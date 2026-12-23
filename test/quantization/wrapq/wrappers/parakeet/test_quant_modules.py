# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the Parakeet feed-forward, attention and convolution wrappers."""

import unittest

import torch
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.wrappers.parakeet.quant_attention import (
    QuantParakeetEncoderAttention,
    relative_shift,
)
from tico.quantization.wrapq.wrappers.parakeet.quant_convolution import (
    QuantParakeetEncoderConvolutionModule,
)
from tico.quantization.wrapq.wrappers.parakeet.quant_feed_forward import (
    QuantParakeetEncoderFeedForward,
)
from tico.quantization.wrapq.wrappers.registry import lookup

from test.quantization.wrapq.wrappers.parakeet.common import (
    HAS_PARAKEET,
    HEADS,
    HIDDEN,
    KERNEL,
    make_ctc_model,
    positions,
    SKIP_MESSAGE,
    sqnr,
)

LENGTH = 7
FILL = PTQConfig().attention_mask_fill_value


@unittest.skipUnless(HAS_PARAKEET, SKIP_MESSAGE)
class ParakeetModulesTest(unittest.TestCase):
    """Compare each wrapper with the Hugging Face module it replaces."""

    def setUp(self) -> None:
        self.model = make_ctc_model()
        self.block = self.model.encoder.layers[0]
        self.x = torch.randn(2, LENGTH, HIDDEN)
        grad = torch.no_grad()
        grad.__enter__()
        self.addCleanup(grad.__exit__, None, None, None)

    def test_registry(self) -> None:
        for module, wrapper in (
            (self.block.feed_forward1, QuantParakeetEncoderFeedForward),
            (self.block.self_attn, QuantParakeetEncoderAttention),
            (self.block.conv, QuantParakeetEncoderConvolutionModule),
        ):
            self.assertIs(lookup(type(module)), wrapper)

    def test_feed_forward_folds_output_scale(self) -> None:
        """Scale both weight and bias without touching the source module."""
        source = self.block.feed_forward1
        weight = source.linear2.weight.clone()
        wrapper = QuantParakeetEncoderFeedForward(source, output_scale=0.5)
        torch.testing.assert_close(wrapper(self.x), 0.5 * source(self.x))
        self.assertTrue(torch.equal(source.linear2.weight, weight))

    def test_relative_shift_matches_native(self) -> None:
        """Match the padded shift, including cached keys and one query."""
        native = self.block.self_attn._rel_shift
        for queries, keys in ((7, 7), (3, 8), (1, 6), (1, 1), (2, 2)):
            with self.subTest(queries=queries, keys=keys):
                scores = torch.randn(2, HEADS, queries, 2 * keys - 1)
                self.assertTrue(
                    torch.equal(
                        relative_shift(scores, keys), native(scores)[..., :keys]
                    )
                )

    def test_attention_matches_native(self) -> None:
        """Match unmasked and padded attention before quantization."""
        source = self.block.self_attn
        pos = positions(self.model, LENGTH).expand(2, -1, -1)
        wrapper = QuantParakeetEncoderAttention(source)
        torch.testing.assert_close(
            wrapper(self.x, pos), source(self.x, pos)[0], rtol=1e-5, atol=1e-6
        )
        keep = torch.arange(LENGTH) < 5
        additive = torch.where(keep, 0.0, FILL)[None, None, None]
        native = source(self.x, pos, attention_mask=keep.expand(2, 1, LENGTH, LENGTH))[
            0
        ]
        torch.testing.assert_close(
            wrapper(self.x, pos, attention_mask=additive),
            native,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_attention_cache_matches_full_context(self) -> None:
        """Reproduce the last frames of a full pass from cached inputs."""
        wrapper = QuantParakeetEncoderAttention(self.block.self_attn)
        pos = positions(self.model, LENGTH)
        full = wrapper(self.x, pos)
        output, cache = wrapper(self.x[:, 4:], pos, past_hidden_states=self.x[:, :4])
        torch.testing.assert_close(output, full[:, 4:], rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(cache, self.x[:, 3:]))

    def test_attention_rejects_invalid_inputs(self) -> None:
        wrapper = QuantParakeetEncoderAttention(self.block.self_attn)
        pos = positions(self.model, LENGTH)
        with self.assertRaisesRegex(ValueError, "relative positions"):
            wrapper(self.x, pos[:, 1:])
        with self.assertRaisesRegex(TypeError, "floating-point mask"):
            wrapper(
                self.x,
                pos,
                attention_mask=torch.ones(1, 1, 1, LENGTH, dtype=torch.bool),
            )

    def test_convolution_matches_native(self) -> None:
        """Fold BatchNorm and match unmasked and padded convolution."""
        source = self.block.conv
        wrapper = QuantParakeetEncoderConvolutionModule(source)
        torch.testing.assert_close(
            wrapper(self.x), source(self.x), rtol=1e-5, atol=1e-6
        )
        keep = torch.arange(LENGTH) < 5
        square = (keep[:, None] & keep[None]).expand(2, 1, LENGTH, LENGTH)
        torch.testing.assert_close(
            wrapper(self.x, conv_mask=keep[None, None].float()),
            source(self.x, attention_mask=square),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_convolution_cache(self) -> None:
        """Chain chunks causally and keep the offline alignment with zeros."""
        wrapper = QuantParakeetEncoderConvolutionModule(self.block.conv)
        half = (KERNEL - 1) // 2
        zeros = torch.zeros(2, HIDDEN, 2 * half)
        torch.testing.assert_close(
            wrapper(self.x, past_conv_states=zeros[..., :half])[0], wrapper(self.x)
        )

        full, _ = wrapper(self.x, past_conv_states=zeros)
        first, cache = wrapper(self.x[:, :3], past_conv_states=zeros)
        second, cache = wrapper(self.x[:, 3:], past_conv_states=cache)
        self.assertEqual(cache.shape, zeros.shape)
        torch.testing.assert_close(torch.cat((first, second), 1), full)

        for frames in (half - 1, 2 * half + 1):
            with self.assertRaisesRegex(ValueError, "past_conv_states"):
                wrapper(self.x, past_conv_states=torch.zeros(2, HIDDEN, frames))

    def test_convolution_requires_eval(self) -> None:
        with self.assertRaisesRegex(ValueError, "eval"):
            QuantParakeetEncoderConvolutionModule(self.block.conv.train())

    def test_masks_are_optional_capabilities(self) -> None:
        """Freeze without masks, then refuse to run the uncalibrated path."""
        pos = positions(self.model, LENGTH)
        attention = QuantParakeetEncoderAttention(self.block.self_attn)
        convolution = QuantParakeetEncoderConvolutionModule(self.block.conv)
        fp_attention = attention(self.x, pos)
        fp_convolution = convolution(self.x)
        for wrapper in (attention, convolution):
            wrapper.enable_calibration()
        attention(self.x, pos)
        convolution(self.x)
        for wrapper in (attention, convolution):
            wrapper.freeze_qparams()

        self.assertGreater(sqnr(fp_attention, attention(self.x, pos)), 25)
        self.assertGreater(sqnr(fp_convolution, convolution(self.x)), 25)
        with self.assertRaisesRegex(RuntimeError, "attention_mask"):
            attention(self.x, pos, attention_mask=torch.zeros(1, 1, 1, LENGTH))
        with self.assertRaisesRegex(RuntimeError, "conv_mask"):
            convolution(self.x, conv_mask=torch.ones(1, 1, LENGTH))


if __name__ == "__main__":
    unittest.main()
