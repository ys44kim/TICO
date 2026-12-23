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

"""Lifecycle and Circle export tests for the Parakeet block and CTC model."""

import copy
import unittest

import tico
import torch
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.wrappers.parakeet.quant_encoder_block import (
    QuantParakeetEncoderBlock,
)
from tico.quantization.wrapq.wrappers.parakeet.quant_for_ctc import QuantParakeetForCTC

from test.quantization.wrapq.wrappers.parakeet.common import (
    HAS_PARAKEET,
    HIDDEN,
    int16_config,
    KERNEL,
    make_ctc_model,
    MELS,
    positions,
    SKIP_MESSAGE,
    sqnr,
)

FRAMES = 64
CHUNK, CACHE = 6, 5
FILL = PTQConfig().attention_mask_fill_value


def _run_circle(module, inputs):
    """Export and execute on the serialized grids; return runtime and outputs."""
    runtime = CircleReferenceRuntime(tico.convert(module, inputs).circle_binary)
    result = runtime.run([x.numpy() for x in inputs], mode=ExecutionMode.FAKE_QUANTIZE)
    return runtime, [torch.as_tensor(x) for x in result.outputs]


@unittest.skipUnless(HAS_PARAKEET, SKIP_MESSAGE)
class ParakeetModelTest(unittest.TestCase):
    """Verify prepare, calibrate, freeze, reload and export."""

    def setUp(self) -> None:
        grad = torch.no_grad()
        grad.__enter__()
        self.addCleanup(grad.__exit__, None, None, None)

    def _assert_integer_circle(self, module, inputs, expected, lsb: float) -> None:
        runtime, actual = _run_circle(module, inputs)
        self.assertEqual(len(actual), len(expected))
        for tensor, value, reference in zip(runtime.output_tensors, actual, expected):
            assert tensor.quantization is not None
            torch.testing.assert_close(
                value, reference, rtol=0, atol=lsb * tensor.quantization.scale[0]
            )
        self.assertNotIn("float32", {str(t.dtype) for t in runtime.program.tensors})

    def test_ctc_lifecycle_and_export(self) -> None:
        """Quantize the complete model, reload it, and export integer Circle."""
        model = make_ctc_model()
        x = torch.randn(1, FRAMES, MELS)
        expected = model(x).logits
        for name, config, minimum in (
            ("uint8", PTQConfig(), 25.0),
            ("int16", int16_config(), 35.0),
        ):
            with self.subTest(config=name):
                prepared = prepare(copy.deepcopy(model), config)
                self.assertIsInstance(prepared.wrapped, QuantParakeetForCTC)
                torch.testing.assert_close(
                    prepared(x).logits, expected, rtol=1e-5, atol=1e-6
                )
                for _ in range(3):
                    prepared(torch.randn(1, FRAMES, MELS))
                prepared(x)
                quantized = convert(prepared).eval()
                logits = quantized(x).logits
                self.assertGreater(sqnr(expected, logits), minimum)

                restored = prepare(copy.deepcopy(model), config).eval()
                restored.load_state_dict(quantized.state_dict())
                self.assertTrue(torch.equal(restored(x).logits, logits))

                # INT16 bias rounding can move a value by a few 1/65536 steps.
                self._assert_integer_circle(
                    quantized, (x,), [logits], 1 if name == "uint8" else 8
                )

    def test_streaming_block_with_masks(self) -> None:
        """Export one block with both masks and both caches."""
        model = make_ctc_model()
        block = model.encoder.layers[0]
        pos = positions(model, CACHE + CHUNK)
        attention_mask = torch.zeros(1, 1, 1, CACHE + CHUNK)
        attention_mask[..., :2] = FILL
        conv_mask = torch.ones(1, 1, CHUNK)
        conv_mask[..., -1] = 0

        def step(module, x, past, conv):
            return module(x, attention_mask, pos, conv_mask, past, conv)

        empty = (torch.zeros(1, CACHE, HIDDEN), torch.zeros(1, HIDDEN, KERNEL - 1))
        prepared = prepare(copy.deepcopy(block), PTQConfig())
        self.assertIsInstance(prepared.wrapped, QuantParakeetEncoderBlock)
        chunks = [torch.randn(1, CHUNK, HIDDEN) for _ in range(4)]
        state, reference = empty, []
        for chunk in chunks:
            output, *state = step(prepared, chunk, *state)
            reference.append(output)

        quantized = convert(prepared).eval()
        attention = quantized.wrapped.self_attn.wrapped
        self.assertTrue(attention.has_capability("attention_mask"))
        state, actual = empty, []
        for chunk in chunks:
            output, *state = step(quantized, chunk, *state)
            actual.append(output)
        self.assertGreater(sqnr(torch.cat(reference), torch.cat(actual)), 25)

        inputs = (chunks[0], attention_mask, pos, conv_mask, *state)
        expected = quantized(*inputs)
        self._assert_integer_circle(quantized, inputs, list(expected), 1)

        # A returned cache re-enters on its own grid, so no requantization occurs.
        hidden_grid = attention.obs_hidden
        self.assertTrue(torch.equal(hidden_grid.fake_quant(expected[1]), expected[1]))

        with self.assertRaisesRegex(ValueError, "given together"):
            quantized(chunks[0], None, pos, None, state[0])


if __name__ == "__main__":
    unittest.main()
