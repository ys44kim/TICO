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

"""Unit tests for regular, depthwise and pointwise Conv1d WrapQ support."""

from __future__ import annotations

import unittest

import tico
import torch
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_conv1d import QuantConv1d
from tico.quantization.wrapq.wrappers.registry import lookup
from torch import nn


def _config(bits: int) -> PTQConfig:
    """Create the UINT8 or INT16 policy used by the tests."""
    dtype = DType.uint(8) if bits == 8 else DType.int(16)
    return PTQConfig(activation=affine(dtype), weight=affine(dtype))


def _modules() -> dict[str, nn.Conv1d]:
    return {
        "regular": nn.Conv1d(4, 6, kernel_size=3, stride=2, padding=1),
        "depthwise": nn.Conv1d(4, 4, kernel_size=5, padding=2, groups=4),
        "pointwise": nn.Conv1d(4, 8, kernel_size=1, bias=False),
    }


class QuantConv1dTest(unittest.TestCase):
    """Verify Conv1d registration, calibration, and fake quantization."""

    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_registry_maps_torch_conv1d(self) -> None:
        self.assertIs(lookup(nn.Conv1d), QuantConv1d)

    def test_weight_observer_axis_and_symmetry(self) -> None:
        """Use output channels, with the symmetry of the configured dtype."""
        for bits, weight, activation in (
            (8, QScheme.PER_CHANNEL_ASYMM, QScheme.PER_TENSOR_ASYMM),
            (16, QScheme.PER_CHANNEL_SYMM, QScheme.PER_TENSOR_SYMM),
        ):
            with self.subTest(bits=bits):
                wrapper = QuantConv1d(nn.Conv1d(3, 5, 3), qcfg=_config(bits))
                self.assertEqual(wrapper.obs_weight.channel_axis, 0)
                self.assertIs(wrapper.obs_weight.qscheme, weight)
                self.assertIs(wrapper.obs_act_in.qscheme, activation)
                self.assertIs(wrapper.obs_act_out.qscheme, activation)

    def test_modes_match_native_convolution(self) -> None:
        """Stay exact before freezing and within the output grid error after."""
        x = torch.randn(2, 4, 16)
        for name, module in _modules().items():
            for bits in (8, 16):
                with self.subTest(module=name, bits=bits), torch.no_grad():
                    expected = module(x)
                    wrapper = QuantConv1d(module, qcfg=_config(bits))
                    self.assertTrue(torch.equal(wrapper(x), expected))
                    wrapper.enable_calibration()
                    self.assertTrue(torch.equal(wrapper(x), expected))
                    wrapper.freeze_qparams()
                    actual = wrapper(x)
                    scale = wrapper.obs_weight.require_frozen().scale
                    assert scale is not None
                    self.assertEqual(scale.numel(), module.out_channels)
                    self.assertFalse(torch.equal(actual, expected))
                    noise = (actual - expected).pow(2).mean()
                    self.assertGreater(expected.pow(2).mean() / noise, 1e3)

    def test_circle_matches_fake_quantized_module(self) -> None:
        """Lower to integer Conv2D without leaving a float activation."""
        x = torch.randn(1, 4, 16)
        for name, module in _modules().items():
            with self.subTest(module=name), torch.no_grad():
                prepared = prepare(module.eval(), _config(8))
                prepared(x)
                quantized = convert(prepared).eval()
                expected = quantized(x)
                runtime = CircleReferenceRuntime(
                    tico.convert(quantized, (x,)).circle_binary
                )
                actual = runtime.run(
                    [x.numpy()], mode=ExecutionMode.FAKE_QUANTIZE
                ).outputs[0]
                grid = runtime.output_tensors[0].quantization
                assert grid is not None
                torch.testing.assert_close(
                    torch.as_tensor(actual), expected, rtol=0, atol=grid.scale[0]
                )
                for tensor in runtime.program.tensors:
                    if not tensor.is_constant:
                        self.assertEqual(str(tensor.dtype), "uint8")

                # The filter layout must be folded, with one scale per channel
                # on the axis that the Circle convolution reads.
                (conv,) = [
                    operator
                    for operator in runtime.program.operators
                    if operator.name in ("CONV_2D", "DEPTHWISE_CONV_2D")
                ]
                weight = runtime.program.tensor(conv.inputs[1])
                self.assertTrue(weight.is_constant)
                assert weight.quantization is not None
                self.assertEqual(len(weight.quantization.scale), module.out_channels)
                self.assertEqual(
                    weight.quantization.quantized_dimension,
                    3 if conv.name == "DEPTHWISE_CONV_2D" else 0,
                )


if __name__ == "__main__":
    unittest.main()
