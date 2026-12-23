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

from typing import cast, Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from transformers.models.parakeet.modeling_parakeet import (
        ParakeetEncoderSubsamplingConv2D,
    )

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.linear_folding import fold_output_scale_into_linear
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoderSubsamplingConv2D",
)
class QuantParakeetEncoderSubsamplingConv2D(QuantModuleBase):
    """Quantize the convolutional mel-spectrogram subsampling.

    Args:
        output_scale: Constant multiplied into the output. The encoder passes its
            input scale here so that it is folded into ``linear``.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
        output_scale: float = 1.0,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetEncoderSubsamplingConv2D", fp)
        layers_cfg = self.qcfg.child("layers")
        layers_name = join_name(fp_name, "layers")
        self.layers = nn.ModuleList(
            PTQWrapper(
                layer,
                qcfg=layers_cfg.child(str(idx)),
                fp_name=join_name(layers_name, str(idx)),
            )
            for idx, layer in enumerate(fp.layers)
        )
        linear = fp.linear
        if output_scale != 1.0:
            linear = fold_output_scale_into_linear(linear, scale=output_scale)
        self.linear = PTQWrapper(
            linear,
            qcfg=self.qcfg.child("linear"),
            fp_name=join_name(fp_name, "linear"),
        )

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """Map ``(B, frames, mels)`` features to ``(B, T, hidden)``."""
        x = input_features.unsqueeze(1)
        for layer in self.layers:
            x = layer(x)
        x = x.transpose(1, 2)
        return self.linear(x.reshape(x.shape[0], x.shape[1], -1))

    def observation_sources(self):
        """Declare no local sites; every observer belongs to a child wrapper."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return ()
