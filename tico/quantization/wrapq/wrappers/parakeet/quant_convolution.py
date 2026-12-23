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

from typing import cast, Optional, TYPE_CHECKING, Union

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

if TYPE_CHECKING:
    from transformers.models.parakeet.modeling_parakeet import (
        ParakeetEncoderConvolutionModule,
    )

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.parakeet.utils import require_float_mask
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoderConvolutionModule",
)
class QuantParakeetEncoderConvolutionModule(QuantModuleBase):
    """Quantize the Conformer convolution module.

    BatchNorm is folded into the depthwise convolution before calibration, so
    the module must be in evaluation mode when it is prepared.

    ``conv_mask`` has shape ``(B, 1, T)`` or ``(1, 1, T)`` and holds one for
    valid and zero for padded frames. It is an optional capability and must be
    present during calibration to be usable afterwards.

    ``past_conv_states`` of shape ``(B, C, L)`` holds the depthwise inputs of the
    preceding frames and replaces the left zero padding. ``L = kernel - 1``
    makes the convolution causal, while ``L = (kernel - 1) / 2`` keeps the
    offline alignment. The cache shares the grid of the GLU output.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetEncoderConvolutionModule", fp)
        if fp.norm.training:
            raise ValueError(
                "Parakeet convolution folds BatchNorm running statistics; call "
                "model.eval() before prepare()."
            )
        self.padding = int(fp.padding)

        def wrap(module: nn.Module, name: str) -> PTQWrapper:
            return PTQWrapper(
                module,
                qcfg=self.qcfg.child(name),
                fp_name=join_name(fp_name, name),
            )

        self.pointwise_conv1 = wrap(fp.pointwise_conv1, "pointwise_conv1")
        self.depthwise_conv = wrap(
            fuse_conv_bn_eval(fp.depthwise_conv, fp.norm), "depthwise_conv"
        )
        self.activation = wrap(fp.activation, "activation")
        self.pointwise_conv2 = wrap(fp.pointwise_conv2, "pointwise_conv2")

        self.obs_gate = self._make_obs("gate")
        self.obs_glu = self._make_obs("glu")
        self.obs_conv_mask = self._make_obs("conv_mask")

    def forward(
        self,
        hidden_states: torch.Tensor,
        conv_mask: Optional[torch.Tensor] = None,
        past_conv_states: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Return the module output, plus the next cache when one is given."""
        length = hidden_states.shape[1]
        expanded = self.pointwise_conv1(hidden_states.transpose(1, 2))
        value, gate = torch.chunk(expanded, 2, dim=1)
        gate = self._fq(torch.sigmoid(gate), self.obs_gate)
        x = self._fq(value * gate, self.obs_glu)
        if conv_mask is not None:
            self.require_capability("conv_mask")
            require_float_mask(conv_mask, "conv_mask")
            # Zero and the GLU values are exact on the GLU grid already.
            x = self._fq(x * self._fq(conv_mask, self.obs_conv_mask), self.obs_glu)

        next_cache: Optional[torch.Tensor] = None
        if past_conv_states is None:
            x = self.depthwise_conv(x)
        else:
            cache_length = past_conv_states.shape[-1]
            if not self.padding <= cache_length <= 2 * self.padding:
                raise ValueError(
                    f"past_conv_states must hold {self.padding} to "
                    f"{2 * self.padding} frames, got {cache_length}."
                )
            past = self._fq(past_conv_states, self.obs_glu)
            x = torch.cat((past, x), dim=-1)
            next_cache = x[..., length:]
            # Window j starts at cached frame j, which is centered at j + padding.
            x = self.depthwise_conv(x)[..., self.padding : self.padding + length]

        output = self.pointwise_conv2(self.activation(x)).transpose(1, 2)
        if next_cache is None:
            return output
        return output, next_cache

    def local_observer_groups(self):
        """Gate masked execution on calibration coverage of the mask."""
        return {
            "required": (self.obs_gate, self.obs_glu),
            "conv_mask": (self.obs_conv_mask,),
        }

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return self.obs_gate, self.obs_glu, self.obs_conv_mask
