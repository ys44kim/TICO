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
        ParakeetEncoderFeedForward,
    )

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.linear_folding import fold_output_scale_into_linear
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoderFeedForward",
)
class QuantParakeetEncoderFeedForward(QuantModuleBase):
    """Quantize the Conformer feed-forward module.

    Args:
        output_scale: Constant multiplied into the output. The Conformer block
            passes its half-step residual factor here so that the factor is
            folded into ``linear2`` and needs no runtime multiplication.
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
        fp = cast("ParakeetEncoderFeedForward", fp)
        linear2 = fp.linear2
        if output_scale != 1.0:
            linear2 = fold_output_scale_into_linear(linear2, scale=output_scale)

        def wrap(module: nn.Module, name: str) -> PTQWrapper:
            return PTQWrapper(
                module,
                qcfg=self.qcfg.child(name),
                fp_name=join_name(fp_name, name),
            )

        self.linear1 = wrap(fp.linear1, "linear1")
        self.activation = wrap(fp.activation, "activation")
        self.linear2 = wrap(linear2, "linear2")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.activation(self.linear1(hidden_states)))

    def observation_sources(self):
        """Declare no local sites; every observer belongs to a child wrapper."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return ()
