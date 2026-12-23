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
    from transformers.modeling_outputs import CausalLMOutput
    from transformers.models.parakeet.modeling_parakeet import ParakeetForCTC

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetForCTC",
)
class QuantParakeetForCTC(QuantModuleBase):
    """Quantize the FastConformer encoder with its CTC head.

    See :class:`QuantParakeetEncoder` for the mask inputs.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetForCTC", fp)
        self.config = fp.config
        self.encoder = PTQWrapper(
            fp.encoder,
            qcfg=self.qcfg.child("encoder"),
            fp_name=join_name(fp_name, "encoder"),
        )
        self.ctc_head = PTQWrapper(
            fp.ctc_head,
            qcfg=self.qcfg.child("ctc_head"),
            fp_name=join_name(fp_name, "ctc_head"),
        )

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
    ) -> "CausalLMOutput":
        from transformers.modeling_outputs import CausalLMOutput

        hidden_states = self.encoder(
            input_features, attention_mask=attention_mask, conv_mask=conv_mask
        ).last_hidden_state
        logits = self.ctc_head(hidden_states.transpose(1, 2)).transpose(1, 2)
        return CausalLMOutput(logits=logits)

    def observation_sources(self):
        """Declare no local sites; every observer belongs to a child wrapper."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return ()
