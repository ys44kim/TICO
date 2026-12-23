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
    from transformers.modeling_outputs import BaseModelOutput
    from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.parakeet.quant_subsampling import (
    QuantParakeetEncoderSubsamplingConv2D,
)
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoder",
)
class QuantParakeetEncoder(QuantModuleBase):
    """Quantize the offline FastConformer encoder.

    ``attention_mask`` and ``conv_mask`` are precomputed at the subsampled frame
    rate and are both needed to pad an utterance to a static length. They replace
    the boolean feature-rate mask of the Hugging Face module, which is rejected.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetEncoder", fp)
        self.config = fp.config
        self.subsampling = QuantParakeetEncoderSubsamplingConv2D(
            fp.subsampling,
            qcfg=self.qcfg.child("subsampling"),
            fp_name=join_name(fp_name, "subsampling"),
            output_scale=float(fp.input_scale),
        )
        # Depends only on the sequence length, so a static export folds it. The
        # consuming projection owns its quantization grid.
        self.encode_positions = fp.encode_positions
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

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
    ) -> "BaseModelOutput":
        from transformers.modeling_outputs import BaseModelOutput

        x = self.subsampling(input_features)
        position_embeddings = self.encode_positions(x[:1])
        for layer in self.layers:
            x = layer(
                x,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                conv_mask=conv_mask,
            )
        return BaseModelOutput(last_hidden_state=x)

    def observation_sources(self):
        """Declare no local sites; every observer belongs to a child wrapper."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return ()
