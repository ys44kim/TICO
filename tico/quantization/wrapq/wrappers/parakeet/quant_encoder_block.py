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

if TYPE_CHECKING:
    from transformers.models.parakeet.modeling_parakeet import ParakeetEncoderBlock

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.parakeet.quant_feed_forward import (
    QuantParakeetEncoderFeedForward,
)
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoderBlock",
)
class QuantParakeetEncoderBlock(QuantModuleBase):
    """Quantize one FastConformer block.

    See the attention and convolution wrappers for the mask and cache contracts.
    Without caches the block returns the hidden states. With both caches it
    returns ``(hidden_states, next_hidden_states, next_conv_states)``.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetEncoderBlock", fp)

        def wrap(name: str) -> PTQWrapper:
            return PTQWrapper(
                getattr(fp, name),
                qcfg=self.qcfg.child(name),
                fp_name=join_name(fp_name, name),
            )

        def half_step(name: str) -> QuantParakeetEncoderFeedForward:
            return QuantParakeetEncoderFeedForward(
                getattr(fp, name),
                qcfg=self.qcfg.child(name),
                fp_name=join_name(fp_name, name),
                output_scale=0.5,
            )

        self.norm_feed_forward1 = wrap("norm_feed_forward1")
        self.feed_forward1 = half_step("feed_forward1")
        self.norm_self_att = wrap("norm_self_att")
        self.self_attn = wrap("self_attn")
        self.norm_conv = wrap("norm_conv")
        self.conv = wrap("conv")
        self.norm_feed_forward2 = wrap("norm_feed_forward2")
        self.feed_forward2 = half_step("feed_forward2")
        self.norm_out = wrap("norm_out")

        self.obs_act_in = self._make_obs("act_in")
        self.obs_post_feed_forward1 = self._make_obs("post_feed_forward1")
        self.obs_post_attention = self._make_obs("post_attention")
        self.obs_post_conv = self._make_obs("post_conv")
        self.obs_post_feed_forward2 = self._make_obs("post_feed_forward2")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        past_hidden_states: Optional[torch.Tensor] = None,
        past_conv_states: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if (past_hidden_states is None) != (past_conv_states is None):
            raise ValueError(
                "past_hidden_states and past_conv_states must be given together."
            )
        streaming = past_hidden_states is not None

        x = self._fq(hidden_states, self.obs_act_in)
        x = self._fq(
            x + self.feed_forward1(self.norm_feed_forward1(x)),
            self.obs_post_feed_forward1,
        )

        attention = self.self_attn(
            self.norm_self_att(x),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_hidden_states=past_hidden_states,
        )
        if streaming:
            attention, next_hidden_states = attention
        x = self._fq(x + attention, self.obs_post_attention)

        convolution = self.conv(
            self.norm_conv(x),
            conv_mask=conv_mask,
            past_conv_states=past_conv_states,
        )
        if streaming:
            convolution, next_conv_states = convolution
        x = self._fq(x + convolution, self.obs_post_conv)

        x = self._fq(
            x + self.feed_forward2(self.norm_feed_forward2(x)),
            self.obs_post_feed_forward2,
        )
        x = self.norm_out(x)
        if streaming:
            return x, next_hidden_states, next_conv_states
        return x

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return (
            self.obs_act_in,
            self.obs_post_feed_forward1,
            self.obs_post_attention,
            self.obs_post_conv,
            self.obs_post_feed_forward2,
        )
