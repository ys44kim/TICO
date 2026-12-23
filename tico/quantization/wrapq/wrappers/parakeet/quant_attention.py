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
    from transformers.models.parakeet.modeling_parakeet import ParakeetEncoderAttention

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.utils.linear_folding import fold_output_scale_into_linear
from tico.quantization.wrapq.utils.utils import join_name
from tico.quantization.wrapq.wrappers.parakeet.utils import require_float_mask
from tico.quantization.wrapq.wrappers.ptq_wrapper import PTQWrapper
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from tico.quantization.wrapq.wrappers.registry import try_register


def relative_shift(scores: torch.Tensor, key_length: int) -> torch.Tensor:
    """Align relative-position scores with absolute key positions.

    Equivalent to the Transformer-XL shift followed by ``[..., :key_length]``:
    ``out[..., i, j] = scores[..., i, j + Q - 1 - i]``. The usual form pads a
    zero column first. This one only reshapes and slices, so the result stays on
    the quantization grid of ``scores`` without an extra Pad operator.

    Args:
        scores: Tensor of shape ``(B, H, Q, P)`` with ``P = 2 * key_length - 1``.
        key_length: Number of keys, including any cached left context.
    """
    batch, heads, query_length, position_length = scores.shape
    if query_length == 1:
        return scores[..., :key_length]
    stride = position_length - 1
    start = query_length - 1
    flat = scores.reshape(batch, heads, query_length * position_length)
    flat = flat[..., start : start + query_length * stride]
    return flat.reshape(batch, heads, query_length, stride)[..., :key_length]


@try_register(
    "transformers.models.parakeet.modeling_parakeet.ParakeetEncoderAttention",
)
class QuantParakeetEncoderAttention(QuantModuleBase):
    """Quantize multi-head attention with relative positional encoding.

    The score factor ``1 / sqrt(d)`` is folded into ``k_proj`` and
    ``relative_k_proj``.

    ``attention_mask`` is an additive floating-point mask broadcastable to
    ``(B, H, Q, K)``: zero keeps a key and
    ``PTQConfig.attention_mask_fill_value`` hides it. It is an optional
    capability and must be present during calibration to be usable afterwards.

    ``past_hidden_states`` holds the attention inputs of the preceding frames
    for cache-aware streaming. It shares the quantization grid of
    ``hidden_states``, so an output cache can be fed back without requantization.
    """

    def __init__(
        self,
        fp: nn.Module,
        *,
        qcfg: Optional[PTQConfig] = None,
        fp_name: Optional[str] = None,
    ):
        super().__init__(qcfg, fp_name=fp_name)
        fp = cast("ParakeetEncoderAttention", fp)
        if fp.num_key_value_groups != 1:
            raise NotImplementedError(
                "Parakeet attention with grouped key/value heads is not supported."
            )
        self.config = fp.config
        self.layer_idx = fp.layer_idx
        self.head_dim = fp.head_dim
        self.num_heads = fp.config.num_attention_heads

        def wrap(module: nn.Module, name: str) -> PTQWrapper:
            return PTQWrapper(
                module,
                qcfg=self.qcfg.child(name),
                fp_name=join_name(fp_name, name),
            )

        def scaled(linear: nn.Linear) -> nn.Linear:
            return fold_output_scale_into_linear(linear, scale=float(fp.scaling))

        self.q_proj = wrap(fp.q_proj, "q_proj")
        self.k_proj = wrap(scaled(fp.k_proj), "k_proj")
        self.v_proj = wrap(fp.v_proj, "v_proj")
        self.o_proj = wrap(fp.o_proj, "o_proj")
        self.relative_k_proj = wrap(scaled(fp.relative_k_proj), "relative_k_proj")
        self.bias_u = fp.bias_u
        self.bias_v = fp.bias_v

        mk = self._make_obs
        self.obs_hidden = mk("hidden")
        # Scalar grids: these parameters are added to activations.
        self.obs_bias_u = mk("bias_u")
        self.obs_bias_v = mk("bias_v")
        self.obs_query_u = mk("query_u")
        self.obs_query_v = mk("query_v")
        self.obs_content_scores = mk("content_scores")
        self.obs_position_scores = mk("position_scores")
        self.obs_logits = mk("logits")
        self.obs_attention_mask = mk("attention_mask")
        self.obs_mask_add = mk("mask_add")
        self.obs_softmax = mk("softmax")
        self.obs_attn_out = mk("attn_out")

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _bias(self, bias: torch.Tensor) -> torch.Tensor:
        return bias.reshape(1, self.num_heads, 1, self.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_hidden_states: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Return the attention output, plus the next cache when one is given."""
        hidden = self._fq(hidden_states, self.obs_hidden)
        context = hidden
        if past_hidden_states is not None:
            past = self._fq(past_hidden_states, self.obs_hidden)
            context = torch.cat((past, hidden), dim=1)
        key_length = context.shape[1]
        if position_embeddings.shape[1] != 2 * key_length - 1:
            raise ValueError(
                f"Expected {2 * key_length - 1} relative positions for "
                f"{key_length} keys, got {position_embeddings.shape[1]}."
            )

        query = self._split_heads(self.q_proj(hidden))
        key = self._split_heads(self.k_proj(context))
        value = self._split_heads(self.v_proj(context))
        relative_key = self._split_heads(self.relative_k_proj(position_embeddings))

        bias_u = self._fq(self._bias(self.bias_u), self.obs_bias_u)
        bias_v = self._fq(self._bias(self.bias_v), self.obs_bias_v)
        query_u = self._fq(query + bias_u, self.obs_query_u)
        query_v = self._fq(query + bias_v, self.obs_query_v)

        content = self._fq(query_u @ key.transpose(-2, -1), self.obs_content_scores)
        position = self._fq(
            query_v @ relative_key.transpose(-2, -1), self.obs_position_scores
        )
        logits = self._fq(
            content + relative_shift(position, key_length), self.obs_logits
        )
        if attention_mask is not None:
            self.require_capability("attention_mask")
            require_float_mask(attention_mask, "attention_mask")
            mask = self._fq(attention_mask, self.obs_attention_mask)
            logits = self._fq(logits + mask, self.obs_mask_add)

        weights = torch.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
        weights = self._fq(weights, self.obs_softmax)
        output = self._fq(weights @ value, self.obs_attn_out)

        batch, query_length, _ = hidden.shape
        output = self.o_proj(output.transpose(1, 2).reshape(batch, query_length, -1))
        if past_hidden_states is None:
            return output
        return output, context[:, key_length - past_hidden_states.shape[1] :]

    def local_observer_groups(self):
        """Gate masked execution on calibration coverage of the mask path."""
        masked = (self.obs_attention_mask, self.obs_mask_add)
        return {
            "required": tuple(o for o in self._all_observers() if o not in masked),
            "attention_mask": masked,
        }

    def observation_sources(self):
        """Declare local observations delivered by this wrapper during forward."""
        return self._runtime_observation_sources()

    def _all_observers(self):
        return (
            self.obs_hidden,
            self.obs_bias_u,
            self.obs_bias_v,
            self.obs_query_u,
            self.obs_query_v,
            self.obs_content_scores,
            self.obs_position_scores,
            self.obs_logits,
            self.obs_attention_mask,
            self.obs_mask_add,
            self.obs_softmax,
            self.obs_attn_out,
        )
