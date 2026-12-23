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

"""Shared synthetic fixtures for the Parakeet wrapper tests."""

import torch
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.config.specs import affine
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.utils.version import has_transformers_for

SKIP_MESSAGE = "required transformers not installed — skipping Parakeet tests"
HAS_PARAKEET = has_transformers_for("parakeet")

HIDDEN = 32
HEADS = 4
KERNEL = 5
MELS = 16


def make_ctc_model(num_layers: int = 1):
    """Create a small random ParakeetForCTC in evaluation mode."""
    from transformers import ParakeetCTCConfig, ParakeetEncoderConfig, ParakeetForCTC

    torch.manual_seed(0)
    encoder = ParakeetEncoderConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=num_layers,
        num_attention_heads=HEADS,
        intermediate_size=64,
        num_mel_bins=MELS,
        subsampling_conv_channels=8,
        subsampling_factor=4,
        conv_kernel_size=KERNEL,
        attention_bias=True,
        scale_input=True,
        attn_implementation="eager",
    )
    model = ParakeetForCTC(
        ParakeetCTCConfig(
            vocab_size=20, pad_token_id=19, encoder_config=encoder.to_dict()
        )
    ).eval()
    # Default BatchNorm statistics are an identity and would hide folding bugs.
    for layer in model.encoder.layers:
        layer.conv.norm.running_mean.uniform_(-0.2, 0.2)
        layer.conv.norm.running_var.uniform_(0.5, 2.0)
        torch.nn.init.normal_(layer.self_attn.bias_u, std=0.5)
        torch.nn.init.normal_(layer.self_attn.bias_v, std=0.5)
    return model


def positions(model, key_length: int) -> torch.Tensor:
    """Return relative position embeddings for ``key_length`` keys."""
    return model.encoder.encode_positions(torch.zeros(1, key_length, HIDDEN))


def int16_config() -> PTQConfig:
    """Use INT16 activations with UINT8 per-channel weights."""
    return PTQConfig(
        activation=affine(DType.int(16)),
        weight=affine(DType.uint(8)),
    )


def sqnr(reference: torch.Tensor, actual: torch.Tensor) -> float:
    """Return the signal-to-quantization-noise ratio in dB."""
    noise = (reference - actual).pow(2).mean()
    return float(10 * torch.log10(reference.pow(2).mean() / noise))
