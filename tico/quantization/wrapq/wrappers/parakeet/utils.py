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

import torch


def require_float_mask(mask: torch.Tensor, name: str) -> None:
    """Reject Hugging Face keep masks where a precomputed float mask is needed.

    Boolean masks have the opposite meaning of an additive mask, so accepting
    one silently would attend to the padded frames only.
    """
    if not mask.is_floating_point():
        raise TypeError(
            f"{name} must be a precomputed floating-point mask, got {mask.dtype}."
        )
