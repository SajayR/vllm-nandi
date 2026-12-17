# SPDX-License-Identifier: Apache-2.0
"""vLLM VerifyAndUpdateConfig hook for NandiEncoderModel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.transformers_utils.config import get_pooling_config

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_MATRYOSHKA_DIMS_BY_HIDDEN: dict[int, list[int]] = {
    768: [128, 256, 512, 768],
    1024: [128, 256, 512, 768, 1024],
}


class NandiEncoderModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        hf_config = model_config.hf_config
        if hasattr(hf_config, "matryoshka_dimensions") or hasattr(
            hf_config, "is_matryoshka"
        ):
            return
        if get_pooling_config(model_config.model, model_config.revision) is None:
            return
        dims = _MATRYOSHKA_DIMS_BY_HIDDEN.get(hf_config.hidden_size)
        if dims is not None:
            hf_config.matryoshka_dimensions = dims
            logger.info(
                "Inferred EmbeddingNandi Matryoshka dimensions %s; override via "
                "hf_overrides={'is_matryoshka': False} for non-MRL fine-tunes.",
                dims,
            )
