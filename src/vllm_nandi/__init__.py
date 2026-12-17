# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point for FrontiersMind NandiEncoder models."""

from __future__ import annotations

_MODELS: dict[str, str] = {
    "NandiEncoderModel": "vllm_nandi.modeling:NandiEncoderEmbeddingModel",
    "NandiForMaskedLM": "vllm_nandi.modeling:NandiEncoderEmbeddingModel",
    "NandiForSequenceClassification": "vllm_nandi.modeling:NandiForSequenceClassification",
    "NandiForTokenClassification": "vllm_nandi.modeling:NandiForTokenClassification",
}


def register() -> None:
    """Register NandiEncoder config, tokenizer, and vLLM models (idempotent)."""
    from transformers import AutoConfig, AutoTokenizer
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        register_model_config,
    )
    from vllm.model_executor.models.registry import ModelRegistry

    from vllm_nandi.config import NandiEncoderConfig
    from vllm_nandi.tokenizer import NandiEncoderTokenizer
    from vllm_nandi.vllm_config import NandiEncoderModelConfig

    AutoConfig.register("nandi_encoder", NandiEncoderConfig, exist_ok=True)
    AutoTokenizer.register(
        NandiEncoderConfig,
        fast_tokenizer_class=NandiEncoderTokenizer,
        exist_ok=True,
    )

    supported = ModelRegistry.get_supported_archs()
    for arch, target in _MODELS.items():
        if arch not in supported:
            ModelRegistry.register_model(arch, target)

    if "NandiEncoderModel" not in MODELS_CONFIG_MAP:
        register_model_config("NandiEncoderModel", NandiEncoderModelConfig)
