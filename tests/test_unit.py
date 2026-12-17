"""Local unit tests for vllm-nandi config and tokenizer parity (no vLLM required)."""

from __future__ import annotations

import pytest
from transformers import AutoConfig, AutoTokenizer

from vllm_nandi.config import NandiEncoderConfig
from vllm_nandi.tokenizer import NandiEncoderTokenizer

HF_REPOS = [
    "FrontiersMind/EmbeddingNandi-450M",
    "FrontiersMind/NandiBERT-450M",
]


def test_config_validation():
    cfg = NandiEncoderConfig()
    assert cfg.model_type == "nandi_encoder"
    assert cfg.head_dim == 128
    assert cfg.layer_sharing_repeats == 1

    cfg_shared = NandiEncoderConfig(layer_sharing=True, layer_sharing_repeats=3)
    assert cfg_shared.layer_sharing_repeats == 3

    cfg_mlm = NandiEncoderConfig(mlm_head="dense", classifier_head="mlm")
    assert cfg_mlm.classifier_head == "mlm"

    with pytest.raises(ValueError):
        NandiEncoderConfig(classifier_pooling="last")
    with pytest.raises(ValueError):
        NandiEncoderConfig(factorized_embedding=True, embedding_rank=0)
    with pytest.raises(ValueError):
        NandiEncoderConfig(mlm_head="unknown")
    with pytest.raises(ValueError):
        NandiEncoderConfig(classifier_head="unknown")
    with pytest.raises(ValueError):
        NandiEncoderConfig(mlm_head="tied_factorized", classifier_head="mlm")


def test_local_config_and_tokenizer_match_remote():
    # Load upstream remote configs BEFORE registering NandiEncoderConfig so the
    # comparison checks the plugin class against FrontiersMind's remote module.
    remote_cfgs = {
        repo_id: AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
        for repo_id in HF_REPOS
    }
    remote_toks = {
        repo_id: AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        for repo_id in HF_REPOS
    }

    AutoConfig.register("nandi_encoder", NandiEncoderConfig, exist_ok=True)
    AutoTokenizer.register(
        NandiEncoderConfig,
        fast_tokenizer_class=NandiEncoderTokenizer,
        exist_ok=True,
    )

    samples = [
        "task: search result | query: What causes the northern lights?",
        "task: search result | query: फ्रांस की राजधानी क्या है?",
        "title: none | text: phone ki battery jaldi khatam kyun hoti hai",
        "The capital of India is <|mask|>.",
        "def reverse(s):\n    return s[::-1]",
    ]

    for repo_id in HF_REPOS:
        cfg_remote = remote_cfgs[repo_id]
        cfg_local = AutoConfig.from_pretrained(repo_id, trust_remote_code=False)
        assert isinstance(cfg_local, NandiEncoderConfig)
        assert type(cfg_local) is not type(cfg_remote)
        for attr in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rms_norm_eps",
            "factorized_embedding",
            "embedding_rank",
            "qk_norm",
            "rope_parameters",
        ):
            assert getattr(cfg_local, attr) == getattr(cfg_remote, attr), (repo_id, attr)

        tok_remote = remote_toks[repo_id]
        tok_local = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
        assert isinstance(tok_local, NandiEncoderTokenizer)
        for text in samples:
            assert tok_local.encode(text) == tok_remote.encode(text), (repo_id, text)
        words = ["New", "Delhi", "is", "<|mask|>"]
        assert tok_local(words, is_split_into_words=True)["input_ids"] == tok_remote(
            words, is_split_into_words=True
        )["input_ids"]
