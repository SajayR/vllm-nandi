# Copyright 2026 FrontiersMind. All rights reserved.
# Modified by vllm-nandi contributors to unify EmbeddingNandi and NandiBERT config defaults.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Hugging Face configuration for NandiEncoder models."""

from __future__ import annotations

from transformers.configuration_utils import PretrainedConfig


class NandiEncoderConfig(PretrainedConfig):
    """Configuration for the bidirectional Nandi encoder (NandiBERT / EmbeddingNandi)."""

    model_type = "nandi_encoder"

    def __init__(
        self,
        vocab_size: int = 100352,
        hidden_size: int = 1024,
        intermediate_size: int = 3712,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 8,
        num_key_value_heads: int | None = 2,
        head_dim: int | None = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        pad_token_id: int = 3,
        bos_token_id: int = 0,
        eos_token_id: int = 0,
        mask_token_id: int = 4,
        tie_word_embeddings: bool = False,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        mlp_bias: bool = False,
        factorized_embedding: bool = True,
        embedding_rank: int = 512,
        layer_sharing: bool = False,
        layer_sharing_repeats: int = 1,
        classifier_pooling: str = "mean",
        classifier_dropout: float = 0.0,
        qk_norm: bool = True,
        mlm_head: str = "tied_factorized",
        mlm_head_act: str = "silu",
        mlm_head_decoder_bias: bool = False,
        classifier_head: str | None = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        )
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.mask_token_id = mask_token_id
        self.rope_parameters = (
            rope_parameters
            if rope_parameters is not None
            else {"rope_type": "default", "rope_theta": 1000000.0}
        )
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.factorized_embedding = factorized_embedding
        self.embedding_rank = embedding_rank
        self.layer_sharing = layer_sharing
        self.layer_sharing_repeats = layer_sharing_repeats if layer_sharing else 1
        if classifier_pooling not in ("mean", "first"):
            raise ValueError(
                f"`classifier_pooling` must be 'mean' or 'first', got {classifier_pooling!r}"
            )
        self.classifier_pooling = classifier_pooling
        self.classifier_dropout = classifier_dropout
        self.qk_norm = qk_norm
        if mlm_head not in ("tied_factorized", "dense"):
            raise ValueError(
                f"`mlm_head` must be 'tied_factorized' or 'dense', got {mlm_head!r}"
            )
        self.mlm_head = mlm_head
        self.mlm_head_act = mlm_head_act
        self.mlm_head_decoder_bias = mlm_head_decoder_bias
        if classifier_head not in (None, "mlm"):
            raise ValueError(
                f"`classifier_head` must be None or 'mlm', got {classifier_head!r}"
            )
        if classifier_head == "mlm" and mlm_head != "dense":
            raise ValueError(
                "`classifier_head='mlm'` needs the dense MLM head (`mlm_head='dense'`)."
            )
        self.classifier_head = classifier_head

        if self.factorized_embedding and self.embedding_rank <= 0:
            raise ValueError(
                f"`embedding_rank` must be positive when `factorized_embedding=True`, "
                f"got {embedding_rank}."
            )
        if self.layer_sharing_repeats < 1:
            raise ValueError(
                f"`layer_sharing_repeats` must be >= 1, got {self.layer_sharing_repeats}."
            )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
