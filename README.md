# vllm-nandi

Native vLLM plugin for FrontiersMind `NandiEncoder` checkpoints (`EmbeddingNandi` and `NandiBERT`). Registers via `vllm.general_plugins` so `vllm serve` and `LLM` work out of the box without `--trust-remote-code`.

## Features

- Native vLLM encoder implementation (`EncoderOnlyAttention` bidirectional GQA on FlashAttention 2, zero KV cache, fused `QKVParallelLinear`, fused `MergedColumnParallelLinear` + `SiluAndMul`, fused `RMSNorm` residual-add, QK-norm, rank-factorized embeddings, `layer_sharing_repeats`, `torch.compile`, piecewise CUDA graphs).
- SentenceTransformers mean pooling, L2 normalization, Matryoshka `dimensions` (`128..1024` for 450M, `128..768` for 150M), and ST task prompt prefixes on `/v2/embed` (`input_type`).
- Bundled `NandiEncoderConfig` and `NandiEncoderTokenizer` registered with Hugging Face and vLLM.
- Supports `NandiEncoderModel`, `NandiForMaskedLM` (served as an embedding encoder), `NandiForSequenceClassification`, and `NandiForTokenClassification`.

## Install

Requires `vllm>=0.35,<0.36` (tested on `vllm==0.35.0`, Python 3.12, `transformers==5.25.1`).

```bash
pip install git+https://github.com/SajayR/vllm-nandi.git
```

If `VLLM_PLUGINS` is set in your environment, include `nandi`.

## Serve

```bash
vllm serve FrontiersMind/EmbeddingNandi-450M --dtype bfloat16
```

OpenAI-compatible `/v1/embeddings` (with optional Matryoshka `dimensions`) and `/score`:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "FrontiersMind/EmbeddingNandi-450M",
    "input": [
      "task: search result | query: What causes the northern lights?",
      "title: none | text: पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।"
    ],
    "dimensions": 256
  }'
```

For `/v1/embeddings`, `/score`, and `LLM.embed`, include the task prompt prefix in the input text. For non-MRL `NandiEncoderModel` fine-tunes, disable inferred Matryoshka dims with `--hf-overrides '{"is_matryoshka": false}'`.

## Offline Python

```python
from vllm import LLM, PoolingParams

llm = LLM(model="FrontiersMind/EmbeddingNandi-450M", dtype="bfloat16")

embs = llm.embed([
    "task: search result | query: फ्रांस की राजधानी क्या है?",
    "title: none | text: पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।",
])

# Matryoshka truncation (re-normalized automatically)
embs_256 = llm.embed(
    ["task: search result | query: phone ki battery jaldi khatam kyun hoti hai"],
    pooling_params=PoolingParams(dimensions=256),
)
```

Tested on `FrontiersMind/EmbeddingNandi-450M`, `FrontiersMind/EmbeddingNandi-150M`, and `FrontiersMind/NandiBERT-450M`.

## Benchmarks

NVIDIA L4 (24 GB), `FrontiersMind/EmbeddingNandi-450M`, BF16, token-ID inputs through mean pooling + L2 normalization (`vllm==0.35.0` default `torch.compile` + piecewise CUDA graphs, 0.85 GiB model weights) vs upstream HF `AutoModel` BF16 `sdpa` and unpadded HF `sdpa` + `F.rms_norm`:

| Workload | Tokens | HF Base | HF Unpad | `vllm-nandi` | vs Base | vs Unpad | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BS=32`, len 128..256 (28% pad) | 5,888 | 269.8 ms | 155.6 ms | 129.6 ms | 2.08x | 1.20x | 45,436 tok/s |
| `BS=32`, len 32..2048 (93% pad) | 4,800 | 3,090.1 ms | 138.4 ms | 112.1 ms | 27.56x | 1.23x | 42,812 tok/s |
| `BS=128`, len 32..2048 (93% pad) | 19,200 | 12,629.7 ms | 579.6 ms | 467.4 ms | 27.02x | 1.24x | 41,075 tok/s |
| `BS=16`, len 64..4096 (88% pad) | 7,936 | 3,781.8 ms | 255.4 ms | 198.6 ms | 19.04x | 1.29x | 39,950 tok/s |
| `BS=4`, len 512..8192 (64% pad) | 11,776 | 2,590.9 ms | 460.9 ms | 362.1 ms | 7.16x | 1.27x | 32,525 tok/s |
| `BS=1`, len 16,384 (0% pad) | 16,384 | 1,119.9 ms | 917.8 ms | 805.6 ms | 1.39x | 1.14x | 20,336 tok/s |
| `BS=1`, len 32,768 (0% pad) | 32,768 | 3,263.9 ms | 2,878.5 ms | 2,585.4 ms | 1.26x | 1.11x | 12,674 tok/s |

Parity against HF FP32: `min_cos = 0.99986` on `EmbeddingNandi-450M` (multilingual + 5,948-token doc), `0.99986` on `EmbeddingNandi-150M`, `0.99991` on `NandiBERT-450M`, and `>= 0.99995` across Matryoshka sizes (`768/512/256/128`).

## License

Apache-2.0. Config and tokenizer classes are adapted from [FrontiersMind/EmbeddingNandi-450M](https://huggingface.co/FrontiersMind/EmbeddingNandi-450M) (Apache-2.0).
