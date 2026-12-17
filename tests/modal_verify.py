"""Modal L4 end-to-end verification and benchmark harness for vllm-nandi.

Run with:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tests/modal_verify.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "vllm-nandi-verify"
PKG_DIR = Path(__file__).resolve().parents[1]
PATCHED_HF_MODELING = (
    PKG_DIR.parent / "nandi-encoder-pr" / "embedding_nandi" / "modeling_nandi_encoder.py"
)

hf_cache = modal.Volume.from_name("vllm-nandi-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0", "httpx")
    .add_local_dir(str(PKG_DIR), remote_path="/opt/vllm-nandi", copy=True)
)
if PATCHED_HF_MODELING.exists():
    image = image.add_local_file(
        str(PATCHED_HF_MODELING),
        remote_path="/opt/patched_modeling_nandi_encoder.py",
        copy=True,
    )
image = image.run_commands("pip install --no-deps --no-build-isolation /opt/vllm-nandi")

app = modal.App(APP_NAME, image=image)


def _run_py(code: str, label: str) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


_TEST_PLUGIN_AND_EMBED_450M = r"""
import gc, time, json
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from vllm import LLM, PoolingParams
from vllm.model_executor.models.registry import ModelRegistry

# 1. Verify entry-point registration (without importing vllm_nandi manually!)
from importlib.metadata import entry_points
eps = {ep.name: ep.value for ep in entry_points(group="vllm.general_plugins")}
assert eps.get("nandi") == "vllm_nandi:register", f"Unexpected entry points: {eps}"
print("Entry point registered:", eps)

model_id = "FrontiersMind/EmbeddingNandi-450M"
QUERY_PROMPT = "task: search result | query: "
DOC_PROMPT = "title: none | text: "

queries = [
    QUERY_PROMPT + "What causes the northern lights?",
    QUERY_PROMPT + "फ्रांस की राजधानी क्या है?",
    QUERY_PROMPT + "phone ki battery jaldi khatam kyun hoti hai",
]
docs = [
    DOC_PROMPT + "The northern lights are caused by charged particles from the sun hitting the Earth's atmosphere.",
    DOC_PROMPT + "पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।",
    DOC_PROMPT + "Phone batteries drain quickly when many apps run in the background and the screen is very bright.",
    DOC_PROMPT + "The Amazon is the largest rainforest in the world.",
]
long_doc = DOC_PROMPT + ("India's multilingual AI ecosystem spans English, Hindi, Tamil, Telugu, Bengali, Marathi, and Hinglish. " * 220)
all_texts = queries + docs + [long_doc]

# Compute HF FP32 + BF16 references first, then free GPU before vLLM starts
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
print("Long doc tokens:", len(tok.encode(long_doc)))

def hf_embed(dtype):
    m = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype, attn_implementation="sdpa").cuda().eval()
    embs = []
    hidden_last = []
    with torch.inference_mode():
        for t in all_texts:
            inp = tok([t], return_tensors="pt").to("cuda")
            h = m(**inp).last_hidden_state
            hidden_last.append(h[0].float().cpu())
            emb = h.mean(dim=1)
            embs.append(emb[0].float().cpu())
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return torch.stack(embs), hidden_last

raw_fp32, hid_fp32 = hf_embed(torch.float32)
norm_fp32 = F.normalize(raw_fp32, dim=-1)
raw_bf16, _ = hf_embed(torch.bfloat16)
norm_bf16 = F.normalize(raw_bf16, dim=-1)

# Load vLLM WITHOUT trust_remote_code=True and WITHOUT importing vllm_nandi!
llm = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.7)
archs = ModelRegistry.get_supported_archs()
for a in ("NandiEncoderModel", "NandiForMaskedLM", "NandiForSequenceClassification", "NandiForTokenClassification"):
    assert a in archs, f"Missing arch {a}"
print("Plugin auto-discovery OK after LLM init")
mc = llm.llm_engine.model_config
print("vLLM ModelConfig:",
      "runner=", mc.runner_type,
      "attn_type=", mc.attn_type,
      "seq_pooling=", mc.pooler_config.seq_pooling_type,
      "use_act=", mc.pooler_config.use_activation,
      "matryoshka=", mc.matryoshka_dimensions)
assert mc.runner_type == "pooling"
assert mc.attn_type == "encoder_only"
assert mc.pooler_config.seq_pooling_type == "MEAN"
assert mc.pooler_config.use_activation is True
assert mc.matryoshka_dimensions == [128, 256, 512, 768, 1024]

# Full 1024-d embeddings
outs = llm.embed(all_texts, use_tqdm=False)
vllm_emb = torch.tensor([o.outputs.embedding for o in outs], dtype=torch.float32)
norms = vllm_emb.norm(dim=-1)
cos_vs_fp32 = F.cosine_similarity(vllm_emb, norm_fp32, dim=-1)
cos_vs_bf16 = F.cosine_similarity(vllm_emb, norm_bf16, dim=-1)
print(f"EmbeddingNandi-450M vs HF FP32: min_cos={cos_vs_fp32.min().item():.6f}, mean_cos={cos_vs_fp32.mean().item():.6f}, max_diff={(vllm_emb - norm_fp32).abs().max().item():.5f}")
print(f"EmbeddingNandi-450M vs HF BF16: min_cos={cos_vs_bf16.min().item():.6f}, mean_cos={cos_vs_bf16.mean().item():.6f}")
print(f"L2 norms min/max: {norms.min().item():.6f} / {norms.max().item():.6f}")
sim = vllm_emb[:3] @ vllm_emb[3:7].T
print("README similarity matrix:\n", sim)
assert cos_vs_fp32.min().item() > 0.999, f"Low cosine vs FP32: {cos_vs_fp32}"
assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3)

# Matryoshka dimensions
for d in (768, 512, 256, 128):
    m_outs = llm.embed(all_texts[:7], pooling_params=PoolingParams(dimensions=d), use_tqdm=False)
    m_emb = torch.tensor([o.outputs.embedding for o in m_outs], dtype=torch.float32)
    ref_d = F.normalize(raw_fp32[:7, :d], dim=-1)
    c_d = F.cosine_similarity(m_emb, ref_d, dim=-1)
    n_d = m_emb.norm(dim=-1)
    print(f"  Matryoshka dim={d:4d}: shape={tuple(m_emb.shape)}, min_cos={c_d.min().item():.6f}, norm_err={(n_d - 1.0).abs().max().item():.6f}")
    assert m_emb.shape == (7, d)
    assert c_d.min().item() > 0.999

# Score API (bi-encoder cosine)
s_outs = llm.score(queries[0], docs, use_tqdm=False)
scores = [o.outputs.score for o in s_outs]
ref_scores = sim[0].tolist()
print("Score API:", [round(x, 4) for x in scores], "vs dot:", [round(x, 4) for x in ref_scores])
assert max(abs(a - b) for a, b in zip(scores, ref_scores)) < 1e-3

# 32K single-sequence sanity check (verify full 32K context runs cleanly)
ids_32k = list(range(10, 10 + 32000))
o32 = llm.embed([{"prompt_token_ids": [0] + ids_32k}], use_tqdm=False)
e32 = torch.tensor(o32[0].outputs.embedding)
print(f"32K context embed OK: shape={tuple(e32.shape)}, norm={e32.norm().item():.5f}, finite={torch.isfinite(e32).all().item()}")
assert torch.isfinite(e32).all()

# Token embeddings via PoolerConfig(task="token_embed")
del llm; gc.collect(); torch.cuda.empty_cache()
from vllm.config import PoolerConfig
llm_tok = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.5, enforce_eager=True, pooler_config=PoolerConfig(task="token_embed"))
t_outs = llm_tok.encode(queries[:2], pooling_task="token_embed", use_tqdm=False)
for i, o in enumerate(t_outs):
    td = o.outputs.data.float().cpu()
    c_tok = F.cosine_similarity(td, hid_fp32[i], dim=-1)
    print(f"  token_embed[{i}]: shape={tuple(td.shape)}, min_cos={c_tok.min().item():.6f}")
    assert td.shape == hid_fp32[i].shape
    assert c_tok.min().item() > 0.998
del llm_tok; gc.collect(); torch.cuda.empty_cache()
"""

_TEST_150M_NANDIBERT_AND_CLASSIFIERS = r"""
import gc, shutil, tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from vllm import LLM, PoolingParams

# A) EmbeddingNandi-150M (6 Q / 2 KV, rank-192 factorized, 16K ctx)
model_150 = "FrontiersMind/EmbeddingNandi-150M"
texts = [
    "task: search result | query: What causes the northern lights?",
    "task: search result | query: फ्रांस की राजधानी क्या है?",
    "title: none | text: The northern lights are caused by charged particles from the sun hitting the Earth's atmosphere.",
    "title: none | text: पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।",
]
tok150 = AutoTokenizer.from_pretrained(model_150, trust_remote_code=True)
m150 = AutoModel.from_pretrained(model_150, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
with torch.inference_mode():
    raw150 = torch.stack([m150(**tok150([t], return_tensors="pt").to("cuda")).last_hidden_state.mean(1)[0].cpu() for t in texts])
del m150; gc.collect(); torch.cuda.empty_cache()

llm150 = LLM(model=model_150, dtype="bfloat16", gpu_memory_utilization=0.5, enforce_eager=True)
assert llm150.llm_engine.model_config.matryoshka_dimensions == [128, 256, 512, 768]
v150 = torch.tensor([o.outputs.embedding for o in llm150.embed(texts, use_tqdm=False)], dtype=torch.float32)
c150 = F.cosine_similarity(v150, F.normalize(raw150, dim=-1), dim=-1)
print(f"EmbeddingNandi-150M vs HF FP32: min_cos={c150.min().item():.6f}, mean_cos={c150.mean().item():.6f}")
assert c150.min().item() > 0.999
v150_256 = torch.tensor([o.outputs.embedding for o in llm150.embed(texts, pooling_params=PoolingParams(dimensions=256), use_tqdm=False)], dtype=torch.float32)
assert F.cosine_similarity(v150_256, F.normalize(raw150[:, :256], dim=-1), dim=-1).min().item() > 0.999
print("EmbeddingNandi-150M Matryoshka 256 OK")
del llm150; gc.collect(); torch.cuda.empty_cache()
"""

_TEST_NANDIBERT_AND_HEADS = r"""
import gc, sys, tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer
from vllm import LLM

# B) NandiBERT-450M (NandiForMaskedLM, model.* prefix + ignored head/lm_head)
nb_id = "FrontiersMind/NandiBERT-450M"
texts = [
    "The capital of India is New Delhi.",
    "भारत की राजधानी नई दिल्ली है।",
    "Bengaluru is India's technology hub.",
]
tok_nb = AutoTokenizer.from_pretrained(nb_id, trust_remote_code=True)
m_nb = AutoModel.from_pretrained(nb_id, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
with torch.inference_mode():
    ref_nb = F.normalize(
        torch.stack([m_nb(**tok_nb([t], return_tensors="pt").to("cuda")).last_hidden_state.mean(1)[0].cpu() for t in texts]),
        dim=-1,
    )
del m_nb; gc.collect(); torch.cuda.empty_cache()

llm_nb = LLM(model=nb_id, dtype="bfloat16", gpu_memory_utilization=0.5, enforce_eager=True)
v_nb = torch.tensor([o.outputs.embedding for o in llm_nb.embed(texts, use_tqdm=False)], dtype=torch.float32)
c_nb = F.cosine_similarity(v_nb, ref_nb, dim=-1)
print(f"NandiBERT-450M (NandiForMaskedLM) vs HF FP32: min_cos={c_nb.min().item():.6f}, mean_cos={c_nb.mean().item():.6f}")
assert c_nb.min().item() > 0.998
del llm_nb; gc.collect(); torch.cuda.empty_cache()
"""

_TEST_SYNTHETIC_CLASSIFIERS = r"""
import gc, importlib.util, tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, PoolingParams

snap = Path(snapshot_download("FrontiersMind/NandiBERT-450M"))
# Load HF modeling/config dynamically to construct synthetic checkpoints
spec_c = importlib.util.spec_from_file_location("hf_ncfg", snap / "configuration_nandi_encoder.py")
mod_c = importlib.util.module_from_spec(spec_c); spec_c.loader.exec_module(mod_c)
# Load modeling module as package-compatible
import types
pkg = types.ModuleType("_hf_nandi_pkg")
pkg.__path__ = [str(snap)]
import sys
sys.modules["_hf_nandi_pkg"] = pkg
sys.modules["_hf_nandi_pkg.configuration_nandi_encoder"] = mod_c
spec_m = importlib.util.spec_from_file_location("_hf_nandi_pkg.modeling_nandi_encoder", snap / "modeling_nandi_encoder.py")
mod_m = importlib.util.module_from_spec(spec_m); spec_m.loader.exec_module(mod_m)

tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
texts = ["Short sentence.", "A slightly longer multilingual sentence about Bengaluru and AI."]

for name, cls_name, extra_cfg, task in [
    ("SeqCls_mlm_mean_shared", "NandiForSequenceClassification",
     dict(mlm_head="dense", classifier_head="mlm", classifier_pooling="mean", layer_sharing=True, layer_sharing_repeats=2, num_labels=3),
     "classify"),
    ("SeqCls_plain_first", "NandiForSequenceClassification",
     dict(classifier_head=None, classifier_pooling="first", layer_sharing=False, num_labels=2),
     "classify"),
    ("TokCls_mlm", "NandiForTokenClassification",
     dict(mlm_head="dense", classifier_head="mlm", num_labels=5),
     "token_classify"),
]:
    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(42)
        cfg = mod_c.NandiEncoderConfig(
            vocab_size=tok.vocab_size,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=512,
            factorized_embedding=True,
            embedding_rank=64,
            qk_norm=True,
            **extra_cfg,
        )
        cfg.architectures = [cls_name]
        hf_m = getattr(mod_m, cls_name)(cfg).eval()
        # Init weights nicely (non-zero classifier)
        with torch.no_grad():
            for p in hf_m.parameters():
                if p.ndim >= 2:
                    torch.nn.init.normal_(p, 0.0, 0.05)
        hf_m.save_pretrained(td)
        tok.save_pretrained(td)

        # HF FP32 reference
        hf_m = hf_m.cuda()
        refs = []
        with torch.inference_mode():
            for t in texts:
                inp = tok([t], return_tensors="pt").to("cuda")
                logits = hf_m(**inp).logits[0].float().cpu()
                refs.append(logits)
        del hf_m; gc.collect(); torch.cuda.empty_cache()

        llm = LLM(model=td, dtype="bfloat16", gpu_memory_utilization=0.3, enforce_eager=True)
        if task == "classify":
            outs = llm.classify(texts, pooling_params=PoolingParams(use_activation=False), use_tqdm=False)
            for i, o in enumerate(outs):
                v = torch.tensor(o.outputs.probs, dtype=torch.float32)
                diff = (v - refs[i]).abs().max().item()
                cos = F.cosine_similarity(v.unsqueeze(0), refs[i].unsqueeze(0)).item()
                print(f"  {name}[{i}]: cos={cos:.6f}, max_diff={diff:.5f}")
                assert cos > 0.998 and diff < 0.05
        else:
            outs = llm.encode(texts, pooling_task="token_classify", pooling_params=PoolingParams(use_activation=False), use_tqdm=False)
            for i, o in enumerate(outs):
                v = o.outputs.data.float().cpu()
                diff = (v - refs[i]).abs().max().item()
                cos = F.cosine_similarity(v, refs[i], dim=-1).min().item()
                print(f"  {name}[{i}]: shape={tuple(v.shape)}, min_cos={cos:.6f}, max_diff={diff:.5f}")
                assert v.shape == refs[i].shape and cos > 0.998 and diff < 0.05
        del llm; gc.collect(); torch.cuda.empty_cache()
print("All synthetic classifier + layer_sharing checks PASSED!")
"""

_TEST_SERVE_HTTP = r"""
import gc, subprocess, tempfile, time
import httpx
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_id = "FrontiersMind/EmbeddingNandi-450M"
texts = [
    "task: search result | query: What causes the northern lights?",
    "title: none | text: The northern lights are caused by charged particles from the sun hitting the Earth's atmosphere.",
    "title: none | text: पेरिस फ्रांस की राजधानी और सबसे बड़ा शहर है।",
]
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
m = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
with torch.inference_mode():
    raw_ref = torch.stack([m(**tok([t], return_tensors="pt").to("cuda")).last_hidden_state.mean(1)[0].cpu() for t in texts])
del m; gc.collect(); torch.cuda.empty_cache()

# Launch `vllm serve` WITHOUT --trust-remote-code!
cmd = [
    "vllm", "serve", model_id,
    "--port", "8123",
    "--dtype", "bfloat16",
    "--gpu-memory-utilization", "0.65",
]
print("Starting:", " ".join(cmd), flush=True)
log_f = tempfile.TemporaryFile(mode="w+t")
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
try:
    t0 = time.perf_counter()
    ready = False
    while time.perf_counter() - t0 < 180:
        if proc.poll() is not None:
            log_f.seek(0)
            out = log_f.read()
            raise RuntimeError(f"vllm serve exited early ({proc.returncode}):\n{out[-3000:]}")
        try:
            r = httpx.get("http://127.0.0.1:8123/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(1.5)
    assert ready, "vllm serve timed out waiting for /health"
    print(f"vllm serve ready in {time.perf_counter() - t0:.1f}s", flush=True)

    # 1. /v1/embeddings (default 1024-d)
    r = httpx.post("http://127.0.0.1:8123/v1/embeddings", json={"model": model_id, "input": texts}, timeout=30.0)
    assert r.status_code == 200, r.text
    emb = torch.tensor([d["embedding"] for d in r.json()["data"]], dtype=torch.float32)
    c = F.cosine_similarity(emb, F.normalize(raw_ref, dim=-1), dim=-1)
    print(f"HTTP /v1/embeddings (1024): shape={tuple(emb.shape)}, min_cos={c.min().item():.6f}")
    assert emb.shape == (3, 1024) and c.min().item() > 0.999

    # 2. /v1/embeddings with Matryoshka dimensions=256
    r2 = httpx.post("http://127.0.0.1:8123/v1/embeddings", json={"model": model_id, "input": texts, "dimensions": 256}, timeout=30.0)
    assert r2.status_code == 200, r2.text
    emb2 = torch.tensor([d["embedding"] for d in r2.json()["data"]], dtype=torch.float32)
    c2 = F.cosine_similarity(emb2, F.normalize(raw_ref[:, :256], dim=-1), dim=-1)
    print(f"HTTP /v1/embeddings (256):  shape={tuple(emb2.shape)}, min_cos={c2.min().item():.6f}, norm_err={(emb2.norm(dim=-1)-1).abs().max().item():.5f}")
    assert emb2.shape == (3, 256) and c2.min().item() > 0.999

    # 3. /score (bi-encoder cosine)
    r3 = httpx.post("http://127.0.0.1:8123/score", json={"model": model_id, "text_1": texts[0], "text_2": texts[1:]}, timeout=30.0)
    assert r3.status_code == 200, r3.text
    scores = [d["score"] for d in r3.json()["data"]]
    print("HTTP /score:", [round(s, 4) for s in scores])
    assert scores[0] > 0.7 and scores[1] < 0.25
finally:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_f.close()
print("vllm serve HTTP end-to-end PASSED!")
"""

_BENCHMARK = r"""
import gc, shutil, tempfile, time
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel
from vllm import LLM

model_id = "FrontiersMind/EmbeddingNandi-450M"
snap = Path(snapshot_download(model_id))

# Exact same workloads as our HF PR benchmarks + high-batch BS=128
workloads = [
    ("BS=32, len 128..256 (28% pad)", [256] * 8 + [192] * 12 + [128] * 12),
    ("BS=32, len 32..2048 (93% pad)", [2048] + [256] * 3 + [128] * 8 + [64] * 10 + [32] * 10),
    ("BS=128, len 32..2048 (93% pad)", ([2048] + [256] * 3 + [128] * 8 + [64] * 10 + [32] * 10) * 4),
    ("BS=16, len 64..4096 (88% pad)", [4096] + [1024] * 2 + [256] * 5 + [64] * 8),
    ("BS=4, len 512..8192 (64% pad)", [8192, 2048, 1024, 512]),
    ("BS=1, len 16,384 (0% pad)", [16384]),
    ("BS=1, len 32,768 (0% pad)", [32768]),
]

torch.manual_seed(0)
# Pre-generate deterministic token IDs per workload
wl_tokens = {}
for name, lens in workloads:
    wl_tokens[name] = [[0] + torch.randint(10, 50000, (l - 1,)).tolist() for l in lens]

def bench_hf(model_path):
    m = AutoModel.from_pretrained(str(model_path), trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    res = {}
    for name, lens in workloads:
        bs = len(lens)
        max_l = max(lens)
        ids = torch.full((bs, max_l), 3, dtype=torch.long, device="cuda")
        am = torch.zeros((bs, max_l), dtype=torch.long, device="cuda")
        for i, seq in enumerate(wl_tokens[name]):
            ids[i, :len(seq)] = torch.tensor(seq, device="cuda")
            am[i, :len(seq)] = 1
        try:
            with torch.inference_mode():
                for _ in range(2):
                    h = m(input_ids=ids, attention_mask=am).last_hidden_state
                    mask = am.unsqueeze(-1).to(h.dtype)
                    _ = torch.nn.functional.normalize(((h * mask).sum(1) / mask.sum(1)).float(), dim=-1)
                torch.cuda.synchronize()
                iters = 5 if bs >= 128 or max_l >= 16384 else 10
                t0 = time.perf_counter()
                for _ in range(iters):
                    h = m(input_ids=ids, attention_mask=am).last_hidden_state
                    mask = am.unsqueeze(-1).to(h.dtype)
                    _ = torch.nn.functional.normalize(((h * mask).sum(1) / mask.sum(1)).float(), dim=-1)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                res[name] = ms
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            res[name] = None
    del m; gc.collect(); torch.cuda.empty_cache()
    return res

hf_base = bench_hf(snap)

hf_patched = {}
if Path("/opt/patched_modeling_nandi_encoder.py").exists():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for f in snap.iterdir():
            if f.name == "modeling_nandi_encoder.py":
                shutil.copy2("/opt/patched_modeling_nandi_encoder.py", td_p / f.name)
            else:
                (td_p / f.name).symlink_to(f)
        hf_patched = bench_hf(td_p)

# vLLM (default compiled + CUDA graphs!)
llm = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.8)
vllm_res = {}
for name, lens in workloads:
    prompts = [{"prompt_token_ids": seq} for seq in wl_tokens[name]]
    # Warmup
    for _ in range(2):
        llm.embed(prompts, use_tqdm=False)
    iters = 5 if len(lens) >= 128 or max(lens) >= 16384 else 10
    t0 = time.perf_counter()
    for _ in range(iters):
        llm.embed(prompts, use_tqdm=False)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    vllm_res[name] = ms

print("\n=== L4 BENCHMARK SUMMARY (EmbeddingNandi-450M, BF16, end-to-end) ===")
print(f"{'Workload':34s} | {'Toks':>6s} | {'HF Base':>9s} | {'HF Unpad':>9s} | {'vllm-nandi':>10s} | {'vs Base':>7s} | {'vs Unpad':>8s} | {'vLLM tok/s':>10s}")
print("-" * 116)
for name, lens in workloads:
    toks = sum(lens)
    tb = hf_base[name]
    tp = hf_patched.get(name)
    tv = vllm_res[name]
    sb = f"{tb:.1f} ms" if tb is not None else "OOM"
    sp = f"{tp:.1f} ms" if tp is not None else "-"
    vsb = f"{tb/tv:.2f}x" if tb is not None else "inf"
    vsp = f"{tp/tv:.2f}x" if tp is not None else "-"
    tps = toks / (tv / 1000.0)
    print(f"{name:34s} | {toks:6d} | {sb:>9s} | {sp:>9s} | {tv:7.1f} ms | {vsb:>7s} | {vsp:>8s} | {tps:10.0f}")
"""


@app.function(
    gpu="L4",
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_suite(mode: str = "all") -> None:
    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["VLLM_CACHE_ROOT"] = "/root/.cache/huggingface/vllm_cache"
    try:
        if mode in ("all", "parity"):
            _run_py(_TEST_PLUGIN_AND_EMBED_450M, "1. Plugin Discovery + EmbeddingNandi-450M Parity & Features")
            _run_py(_TEST_150M_NANDIBERT_AND_CLASSIFIERS, "2. EmbeddingNandi-150M Parity & Matryoshka")
        if mode in ("all", "parity", "smoke"):
            _run_py(_TEST_NANDIBERT_AND_HEADS, "3. NandiBERT-450M (NandiForMaskedLM) Parity")
        if mode in ("all", "parity", "remaining", "smoke"):
            _run_py(_TEST_SYNTHETIC_CLASSIFIERS, "4. SeqCls / TokCls / layer_sharing Parity")
        if mode in ("all", "serve", "remaining", "smoke"):
            _run_py(_TEST_SERVE_HTTP, "5. vllm serve HTTP (/v1/embeddings, Matryoshka, /score)")
        if mode in ("all", "bench", "remaining"):
            _run_py(_BENCHMARK, "6. Benchmark: HF Baseline vs HF Unpadded vs vllm-nandi")
    finally:
        hf_cache.commit()


@app.local_entrypoint()
def main(mode: str = "all") -> None:
    run_suite.remote(mode=mode)
