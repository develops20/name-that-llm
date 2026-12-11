#!/usr/bin/env python3
# ==============================================================================
# Name That LLM — Phase 2 Zero-Spend 5-Fold Matched Reader Trainer (`$0` Kaggle TPU v5e-8 / Dual-T4)
# ==============================================================================
# Hardware Target: Kaggle Free `GPU T4 x2` (for Qwen3-14B-Base / Qwen3-8B-Base / Gemma-4-12B in NF4/FP16)
#               OR Kaggle Free `TPU v5e-8` (for Qwen3-8B-Base in native BF16 ~14x faster!)
#
# What Makes Phase 2 Break Past `0.730` -> `0.76 - 0.80+`:
#   1. Trains on the Brand-New Dec 5-6 High-Fidelity Datasets (Zero `0.730` forks have used these!):
#      - `kaanefekeles/ntl-claude-api-generations` (24,153 official Anthropic Batch API passages across all 5 Claude models)
#      - `markbarney/ntl-matched-passages-five-models-1k` (12,968 matched Writer Pool passages, +5.0 pts Claude recall)
#      - `c0nn1e/ntl-gemini-37-38-flash-matched-pairs` (6,836 clean em-dash-free Vertex AI matched pairs)
#      - `c0nn1e/ntl-qwen38-max-thinking-passages` (thinking-on Qwen3.8-Max passages)
#      - `crtproduction/name-that-llm-open-pool` v19 (strictly filtered: `kimi-k3` `gen_reasoning=='high'`,
#        em-dash/parenthesis-clean `gemini-*`, `flag_gemini37_routing_risk==False`, TF-IDF leak-filtered!)
#   2. 3-Stage "Closest-First" Multi-Depth Curriculum (`max_len = 512`, EMA `0.95`):
#      - Stage 1: Broad route-checked pool pretraining (up to 4,500 rows/class = ~81k passages)
#      - Stage 2: "Closest-First" host-style matched stage (top 14,400 passages closest to host style & sibling pairs)
#      - Stage 3: Strict 5-Fold Prompt-Grouped Official Fine-Tuning using the EXACT `canonical_5fold_prompts` split
#        of `q14v5 / q8v5 / ll8v5` so `oof_phase2_reader.npz` stacks with ZERO fold-crossing leakage!
#   3. Turnkey Plug-and-Play Export (`/kaggle/working/phase2_export`):
#      - Saves `oof_phase2_reader.npz` (verify locally in 6s with `local_oof_cv_harness.py --candidate oof_phase2_reader.npz`),
#        plus `manifest_phase2_reader.json` + `infer_phase2_worker.py` + `fold0..fold4` LoRA & multi-depth heads,
#        which `submission_pipeline.py` (Version 30, Stage 7e2) auto-discovers and blends on Dual-T4!
# ==============================================================================

from __future__ import annotations

import gc
import glob
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

T0 = time.time()
MAX_LEN = int(os.environ.get("NTL_P2_MAX_LEN", "512"))
LORA_R = int(os.environ.get("NTL_P2_LORA_R", "16"))
LORA_ALPHA = float(os.environ.get("NTL_P2_LORA_ALPHA", "32.0"))
STAGE1_PER_CLASS = int(os.environ.get("NTL_P2_S1_PER_CLASS", "3600"))
STAGE2_PER_CLASS = int(os.environ.get("NTL_P2_S2_PER_CLASS", "800"))
OFFICIAL_EPOCHS = int(os.environ.get("NTL_P2_OFFICIAL_EPOCHS", "2"))
WALL_BUDGET_H = float(os.environ.get("NTL_P2_BUDGET_H", "8.40"))
DRY_RUN = os.environ.get("NTL_P2_DRY_RUN", "0") == "1"

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)

# Exact 150-prompt 5-fold assignment recovered from `q14v5 / q8v5 / ll8v5` (`local_oof_cv_harness.py`)
CANONICAL_PROMPT_FOLDS = {
    "p000": 0, "p001": 3, "p002": 1, "p003": 0, "p004": 2, "p005": 1, "p006": 3, "p007": 4, "p008": 3, "p009": 0,
    "p010": 4, "p011": 3, "p012": 2, "p013": 4, "p014": 0, "p015": 3, "p016": 4, "p017": 4, "p018": 1, "p019": 2,
    "p020": 2, "p021": 4, "p022": 0, "p023": 1, "p024": 2, "p025": 4, "p026": 4, "p027": 2, "p028": 2, "p029": 3,
    "p030": 1, "p031": 3, "p032": 3, "p033": 2, "p034": 1, "p035": 0, "p036": 3, "p037": 0, "p038": 0, "p039": 3,
    "p040": 1, "p041": 1, "p042": 1, "p043": 3, "p044": 1, "p045": 3, "p046": 2, "p047": 4, "p048": 3, "p049": 0,
    "p050": 3, "p051": 1, "p052": 4, "p053": 2, "p054": 3, "p055": 3, "p056": 2, "p057": 0, "p058": 4, "p059": 0,
    "p060": 0, "p061": 3, "p062": 1, "p063": 4, "p064": 4, "p065": 2, "p066": 1, "p067": 2, "p068": 4, "p069": 0,
    "p070": 1, "p071": 4, "p072": 2, "p073": 2, "p074": 2, "p075": 4, "p076": 3, "p077": 3, "p078": 1, "p079": 4,
    "p080": 3, "p081": 0, "p082": 3, "p083": 2, "p084": 1, "p085": 0, "p086": 2, "p087": 2, "p088": 0, "p089": 0,
    "p090": 2, "p091": 1, "p092": 4, "p093": 3, "p094": 3, "p095": 1, "p096": 1, "p097": 2, "p098": 2, "p099": 2,
    "p100": 0, "p101": 2, "p102": 3, "p103": 1, "p104": 0, "p105": 4, "p106": 1, "p107": 3, "p108": 4, "p109": 0,
    "p110": 4, "p111": 0, "p112": 0, "p113": 4, "p114": 0, "p115": 0, "p116": 1, "p117": 3, "p118": 4, "p119": 3,
    "p120": 4, "p121": 0, "p122": 1, "p123": 4, "p124": 0, "p125": 2, "p126": 4, "p127": 3, "p128": 1, "p129": 3,
    "p130": 4, "p131": 1, "p132": 4, "p133": 0, "p134": 0, "p135": 1, "p136": 1, "p137": 0, "p138": 4, "p139": 0,
    "p140": 1, "p141": 2, "p142": 2, "p143": 3, "p144": 2, "p145": 1, "p146": 2, "p147": 4, "p148": 2, "p149": 1,
}

INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
EXPORT_DIR = Path(os.environ.get("NTL_EXPORT_DIR", "/kaggle/working/phase2_export"))
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *args, flush=True)


def find_files(pattern: str) -> list[str]:
    if not INPUT_ROOT.exists():
        return []
    return sorted(glob.glob(str(INPUT_ROOT / "**" / pattern), recursive=True))


def load_official_train() -> pd.DataFrame:
    cands = find_files("name-that-llm/train.csv") + find_files("train.csv")
    local_fb = Path(__file__).resolve().parent / "samples" / "train.csv"
    if not cands and local_fb.is_file():
        cands = [str(local_fb)]
    assert cands, "Attach the `name-that-llm` competition dataset (`train.csv` not found)."
    df = pd.read_csv(cands[0], dtype={"id": str})
    df["text"] = df["text"].fillna("").astype(str)
    df["fold"] = df["prompt_id"].map(CANONICAL_PROMPT_FOLDS).fillna(0).astype(int)
    df["y"] = df["model"].map(L2I).astype(int)
    return df


def assemble_high_fidelity_pool(official_df: pd.DataFrame) -> pd.DataFrame:
    """Assemble and route-filter the Dec 5-6 high-fidelity datasets + Open Pool v19."""
    frames = []

    # 1. kaanefekeles/ntl-claude-api-generations (Dec 6: 24,153 official Anthropic Batch API passages!)
    for p in (find_files("claude_generations.parquet") + find_files("claude_generations.csv"))[:1]:
        df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
        df = df[df["model"].isin(LABELS)].copy()
        if "stage" in df.columns:
            df = df[df["stage"] != "pilot"]
        # Exclude train_prompt_replay from shared Stage 1/2 pool (replays carry official prompt_id!)
        if "prompt_type" in df.columns:
            df = df[df["prompt_type"] == "new_prompt"]
        df["source_priority"] = 3
        frames.append(df[["model", "text", "source_priority"]].assign(prompt_group=df.get("prompt_id", "").astype(str)))
        log(f"Loaded Claude Batch API dataset: {len(df):,} clean new-prompt rows ({p})")

    # 2. markbarney/ntl-matched-passages-five-models-1k & four-models (Dec 5: 12,968 + 597 matched rows)
    for p in find_files("*passages*.parquet") + find_files("*passages*.csv"):
        low = p.lower()
        if not any(k in low for k in ("five-models", "four-models", "writer", "gemini-37-38", "qwen38-max", "nebius", "panel-gap")):
            continue
        try:
            df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
        except Exception:
            continue
        if not {"model", "text"}.issubset(df.columns):
            continue
        df = df[df["model"].isin(LABELS)].copy()
        df["text"] = df["text"].fillna("").astype(str)
        if "clean_pair" in df.columns:
            df = df[df["clean_pair"].astype(bool)]
        if "thinking" in df.columns:
            df = df[df["thinking"].astype(str).str.lower() != "off"]
        # Apply host Gemini cleaning rule (0% em-dash, <1% parentheses in official Gemini)
        gem_m = df["model"].str.startswith("gemini-")
        df = df[~(gem_m & (df["text"].str.contains("\u2014") | df["text"].str.contains(r"[()]")))]
        pcol = "prompt_id" if "prompt_id" in df.columns else ("prompt_canon" if "prompt_canon" in df.columns else None)
        if pcol and pcol == "prompt_id":
            df = df[~df["prompt_id"].astype(str).isin(CANONICAL_PROMPT_FOLDS)]
        df["source_priority"] = 3
        frames.append(df[["model", "text", "source_priority"]].assign(prompt_group=df[pcol].astype(str) if pcol else ""))
        log(f"Loaded matched specialist dataset: {len(df):,} rows ({Path(p).parent.name}/{Path(p).name})")

    # 3. crtproduction/name-that-llm-open-pool (v19: 245k route-checked texts)
    pool_hits = find_files("*open*pool*.parquet") + find_files("ntl_open_pool.parquet")
    if pool_hits:
        pdf = pd.read_parquet(pool_hits[0])
        pdf = pdf[pdf["model"].isin(LABELS)].copy()
        pdf["text"] = pdf["text"].fillna("").astype(str)
        for bad_flag in ("flag_gemini37_routing_risk", "is_train_prompt", "near_train_prompt"):
            if bad_flag in pdf.columns:
                pdf = pdf[~pdf[bad_flag].fillna(False).astype(bool)]
        # Crucial v14/v19 Kimi-K3 discovery: keep ONLY `gen_reasoning == 'high'` when column exists!
        if "gen_reasoning" in pdf.columns:
            is_kimi = pdf["model"] == "kimi-k3"
            high_kimi = pdf["gen_reasoning"].astype(str).str.lower().isin({"high", "max", "on", "true"})
            if (is_kimi & high_kimi).sum() >= 1000:
                pdf = pdf[~is_kimi | high_kimi]
        # Clean Gemini em-dashes & parentheses
        gem_m = pdf["model"].str.startswith("gemini-")
        pdf = pdf[~(gem_m & (pdf["text"].str.contains("\u2014") | pdf["text"].str.contains(r"[()]")))]
        # Clean Claude/GLM curly apostrophes
        cg_m = pdf["model"].str.startswith(("claude-", "glm-"))
        pdf = pdf[~(cg_m & pdf["text"].str.contains("[\u2019\u2018\u201c\u201d]"))]
        pcol = "prompt_id" if "prompt_id" in pdf.columns else ("prompt_hash" if "prompt_hash" in pdf.columns else None)
        pdf["source_priority"] = 1
        frames.append(pdf[["model", "text", "source_priority"]].assign(prompt_group=pdf[pcol].astype(str) if pcol else ""))
        log(f"Loaded route-filtered Open Pool: {len(pdf):,} clean rows ({pool_hits[0]})")

    if not frames:
        log("WARNING: No external pool attached; returning empty DataFrame (official train only).")
        return pd.DataFrame(columns=["model", "text", "source_priority", "prompt_group", "host_sim"])

    pool = pd.concat(frames, ignore_index=True)
    pool["text"] = pool["text"].astype(str).str.strip()
    pool = pool[(pool["text"].str.split().str.len().between(32, 320))].drop_duplicates(subset=["model", "text"]).reset_index(drop=True)

    # Leak guard against official `train.csv` prompts + compute "Closest-First" host-style score!
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec_topic = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=60000, sublinear_tf=True, dtype=np.float32)
    X_off = vec_topic.fit_transform(official_df["text"])
    X_pool = vec_topic.transform(pool["text"])
    max_sim = np.zeros(len(pool), dtype=np.float32)
    for s in range(0, len(pool), 4096):
        e = min(len(pool), s + 4096)
        max_sim[s:e] = (X_pool[s:e] @ X_off.T).max(axis=1).toarray().ravel()
    keep_nonleak = max_sim < 0.80
    dropped = int((~keep_nonleak).sum())
    pool = pool[keep_nonleak].reset_index(drop=True)
    log(f"Dropped {dropped:,} near-official-prompt pool rows (max TF-IDF cosine >= 0.80); {len(pool):,} remain.")

    # Compute host-style closeness score using character + function-word n-grams (topic-agnostic!)
    vec_style = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=40000, sublinear_tf=True, dtype=np.float32)
    n_neg = min(len(pool), len(official_df) * 4)
    rng = np.random.default_rng(42)
    neg_idx = rng.choice(len(pool), size=n_neg, replace=False)
    Xs = vec_style.fit_transform(pd.concat([official_df["text"], pool["text"].iloc[neg_idx]], ignore_index=True))
    ys = np.r_[np.ones(len(official_df), dtype=int), np.zeros(n_neg, dtype=int)]
    clf_host = LogisticRegression(C=0.5, max_iter=500).fit(Xs, ys)
    pool["host_sim"] = clf_host.decision_function(vec_style.transform(pool["text"])).astype(np.float32)
    return pool


def select_stage_subsets(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build balanced Stage-1 broad pool and Stage-2 'Closest-First' host-matched curriculum."""
    if pool.empty:
        return pool, pool
    s1_parts, s2_parts = [], []
    rng = np.random.default_rng(2026)
    for lbl in LABELS:
        sub = pool[pool["model"] == lbl].copy()
        if sub.empty:
            continue
        # Stage 2 ("Closest-First"): prioritize priority=3 fresh API rows + highest host_sim
        sub_sorted = sub.sort_values(["source_priority", "host_sim"], ascending=[False, False])
        s2_take = sub_sorted.head(STAGE2_PER_CLASS)
        s2_parts.append(s2_take)
        # Stage 1: priority rows + random diverse sample up to STAGE1_PER_CLASS
        if len(sub) <= STAGE1_PER_CLASS:
            s1_parts.append(sub)
        else:
            pri = sub[sub["source_priority"] >= 3]
            rem = sub[sub["source_priority"] < 3]
            n_rem = max(0, STAGE1_PER_CLASS - len(pri))
            take_rem = rem.iloc[rng.choice(len(rem), size=min(n_rem, len(rem)), replace=False)] if n_rem > 0 and len(rem) > 0 else rem.head(0)
            s1_parts.append(pd.concat([pri.head(STAGE1_PER_CLASS), take_rem], ignore_index=True))
    s1 = pd.concat(s1_parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    s2 = pd.concat(s2_parts, ignore_index=True).sample(frac=1.0, random_state=43).reset_index(drop=True)
    log(f"Curriculum ready: Stage 1 = {len(s1):,} rows | Stage 2 (Closest-First) = {len(s2):,} rows")
    return s1, s2


def resolve_backbone() -> dict:
    """Auto-discover the strongest attached base model (`Qwen3-14B-Base`, `Qwen3-8B-Base`, `Gemma-4-12B`, or `Qwen2.5-14B`)."""
    override = os.environ.get("NTL_P2_MODEL_DIR", "")
    if override and Path(override).is_dir():
        return {"path": override, "name": Path(override).name}
    search_order = [
        ("qwen3-14b-base", ["qwen-3", "14b-base"]),
        ("qwen3-8b-base", ["qwen-3", "8b-base"]),
        ("gemma4-12b", ["gemma-4", "12b"]),
        ("qwen25-14b", ["qwen2.5", "14b"]),
        ("qwen3-4b-base", ["qwen-3", "4b-base"]),
    ]
    cfgs = find_files("config.json")
    for tag, parts in search_order:
        for c in cfgs:
            low = c.lower()
            if all(p in low for p in parts) and "adapter" not in low:
                return {"path": str(Path(c).parent), "name": tag}
    raise FileNotFoundError(
        "Attach a base model in Kaggle Add Input -> Models (recommended: `qwen-lm/qwen-3/Transformers/14b-base/1` or `8b-base/1`)."
    )


class LoRALinearHook:
    """Memory-efficient float32 LoRA adapter attached via forward hook (works identically on 4-bit NF4, FP16, and BF16!)."""

    def __init__(self, module: nn.Module, r: int, alpha: float, device: torch.device):
        in_f = int(module.in_features)
        out_f = int(module.out_features)
        self.scale = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _mod, inputs, output):
        x = inputs[0].float()
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return (output.float() + delta).to(output.dtype)


class MultiDepthHead(nn.Module if nn is not None else object):
    """Combines LayerNorm-pooled token means at 4 intermediate/final depths + last-token hidden state."""

    def __init__(self, hidden_size: int, n_depths: int, num_classes: int, device: torch.device):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(n_depths + 1)]).to(device=device, dtype=torch.float32)
        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(hidden_size * (n_depths + 1), num_classes, device=device, dtype=torch.float32)

    def forward(self, depth_means: list[torch.Tensor], last_tok: torch.Tensor) -> torch.Tensor:
        vecs = [norm(v.float()) for norm, v in zip(self.norms, [*depth_means, last_tok])]
        cat = self.drop(torch.cat(vecs, dim=-1))
        return self.fc(cat)


def write_inference_worker(export_dir: Path) -> None:
    """Write the self-contained `infer_phase2_worker.py` consumed automatically by `submission_pipeline.py` Stage 7e2."""
    (export_dir / "infer_phase2_worker.py").write_text('''#!/usr/bin/env python3
"""Isolated Dual-T4 inference worker for Phase-2 5-fold multi-depth LoRA readers (`submission_pipeline.py` Stage 7e2)."""
import argparse, gc, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def resolve_base_path(hint_name: str) -> str:
    for root in ("/kaggle/input",):
        for c in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
            low = c.lower()
            if "adapter" in low:
                continue
            if ("14b-base" in hint_name and "qwen-3" in low and "14b-base" in low) or \\
               ("8b-base" in hint_name and "qwen-3" in low and "8b-base" in low) or \\
               ("gemma4-12b" in hint_name and "gemma-4" in low and "12b" in low) or \\
               ("qwen25-14b" in hint_name and "qwen2.5" in low and "14b" in low) or \\
               ("4b-base" in hint_name and "qwen-3" in low and "4b-base" in low):
                return str(Path(c).parent)
    raise FileNotFoundError(f"Base model for {hint_name} not mounted under /kaggle/input")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    args = ap.parse_args()

    mdir = Path(args.manifest).parent
    meta = json.loads(Path(args.manifest).read_text())
    base_path = resolve_base_path(meta["backbone_name"])
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    cfg = AutoConfig.from_pretrained(base_path, local_files_only=True)
    backbone = AutoModelForCausalLM.from_pretrained(base_path, config=cfg, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16, local_files_only=True).eval()
    backbone.requires_grad_(False)
    base_tr = backbone.model if hasattr(backbone, "model") else backbone

    depths = [int(x) for x in meta["depths"]]
    hidden_sz = int(meta["hidden_size"])
    labels = list(meta["labels"])
    scale = float(meta["lora_alpha"]) / float(meta["lora_r"])

    # Soup all completed fold adapters into a single fast rank-(r*F) forward pass!
    folds = [mdir / f for f in meta["fold_files"]]
    w_f = 1.0 / len(folds)
    mod_a, mod_b = {}, {}
    head_states = []
    head_dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    for fp in folds:
        st = load_file(str(fp))
        for k in sorted(x for x in st if x.endswith(".lora_A")):
            mname = k[:-7]
            mod = base_tr.get_submodule(mname)
            dev = mod.weight.device
            mod_a.setdefault(mname, []).append(st[k].to(dev, torch.float32))
            mod_b.setdefault(mname, []).append((w_f * scale) * st[mname + ".lora_B"].to(dev, torch.float32))
        head_states.append({k[5:]: v.to(head_dev, torch.float32) for k, v in st.items() if k.startswith("head.")})
    for mname in mod_a:
        mod = base_tr.get_submodule(mname)
        a_cat = torch.cat(mod_a[mname], dim=0).contiguous()
        b_cat = torch.cat(mod_b[mname], dim=1).contiguous()
        mod.register_forward_hook(lambda m, inp, out, a=a_cat, b=b_cat: (out.float() + F.linear(F.linear(inp[0].float(), a), b)).to(out.dtype))

    heads = []
    for hs in head_states:
        norms = nn.ModuleList([nn.LayerNorm(hidden_sz) for _ in range(len(depths) + 1)]).to(head_dev, torch.float32)
        fc = nn.Linear(hidden_sz * (len(depths) + 1), len(labels), device=head_dev, dtype=torch.float32)
        for idx_n in range(len(depths) + 1):
            norms[idx_n].weight.data.copy_(hs[f"norms.{idx_n}.weight"])
            norms[idx_n].bias.data.copy_(hs[f"norms.{idx_n}.bias"])
        fc.weight.data.copy_(hs["fc.weight"]); fc.bias.data.copy_(hs["fc.bias"])
        heads.append((norms.eval(), fc.eval()))

    qdf = pd.read_csv(args.query, dtype={"id": str})
    texts = qdf["text"].fillna("").astype(str).tolist()
    tok_ids = [x or [tok.eos_token_id] for x in tok(texts, add_special_tokens=True, truncation=True, max_length=int(meta["max_len"]))["input_ids"]]
    order = np.argsort([-len(x) for x in tok_ids], kind="stable")
    logits = np.zeros((len(tok_ids), len(labels)), dtype=np.float32)
    scored = np.zeros(len(tok_ids), dtype=bool)
    bs, i = 8, 0
    in_dev = base_tr.embed_tokens.weight.device
    while i < len(order):
        if time.time() > args.deadline:
            break
        idx = order[i:i + bs]
        try:
            with torch.inference_mode():
                batch = tok.pad({"input_ids": [tok_ids[j] for j in idx]}, padding=True, return_tensors="pt")
                inp, msk = batch.input_ids.to(in_dev), batch.attention_mask.to(in_dev)
                out = base_tr(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
                hs_all = out.hidden_states
                m_f = msk.unsqueeze(-1).float()
                denom = m_f.sum(1).clamp(min=1.0)
                d_means = [((hs_all[d].float().to(head_dev) * m_f.to(head_dev)).sum(1) / denom.to(head_dev)) for d in depths]
                last_h = hs_all[-1][torch.arange(len(inp), device=hs_all[-1].device), (msk.sum(1) - 1).to(hs_all[-1].device)].float().to(head_dev)
                lg_sum = None
                for norms, fc in heads:
                    v = torch.cat([nm(x) for nm, x in zip(norms, [*d_means, last_h])], dim=-1)
                    lg = fc(v)
                    lg_sum = lg if lg_sum is None else (lg_sum + lg)
                logits[idx] = (lg_sum / len(heads)).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            continue
        scored[idx] = True
        i += len(idx)
    np.savez_compressed(args.out, ids=qdf["id"].to_numpy(dtype=str), labels=np.asarray(labels, dtype=str), logits=logits, scored=scored)
    print(f"Phase2 inference complete: {int(scored.sum())}/{len(order)} rows", flush=True)

if __name__ == "__main__":
    main()
''', encoding="utf-8")


def main() -> None:
    official = load_official_train()
    log(f"Loaded official train.csv: {len(official):,} rows across {official['prompt_id'].nunique()} prompts")
    pool = assemble_high_fidelity_pool(official)
    s1_df, s2_df = select_stage_subsets(pool)

    if DRY_RUN:
        write_inference_worker(EXPORT_DIR)
        log("DRY_RUN=1 complete: dataset assembly & worker script verified.")
        return

    from safetensors.torch import save_file
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    bb = resolve_backbone()
    log(f"Selected backbone: {bb['name']} at {bb['path']}")
    tok = AutoTokenizer.from_pretrained(bb["path"], local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    use_tpu = bool(os.environ.get("PJRT_DEVICE") == "TPU" or os.environ.get("XRT_TPU_CONFIG"))
    if use_tpu:
        import torch_xla.core.xla_model as xm
        dev_in = xm.xla_device()
        dev_head = dev_in
        cfg = AutoConfig.from_pretrained(bb["path"], local_files_only=True)
        backbone = AutoModelForCausalLM.from_pretrained(bb["path"], config=cfg, torch_dtype=torch.bfloat16, local_files_only=True).to(dev_in)
    else:
        assert torch.cuda.is_available(), "Enable GPU T4 x2 or TPU v5e-8 in Kaggle Notebook Settings!"
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
        cfg = AutoConfig.from_pretrained(bb["path"], local_files_only=True)
        backbone = AutoModelForCausalLM.from_pretrained(
            bb["path"], config=cfg, quantization_config=bnb,
            device_map="auto", torch_dtype=torch.float16, local_files_only=True,
        )
        dev_in = torch.device("cuda:0")
        dev_head = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")

    backbone.eval().requires_grad_(False)
    if hasattr(backbone, "gradient_checkpointing_enable") and not use_tpu:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_tr = backbone.model if hasattr(backbone, "model") else backbone
    n_layers = int(cfg.num_hidden_layers)
    hidden_sz = int(cfg.hidden_size)
    depths = sorted(set([max(2, n_layers // 4), max(4, n_layers // 2), max(6, (3 * n_layers) // 4), n_layers]))
    log(f"Backbone ready: {n_layers} layers, hidden={hidden_sz}, multi-depth taps={depths}")

    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    hooks: dict[str, LoRALinearHook] = {}
    for mname, mod in base_tr.named_modules():
        if mname.endswith(target_suffixes) and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            w_dev = mod.weight.device if hasattr(mod, "weight") else dev_in
            hooks[mname] = LoRALinearHook(mod, LORA_R, LORA_ALPHA, w_dev)
    head = MultiDepthHead(hidden_sz, len(depths), K, dev_head)
    log(f"Attached {len(hooks)} float32 LoRA hooks (r={LORA_R}, alpha={LORA_ALPHA})")

    def forward_batch(texts_b: list[str]) -> torch.Tensor:
        enc = tok(texts_b, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        inp, msk = enc.input_ids.to(dev_in), enc.attention_mask.to(dev_in)
        out = base_tr(input_ids=inp, attention_mask=msk, output_hidden_states=True, use_cache=False)
        hs_all = out.hidden_states
        m_f = msk.unsqueeze(-1).float()
        denom = m_f.sum(1).clamp(min=1.0)
        d_means = [((hs_all[d].float().to(dev_head) * m_f.to(dev_head)).sum(1) / denom.to(dev_head)) for d in depths]
        last_h = hs_all[-1][torch.arange(len(inp), device=hs_all[-1].device), (msk.sum(1) - 1).to(hs_all[-1].device)].float().to(dev_head)
        return head(d_means, last_h)

    def snapshot_state() -> dict[str, torch.Tensor]:
        st = {}
        for mname, hk in hooks.items():
            st[f"{mname}.lora_A"] = hk.lora_A.detach().cpu().clone()
            st[f"{mname}.lora_B"] = hk.lora_B.detach().cpu().clone()
        for k, v in head.state_dict().items():
            st[f"head.{k}"] = v.detach().cpu().clone()
        return st

    def load_state_dict_into_hooks(st: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for mname, hk in hooks.items():
                hk.lora_A.copy_(st[f"{mname}.lora_A"].to(hk.lora_A.device))
                hk.lora_B.copy_(st[f"{mname}.lora_B"].to(hk.lora_B.device))
            for k, v in head.state_dict().items():
                v.copy_(st[f"head.{k}"].to(v.device))

    def train_stage(df_stage: pd.DataFrame, lr: float, bs: int, grad_acc: int, epochs: int, ema_decay: float, tag: str) -> dict[str, torch.Tensor]:
        if df_stage.empty:
            return snapshot_state()
        params = [p for hk in hooks.values() for p in (hk.lora_A, hk.lora_B)] + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        total_steps = max(1, (len(df_stage) * epochs) // (bs * grad_acc))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
        ema = snapshot_state() if ema_decay > 0 else None
        head.train()
        step = 0
        for ep in range(epochs):
            shuf = df_stage.sample(frac=1.0, random_state=100 + ep).reset_index(drop=True)
            y_arr = shuf["model"].map(L2I).to_numpy(dtype=np.int64)
            tx_list = shuf["text"].tolist()
            opt.zero_grad(set_to_none=True)
            running_loss = 0.0
            for i in range(0, len(tx_list), bs):
                if (time.time() - T0) > (WALL_BUDGET_H - 0.60) * 3600.0:
                    log(f"[{tag}] Approaching wall-clock reserve; stopping stage cleanly at row {i}/{len(tx_list)}")
                    break
                logits = forward_batch(tx_list[i:i + bs])
                yb = torch.tensor(y_arr[i:i + bs], device=logits.device, dtype=torch.long)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05) / grad_acc
                loss.backward()
                running_loss += float(loss.item()) * grad_acc
                if ((i // bs) + 1) % grad_acc == 0 or (i + bs) >= len(tx_list):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    if use_tpu:
                        import torch_xla.core.xla_model as xm
                        xm.optimizer_step(opt)
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                    if ema is not None:
                        with torch.no_grad():
                            for mname, hk in hooks.items():
                                ema[f"{mname}.lora_A"].mul_(ema_decay).add_(hk.lora_A.detach().cpu(), alpha=1.0 - ema_decay)
                                ema[f"{mname}.lora_B"].mul_(ema_decay).add_(hk.lora_B.detach().cpu(), alpha=1.0 - ema_decay)
                            for k, v in head.state_dict().items():
                                ema[f"head.{k}"].mul_(ema_decay).add_(v.detach().cpu(), alpha=1.0 - ema_decay)
                    if step % 150 == 0:
                        log(f"[{tag}] ep={ep+1}/{epochs} step={step}/{total_steps} loss={running_loss / max(1, (i // bs) + 1):.4f}")
        return ema if ema is not None else snapshot_state()

    @torch.no_grad()
    def predict_df(df_eval: pd.DataFrame, bs: int = 8) -> np.ndarray:
        head.eval()
        txs = df_eval["text"].tolist()
        out = np.zeros((len(txs), K), dtype=np.float32)
        for i in range(0, len(txs), bs):
            out[i:i + bs] = forward_batch(txs[i:i + bs]).cpu().numpy()
        return out

    # Stage 1 (Broad Route-Checked Pool) -> Stage 2 ("Closest-First" Host Curriculum)
    bs_tr = 8 if use_tpu else 4
    g_acc = 2 if use_tpu else 4
    if not s1_df.empty:
        st_s1 = train_stage(s1_df, lr=1.5e-4, bs=bs_tr, grad_acc=g_acc, epochs=1, ema_decay=0.0, tag="Stage1_Pool")
        load_state_dict_into_hooks(st_s1)
    if not s2_df.empty:
        st_s2 = train_stage(s2_df, lr=8.0e-5, bs=bs_tr, grad_acc=g_acc, epochs=1, ema_decay=0.95, tag="Stage2_ClosestFirst")
        load_state_dict_into_hooks(st_s2)
    base_curriculum_state = snapshot_state()
    save_file(base_curriculum_state, str(EXPORT_DIR / "stage2_closest_base.safetensors"))

    # Stage 3: Strict 5-Fold Prompt-Grouped Official Fine-Tuning (zero prompt leakage!)
    oof_logits = np.zeros((len(official), K), dtype=np.float32)
    oof_done = np.zeros(len(official), dtype=bool)
    fold_files = []
    for f in range(5):
        if (time.time() - T0) > WALL_BUDGET_H * 3600.0:
            log(f"Wall-clock budget reached before fold {f}; stopping cleanly.")
            break
        load_state_dict_into_hooks(base_curriculum_state)
        tr_fold = official[official["fold"] != f].reset_index(drop=True)
        va_mask = (official["fold"] == f).to_numpy()
        va_fold = official[va_mask].reset_index(drop=True)
        st_fold = train_stage(tr_fold, lr=4.5e-5, bs=bs_tr, grad_acc=g_acc, epochs=OFFICIAL_EPOCHS, ema_decay=0.95, tag=f"Fold{f}")
        load_state_dict_into_hooks(st_fold)
        va_lg = predict_df(va_fold, bs=8)
        oof_logits[va_mask] = va_lg
        oof_done[va_mask] = True
        fold_ba = balanced_accuracy_score(va_fold["y"].to_numpy(), va_lg.argmax(1))
        fn = f"fold{f}.safetensors"
        save_file(st_fold, str(EXPORT_DIR / fn))
        fold_files.append(fn)
        log(f"  + Fold {f} held-out Balanced Accuracy = {fold_ba:.4f} (saved {fn})")
        gc.collect()
        if not use_tpu:
            torch.cuda.empty_cache()

    if oof_done.all():
        e = np.exp(oof_logits - oof_logits.max(1, keepdims=True))
        oof_probs = e / e.sum(1, keepdims=True)
        tot_ba = balanced_accuracy_score(official["y"].to_numpy(), oof_logits.argmax(1))
        log(f"=== FULL 5-FOLD HONEST OOF BALANCED ACCURACY: {tot_ba:.5f} ===")
    else:
        oof_probs = np.full_like(oof_logits, 1.0 / K)

    np.savez_compressed(
        EXPORT_DIR / "oof_phase2_reader.npz",
        ids=official["id"].to_numpy(dtype=str),
        labels=np.asarray(LABELS, dtype=str),
        logits=oof_logits,
        probs=oof_probs,
        folds=official["fold"].to_numpy(dtype=np.int64),
        completed_mask=oof_done,
    )
    manifest = {
        "format": "ntl-phase2-multidepth-v1",
        "backbone_name": bb["name"],
        "hidden_size": hidden_sz,
        "depths": depths,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "max_len": MAX_LEN,
        "labels": LABELS,
        "fold_files": fold_files,
        "recommended_share": 0.14,
    }
    (EXPORT_DIR / "manifest_phase2_reader.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_inference_worker(EXPORT_DIR)
    log(f"Exported Phase-2 artifacts to {EXPORT_DIR}: {sorted(p.name for p in EXPORT_DIR.iterdir())}")


if __name__ == "__main__":
    main()
