# ==============================================================================
# Name That LLM — Fast Fold-Safe Warm-Started Qwen3-Embedding-8B v14 Refiner
# ==============================================================================
# Paste this `.py` file directly into a Kaggle GPU T4 x2 notebook cell!
# Expected Runtime: ~3.6–4.2 hours on GPU T4 x2 (Hard safety cap: 7.5h << 12h limit)
#
# Why Previous Cold-Start Run Timed Out at 12h (43,200s) & How This Fixes Both Speed & Accuracy:
#   1. CHEN Han's public `0.679` `Qwen3-Embedding-8B` checkpoint (`ntl-native-q8-multidepth-fivefold-0679`)
#      was pretrained for 6,132 updates (392,380 presentations = ~70 T4-hours on A100s).
#      Cold-starting from random LoRA weights on T4 only reached 509 updates (8%) in 6h
#      and then ran 10 full backbone passes in Stage 2 (>15h total -> killed at 43,200s).
#   2. Fold-Safe Warm-Start (Starts at 0.6516 Singleton / 0.676 Centered OOF at Step 0!):
#      - Each `fold{k}/trainables.safetensors` in `ntl-native-q8-multidepth-fivefold-0679`
#        was trained strictly on external data + `fold{k}/split.json['training_rows']`
#        (ZERO exposure to `fold{k}/split.json['validation_rows']`!).
#      - Initializing Fold `k` from `fold{k}/trainables.safetensors` inherits all 6,132
#        A100 warmup updates with zero outer-fold leakage!
#   3. Surgical v14 High-Fidelity + L2-SP Anchored Adaptation + Sparse-Subset Centering:
#      - Fixes CHEN Han's old-pool blindspots (`kimi-k3` strictly `gen_reasoning == 'high'`,
#        drops `kilupy`/`adurey` low-fidelity proxies, enriches hard Claude/Gemini/GPT-5.6
#        siblings + optional `dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks`).
#      - Uses L2-SP anchor regularization (`||W - W_ref||^2`) toward `fold{k}` so weights
#        cannot drift or forget, alternating 50/50 between official prompt-contrast batches
#        and fold-diversified v14 high-fidelity batches (100 steps/fold ≈ 35 min/fold).
#      - Extracts exact covering-window 32,768-d embeddings ONCE per fold (~5 min), fits
#        a sparse-neighbor (`sadamtorres` 1..4 subset `train_centre_aug`) standardized
#        L2 Logistic readout, selects optimal neural/linear interpolation strictly on
#        unseen inner prompts (`outer_labels_used = False`), folds affine weights into
#        `trainables.safetensors` (100% byte-compatible with `NativeQwen`), and logs
#        exact Singleton + GoPain Sparse-2 OOF gains vs `oof_reference.npz`!
#
# Required Inputs on Kaggle (GPU T4 x 2, Internet OFF):
#   1. Competition: `name-that-llm`
#   2. Dataset:     `crtproduction/name-that-llm-open-pool` (v14+)
#   3. Dataset:     `lightningv08/ntl-olmo2-native24-final-inference-assets`
#   4. Model:       `qwen-lm/qwen-3-embedding/Transformers/8b/1`
#   (Optional Dataset: `dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks`)
#
# Output (`/kaggle/working/ntl-own-q8-v14-fivefold/`):
#   Attach this notebook's output directly to `submission_pipeline.py`!
# ==============================================================================

import gc
import glob
import json
import math
import os
import pathlib
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

T0 = time.time()
SMOKE = os.environ.get('NTL_SMOKE') == '1'
HARD_WALL_BUDGET_S = float(os.environ.get('NTL_MAX_WALL_S', str(7.5 * 3600)))  # 7.5h << 12h Kaggle limit
STEPS_PER_FOLD = 4 if SMOKE else int(os.environ.get('NTL_STEPS_PER_FOLD', '100'))

INSTRUCTION = 'Instruct: Identify the language model that generated the text based on its writing style.\nQuery: '
DEPTHS = (3, 6, 9, 12, 18, 24, 30, 36)
SUFFIXES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
RANK = 16
ALPHA = 32.0
SCALE = ALPHA / RANK
MAX_LENGTH = 512
TERMINAL = 151643

CLASSES = [
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra',
    'gpt-6-astra', 'kimi-k3', 'qwen3.8-max',
]
K = len(CLASSES)
C2I = {c: i for i, c in enumerate(CLASSES)}

# Up-weight the exact non-GLM classes where `oof_reference.npz` has lowest recall (50–61%)
HARD_FOCUS_BOOST = {
    'kimi-k3': 2.5,
    'claude-fable-5': 2.2,
    'claude-opus-4-8': 1.8,
    'claude-opus-5': 1.5,
    'gemini-3.7-flash': 2.2,
    'gemini-3.8-flash': 1.8,
    'gpt-5.6-luna': 1.7,
    'gpt-5.6-sol': 1.7,
    'gpt-5.6-terra': 1.7,
    'glm-5.3': 1.8,
    'glm-5.3-flash': 1.8,
}

LOW_FIDELITY_GLOBAL_SOURCES = {
    'kilupy/ntl-18-model-corpus',
    'hansamaqht/name-that-llm-glm-extra',
}
LOW_FIDELITY_PAIR_SOURCES = {
    ('claude-opus-4-8', 'kilupy/ntl-claude-family-passages'),
    ('claude-opus-4-8', 'adurey/ntl-proxy-gen-20261031'),
    ('claude-opus-4-8', 'rainycloudss/ntl-free-proxy-fresh-prompts'),
    ('claude-opus-4-8', 'vidhikishorwaghela/ntl-own-proxy-generations'),
    ('gemini-3.7-flash', 'prvsiyan/prvsiyans-extended-name-that-llm-dataset'),
    ('kimi-k3', 'michaelsemenoff/ntl-pool-v3'),
    ('kimi-k3', 'lxdlxdlxd/ntl-synth-generations-v1'),
    ('kimi-k3', 'michaelsemenoff/ntl-own-extra-v1'),
}


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def set_seed(seed=107):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_first(pattern):
    for root in ('/kaggle/input', '.'):
        hits = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
        if hits:
            return pathlib.Path(hits[0])
    return None


def resolve_inputs():
    data_csv = None
    for cand in (
        pathlib.Path('/kaggle/input/competitions/name-that-llm/train.csv'),
        pathlib.Path('/kaggle/input/name-that-llm/train.csv'),
        pathlib.Path('name-that-llm/samples/train.csv'),
        pathlib.Path('samples/train.csv'),
    ):
        if cand.is_file():
            data_csv = cand
            break
    if data_csv is None:
        data_csv = find_first('**/name-that-llm/train.csv')
    assert data_csv is not None and data_csv.is_file(), 'Could not locate competition train.csv'

    ref_manifest = find_first('**/ntl-native-q8-multidepth-fivefold-0679/manifest.json')
    assert ref_manifest is not None, (
        'Attach `lightningv08/ntl-olmo2-native24-final-inference-assets` for fold-safe warm-start!'
    )
    ref_assets = ref_manifest.parent

    base_model = None
    for cand in (
        pathlib.Path('/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/8b/1'),
        pathlib.Path('/kaggle/input/qwen-3-embedding/transformers/8b/1'),
    ):
        if (cand / 'model.safetensors.index.json').is_file():
            base_model = cand
            break
    if base_model is None:
        for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
            if ('qwen-3-embedding' in cfg.lower() or 'qwen3-embedding' in cfg.lower()) and 'ntl-native-q8' not in cfg:
                d = pathlib.Path(cfg).parent
                if (d / 'model.safetensors.index.json').is_file():
                    base_model = d
                    break
    assert base_model is not None, 'Attach Model `qwen-lm/qwen-3-embedding/Transformers/8b/1`!'

    open_pool = find_first('**/ntl_open_pool.parquet')
    kbench_gaps = find_first('**/ntl_kbench_gaps.parquet') or find_first('**/ntl_kbench_gaps.csv')
    return dict(
        train_csv=data_csv,
        ref_assets=ref_assets,
        base_model=base_model,
        open_pool=open_pool,
        kbench_gaps=kbench_gaps,
    )


def build_v14_surgical_pool(open_pool_path, kbench_path, official_texts):
    """Load and clean the high-fidelity v14 external pool once; each fold draws its own
    diversified hard-class-enriched subset."""
    frames = []
    tr_norm = {' '.join(str(t).split()) for t in official_texts}

    if open_pool_path is not None and pathlib.Path(open_pool_path).is_file():
        import pyarrow.parquet as pq
        cols_wanted = [
            'text', 'model', 'source_dataset', 'match_weight',
            'gen_reasoning', 'flag_kb_proxy', 'flag_train_prompt_regen', 'flag_near_train_prompt',
        ]
        avail = [c for c in cols_wanted if c in pq.read_schema(open_pool_path).names]
        df = pd.read_parquet(open_pool_path, columns=avail)
        for fc in ('flag_train_prompt_regen', 'flag_near_train_prompt'):
            if fc in df.columns:
                df = df[~df[fc].astype(bool)]
        df = df[df['model'].isin(CLASSES) & df['text'].notna()].copy()
        df['text'] = df['text'].astype(str)
        df = df[~df['text'].map(lambda s: ' '.join(s.split()) in tr_norm)].copy()

        if 'source_dataset' in df.columns:
            df = df[~df['source_dataset'].isin(LOW_FIDELITY_GLOBAL_SOURCES)]
            pair_bad = [(m, s) in LOW_FIDELITY_PAIR_SOURCES for m, s in zip(df['model'].values, df['source_dataset'].values)]
            df = df[~np.asarray(pair_bad, dtype=bool)]

        if 'gen_reasoning' in df.columns:
            is_kimi = df['model'].eq('kimi-k3')
            high_kimi = df['gen_reasoning'].astype(str).eq('high')
            if 'source_dataset' in df.columns:
                high_kimi = high_kimi | df['source_dataset'].isin({'arxitekton/ntl-claude-gen-v1', 'arxitekton/ntl-claude-gen-v2'})
            df = df[~is_kimi | high_kimi].copy()
            bad_off = df['gen_reasoning'].astype(str).eq('off') & df['model'].isin({'claude-sonnet-5', 'gemini-3.8-flash'})
            df = df[~bad_off].copy()

        w = np.nan_to_num(df['match_weight'].to_numpy(dtype=np.float64), nan=1.0) if 'match_weight' in df.columns else np.ones(len(df))
        w = np.clip(w, 0.1, 8.0)
        if 'flag_kb_proxy' in df.columns:
            w = w * np.where(~df['flag_kb_proxy'].astype(bool).to_numpy(), 2.2, 0.65)
        df['sample_w'] = w
        frames.append(df[['text', 'model', 'sample_w']])

    if kbench_path is not None and pathlib.Path(kbench_path).is_file():
        kb = pd.read_parquet(kbench_path) if str(kbench_path).endswith('.parquet') else pd.read_csv(kbench_path)
        if {'text', 'model'} <= set(kb.columns):
            kb = kb[kb['model'].isin(CLASSES) & kb['text'].notna()].copy()
            kb['text'] = kb['text'].astype(str)
            kb = kb[~kb['text'].map(lambda s: ' '.join(s.split()) in tr_norm)].copy()
            kb['sample_w'] = 3.0
            frames.append(kb[['text', 'model', 'sample_w']])
            log(f'  + Added {len(kb)} verified Kaggle-Benchmarks panel gap rows from {kbench_path.name}')

    if not frames:
        log('WARNING: No external v14 pool attached; fine-tuning will use official prompt-contrast batches only.')
        return pd.DataFrame(columns=['text', 'model', 'sample_w'])

    pool = pd.concat(frames, ignore_index=True)
    log(f'Cleaned v14 High-Fidelity Pool ready: {len(pool)} passages (kimi-k3 high-reasoning = {int((pool["model"] == "kimi-k3").sum())})')
    return pool


def sample_fold_v14_subset(pool_df, n_total=2400, seed=107):
    if len(pool_df) == 0:
        return pool_df
    rng = np.random.RandomState(seed)
    raw_targets = np.array([HARD_FOCUS_BOOST.get(c, 1.0) for c in CLASSES], dtype=np.float64)
    raw_targets = raw_targets / raw_targets.sum() * n_total
    parts = []
    for ci, cls in enumerate(CLASSES):
        g = pool_df[pool_df['model'] == cls]
        if len(g) == 0:
            continue
        want = max(16, int(round(raw_targets[ci])))
        take = min(len(g), want)
        p = g['sample_w'].to_numpy(dtype=np.float64)
        p /= p.sum()
        idx = rng.choice(len(g), size=take, replace=False, p=p)
        parts.append(g.iloc[idx])
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


class TaskLoRA(nn.Module):
    def __init__(self, base_layer, dropout=0.05):
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)
        dev = base_layer.weight.device
        self.drop = nn.Dropout(dropout)
        self.a = nn.Linear(base_layer.in_features, RANK, bias=False, device=dev, dtype=torch.float32)
        self.b = nn.Linear(RANK, base_layer.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        result = self.base_layer(x)
        delta = self.b(self.a(self.drop(x.float()))) * SCALE
        return (result + delta).to(result.dtype)


class TrainableNativeQwen8(nn.Module):
    def __init__(self, staged_dir, lora_dropout=0.05, head_dropout=0.10):
        super().__init__()
        n_gpu = torch.cuda.device_count()
        assert n_gpu >= 1, 'Requires CUDA GPU'
        if n_gpu >= 2:
            placement = {'embed_tokens': 0, 'norm': 1, 'rotary_emb': 1}
            placement.update({f'layers.{i}': 0 if i < 16 else 1 for i in range(36)})
        else:
            placement = {'': 0}

        self.model = AutoModel.from_pretrained(
            staged_dir, local_files_only=True, dtype=torch.float16,
            device_map=placement, attn_implementation='sdpa',
        )
        self.model.config.use_cache = False
        self.model.requires_grad_(False)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()

        self.lora_modules = {}
        for name, layer in list(self.model.named_modules()):
            if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in SUFFIXES:
                wrapped = TaskLoRA(layer, dropout=lora_dropout)
                parent, attr = name.rsplit('.', 1)
                setattr(self.model.get_submodule(parent), attr, wrapped)
                self.lora_modules[name] = wrapped
        assert len(self.lora_modules) == 252

        self.head_dev = torch.device('cuda:0')
        self.norms = nn.ModuleList([nn.LayerNorm(4096, device=self.head_dev, dtype=torch.float32) for _ in DEPTHS])
        self.head_drop = nn.Dropout(head_dropout)
        self.plain = nn.Linear(32768, K, device=self.head_dev, dtype=torch.float32)
        self.centered = nn.Linear(32768, K, device=self.head_dev, dtype=torch.float32)

    def trainable_state_dict(self):
        state = {}
        for name, mod in self.lora_modules.items():
            state[f'encoder.backbone.base_model.model.{name}.lora_A.default.weight'] = mod.a.weight.detach().cpu().float().contiguous()
            state[f'encoder.backbone.base_model.model.{name}.lora_B.default.weight'] = mod.b.weight.detach().cpu().float().contiguous()
        for prefix, module in [('norms', self.norms), ('plain', self.plain), ('centered', self.centered)]:
            for k, p in module.named_parameters():
                state[f'{prefix}.{k}'] = p.detach().cpu().float().contiguous()
        assert len(state) == 524
        return state

    def load_trainable_state_dict(self, state):
        with torch.no_grad():
            for name, mod in self.lora_modules.items():
                mod.a.weight.copy_(state[f'encoder.backbone.base_model.model.{name}.lora_A.default.weight'].to(mod.a.weight.device))
                mod.b.weight.copy_(state[f'encoder.backbone.base_model.model.{name}.lora_B.default.weight'].to(mod.b.weight.device))
            for prefix, module in [('norms', self.norms), ('plain', self.plain), ('centered', self.centered)]:
                for k, p in module.named_parameters():
                    p.copy_(state[f'{prefix}.{k}'].to(p.device))

    def snapshot_lora_anchors(self):
        anchors = []
        for mod in self.lora_modules.values():
            anchors.append((mod.a.weight, mod.a.weight.detach().clone()))
            anchors.append((mod.b.weight, mod.b.weight.detach().clone()))
        for p in self.norms.parameters():
            anchors.append((p, p.detach().clone()))
        return anchors

    def features(self, input_ids, attention_mask):
        out = self.model(
            input_ids=input_ids.to('cuda:0'),
            attention_mask=attention_mask.to('cuda:0'),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        pos = attention_mask.sum(1) - 1
        rows = torch.arange(len(input_ids))
        parts = []
        for depth, norm in zip(DEPTHS, self.norms):
            hs = out.last_hidden_state if depth == 36 else out.hidden_states[depth]
            pooled = hs[rows.to(hs.device), pos.to(hs.device)].float()
            if depth == 36:
                pooled = F.normalize(pooled, dim=-1)
            parts.append(norm(pooled.to(self.head_dev)))
        return torch.cat(parts, dim=-1)


def stage_qwen8_base(base_dir, ref_assets_dir, work_dir):
    staged = pathlib.Path(work_dir) / 'qwen8-staged-base'
    staged.mkdir(parents=True, exist_ok=True)
    small_src = pathlib.Path(ref_assets_dir) / 'base'
    index = json.loads((pathlib.Path(base_dir) / 'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json'):
        src = (small_src / name) if (small_src / name).is_file() else (pathlib.Path(base_dir) / name)
        dst = staged / name
        if not dst.exists():
            shutil.copyfile(src, dst)
    for name in shards:
        src = pathlib.Path(base_dir) / name
        dst = staged / name
        if not dst.exists():
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copyfile(src, dst)
    return staged


def tokenize_512(tokenizer, texts):
    raw = tokenizer([INSTRUCTION + str(t) for t in texts], add_special_tokens=False, truncation=True, max_length=MAX_LENGTH - 1)['input_ids']
    return [ids + [TERMINAL] for ids in raw]


def covering_windows(tokenizer, texts):
    prefix = tokenizer(INSTRUCTION, add_special_tokens=False)['input_ids']
    cap = MAX_LENGTH - len(prefix) - 1
    first_cap = MAX_LENGTH - 1
    full = tokenizer([INSTRUCTION + str(t) for t in texts], add_special_tokens=False, truncation=False)['input_ids']
    seqs, owners, weights = [], [], []
    for r, toks in enumerate(full):
        seqs.append(toks[:first_cap] + [TERMINAL])
        owners.append(r)
        weights.append(max(1, min(len(toks), first_cap) - len(prefix)))
        pos = first_cap
        while pos < len(toks):
            ch = toks[pos:pos + cap]
            seqs.append(prefix + ch + [TERMINAL])
            owners.append(r)
            weights.append(len(ch))
            pos += len(ch)
    return seqs, np.asarray(owners), np.asarray(weights, dtype=np.float64)


@torch.inference_mode()
def extract_covering_features(net, tokenizer, texts, batch_size=8):
    """Extract exact token-weighted 32,768-dim document features across covering 512-token windows
    in a single inference pass (~5 min for all 2,699 official passages)."""
    net.eval()
    seqs, owners, weights = covering_windows(tokenizer, texts)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    n = len(texts)
    doc_feats = np.zeros((n, 32768), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = tokenizer.pad({'input_ids': [seqs[i] for i in idx]}, padding=True, return_tensors='pt')
        feats = net.features(batch['input_ids'], batch['attention_mask']).float().cpu().numpy()
        w_b = weights[idx, None].astype(np.float32)
        np.add.at(doc_feats, owners[idx], feats * w_b)
        del feats, batch
    denom = np.bincount(owners, weights=weights, minlength=n)[:, None].astype(np.float32)
    doc_feats /= np.maximum(denom, 1.0)
    return doc_feats


def make_sparse_centre_aug(X, prompt_ids, reps=4, rmax=4, seed=42):
    """`sadamtorres` noisy sparse-neighbor centering augmentation: each passage minus the mean of
    1..4 random passages from the same prompt so `centered` is calibrated for sparse test groups!"""
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=np.float32)
    _, inv = np.unique(prompt_ids, return_inverse=True)
    by_g = {g: np.flatnonzero(inv == g) for g in np.unique(inv)}
    out_blocks = []
    for _ in range(reps):
        Xc = np.empty_like(X)
        for ix in by_g.values():
            for i in ix:
                others = ix[ix != i]
                if len(others) == 0:
                    Xc[i] = X[i]
                else:
                    r = int(rng.randint(1, min(rmax, len(others)) + 1))
                    chosen = rng.choice(others, size=r, replace=False)
                    Xc[i] = X[i] - X[chosen].mean(axis=0)
        out_blocks.append(Xc)
    return np.concatenate(out_blocks, axis=0), np.tile(np.arange(len(X)), reps)


def bacc_score(y_true, y_pred):
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in range(K) if (y_true == c).any()]))


def make_sparse_eval_groups(prompt_ids, min_sz=2, max_sz=2, seed=42):
    """GoPain's 2-answers-per-prompt ("mix", r=0.91 LB correlation) & sparse 1..5 group builder."""
    rng = np.random.RandomState(seed)
    _, inv = np.unique(prompt_ids, return_inverse=True)
    gids = np.zeros(len(prompt_ids), dtype=np.int64)
    nxt = 0
    for g in np.unique(inv):
        rows = np.flatnonzero(inv == g).copy()
        rng.shuffle(rows)
        pos = 0
        while pos < len(rows):
            sz = min_sz if min_sz == max_sz else int(rng.randint(min_sz, max_sz + 1))
            gids[rows[pos:pos + sz]] = nxt
            nxt += 1
            pos += sz
    return gids


def fit_temperature(logits, y_true):
    y_true = np.asarray(y_true, dtype=np.int64)

    def nll(scale):
        lp = log_softmax(logits * float(scale), axis=1)
        return -float(np.mean(lp[np.arange(len(y_true)), y_true]))

    return float(minimize_scalar(nll, bounds=(0.25, 4.0), method='bounded').x)


def calibrate_and_fuse_heads(F_all, y_all, prompts_all, inner_tr_idx, inner_va_idx, tr_rows, va_rows, net, fold):
    """Strictly on `inner_tr_idx -> inner_va_idx` (`outer_labels_used = False`):
    1) Fits standardized L2 LogisticRegression `plain` + sparse-subset `centered` readout (`C=0.05`),
    2) Selects optimal affine blend `beta in {0.0, 0.20, 0.35, 0.50}` between Neural head and Sparse-Refit head
       using Singleton + GoPain Pair-2 + Sparse-1..5 inner Balanced Accuracy,
    3) Refits Sparse-Refit head on all 2,159 `tr_rows` at `beta*`, folds exact `(mu, sd)` affine weights
       directly into `net.plain` and `net.centered`, and returns `calibration.json` + outer OOF logits!"""
    W_pn = net.plain.weight.detach().cpu().numpy().astype(np.float64)
    b_pn = net.plain.bias.detach().cpu().numpy().astype(np.float64)
    W_cn = net.centered.weight.detach().cpu().numpy().astype(np.float64)
    b_cn = net.centered.bias.detach().cpu().numpy().astype(np.float64)

    def _fit_affine_heads(fit_indices, seed_aug):
        F_fit = F_all[fit_indices]
        y_fit = y_all[fit_indices]
        p_fit = prompts_all[fit_indices]

        sc_p = StandardScaler().fit(F_fit)
        clf_p = LogisticRegression(C=0.04, max_iter=500, solver='lbfgs').fit(sc_p.transform(F_fit), y_fit)
        inv_sd_p = 1.0 / np.maximum(sc_p.scale_, 1e-6)
        W_pl = clf_p.coef_.astype(np.float64) * inv_sd_p[None, :]
        b_pl = clf_p.intercept_.astype(np.float64) - W_pl @ sc_p.mean_.astype(np.float64)

        Fc_aug, aug_idx = make_sparse_centre_aug(F_fit, p_fit, reps=4, rmax=4, seed=seed_aug)
        sc_c = StandardScaler(with_mean=False).fit(Fc_aug)
        clf_c = LogisticRegression(C=0.03, max_iter=500, solver='lbfgs').fit(sc_c.transform(Fc_aug), y_fit[aug_idx])
        inv_sd_c = 1.0 / np.maximum(sc_c.scale_, 1e-6)
        W_cl = clf_c.coef_.astype(np.float64) * inv_sd_c[None, :]
        b_cl = clf_c.intercept_.astype(np.float64)

        # Match logit std on `F_fit` so `beta` is scale-invariant
        std_pn = float(np.std(F_fit @ W_pn.T + b_pn))
        std_pl = max(float(np.std(F_fit @ W_pl.T + b_pl)), 1e-6)
        ratio_p = std_pn / std_pl
        W_pl *= ratio_p
        b_pl *= ratio_p

        std_cn = float(np.std(F_fit @ W_cn.T))
        std_cl = max(float(np.std(F_fit @ W_cl.T)), 1e-6)
        ratio_c = std_cn / std_cl
        W_cl *= ratio_c
        b_cl *= ratio_c
        return W_pl, b_pl, W_cl, b_cl

    W_pl_in, b_pl_in, W_cl_in, b_cl_in = _fit_affine_heads(inner_tr_idx, seed_aug=300 + fold)
    F_iva = F_all[inner_va_idx].astype(np.float64)
    y_iva = y_all[inner_va_idx]
    p_iva = prompts_all[inner_va_idx]

    g_sing = np.arange(len(y_iva), dtype=np.int64)
    g_pair2 = make_sparse_eval_groups(p_iva, 2, 2, seed=42 + fold)
    g_sprs = make_sparse_eval_groups(p_iva, 1, 5, seed=142 + fold)
    _, g_full = np.unique(p_iva, return_inverse=True)

    best_tuple = (-1.0, 0.0, 0.35, 1.0, 1.0, {})
    for beta in (0.0, 0.20, 0.35, 0.50):
        Wp = (1.0 - beta) * W_pn + beta * W_pl_in
        bp = (1.0 - beta) * b_pn + beta * b_pl_in
        Wc = (1.0 - beta) * W_cn + beta * W_cl_in
        bc = (1.0 - beta) * b_cn + beta * b_cl_in

        plain_iva = F_iva @ Wp.T + bp
        cent_iva = F_iva @ Wc.T + bc
        ps = fit_temperature(plain_iva, y_iva)

        cnt_f = np.bincount(g_full)
        m_f = np.zeros((len(cnt_f), K), dtype=np.float64)
        np.add.at(m_f, g_full, cent_iva)
        m_f /= cnt_f[:, None]
        rel_f = cent_iva - m_f[g_full] + bc
        cs = fit_temperature(rel_f[cnt_f[g_full] >= 2], y_iva[cnt_f[g_full] >= 2])

        def _eval_ctx(grp, wc):
            _, gi = np.unique(grp, return_inverse=True)
            gc_ = np.bincount(gi)
            el_ = (gc_[gi] >= 2) & (gc_[gi] <= 18)
            gm_ = np.zeros((len(gc_), K), dtype=np.float64)
            np.add.at(gm_, gi, cent_iva)
            gm_ /= gc_[:, None]
            gr_ = cent_iva - gm_[gi] + bc
            a_ = log_softmax(plain_iva * ps, axis=1)
            b_ = log_softmax(gr_ * cs, axis=1)
            fr_ = np.where(el_, float(wc), 0.0)[:, None]
            return bacc_score(y_iva, ((1.0 - fr_) * a_ + fr_ * b_).argmax(1))

        grid_b = {}
        for wc in (0.0, 0.15, 0.35, 0.50):
            s_s = _eval_ctx(g_sing, wc)
            s_2 = _eval_ctx(g_pair2, wc)
            s_5 = _eval_ctx(g_sprs, wc)
            s_f = _eval_ctx(g_full, wc)
            # Weight sparse-2 & sparse-1..5 highest since hidden test has sparse prompt groups
            sc_mean = float(0.30 * s_s + 0.35 * s_2 + 0.25 * s_5 + 0.10 * s_f)
            grid_b[str(wc)] = {'contexts': {'singletons': s_s, 'pair2': s_2, 'sparse1_5': s_5, 'full': s_f}, 'mean': sc_mean}
            if sc_mean > best_tuple[0]:
                best_tuple = (sc_mean, beta, wc, ps, cs, grid_b)

    best_sc, best_beta, best_wc, best_ps, best_cs, best_grid = best_tuple
    if best_beta > 0.0:
        W_pl_full, b_pl_full, W_cl_full, b_cl_full = _fit_affine_heads(tr_rows, seed_aug=600 + fold)
        W_p_fin = (1.0 - best_beta) * W_pn + best_beta * W_pl_full
        b_p_fin = (1.0 - best_beta) * b_pn + best_beta * b_pl_full
        W_c_fin = (1.0 - best_beta) * W_cn + best_beta * W_cl_full
        b_c_fin = (1.0 - best_beta) * b_cn + best_beta * b_cl_full
        with torch.no_grad():
            net.plain.weight.copy_(torch.tensor(W_p_fin, dtype=torch.float32, device=net.head_dev))
            net.plain.bias.copy_(torch.tensor(b_p_fin, dtype=torch.float32, device=net.head_dev))
            net.centered.weight.copy_(torch.tensor(W_c_fin, dtype=torch.float32, device=net.head_dev))
            net.centered.bias.copy_(torch.tensor(b_c_fin, dtype=torch.float32, device=net.head_dev))
    else:
        W_p_fin, b_p_fin, W_c_fin, b_c_fin = W_pn, b_pn, W_cn, b_cn

    F_va = F_all[va_rows].astype(np.float64)
    p_oof = F_va @ W_p_fin.T + b_p_fin
    c_oof = F_va @ W_c_fin.T + b_c_fin

    cal_record = {
        'models': {
            'qwen8': {
                'plain_scale': float(best_ps),
                'centered_head_trained': True,
                'centered_scale': float(best_cs),
                'centered_calibration_rows': int(len(y_iva)),
                'outer_labels_used': False,
                'selected_centered_weight': float(best_wc),
                'selected_linear_beta': float(best_beta),
                'selected_inner_score': float(best_sc),
                'grid': best_grid,
            }
        }
    }
    return cal_record, p_oof, c_oof, b_c_fin.copy()


def run_fold(fold, net, tokenizer, inp, train_df, pool_df, split_dict, out_root, ref_oof_plain):
    fold_t0 = time.time()
    fold_dir = out_root / f'fold{fold}'
    cal_path = out_root / 'calibration' / f'fold{fold}.json'
    fold_dir.mkdir(parents=True, exist_ok=True)
    cal_path.parent.mkdir(parents=True, exist_ok=True)

    tr_rows = np.asarray(split_dict['training_rows'], dtype=np.int64)
    va_rows = np.asarray(split_dict['validation_rows'], dtype=np.int64)
    y_all = train_df['model'].map(C2I).to_numpy(dtype=np.int64)
    prompts_all = train_df['prompt_id'].astype(str).to_numpy()
    assert len(set(prompts_all[tr_rows]) & set(prompts_all[va_rows])) == 0

    # Resume support if fold was already saved
    if (fold_dir / 'trainables.safetensors').is_file() and cal_path.is_file() and (fold_dir / 'oof_fold.npz').is_file():
        log(f'[Fold {fold}] Resuming completed fold from {fold_dir}')
        zf = np.load(fold_dir / 'oof_fold.npz')
        return va_rows, zf['plain'], zf['centered'], zf['bias']

    # 1) Exact Fold-Safe Warm-Start from CHEN Han's `fold{fold}/trainables.safetensors`
    ref_ckpt = inp['ref_assets'] / f'fold{fold}/trainables.safetensors'
    ref_state = load_file(str(ref_ckpt))
    net.load_trainable_state_dict(ref_state)
    anchors = net.snapshot_lora_anchors()
    del ref_state

    # Hold out 20 inner prompts from `tr_rows` so inner validation is 100% unseen during backbone fine-tuning
    tr_prompts = sorted(np.unique(prompts_all[tr_rows]).tolist())
    rng = np.random.RandomState(1000 + fold)
    rng.shuffle(tr_prompts)
    inner_val_set = set(tr_prompts[:20])
    is_inner_va = np.array([p in inner_val_set for p in prompts_all[tr_rows]], dtype=bool)
    inner_tr_rows = tr_rows[~is_inner_va]
    inner_va_rows = tr_rows[is_inner_va]

    # Build alternating microbatches: 4 microbatches official same-prompt contrast + 4 microbatches v14 surgical pool
    off_df = train_df.iloc[inner_tr_rows].reset_index(drop=True)
    off_toks = tokenize_512(tokenizer, off_df['text'].tolist())
    off_y = off_df['model'].map(C2I).to_numpy(dtype=np.int64)
    by_prompt = [g.index.to_numpy().copy() for _, g in off_df.groupby('prompt_id')]

    fold_pool = sample_fold_v14_subset(pool_df, n_total=(64 if SMOKE else 2200), seed=107 + 31 * fold)
    pool_toks = tokenize_512(tokenizer, fold_pool['text'].tolist()) if len(fold_pool) else []
    pool_y = fold_pool['model'].map(C2I).to_numpy(dtype=np.int64) if len(fold_pool) else np.zeros(0, dtype=np.int64)

    grad_accum = 8  # 8 microbatches × 4 passages = eff_bs 32 (~21s/step -> 100 steps ≈ 35 min/fold!)
    lora_params = [p for m in net.lora_modules.values() for p in m.parameters() if p.requires_grad]
    head_params = list(net.norms.parameters()) + list(net.plain.parameters()) + list(net.centered.parameters())
    opt = torch.optim.AdamW([
        {'params': lora_params, 'lr': 1.2e-5, 'weight_decay': 0.0},
        {'params': head_params, 'lr': 6.0e-5, 'weight_decay': 0.0},
    ])
    warmup_steps = max(1, STEPS_PER_FOLD // 8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, STEPS_PER_FOLD - warmup_steps)))),
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    lambda_sp = 0.02

    # Per-fold wall-clock budget so all 5 folds are guaranteed to finish before HARD_WALL_BUDGET_S
    rem_folds = max(1, (1 if SMOKE else 5) - fold)
    fold_train_deadline = time.time() + max(300.0, (HARD_WALL_BUDGET_S - (time.time() - T0)) / rem_folds - 480.0)

    log(f'[Fold {fold}] Warm-started from public fold{fold} | Running {STEPS_PER_FOLD} L2-SP v14 steps (eff_bs=32)...')
    net.train()
    pool_ptr = 0
    pool_perm = rng.permutation(len(pool_toks)) if len(pool_toks) else np.zeros(0, dtype=np.int64)

    for step in range(STEPS_PER_FOLD):
        if time.time() > fold_train_deadline:
            log(f'  [Fold {fold}] Reached per-fold time guard at step {step}/{STEPS_PER_FOLD}; proceeding to feature readout!')
            break
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_i in range(grad_accum):
            use_pool = (mb_i % 2 == 1) and (len(pool_toks) >= 4)
            if use_pool:
                if pool_ptr + 4 > len(pool_perm):
                    pool_perm = rng.permutation(len(pool_toks))
                    pool_ptr = 0
                sel = pool_perm[pool_ptr:pool_ptr + 4]
                pool_ptr += 4
                batch = tokenizer.pad({'input_ids': [pool_toks[int(i)] for i in sel]}, padding=True, return_tensors='pt')
                yb = torch.tensor(pool_y[sel], dtype=torch.long, device=net.head_dev)
                feats = net.features(batch['input_ids'], batch['attention_mask'])
                loss = loss_fn(net.plain(net.head_drop(feats)), yb) / grad_accum
            else:
                p_rows = by_prompt[int(rng.randint(len(by_prompt)))]
                sel = rng.choice(p_rows, size=min(4, len(p_rows)), replace=False)
                batch = tokenizer.pad({'input_ids': [off_toks[int(i)] for i in sel]}, padding=True, return_tensors='pt')
                yb = torch.tensor(off_y[sel], dtype=torch.long, device=net.head_dev)
                feats = net.features(batch['input_ids'], batch['attention_mask'])
                # Noisy sparse 2..4 centering inside the prompt microbatch
                sub_k = int(rng.randint(2, len(sel) + 1))
                feats_c = feats - feats[:sub_k].mean(dim=0, keepdim=True)
                loss = (loss_fn(net.plain(net.head_drop(feats)), yb) + 0.5 * loss_fn(net.centered(net.head_drop(feats_c)), yb)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            del feats, batch

        # L2-SP anchor gradient toward CHEN Han's `fold{fold}` weights (zero extra forward cost!)
        with torch.no_grad():
            for p, p0 in anchors:
                if p.grad is not None:
                    p.grad.add_(p - p0, alpha=lambda_sp)
        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 25 == 0 or (step + 1) == STEPS_PER_FOLD:
            log(f'  [Fold {fold}] step {step + 1}/{STEPS_PER_FOLD} | loss={step_loss:.4f}')

    del anchors, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    log(f'[Fold {fold}] Extracting covering-window 32,768-d features on all {len(train_df)} official rows...')
    F_all = extract_covering_features(net, tokenizer, train_df['text'].tolist(), batch_size=8)
    cal_record, p_oof, c_oof, b_oof = calibrate_and_fuse_heads(
        F_all, y_all, prompts_all, inner_tr_rows, inner_va_rows, tr_rows, va_rows, net, fold
    )
    del F_all

    save_file(net.trainable_state_dict(), str(fold_dir / 'trainables.safetensors'))
    (fold_dir / 'split.json').write_text(json.dumps(split_dict, indent=2), encoding='utf-8')
    cal_path.write_text(json.dumps(cal_record, indent=2), encoding='utf-8')
    np.savez_compressed(fold_dir / 'oof_fold.npz', plain=p_oof, centered=c_oof, bias=b_oof)

    y_va = y_all[va_rows]
    own_bacc = bacc_score(y_va, p_oof.argmax(1))
    st_c = cal_record['models']['qwen8']
    msg = (f'[Fold {fold}] Saved in {(time.time() - fold_t0) / 60:.1f}m | beta={st_c["selected_linear_beta"]:.2f} '
           f'w_cent={st_c["selected_centered_weight"]:.2f} | Singleton OOF={own_bacc:.4f}')
    if ref_oof_plain is not None:
        ref_b = bacc_score(y_va, ref_oof_plain[va_rows].argmax(1))
        mix_lp = 0.55 * log_softmax(ref_oof_plain[va_rows], axis=1) + 0.45 * log_softmax(p_oof * st_c['plain_scale'], axis=1)
        mix_b = bacc_score(y_va, mix_lp.argmax(1))
        msg += f' (Ref={ref_b:.4f}, Blend={mix_b:.4f} [{mix_b - ref_b:+.4f}])'
    log(msg)
    gc.collect()
    torch.cuda.empty_cache()
    return va_rows, p_oof, c_oof, b_oof


def main():
    set_seed(107)
    inp = resolve_inputs()
    train_df = pd.read_csv(inp['train_csv'])
    train_df['text'] = train_df['text'].fillna('').astype(str)
    assert len(train_df) == 2699

    out_root = pathlib.Path('/kaggle/working/ntl-own-q8-v14-fivefold') if pathlib.Path('/kaggle/working').is_dir() else pathlib.Path('outputs_own_q8_v14')
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = pathlib.Path('/kaggle/temp/q8-v14-train-work') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp/q8-v14-train-work')
    work_dir.mkdir(parents=True, exist_ok=True)

    staged_base = stage_qwen8_base(inp['base_model'], inp['ref_assets'], work_dir)
    out_base_meta = out_root / 'base'
    out_base_meta.mkdir(parents=True, exist_ok=True)
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json'):
        shutil.copyfile(staged_base / name, out_base_meta / name)

    tokenizer = AutoTokenizer.from_pretrained(staged_base, local_files_only=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    splits = [json.loads((inp['ref_assets'] / f'fold{k}/split.json').read_text(encoding='utf-8')) for k in range(5)]
    ref_oof_p = inp['ref_assets'] / 'oof_reference.npz'
    ref_z = np.load(ref_oof_p) if ref_oof_p.is_file() else None
    ref_oof_plain = ref_z['plain'] if ref_z is not None else None

    pool_df = build_v14_surgical_pool(inp['open_pool'], inp['kbench_gaps'], train_df['text'].tolist())
    net = TrainableNativeQwen8(staged_base)

    oof_plain = np.zeros((len(train_df), K), dtype=np.float64)
    oof_centered = np.zeros((len(train_df), K), dtype=np.float64)
    oof_bias = np.zeros((5, K), dtype=np.float64)

    n_folds_run = 1 if SMOKE else 5
    for fold in range(n_folds_run):
        va_rows, p_oof, c_oof, b_oof = run_fold(
            fold, net, tokenizer, inp, train_df, pool_df, splits[fold], out_root, ref_oof_plain
        )
        oof_plain[va_rows] = p_oof
        oof_centered[va_rows] = c_oof
        oof_bias[fold] = b_oof

    np.savez_compressed(out_root / 'oof_v14.npz', plain=oof_plain, centered=oof_centered, centered_bias=oof_bias)
    (out_root / 'manifest.json').write_text(json.dumps({
        'format': 'ntl-own-q8-v14-fivefold-v2-warmstart',
        'model': 'Qwen/Qwen3-Embedding-8B',
        'maximum_length': MAX_LENGTH,
        'official_rows': len(train_df),
        'folds': 5,
        'classes': CLASSES,
        'steps_per_fold': STEPS_PER_FOLD,
        'kimi_k3_reasoning_high_only': True,
    }, indent=2), encoding='utf-8')

    if not SMOKE:
        y_all = train_df['model'].map(C2I).to_numpy(dtype=np.int64)
        prompts_all = train_df['prompt_id'].astype(str).to_numpy()
        own_bacc = bacc_score(y_all, oof_plain.argmax(1))
        log(f'=== ALL 5 FOLDS COMPLETE in {(time.time() - T0) / 3600:.2f}h | Own-v14 Singleton OOF = {own_bacc:.4f} ===')
        if ref_z is not None:
            ref_lp = log_softmax(ref_z['plain'], axis=1)
            own_lp = log_softmax(oof_plain, axis=1)
            ref_bacc = bacc_score(y_all, ref_lp.argmax(1))
            log(f'  Public 0.679 Q8 Singleton OOF = {ref_bacc:.4f}')
            for w_own in (0.25, 0.40, 0.50):
                mb = bacc_score(y_all, ((1.0 - w_own) * ref_lp + w_own * own_lp).argmax(1))
                log(f'  Singleton Blend (Public {1 - w_own:.2f} + Own-v14 {w_own:.2f}) OOF = {mb:.4f} ({mb - ref_bacc:+.4f})')

            # GoPain Sparse 2-Answers-Per-Prompt ("mix", r=0.91 LB correlation) OOF check!
            g2 = make_sparse_eval_groups(prompts_all, 2, 2, seed=2026)
            _, g2_inv = np.unique(g2, return_inverse=True)
            g2_cnt = np.bincount(g2_inv)
            g2_el = (g2_cnt[g2_inv] >= 2)[:, None]

            def _pair2_lp(pl_mat, ct_mat, bi_vec_per_row):
                gm = np.zeros((len(g2_cnt), K), dtype=np.float64)
                np.add.at(gm, g2_inv, ct_mat)
                gm /= g2_cnt[:, None]
                rel = ct_mat - gm[g2_inv] + bi_vec_per_row
                return log_softmax(np.where(g2_el, 0.5 * log_softmax(pl_mat, 1) + 0.5 * log_softmax(rel, 1), log_softmax(pl_mat, 1)), 1)

            own_bi_rows = np.zeros((len(train_df), K), dtype=np.float64)
            ref_bi_rows = np.zeros((len(train_df), K), dtype=np.float64)
            for fk, sp in enumerate(splits):
                vr = np.asarray(sp['validation_rows'], dtype=np.int64)
                own_bi_rows[vr] = oof_bias[fk]
                if 'centered_bias' in ref_z:
                    ref_bi_rows[vr] = ref_z['centered_bias'][fk]
            if 'centered' in ref_z:
                ref_p2 = _pair2_lp(ref_z['plain'], ref_z['centered'], ref_bi_rows)
                own_p2 = _pair2_lp(oof_plain, oof_centered, own_bi_rows)
                rb2 = bacc_score(y_all, ref_p2.argmax(1))
                ob2 = bacc_score(y_all, own_p2.argmax(1))
                mb2 = bacc_score(y_all, (0.55 * ref_p2 + 0.45 * own_p2).argmax(1))
                log(f'  [GoPain Pair-2 OOF (r=0.91 LB)] Public={rb2:.4f} | Own-v14={ob2:.4f} | Blend={mb2:.4f} ({mb2 - rb2:+.4f})')


if __name__ == '__main__':
    main()
