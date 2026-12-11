# ==============================================================================
# Name That LLM — Phase 2 v2: Two-Stage Same-Prompt Triplet LoRA Trainer (0.592+ Recipe)
# ==============================================================================
# Purpose:
#   Implements nishantdahal's exact Two-Stage Same-Prompt Triplet LoRA training
#   recipe (which moved single-model LoRAs from 0.483 CV to 0.569 CV, +8.6 points!)
#   across Qwen3-14B-Base (27 layers), Gemma-4-12B (24 layers), and Qwen3.5-9B (24 layers).
#
# Why Phase 2 v1 Only Gained +0.002 (0.551 -> 0.553) and How Phase 2 v2 Fixes It:
#   1. Same-Prompt Triplet Batching + Joint Plain & Triplet-Centered Loss:
#      Every microbatch is a triplet of 3 passages answering the exact same prompt:
#        loss = CE(plain(drop(z)), y) + CE(centered(drop(z - z.mean(0))), y)
#      This forces the LoRA adapter weights themselves (not just a linear head)
#      to learn prompt-invariant stylistic representations.
#   2. Two-Stage Curriculum on the Public Pool -> Host Data:
#      - Stage 1 (1 epoch, lr 1e-4 LoRA / 1e-3 heads, class-weighted CE):
#        Train on the public multi-prompt passage pool (up to 35,000 passages from
#        attached public datasets, filtered by orthographic rules: drop Gemini rows
#        with em-dashes, drop Claude/GLM rows with curly quotes, 30-300 words).
#      - Stage 2 (2 epochs, lr 5e-5 LoRA / 5e-4 heads):
#        Fine-tune exclusively on the host's 2,699 `train.csv` passages using
#        same-prompt triplets! Adapts the LoRA to the host's exact prompt style.
#
# Recommended Fork Base for Running This Training Script:
#   Fork https://www.kaggle.com/code/zbigniewkirchner/0-574-in-style-qwen3-8b-lora-fully-public
#   (which already has the 9,818-row in-style public pool attached!) and optionally add:
#   - Dataset: sunny114514/ntl-mega-corpus (or willrice/name-that-llm-openrouter-harvest)
#   - Model: qwen-lm/qwen-3/Transformers/14b-base/1 or google/gemma-4/transformers/gemma-4-12b/2
# ==============================================================================

import gc
import glob
import json
import math
import os
import pathlib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

T0 = time.time()
SEED = 42
SMOKE = os.environ.get('NTL_SMOKE') == '1'

LABELS = sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3',
])
K = len(LABELS)
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}

FAMILIES = {
    'claude': [i for i, l in enumerate(LABELS) if l.startswith('claude')],
    'gpt':    [i for i, l in enumerate(LABELS) if l.startswith('gpt')],
    'gemini': [i for i, l in enumerate(LABELS) if l.startswith('gemini')],
    'glm':    [i for i, l in enumerate(LABELS) if l.startswith('glm')],
}

DATA_DIR = next(p for p in [
    pathlib.Path('/kaggle/input/competitions/name-that-llm'),
    pathlib.Path('/kaggle/input/name-that-llm'),
    pathlib.Path('samples'),
    pathlib.Path('name-that-llm/samples'),
    pathlib.Path('data'),
] if (p / 'train.csv').exists())

train = pd.read_csv(DATA_DIR / 'train.csv')
if SMOKE:
    train = train.sample(180, random_state=0).reset_index(drop=True)
train['text'] = train['text'].fillna('').astype(str)
y = train['model'].map(LABEL_TO_IDX).values
groups = train['prompt_id'].astype(str).values
TR = train['text'].tolist()

OUT_ROOT = pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').exists() else pathlib.Path('outputs_phase2')
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f'[{time.time() - T0:6.1f}s] {msg}', flush=True)


log(f'Loaded host train: {train.shape}, unique prompts: {len(np.unique(groups))}, GPUs: {torch.cuda.device_count()}')


# ------------------------------------------------------------------------------
# 1. Load & Clean Stage-1 Public Passage Pool (Orthographic + Single-Paragraph Filter)
# ------------------------------------------------------------------------------
def passes_ortho_filter(text, model_name):
    """Drop pool passages that violate strict host training orthographic invariants (zero violations on 120k v5 pool):
    1. Spaced em-dash (' — '): only allowed in {claude-opus-4-6, claude-opus-5, glm-5.3, glm-5.3-flash}
    2. Curly apostrophe ('’'): never appears in Claude or GLM
    3. Straight double quote ('"'): never appears in gpt-5.6-luna/sol/terra, gpt-6-astra, qwen3.8-max
    4. Curly double quote ('“'): only allowed in {gemini-3.8-flash, gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, kimi-k3, qwen3.8-max}
    5. En-dash ('–'): only allowed in {claude-opus-5, gemini-3.1-pro-preview, glm-5.3-flash, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, kimi-k3}"""
    if ' \u2014 ' in text and model_name not in {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}:
        return False
    if model_name.startswith(('claude', 'glm')) and any(c in text for c in ('\u2018', '\u2019', '\u201c', '\u201d')):
        return False
    if model_name.startswith('gemini') and '\u2014' in text:
        return False
    if '"' in text and model_name in {'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'qwen3.8-max'}:
        return False
    if '\u201c' in text and model_name not in {'gemini-3.8-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max'}:
        return False
    if '\u2013' in text and model_name not in {'claude-opus-5', 'gemini-3.1-pro-preview', 'glm-5.3-flash', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'kimi-k3'}:
        return False
    return True


def fit_and_export_openpool_svc(clean_pool_df):
    """Fit the 4-view StyleGrams LinearSVC on `train.csv` + the full cleaned 255k Open Pool
    and export `openpool255k_svc/` so `submission_pipeline.py` loads it in 5s at inference."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    out_dir = OUT_ROOT / 'openpool255k_svc'
    out_dir.mkdir(parents=True, exist_ok=True)
    small_words = set(
        'a an the and or but if while although because as so than that which who whom whose this these those it its '
        'they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with '
        'without for of by over under between through into about is are was were be been being have has had do does did '
        'can could will would shall should may might must not no nor all any some each every both either neither other '
        'another such only also just very too more most less least here there when where why how what whether then now '
        'still yet even much many few little'.split()
    )
    views = [('char', 3, 5, 250000, 1.0), ('word', 1, 3, 180000, 0.7), ('shape', 2, 6, 60000, 0.5), ('small', 1, 3, 50000, 0.5)]
    shape_fn = lambda t: re.sub(r'[^\W\d_]+', lambda m: 'X' if m[0].isupper() else 'x', t)
    small_fn = lambda t: ' '.join(w.lower() if w.lower() in small_words or not w.isalnum() else 'CONTENT' for w in re.findall(r'\w+|[^\w\s]', t))

    fit_texts = TR + clean_pool_df['text'].astype(str).tolist()
    fit_y = np.r_[y, clean_pool_df['model'].map(LABEL_TO_IDX).to_numpy(dtype=int)]
    sw = np.r_[np.ones(len(TR), dtype=np.float32), clean_pool_df['_srcw'].to_numpy(dtype=np.float32)]
    log(f'[openpool255k_svc] Fitting 4-view StyleGrams LinearSVC on {len(fit_texts)} rows ({len(TR)} official + {len(clean_pool_df)} pool)...')
    mats = []
    for view, lo, hi, maxf, weight in views:
        prep = shape_fn if view == 'shape' else small_fn if view == 'small' else str
        analyzer = 'char' if view == 'shape' else 'word' if view == 'small' else view
        opts = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=maxf, dtype=np.float32)
        if analyzer == 'word':
            opts['token_pattern'] = r'(?u)\b\w+\b|[^\w\s]'
        vec = TfidfVectorizer(**opts).fit([prep(t) for t in fit_texts])
        vocab_ordered = [term for term, _ in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])]
        (out_dir / f'{view}-vocabulary.json').write_text(json.dumps(vocab_ordered, ensure_ascii=False), encoding='utf-8')
        np.save(out_dir / f'{view}-idf.npy', vec.idf_.astype(np.float32), allow_pickle=False)
        mats.append(vec.transform([prep(t) for t in fit_texts]) * weight)
    svc = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight='balanced').fit(
        hstack(mats, format='csr'), fit_y, sample_weight=sw
    )
    np.savez_compressed(
        out_dir / 'readout.npz',
        coef=svc.coef_.astype(np.float32),
        intercept=svc.intercept_.astype(np.float32),
        classes=svc.classes_.astype(np.int64),
    )
    (out_dir / 'metadata.json').write_text(json.dumps({
        'labels': LABELS,
        'views': [list(v) for v in views],
        'official_rows': int(len(TR)),
        'pool_rows': int(len(clean_pool_df)),
        'total_fit_rows': int(len(fit_texts)),
    }, indent=2), encoding='utf-8')
    log(f'[openpool255k_svc] Exported pre-fitted 4-view SVC to {out_dir} ({len(fit_texts)} rows)')
    del mats, svc, fit_texts, fit_y, sw
    gc.collect()


def load_stage1_public_pool():
    # 1. First assemble the multi-file in-style prompt bank (where Claude, GPT, Gemini, etc.
    #    live in separate CSVs but share the exact same `prompt_id`!).
    bank_sources = [
        ('**/ntl_extra_passages_claude.csv', 'model', None),
        ('**/gen_passages.csv', 'model', None),
        ('**/ntl_generations.csv', 'label', 'finish_reason'),
        ('**/ntl_proxy_generations.csv', 'label', None),
        ('**/ntl_generated*.csv', 'model', 'finish'),
        ('**/passages_clean.csv', 'model', None),
        ('**/ntl_gpt_passages.csv', 'model', 'finish'),
    ]
    bank_parts = []
    seen_files = set()
    for pattern, label_col, finish_col in bank_sources:
        for f in sorted(glob.glob('/kaggle/input/' + pattern, recursive=True)):
            seen_files.add(os.path.abspath(f))
            try:
                d = pd.read_csv(f)
                if finish_col and finish_col in d:
                    d = d[d[finish_col].eq('stop')]
                if f.endswith('ntl_gpt_passages.csv') and 'source_prompt_id' in d.columns:
                    d['prompt_id'] = d['source_prompt_id']
                d = d.rename(columns={label_col: 'model'})[['prompt_id', 'model', 'text']].copy()
                d['prompt_id'] = ('pv_' if f.endswith('passages_clean.csv') else '') + d['prompt_id'].astype(str)
                bank_parts.append(d)
            except Exception:
                continue

    frames = []
    if bank_parts:
        bank = pd.concat(bank_parts, ignore_index=True)
        bank = bank[bank['model'].isin(LABELS) & bank['text'].notna()].copy()
        bank = bank.drop_duplicates(subset=['prompt_id', 'model'])
        # Keep prompts answered by at least 12 distinct models (exact 709-prompt in-style pool)
        bank = bank[bank.groupby('prompt_id')['model'].transform('nunique') >= 12].reset_index(drop=True)
        frames.append(bank)

    # 2. Also scan any additional attached 18-model CSV/Parquet corpora (including `crtproduction/name-that-llm-open-pool`,
    #    `dhruvtibarewal/nlm-matched-clean`, `davidpiln/ntl-vertex-gemini-gen`, `danielandresmiranda/ntl-openrouter-glm-kimi`)
    has_open_pool = any(p.endswith('ntl_open_pool.parquet') for p in glob.glob('/kaggle/input/**/*.parquet', recursive=True))
    for f in sorted(glob.glob('/kaggle/input/**/*.csv', recursive=True)) + sorted(glob.glob('/kaggle/input/**/*.parquet', recursive=True)):
        if os.path.abspath(f) in seen_files or any(k in f for k in ('/train.csv', '/test.csv', 'sample_submission', 'sources.csv', 'per_model.csv', 'filter_log.csv', 'excluded_sources.csv', 'append_log.csv', 'prompts.csv')):
            continue
        # When `ntl_open_pool.parquet` (which already merges all 59 open datasets) is attached, only read `ntl_open_pool.parquet`,
        # `nlm_matched_clean.parquet`, `ntl_openrouter_glm_kimi.csv`, and `passages.csv` (Vertex Gemini) to avoid redundant I/O.
        if has_open_pool and not any(k in f for k in ('ntl_open_pool.parquet', 'nlm_matched_clean.parquet', 'ntl_openrouter_glm_kimi.csv', 'ntl-vertex-gemini-gen')):
            continue
        try:
            d = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f)
            # Filter quality flags in `crtproduction/name-that-llm-open-pool` (`flag_gemini37_routing_risk`, `flag_near_train_prompt`, `flag_train_prompt_regen`)
            flag_cols = [c for c in d.columns if c.startswith('flag_') or c == 'flagged_gemini37']
            if flag_cols:
                n_before = len(d)
                d = d[~d[flag_cols].astype(bool).any(axis=1)]
                log(f'  [{os.path.basename(f)}] dropped {n_before - len(d)} flagged rows ({flag_cols})')
            if 'subset' in d.columns:
                d = d[d['subset'] != 'train_regen']
            label_col = 'model' if 'model' in d.columns else ('label' if 'label' in d.columns else None)
            if label_col and 'text' in d.columns:
                sub = d[d[label_col].isin(LABELS) & d['text'].notna()].copy()
                sub = sub.rename(columns={label_col: 'model'})
                if len(sub) >= 100:
                    pcol = next((c for c in ('prompt_group', 'prompt_id', 'source_prompt_id') if c in sub.columns), None)
                    sub['prompt_id'] = (os.path.basename(f) + '_' + sub[pcol].astype(str)) if pcol else [f'{os.path.basename(f)}_{i // 6}' for i in range(len(sub))]
                    sub['_srcw'] = 0.50 if ('matched_clean' in f or 'openrouter_glm_kimi' in f or 'vertex' in f) else 0.35
                    frames.append(sub[['prompt_id', 'model', 'text', '_srcw']])
            elif sum(c in d.columns for c in LABELS) >= 15:
                mcols = [c for c in LABELS if c in d.columns]
                rows = []
                for r_i, row in d.dropna(subset=mcols).head(2500).iterrows():
                    for mc in mcols:
                        rows.append(('wide_' + str(r_i), mc, str(row[mc]), 0.50))
                if rows:
                    frames.append(pd.DataFrame(rows, columns=['prompt_id', 'model', 'text', '_srcw']))
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=['prompt_id', 'model', 'text'])

    for df_part in frames:
        if '_srcw' not in df_part.columns:
            df_part['_srcw'] = 0.50
    pool = pd.concat(frames, ignore_index=True)
    pool = pool[pool['model'].isin(LABELS) & pool['text'].notna()].copy()
    pool['text'] = pool['text'].astype(str).map(lambda t: re.sub(r'\s+', ' ', re.sub(r'^\*\*(.*)\*\*$', r'\1', t.strip())).strip())
    wc = pool['text'].str.split().str.len()
    pool = pool[wc.between(25, 320)].drop_duplicates(subset=['model', 'text'])
    # Remove any passage identical to host train.csv
    train_set = set(TR)
    pool = pool[~pool['text'].isin(train_set)]
    # Apply 5-rule host orthographic filter
    keep_mask = [passes_ortho_filter(t, m) for t, m in zip(pool['text'], pool['model'])]
    pool = pool[keep_mask].reset_index(drop=True)

    # Fit & export `openpool255k_svc/` on the ENTIRE cleaned pool before sub-sampling for GPU Stage-1 LoRA training
    if not SMOKE and len(pool) >= 10000:
        try:
            fit_and_export_openpool_svc(pool)
        except Exception as _svc_err:
            log(f'[openpool255k_svc warning] {_svc_err}')

    # Keep prompts with at least 3 models so same-prompt triplets are pure
    pool_triplets = pool[pool.groupby('prompt_id')['model'].transform('nunique') >= 3].reset_index(drop=True)
    if len(pool_triplets) >= 15000:
        pool = pool_triplets
    # Cap at 3,000 per class (~54k passages) so parallel 2x T4 Stage 1 finishes in ~2.2 hours
    rng = np.random.RandomState(SEED)
    parts = [g if len(g) <= 3000 else g.iloc[rng.permutation(len(g))[:3000]] for _, g in pool.groupby('model')]
    pool = pd.concat(parts, ignore_index=True)
    log(f'Stage 1 Public Pool ready: {len(pool)} passages across {pool["prompt_id"].nunique()} prompts and {pool["model"].nunique()} classes')
    return pool


POOL_DF = load_stage1_public_pool() if not SMOKE else pd.DataFrame(columns=['prompt_id', 'model', 'text'])
POOL_TEXTS = POOL_DF['text'].tolist()
POOL_Y = POOL_DF['model'].map(LABEL_TO_IDX).to_numpy(dtype=np.int64) if len(POOL_DF) else np.array([], dtype=np.int64)
POOL_GROUPS = POOL_DF['prompt_id'].astype(str).to_numpy() if len(POOL_DF) else np.array([], dtype=str)

EXTRA_CLAUDE_TEXTS, EXTRA_CLAUDE_Y = [], []
_x_claude = sorted(glob.glob('/kaggle/input/**/ntl_extra_passages_claude.csv', recursive=True))
if _x_claude and not SMOKE:
    _ce = pd.read_csv(_x_claude[0])
    _ce = _ce[_ce['model'].isin([LABELS[i] for i in FAMILIES['claude']]) & _ce['text'].notna()]
    _ym = {LABELS[c]: j for j, c in enumerate(FAMILIES['claude'])}
    EXTRA_CLAUDE_TEXTS = _ce['text'].astype(str).tolist()
    EXTRA_CLAUDE_Y = [_ym[m] for m in _ce['model']]


def find_backbone_dir(match):
    matches = []
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'path' in match:
            if f'/{match["path"]}/' in cfg or cfg.endswith(f'/{match["path"]}/config.json'):
                if glob.glob(os.path.dirname(cfg) + '/*.safetensors'):
                    matches.append(os.path.dirname(cfg))
            continue
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if all(c.get(k) == v for k, v in match.items()) and glob.glob(os.path.dirname(cfg) + '/*.safetensors'):
            matches.append(os.path.dirname(cfg))
    if not matches:
        return None
    if match.get('model_type') == 'qwen3':
        base_matches = [m for m in matches if '-base' in m.lower()]
        if base_matches:
            return base_matches[0]
    return matches[0]


def group_center(X, grp):
    X = np.asarray(X, dtype=np.float32).copy()
    for g in np.unique(grp):
        i = grp == g
        X[i] -= X[i].mean(0)
    return X


def random_chunks(grp, size, rng):
    chunk = np.empty(len(grp), dtype=object)
    for g in np.unique(grp):
        members = rng.permutation(np.where(grp == g)[0])
        for c, start in enumerate(range(0, len(members), size)):
            chunk[members[start:start + size]] = f'{g}_{c}'
    return chunk


def make_same_prompt_triplets(row_indices, pid_array, accum, rng):
    """Groups passages by prompt_id into microbatches of 3 answers to the SAME prompt
    (the exact triplet batching mechanism from lightningv08 / lucasboesen / nishantdahal)."""
    out, loose = [], []
    for p in np.unique(pid_array[row_indices]):
        m = rng.permutation(row_indices[pid_array[row_indices] == p])
        if len(m) < 3:
            loose.extend(int(v) for v in m)
            continue
        for s in range(0, len(m), 3):
            b = list(m[s:s + 3])
            while len(b) < 3:
                b.append(int(rng.choice([x for x in m if x not in b])))
            out.append(b)
    loose = list(rng.permutation(loose))
    out += [loose[s:s + 3] for s in range(0, len(loose) - 2, 3)]
    out = [out[i] for i in rng.permutation(len(out))]
    while len(out) % accum != 0:
        out.append(out[rng.randint(len(out))])
    return out


def fit_all_readouts(Z, y_arr, grp_arr, pool_layers, plain_head, center_head, Z_extra_claude=None, y_extra_claude=None, C_base=0.0025):
    """Combines the end-to-end trained neural linear heads (plain & triplet-centered) with
    post-hoc L2-regularized logistic readouts and multi-chunk centered readouts."""
    # Blend 50% neural head weights + 50% post-hoc StandardScaler LogisticRegression on host train Z
    sc_p = StandardScaler().fit(Z)
    clf_p = LogisticRegression(C=C_base, max_iter=5000).fit(sc_p.transform(Z), y_arr)
    lr_p_coef = (clf_p.coef_ / sc_p.scale_[None, :]).astype(np.float32)
    lr_p_int = (clf_p.intercept_ - (clf_p.coef_ @ (sc_p.mean_ / sc_p.scale_))).astype(np.float32)

    nn_p_coef = plain_head.weight.detach().cpu().numpy().astype(np.float32)
    nn_p_int = plain_head.bias.detach().cpu().numpy().astype(np.float32)
    nn_c_coef = center_head.weight.detach().cpu().numpy().astype(np.float32)
    nn_c_int = center_head.bias.detach().cpu().numpy().astype(np.float32)

    # Multi-chunk centered readout (chunks of 2, 3, 4, 6)
    rng = np.random.default_rng(SEED)
    chunkings = [random_chunks(grp_arr, s, rng) for s in (2, 3, 4, 6)]
    Z_chk = np.concatenate([group_center(Z, ch) for ch in chunkings], axis=0)
    y_chk = np.tile(y_arr, len(chunkings))
    sc_k = StandardScaler().fit(Z_chk)
    clf_k = LogisticRegression(C=C_base, max_iter=5000).fit(sc_k.transform(Z_chk), y_chk)
    chunk_coef = (clf_k.coef_ / sc_k.scale_[None, :]).astype(np.float32)
    chunk_intercept = (clf_k.intercept_ - (clf_k.coef_ @ (sc_k.mean_ / sc_k.scale_))).astype(np.float32)

    readouts = dict(
        classes=np.array(LABELS),
        pool_layers=np.array(pool_layers, dtype=np.int64),
        plain_coef=nn_p_coef,
        plain_intercept=nn_p_int,
        center_coef=nn_c_coef,
        center_intercept=nn_c_int,
        lr_plain_coef=lr_p_coef,
        lr_plain_intercept=lr_p_int,
        chunk_coef=chunk_coef,
        chunk_intercept=chunk_intercept,
    )

    for fam, f_idx in FAMILIES.items():
        mask = np.isin(y_arr, f_idx)
        Z_fam = Z[mask]
        y_fam = np.array([f_idx.index(val) for val in y_arr[mask]], dtype=np.int64)
        if fam == 'claude' and Z_extra_claude is not None and len(Z_extra_claude) > 0:
            Z_fam = np.concatenate([Z_fam, Z_extra_claude], axis=0)
            y_fam = np.concatenate([y_fam, np.asarray(y_extra_claude, dtype=np.int64)], axis=0)
        sc_f = StandardScaler().fit(Z_fam)
        clf_f = LogisticRegression(C=C_base * 2.0, max_iter=5000).fit(sc_f.transform(Z_fam), y_fam)
        if len(f_idx) == 2:
            c1 = (clf_f.coef_ / sc_f.scale_[None, :]).astype(np.float32)
            i1 = (clf_f.intercept_ - (clf_f.coef_ @ (sc_f.mean_ / sc_f.scale_))).astype(np.float32)
            f_coef = np.vstack([-c1 * 0.5, c1 * 0.5]).astype(np.float32)
            f_int = np.array([-i1[0] * 0.5, i1[0] * 0.5], dtype=np.float32)
        else:
            f_coef = (clf_f.coef_ / sc_f.scale_[None, :]).astype(np.float32)
            f_int = (clf_f.intercept_ - (clf_f.coef_ @ (sc_f.mean_ / sc_f.scale_))).astype(np.float32)
        readouts[f'{fam}_coef'] = f_coef
        readouts[f'{fam}_intercept'] = f_int

    return readouts


# ------------------------------------------------------------------------------
# 2. Two-Stage Triplet LoRA Training Engine
# ------------------------------------------------------------------------------
LORA_CFG = dict(
    r=16, alpha=32, dropout=0.05, wd=0.01,
    stage1_epochs=1, stage1_lr_lora=1e-4, stage1_lr_head=1e-3,
    stage2_epochs=1 if SMOKE else 2, stage2_lr_lora=5e-5, stage2_lr_head=5e-4,
    warmup=0.10, accum=6, max_len=448, head_dropout=0.10,
)

LORA_TARGETS = [
    dict(
        key='gemma4_lora',
        out_dir='gemma4_lora_final',
        match=dict(path='gemma-4-12b'),
        depth=24,
        pool_layers=[2, 4, 8, 12, 14, 16, 20, 24],
        seed=42,
    ),
    dict(
        key='lora8b_2stage',
        out_dir='lora8b_2stage',
        match=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36),
        depth=24,
        pool_layers=[2, 4, 6, 8, 12, 16, 20, 24],
        seed=17,
    ),
]


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * (self.alpha / self.r)
        return out + delta.to(out.dtype)


def train_and_export_two_stage_lora(spec, device, load_lock):
    key = spec['key']
    seed = spec['seed']
    pool_layers = spec['pool_layers']
    depth = 6 if SMOKE else spec['depth']
    if SMOKE:
        pool_layers = [min(L, depth) for L in pool_layers]

    model_dir = find_backbone_dir(spec['match'])
    if model_dir is None:
        log(f'[{key}] Backbone {spec["match"]} not attached under /kaggle/input; skipping.')
        return None

    log(f'[{key}] Starting Two-Stage Triplet LoRA on {device} from {model_dir}')
    torch.cuda.set_device(device)
    torch.cuda.manual_seed(seed)

    with load_lock:
        tok = AutoTokenizer.from_pretrained(model_dir)
        pad_orig = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok('a')['input_ids'][:1] == [tok.bos_token_id] else []

        def encode(ts):
            ids = tok(list(ts), add_special_tokens=False, truncation=True, max_length=LORA_CFG['max_len'] - 1 - len(bos))['input_ids']
            return [bos + x + [tok.eos_token_id] for x in ids]

        ids_tr = encode(TR)
        ids_pool = encode(POOL_TEXTS) if POOL_TEXTS else []
        ids_ex_claude = encode(EXTRA_CLAUDE_TEXTS) if EXTRA_CLAUDE_TEXTS else []

        cfg = AutoConfig.from_pretrained(model_dir)
        tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
        tcfg.num_hidden_layers = depth
        if getattr(tcfg, 'layer_types', None) is not None:
            tcfg.layer_types = tcfg.layer_types[:depth]
        full = AutoModel.from_pretrained(model_dir, config=cfg, dtype=torch.float16, device_map={'': device})
        backbone = full.language_model if hasattr(full, 'language_model') else full
        del full
        gc.collect()
        for p in backbone.parameters():
            p.requires_grad_(False)

        all_id_lists = ids_tr + ids_pool + ids_ex_claude
        used = np.unique(np.concatenate([np.concatenate(all_id_lists), [pad_orig]]))
        vocab = backbone.get_input_embeddings().num_embeddings
        remap = np.full(max(vocab, int(used.max()) + 1), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        keep = torch.as_tensor(used, device=device)
        for m in backbone.modules():
            if isinstance(m, nn.Embedding) and m.num_embeddings == vocab:
                m.weight = nn.Parameter(m.weight.data[keep].clone(), requires_grad=False)
                m.num_embeddings, m.padding_idx = len(used), None
        ids_tr_remapped = [remap[x].tolist() for x in ids_tr]
        ids_pool_remapped = [remap[x].tolist() for x in ids_pool] if ids_pool else []
        ids_ex_remapped = [remap[x].tolist() for x in ids_ex_claude] if ids_ex_claude else []
        pad = int(remap[pad_orig])
        torch.cuda.empty_cache()

        lora_modules = {}
        target_names = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
        for li, layer in enumerate(backbone.layers):
            for name, mod in list(layer.named_modules()):
                if isinstance(mod, nn.Linear) and (name.rsplit('.', 1)[-1] in target_names or not target_names):
                    parent = layer.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else layer
                    lmod = LoRALinear(mod, r=LORA_CFG['r'], alpha=LORA_CFG['alpha'], dropout=LORA_CFG['dropout'])
                    setattr(parent, name.rsplit('.', 1)[-1], lmod)
                    lora_modules[f'layers.{li}.{name}'] = lmod

        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        torch.default_generator.manual_seed(seed)
        H = tcfg.hidden_size
        norms = nn.ModuleList([nn.LayerNorm(H) for _ in pool_layers]).to(device).float()
        plain = nn.Linear(H * len(pool_layers), K).to(device).float()
        centered = nn.Linear(H * len(pool_layers), K).to(device).float()
        drop = nn.Dropout(LORA_CFG['head_dropout'])
        log(f'[{key}] Ready on {device}: vocab {vocab}->{len(used)}, VRAM={torch.cuda.memory_allocated(device)/2**30:.1f}GiB')

    lora_params = [p for n, p in backbone.named_parameters() if 'lora_' in n]
    head_params = list(norms.parameters()) + list(plain.parameters()) + list(centered.parameters())

    def collate(id_list, rows):
        L = max(len(id_list[i]) for i in rows)
        x = torch.full((len(rows), L), pad, dtype=torch.long)
        m = torch.zeros((len(rows), L), dtype=torch.long)
        for r_i, idx_i in enumerate(rows):
            seq = id_list[idx_i]
            x[r_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            m[r_i, :len(seq)] = 1
        return x.to(device), m.to(device)

    def pool_features(x, m):
        with torch.autocast('cuda', dtype=torch.float16):
            hs = backbone(input_ids=x, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
        mm = m.unsqueeze(-1).float()
        mm[:, 0] = 0
        with torch.autocast('cuda', enabled=False):
            return torch.cat([nrm((hs[L].float() * mm).sum(1) / mm.sum(1).clamp(min=1))
                              for nrm, L in zip(norms, pool_layers)], -1)

    def run_stage(stage_name, id_list, y_arr, pid_arr, epochs, lr_lora, lr_head, class_weighted=False):
        if not len(id_list) or epochs <= 0:
            return
        rng = np.random.RandomState(seed + (100 if stage_name == 'Stage1' else 200))
        plan = [make_same_prompt_triplets(np.arange(len(id_list)), pid_arr, LORA_CFG['accum'], rng) for _ in range(epochs)]
        total_steps = sum(len(ep_b) for ep_b in plan) // LORA_CFG['accum']
        warm = max(1, int(LORA_CFG['warmup'] * total_steps))
        opt = torch.optim.AdamW(
            [{'params': lora_params, 'lr': lr_lora}, {'params': head_params, 'lr': lr_head}],
            weight_decay=LORA_CFG['wd'],
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
        )
        scaler = torch.amp.GradScaler('cuda', init_scale=256.0)
        weight_tensor = None
        if class_weighted:
            counts = np.bincount(y_arr, minlength=K).astype(np.float32)
            w_cls = counts.sum() / (K * np.maximum(counts, 1.0))
            weight_tensor = torch.as_tensor(w_cls, dtype=torch.float32, device=device)

        backbone.train(), norms.train(), plain.train(), centered.train()
        step, skipped = 0, 0
        for ep, batches in enumerate(plan):
            losses = []
            for i, b in enumerate(batches):
                x, m = collate(id_list, b)
                z = pool_features(x, m)
                yy = torch.as_tensor(y_arr[b], device=device)
                # Exact Same-Prompt Triplet Loss: Plain CE + Triplet-Centered CE!
                loss_p = F.cross_entropy(plain(drop(z)), yy, weight=weight_tensor)
                loss_c = F.cross_entropy(centered(drop(z - z.mean(0, keepdim=True))), yy, weight=weight_tensor)
                loss = loss_p + loss_c
                scaler.scale(loss / LORA_CFG['accum']).backward()
                losses.append(float(loss.detach()))
                if (i + 1) % LORA_CFG['accum'] == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                    before = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() < before:
                        skipped += 1
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
            log(f'[{key} | {stage_name}] Epoch {ep + 1}/{epochs} steps={step}/{total_steps} '
                f'loss={np.mean(losses):.4f} skipped={skipped}')

    # Stage 1: Train on Public Pool (1 epoch, lr 1e-4 / 1e-3, class-weighted CE)
    if len(ids_pool_remapped) >= 180:
        run_stage(
            'Stage1_Pool', ids_pool_remapped, POOL_Y, POOL_GROUPS,
            epochs=LORA_CFG['stage1_epochs'],
            lr_lora=LORA_CFG['stage1_lr_lora'],
            lr_head=LORA_CFG['stage1_lr_head'],
            class_weighted=True,
        )
    else:
        log(f'[{key}] No large public pool attached; running 3 epochs of Same-Prompt Triplet training on host train.csv')

    # Stage 2: Fine-Tune Exclusively on Host 2,699 Passages (2 epochs, lr 5e-5 / 5e-4, same-prompt triplets)
    s2_epochs = LORA_CFG['stage2_epochs'] if len(ids_pool_remapped) >= 180 else (1 if SMOKE else 3)
    s2_lr_l = LORA_CFG['stage2_lr_lora'] if len(ids_pool_remapped) >= 180 else 1e-4
    s2_lr_h = LORA_CFG['stage2_lr_head'] if len(ids_pool_remapped) >= 180 else 1e-3
    run_stage(
        'Stage2_Host', ids_tr_remapped, y, groups,
        epochs=s2_epochs,
        lr_lora=s2_lr_l,
        lr_head=s2_lr_h,
        class_weighted=False,
    )

    # Extract pooled features Z for all host train rows
    backbone.eval(), norms.eval(), plain.eval(), centered.eval()

    @torch.inference_mode()
    def extract_Z(id_list):
        if not id_list:
            return None
        Z_out = np.zeros((len(id_list), H * len(pool_layers)), dtype=np.float32)
        ord_idx = np.argsort([-len(x) for x in id_list], kind='stable')
        for b0 in range(0, len(ord_idx), 12):
            r_idx = ord_idx[b0:b0 + 12]
            x, m = collate(id_list, r_idx)
            Z_out[r_idx] = pool_features(x, m).float().cpu().numpy()
        return np.nan_to_num(Z_out)

    Z_tr = extract_Z(ids_tr_remapped)
    Z_ex_c = extract_Z(ids_ex_remapped) if ids_ex_remapped else None

    readouts = fit_all_readouts(Z_tr, y, groups, pool_layers, plain, centered, Z_ex_c, EXTRA_CLAUDE_Y)

    ck_dir = OUT_ROOT / spec['out_dir']
    ck_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ck_dir / 'readouts.npz', **readouts)
    np.savez_compressed(ck_dir / 'anchor_features.npz', features=Z_tr[:3].astype(np.float32))

    norm_tensors = {f'norms.{k}': v.detach().cpu().float().contiguous() for k, v in norms.state_dict().items()}
    norm_tensors['plain.weight'] = plain.weight.detach().cpu().float().contiguous()
    norm_tensors['plain.bias'] = plain.bias.detach().cpu().float().contiguous()
    norm_tensors['centered.weight'] = centered.weight.detach().cpu().float().contiguous()
    norm_tensors['centered.bias'] = centered.bias.detach().cpu().float().contiguous()
    save_file(norm_tensors, str(ck_dir / 'heads.safetensors'))

    lora_tensors = {}
    for mod_name, lmod in lora_modules.items():
        lora_tensors[f'{mod_name}.lora_A'] = lmod.lora_A.detach().cpu().half().contiguous()
        lora_tensors[f'{mod_name}.lora_B'] = lmod.lora_B.detach().cpu().half().contiguous()
    save_file(lora_tensors, str(ck_dir / 'lora_weights.safetensors'))

    meta = dict(
        key=key,
        match=spec['match'],
        depth=depth,
        pool_layers=pool_layers,
        hidden_size=H,
        r=LORA_CFG['r'],
        alpha=LORA_CFG['alpha'],
        max_len=LORA_CFG['max_len'],
        bos=bos,
        recipe='two_stage_same_prompt_triplet',
        stage1_rows=int(len(ids_pool_remapped)),
        stage2_rows=int(len(ids_tr_remapped)),
        status='COMPLETE',
    )
    (ck_dir / 'COMPLETE.json').write_text(json.dumps(meta, indent=2))
    log(f'[{key}] Saved Two-Stage Triplet LoRA checkpoint bundle to {ck_dir}')

    del backbone, norms, plain, centered, Z_tr
    gc.collect()
    torch.cuda.empty_cache()
    return ck_dir


if torch.cuda.is_available():
    load_lock = threading.Lock()
    n_gpus = torch.cuda.device_count()
    avail_targets = [t for t in LORA_TARGETS if find_backbone_dir(t['match']) is not None]
    if n_gpus >= 2 and len(avail_targets) >= 2:
        log(f'Launching parallel Two-Stage Triplet LoRA training across 2x T4 GPUs for {[t["key"] for t in avail_targets[:2]]}...')
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(train_and_export_two_stage_lora, avail_targets[0], 'cuda:0', load_lock),
                ex.submit(train_and_export_two_stage_lora, avail_targets[1], 'cuda:1', load_lock),
            ]
            for f in futs:
                f.result()
    else:
        for t_spec in avail_targets[:2]:
            train_and_export_two_stage_lora(t_spec, 'cuda:0', load_lock)

log(f'ALL PHASE 2 v2 TWO-STAGE TRIPLET LORA TRAINING COMPLETE in {time.time() - T0:.1f}s!')
