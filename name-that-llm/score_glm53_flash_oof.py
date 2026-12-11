# ==============================================================================
# Name That LLM — Native GLM-5.3-Flash Exact Token-Likelihood Scorer & Calibrator
# ==============================================================================
# Paste this `.py` file directly into a Kaggle GPU T4 x2 notebook cell!
# Verified Hardware & Timing Geometry (from `prvsiyan/what-the-middle-layers-remember`):
#   - `llama-glm-score` natively shards `GLM-5.3-Flash-UD-IQ2_XXS` across BOTH T4 GPUs
#     inside a SINGLE process (`CUDA0 ~9.6 GiB`, `CUDA1 ~9.9 GiB` at `-c 224 -ub 8192 -ns 56`).
#   - On the first 96 reply tokens (~72 words), zero-shot `GLM-5.3-Flash` achieves:
#       * `0.9192 ROC-AUC` separating `glm-5.3-flash` vs `glm-5.3`
#       * `0.8388 ROC-AUC` separating `glm-5.3-flash` vs all 17 other models (higher than full text!)
#   - At `max_words = 72` (`-c 224 -ub 8192 -ns 56`), ~56 passages fit in a SINGLE PCIe
#     expert-upload pack! Processing `train.csv` (2,699 rows) in 3 RAM-safe chunks of ~900 rows
#     keeps `hc_f16` residual state at ~3.8 GB (<31 GB host RAM, zero page-cache eviction for
#     the 13.7 GB 6-layer MoE groups!), finishing all 2,699 rows in **~2.0–2.4 hours**!
#
# Required Inputs on Kaggle (GPU T4 × 2, Internet OFF):
#   1. Competition:     `name-that-llm`
#   2. Notebook Output: `prvsiyan/what-the-middle-layers-remember`
#                       (attach via "+ Add Input" -> "Notebook Outputs" -> search
#                        `what-the-middle-layers-remember`; provides `bin/llama-glm-score`)
#   3. Dataset:         `prvsiyan/the-lighter-weight-of-a-larger-voice` (101.8 GB GGUF)
#   4. Dataset:         `lightningv08/ntl-olmo2-native24-final-inference-assets`
#                       (for exact 5-fold `split.json` + `oof_reference.npz` gain check)
#
# Output (`/kaggle/working/ntl-glm53-flash-calibrator/`):
#   - `train2699_glm53_features.parquet`
#   - `glm53_calibrator.json` + `bin/llama-glm-score` + `bin/noprefetch.so`
# ==============================================================================

import glob
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

T0 = time.time()
SMOKE = os.environ.get('NTL_SMOKE') == '1'
MAX_WORDS = int(os.environ.get('NTL_GLM_MAX_WORDS', '72'))
CHUNK_ROWS = int(os.environ.get('NTL_GLM_CHUNK_ROWS', '900'))

CLASSES = [
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra',
    'gpt-6-astra', 'kimi-k3', 'qwen3.8-max',
]
K = len(CLASSES)
C2I = {c: i for i, c in enumerate(CLASSES)}
GLM_CLUSTER_COLS = [C2I['glm-5.3'], C2I['glm-5.3-flash'], C2I['claude-fable-5'], C2I['claude-opus-5']]

SHIM_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/types.h>
static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static void *(*real_mmap64)(void *, size_t, int, int, int, off_t);
static int (*real_posix_madvise)(void *, size_t, int);
static int (*real_madvise)(void *, size_t, int);
__attribute__((constructor)) static void shim_init(void) {
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    real_posix_madvise = dlsym(RTLD_NEXT, "posix_madvise");
    real_madvise = dlsym(RTLD_NEXT, "madvise");
}
void *mmap(void *a, size_t l, int p, int f, int fd, off_t o) {
    if (!real_mmap) real_mmap = dlsym(RTLD_NEXT, "mmap");
    return real_mmap(a, l, p, fd >= 0 ? (f & ~MAP_POPULATE) : f, fd, o);
}
void *mmap64(void *a, size_t l, int p, int f, int fd, off_t o) {
    if (!real_mmap64) real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    return real_mmap64(a, l, p, fd >= 0 ? (f & ~MAP_POPULATE) : f, fd, o);
}
int posix_madvise(void *a, size_t l, int adv) {
    if (adv == POSIX_MADV_WILLNEED) return 0;
    if (!real_posix_madvise) real_posix_madvise = dlsym(RTLD_NEXT, "posix_madvise");
    return real_posix_madvise(a, l, adv);
}
int madvise(void *a, size_t l, int adv) {
    if (adv == MADV_WILLNEED) return 0;
    if (!real_madvise) real_madvise = dlsym(RTLD_NEXT, "madvise");
    return real_madvise(a, l, adv);
}
"""

FEATURE_NAMES = [
    'mean_lp', 'std_lp', 'p10_lp', 'p25_lp', 'p50_lp', 'p75_lp', 'p90_lp',
    'first32_lp', 'last32_lp', 'slope_lp',
    'mean_ent', 'std_ent', 'mean_var', 'top1_rate', 'lp_over_ent', 'log_nr',
]


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def find_first(pattern):
    for root in ('/kaggle/input', '.'):
        hits = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
        if hits:
            return pathlib.Path(hits[0])
    return None


def locate_glm_binary(work_bin_dir):
    work_bin_dir.mkdir(parents=True, exist_ok=True)
    for cand in sorted(glob.glob('/kaggle/input/**/llama-glm-score', recursive=True)):
        man = os.path.join(os.path.dirname(cand), 'MANIFEST.txt')
        if os.path.exists(man):
            want = [l.split()[0] for l in open(man) if l.strip().endswith('  llama-glm-score')]
            h = hashlib.sha256(open(cand, 'rb').read()).hexdigest()
            if want and want[0] == h:
                for fn in os.listdir(os.path.dirname(cand)):
                    src_f = os.path.join(os.path.dirname(cand), fn)
                    if os.path.isfile(src_f):
                        shutil.copy(src_f, work_bin_dir / fn)
                bin_dst = work_bin_dir / 'llama-glm-score'
                os.chmod(bin_dst, 0o755)
                return bin_dst
    raise FileNotFoundError(
        'Could not locate `llama-glm-score`. Attach Notebook Output `prvsiyan/what-the-middle-layers-remember`!'
    )


def ensure_noprefetch_shim(work_bin_dir):
    so_path = work_bin_dir / 'noprefetch.so'
    if so_path.is_file():
        return so_path
    c_path = work_bin_dir / 'noprefetch.c'
    c_path.write_text(SHIM_C, encoding='utf-8')
    r = subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-o', str(so_path), str(c_path), '-ldl'], capture_output=True, text=True)
    assert r.returncode == 0, f'Failed to compile noprefetch.so: {r.stderr}'
    return so_path


def truncate_words(text, max_words=72):
    s = str(text)
    words = s.split()
    if len(words) <= max_words:
        return s, len(words)
    pos = 0
    for _ in range(max_words):
        while pos < len(s) and s[pos].isspace():
            pos += 1
        while pos < len(s) and not s[pos].isspace():
            pos += 1
    return s[:pos], len(words)


def make_tsv_rows(df, out_tsv, max_words=72):
    lines = []
    for rid, text in zip(df['id'].astype(str), df['text'].astype(str)):
        snippet, orig_wc = truncate_words(text, max_words=max_words)
        prefix = (
            '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about '
            f'{orig_wc} words, with no title or headings.<|assistant|><think></think>'
        )
        lines.append(f'{rid}\t{prefix.encode("utf-8").hex()}\t{snippet.encode("utf-8").hex()}')
    out_tsv.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def extract_row_features(tsv_files):
    feats = {}
    for fp in tsv_files:
        if not pathlib.Path(fp).is_file():
            continue
        with open(fp, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 9 or not parts[1].isdigit():
                    continue
                rid = parts[0]
                nr = int(parts[2])
                if nr < 1:
                    continue
                lp = np.fromstring(parts[4], sep=',', dtype=np.float64)
                ent = np.fromstring(parts[5], sep=',', dtype=np.float64)
                var = np.fromstring(parts[6], sep=',', dtype=np.float64)
                t1 = np.fromstring(parts[8], sep=',', dtype=np.float64)
                if len(lp) == 0:
                    continue
                k32 = min(32, len(lp))
                first32 = float(lp[:k32].mean())
                last32 = float(lp[-k32:].mean())
                feats[rid] = np.array([
                    float(lp.mean()),
                    float(lp.std()),
                    float(np.percentile(lp, 10)),
                    float(np.percentile(lp, 25)),
                    float(np.percentile(lp, 50)),
                    float(np.percentile(lp, 75)),
                    float(np.percentile(lp, 90)),
                    first32,
                    last32,
                    last32 - first32,
                    float(ent.mean()),
                    float(ent.std()),
                    float(var.mean()),
                    float(t1.mean()),
                    float(lp.mean() / max(ent.mean(), 0.25)),
                    float(np.log1p(nr)),
                ], dtype=np.float64)
    return feats


def run_chunked_dual_t4_glm_scorer(bin_path, shim_path, gguf_shard1, train_df, work_dir, out_dir):
    """Run a SINGLE dual-GPU (`CUDA_VISIBLE_DEVICES=0,1`) `llama-glm-score` process per RAM-safe chunk
    (`-c 224 -ub 8192 -ns 56 --layer-major 6 --hc-f16 --pf-io 4`) with checkpoint resume support."""
    df_run = train_df.iloc[:48].copy() if SMOKE else train_df.copy()
    n_chunks = math.ceil(len(df_run) / CHUNK_ROWS)
    env = {
        **os.environ,
        'CUDA_VISIBLE_DEVICES': '0,1',
        'LD_LIBRARY_PATH': str(bin_path.parent) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
        'LD_PRELOAD': str(shim_path),
    }

    out_tsvs = []
    for ci in range(n_chunks):
        sub_df = df_run.iloc[ci * CHUNK_ROWS:(ci + 1) * CHUNK_ROWS].reset_index(drop=True)
        out_p = out_dir / f'scores_chunk{ci}.tsv'
        out_tsvs.append(out_p)
        if out_p.is_file():
            got = extract_row_features([out_p])
            if len(got) >= int(0.99 * len(sub_df)):
                log(f'[Chunk {ci + 1}/{n_chunks}] Resuming completed {out_p.name} ({len(got)} rows)')
                continue

        in_p = work_dir / f'in_chunk{ci}.tsv'
        log_p = work_dir / f'scores_chunk{ci}.log'
        make_tsv_rows(sub_df, in_p, max_words=MAX_WORDS)
        cmd = [
            str(bin_path), '-m', str(gguf_shard1),
            '-c', '256', '-ub', '8192', '-ns', '56', '-t', '4',
            '--layer-major', '6', '--hc-f16', '--pf-io', '4',
        ]
        log(f'[Chunk {ci + 1}/{n_chunks}] Scoring {len(sub_df)} passages across Dual-T4 (max_words={MAX_WORDS}, ub=8192, ns=56)...')
        with open(in_p, 'r', encoding='utf-8') as fin, open(out_p, 'w', encoding='utf-8') as fout, open(log_p, 'w', encoding='utf-8') as ferr:
            p = subprocess.Popen(cmd, stdin=fin, stdout=fout, stderr=ferr, env=env)
            last_line = ''
            while p.poll() is None:
                time.sleep(30)
                if log_p.is_file():
                    lines = [l for l in log_p.read_text(errors='replace').splitlines() if l.startswith(('GLMSCORE', 'SUMMARY'))]
                    if lines and lines[-1] != last_line:
                        last_line = lines[-1]
                        log(f'  [Chunk {ci + 1}/{n_chunks}] {last_line}')
            rc = p.wait()
        assert rc == 0, f'Chunk {ci} exited with rc={rc}:\n{log_p.read_text(errors="replace")[-2500:]}'
        log(f'[Chunk {ci + 1}/{n_chunks}] Done -> saved {out_p}')

    return out_tsvs


def main():
    train_p = (
        find_first('competitions/name-that-llm/train.csv')
        or find_first('name-that-llm/train.csv')
        or pathlib.Path('name-that-llm/samples/train.csv')
        or pathlib.Path('samples/train.csv')
    )
    assert train_p is not None and train_p.is_file(), 'Could not find train.csv'
    train_df = pd.read_csv(train_p)

    gguf_m1 = find_first('**/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf')
    assert gguf_m1 is not None, 'Attach `prvsiyan/the-lighter-weight-of-a-larger-voice`!'

    out_dir = pathlib.Path('/kaggle/working/ntl-glm53-flash-calibrator') if pathlib.Path('/kaggle/working').is_dir() else pathlib.Path('outputs_glm53_flash')
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = pathlib.Path('/kaggle/temp/glm53-work') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp/glm53-work')
    work_dir.mkdir(parents=True, exist_ok=True)

    bin_path = locate_glm_binary(work_dir / 'bin')
    shim_path = ensure_noprefetch_shim(work_dir / 'bin')
    out_tsvs = run_chunked_dual_t4_glm_scorer(bin_path, shim_path, gguf_m1, train_df, work_dir, out_dir)

    feat_map = extract_row_features(out_tsvs)
    log(f'Extracted exact GLM-5.3-Flash token-likelihood features for {len(feat_map)}/{len(train_df)} rows!')
    if SMOKE:
        return

    X = np.zeros((len(train_df), len(FEATURE_NAMES)), dtype=np.float64)
    valid = np.zeros(len(train_df), dtype=bool)
    for i, rid in enumerate(train_df['id'].astype(str)):
        if rid in feat_map:
            X[i] = feat_map[rid]
            valid[i] = True
    assert valid.mean() > 0.99, f'Too many missing rows: {valid.sum()}/{len(train_df)}'
    if not valid.all():
        X[~valid] = np.median(X[valid], axis=0)

    feat_df = pd.DataFrame(X, columns=FEATURE_NAMES)
    feat_df.insert(0, 'id', train_df['id'].astype(str))
    feat_df['model'] = train_df['model'].astype(str)
    feat_df['prompt_id'] = train_df['prompt_id'].astype(str)
    feat_df.to_parquet(out_dir / 'train2699_glm53_features.parquet', index=False)

    _, p_inv = np.unique(train_df['prompt_id'].astype(str), return_inverse=True)
    p_cnt = np.bincount(p_inv)[:, None]
    p_means = np.zeros((len(p_cnt), X.shape[1]), dtype=np.float64)
    np.add.at(p_means, p_inv, X)
    p_means /= np.maximum(p_cnt, 1)
    X_dual = np.hstack([X, X - p_means[p_inv]])

    ref_manifest = find_first('**/ntl-native-q8-multidepth-fivefold-0679/manifest.json')
    splits = []
    if ref_manifest is not None and all((ref_manifest.parent / f'fold{f}/split.json').is_file() for f in range(5)):
        for f in range(5):
            splits.append(json.loads((ref_manifest.parent / f'fold{f}/split.json').read_text(encoding='utf-8')))
    else:
        from sklearn.model_selection import GroupKFold
        for tr_i, va_i in GroupKFold(n_splits=5).split(train_df, train_df['model'], train_df['prompt_id']):
            splits.append({'training_rows': tr_i.tolist(), 'validation_rows': va_i.tolist()})

    y_all = train_df['model'].map(C2I).to_numpy(dtype=np.int64)
    oof_glm_lp = np.zeros((len(train_df), K), dtype=np.float64)
    oof_glm_plain_lp = np.zeros((len(train_df), K), dtype=np.float64)
    fold_models = []

    for f_idx, sp in enumerate(splits):
        tr_i = np.asarray(sp['training_rows'], dtype=np.int64)
        va_i = np.asarray(sp['validation_rows'], dtype=np.int64)

        sc_p = StandardScaler().fit(X[tr_i])
        clf_p = LogisticRegression(C=0.5, max_iter=1000).fit(sc_p.transform(X[tr_i]), y_all[tr_i])
        oof_glm_plain_lp[va_i] = clf_p.predict_log_proba(sc_p.transform(X[va_i]))

        sc_d = StandardScaler().fit(X_dual[tr_i])
        clf_d = LogisticRegression(C=0.5, max_iter=1000).fit(sc_d.transform(X_dual[tr_i]), y_all[tr_i])
        oof_glm_lp[va_i] = clf_d.predict_log_proba(sc_d.transform(X_dual[va_i]))

        fold_models.append({
            'fold': f_idx,
            'plain_mean': sc_p.mean_.tolist(),
            'plain_scale': sc_p.scale_.tolist(),
            'plain_coef': clf_p.coef_.tolist(),
            'plain_intercept': clf_p.intercept_.tolist(),
            'dual_mean': sc_d.mean_.tolist(),
            'dual_scale': sc_d.scale_.tolist(),
            'dual_coef': clf_d.coef_.tolist(),
            'dual_intercept': clf_d.intercept_.tolist(),
        })

    is_flash = (train_df['model'] == 'glm-5.3-flash').to_numpy()
    auc_all = roc_auc_score(is_flash, X[:, 0])
    glm_pair = train_df['model'].isin(['glm-5.3', 'glm-5.3-flash']).to_numpy()
    auc_pair = roc_auc_score((train_df.loc[glm_pair, 'model'] == 'glm-5.3-flash').to_numpy(), X[glm_pair, 0])
    log(f'=== Exact 2,699-Row Zero-Shot `mean_lp` AUC: Flash-vs-All = {auc_all:.4f} | Flash-vs-GLM-5.3 = {auc_pair:.4f} ===')

    best_w, gate_thr = 0.12, 0.06
    if ref_manifest is not None and (ref_manifest.parent / 'oof_reference.npz').is_file():
        ref_z = np.load(ref_manifest.parent / 'oof_reference.npz')
        ref_lp = log_softmax(ref_z['plain'], axis=1)
        ref_p = softmax(ref_lp, axis=1)
        cand_mask = ref_p[:, GLM_CLUSTER_COLS].sum(axis=1) > gate_thr
        base_bacc = float(np.mean([(ref_lp.argmax(1)[y_all == c] == c).mean() for c in range(K)]))
        log(f'  Baseline Qwen3-Embedding-8B Singleton OOF = {base_bacc:.4f} | Candidate GLM/Claude gate rows = {int(cand_mask.sum())}/{len(train_df)}')
        best_gain = -1.0
        for w in (0.06, 0.10, 0.14, 0.18, 0.22):
            blended = ref_lp.copy()
            blended[cand_mask] = (1.0 - w) * ref_lp[cand_mask] + w * oof_glm_plain_lp[cand_mask]
            b_g = float(np.mean([(blended.argmax(1)[y_all == c] == c).mean() for c in range(K)]))
            log(f'  + Gated GLM-5.3-Flash w={w:.2f} (on {int(cand_mask.sum())} rows): OOF={b_g:.4f} ({b_g - base_bacc:+.4f})')
            if (b_g - base_bacc) > best_gain:
                best_gain = b_g - base_bacc
                best_w = w

    cal_json = {
        'format': 'ntl-glm53-flash-calibrator-v1',
        'classes': CLASSES,
        'feature_names': FEATURE_NAMES,
        'max_words': MAX_WORDS,
        'gate_prob_threshold': gate_thr,
        'auc_flash_vs_all': float(auc_all),
        'auc_flash_vs_glm53': float(auc_pair),
        'recommended_weight': float(best_w),
        'folds': fold_models,
    }
    (out_dir / 'glm53_calibrator.json').write_text(json.dumps(cal_json, indent=2), encoding='utf-8')
    shutil.copytree(work_dir / 'bin', out_dir / 'bin', dirs_exist_ok=True)
    log(f'Saved calibrated 5-fold GLM-5.3-Flash artifact + binary to {out_dir}')


if __name__ == '__main__':
    main()
