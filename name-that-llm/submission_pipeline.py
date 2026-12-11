# ==============================================================================
# Name That LLM — Grandmaster Version 30 ("0.730 PB-115 + 54-Vote + Shilbii All-64L Qwen3.8-27B NF4 Soup + Phase-2 Hook")
# ==============================================================================
# Hardware Target: Kaggle Online GPU T4 x2 | Internet: OFF
# Paste this `.py` file directly into your Kaggle code cell!
#
# Architecture Pillars & Dec 7 Scrape / 2,699-Row Honest OOF Upgrades (Version 30):
#   1. Live GLM Mirror Auto-Resolver (Immune to Nov 30 Emptied `jamesliebel` Mirrors):
#      - Resolves all 6 `GLM-5.3-Flash` + 19 `GLM-5.3` IQ3_XXS GGUF segments by exact byte-size across
#        `jinghengwu/ntl-*`, `tbn12321/*-mirror2`, or any live mirror, plus both `ntl-segrun` CUDA-13 binaries.
#   2. Dec 6 All-64-Layer `Qwen3.8-27B` NF4 LoRA-Soup Reader (`0.711` Held-Out OOF / `0.767` Closed-Model OOF):
#      - Auto-discovers `tbn12321/ntl-pub27` (or `nischaydnk/ntl-27b-nf4-shard1..4`) + Team Shilbii's all-64-layer
#        `SEQ_CLS` adapters (`tarunnn123/ntl-run6a-closest-fold0` + `tarunnn123/ntl-run6a-final` or Phase-2 5-fold),
#        executing an exact rank-32 LoRA-Soup in ONE ~48m pass (`preread` + T4-safe DeltaNet) in an isolated worker,
#        with automatic fallback to `GSQ3` (`share=0.0325`) + plug-and-play Phase-2 custom 5-fold reader hook.
#   3. Full `0.730` `PB-115` Dual-GLM (`40%` Coverage, `0.50->0.60` Ramp, `54-Feat` Conditional Vote, Dynamic `--shrink`):
#      - Upgrades Stage 7i to `lumibee/ntl-prefixb-full-115` (`55% LR + 45% 3-seed LightGBM` on 115 paired token features),
#        `lightningv08` v22 `conditional_glm_vote`, `8.80h` `--priority-order --shrink`, and cold-FUSE-safe commit smoke.
#   4. 2,699-Row OOF-Verified Stage 7j (`0.7250` Honest OOF -> `0.730+` LB):
#      - Combines `All-GLM-Out` protection, `pngy_residual(0.10)`, `Sibling Odds (±2.5, gap<0.8)`, `sel_mask` probability
#        alignment, and joint 3-rule typographic masks (`' — '`, curly quotes `’‘“”`, bare `'—'`).
# ==============================================================================

import ctypes
import fnmatch
import gc
import glob
import hashlib
import itertools
import json
import linecache
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

_IS_AB_GPU_CHILD = os.environ.get('NTL_AB_GPU_CHILD') == '1'
_SELF_CODE_FILE = sys._getframe(0).f_code.co_filename
if os.path.isfile(_SELF_CODE_FILE):
    try:
        _SELF_SOURCE_CODE = pathlib.Path(_SELF_CODE_FILE).read_text(encoding='utf-8')
    except Exception:
        _SELF_SOURCE_CODE = ''
else:
    _SELF_SOURCE_CODE = ''.join(linecache.getlines(_SELF_CODE_FILE))
    if '_V1_SEGRUN_PAYLOAD' not in _SELF_SOURCE_CODE:
        for _cell_cand in reversed(list(globals().get('_ih') or globals().get('In') or [])):
            if isinstance(_cell_cand, str) and '_V1_SEGRUN_PAYLOAD' in _cell_cand:
                _SELF_SOURCE_CODE = _cell_cand
                break

import numpy as np
import pandas as pd
try:
    import torch
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
except ImportError:  # local smoke without torch
    torch = None
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, diags, hstack, vstack
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SMOKE = os.environ.get('NTL_SMOKE') == '1'
T0 = float(os.environ.get('NTL_SUPERVISOR_T0') or time.time())
T0_MONO = float(os.environ.get('NTL_SUPERVISOR_T0_MONO') or time.monotonic())
TIME_BUDGET_S = 31200  # 8h40m wall-clock ceiling (leaves 20m safety buffer inside Kaggle's 9h limit)
NIGHT24_PROB = None    # populated during `lora24_public` if `synthetic4404.joblib` is attached


def stage_checkpoint(src_dir, max_bytes=int(2.5 * 2**30)):
    """Sequentially copy a checkpoint directory (<2.5 GiB) from `/kaggle/input/` (FUSE)
    to `/tmp/ntl_stage/` in 16 MB chunks so `from_pretrained` / `safetensors` never stalls on FUSE `mmap`."""
    if not src_dir:
        return src_dir
    src_str = str(src_dir)
    if not src_str.startswith('/kaggle/input/') or src_str.startswith('/kaggle/input/models/'):
        return src_dir
    try:
        src_p = pathlib.Path(src_str).resolve()
        files = [p for p in src_p.rglob('*') if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total > max_bytes:
            return src_dir
        key = hashlib.sha256(src_str.encode()).hexdigest()[:16]
        dst_p = pathlib.Path('/tmp/ntl_stage') / key
        marker = dst_p / '.staged_ok'
        if marker.exists():
            return str(dst_p)
        dst_p.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dst_p).free < total + (1 << 30):
            return src_dir
        t_s = time.time()
        for f in files:
            rel = f.relative_to(src_p)
            out_f = dst_p / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            with f.open('rb') as rfp, out_f.open('wb') as wfp:
                while True:
                    buf = rfp.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    wfp.write(buf)
        marker.write_text('ok')
        print(f'  [Staged to /tmp] {os.path.basename(src_str)} ({total / 2**20:.1f} MiB in {time.time() - t_s:.1f}s)', flush=True)
        return str(dst_p)
    except Exception as e:
        print(f'  [Stage fallback] {src_str}: {e}', flush=True)
        return src_dir


# ---- Single-pass /kaggle/input file index & legacy LoRA24 recovery archive support
ALL_INPUT_FILES = []
if os.path.exists('/kaggle/input'):
    for _r, _ds, _fs in os.walk('/kaggle/input', followlinks=True):
        for _f in _fs:
            ALL_INPUT_FILES.append(os.path.join(_r, _f))

# If `fleongg/ntl-legacy-qwen24-recovery` is attached and `lora24/final/COMPLETE.json` is not directly mounted,
# reconstruct `/tmp/recovered_legacy/lora24/final` and register its files in `ALL_INPUT_FILES`.
_legacy_manifests = [p for p in ALL_INPUT_FILES if p.endswith('/legacy_recovery_manifest.json')]
if _legacy_manifests and not any(p.endswith('/lora24/final/COMPLETE.json') for p in ALL_INPUT_FILES):
    try:
        _m_path = pathlib.Path(_legacy_manifests[0])
        _m_data = json.loads(_m_path.read_text())
        _leg_root = pathlib.Path('/tmp/recovered_legacy/lora24/final')
        for _rel_name, _rec in _m_data.get('files', {}).items():
            _rel_p = pathlib.Path(_rel_name)
            if not _rel_p.is_absolute() and '..' not in _rel_p.parts:
                _src_f = _m_path.parent / _rec['flat_file']
                _dst_f = _leg_root / _rel_p
                _dst_f.parent.mkdir(parents=True, exist_ok=True)
                if not _dst_f.exists():
                    shutil.copyfile(_src_f, _dst_f)
                ALL_INPUT_FILES.append(str(_dst_f))
        print(f'[Recovery] Reconstructed lora24_public checkpoint in {_leg_root}', flush=True)
    except Exception as _e:
        print(f'[Recovery warning] {_e}', flush=True)

ALL_INPUT_FILES.sort()
_JLB_MIRROR_SLUGS = (
    'jamesliebel/glm53-flash-iq3xxs-segs-mirror',
    'jamesliebel/glm53-iq3xxs-segs-a-mirror',
    'jamesliebel/glm53-iq3xxs-segs-b-mirror',
)


def _kaggle_attached_dataset_slugs():
    slugs = set()
    ds_root = pathlib.Path('/kaggle/input/datasets')
    if ds_root.is_dir():
        for owner in ds_root.iterdir():
            if not owner.is_dir():
                continue
            for slug_dir in owner.iterdir():
                if slug_dir.is_dir():
                    slugs.add(f'{owner.name}/{slug_dir.name}')
    for p in ALL_INPUT_FILES:
        if '/datasets/' in p:
            parts = p.replace('\\', '/').split('/datasets/')[-1].split('/')
            if len(parts) >= 2:
                slugs.add(f'{parts[0]}/{parts[1]}')
    return sorted(slugs)


_jlb_attached = [s for s in _JLB_MIRROR_SLUGS if s in _kaggle_attached_dataset_slugs()]
if _jlb_attached:
    print(
        '[SUBMIT BLOCKER] Non-versioned jamesliebel GLM mirrors are still in Notebook → Input '
        '(Kaggle submit checks this list even when mirrors are empty). Remove ALL of:',
        flush=True,
    )
    for _slug in _JLB_MIRROR_SLUGS:
        mark = 'ATTACHED' if _slug in _jlb_attached else 'listed-but-not-mounted'
        print(f'  /datasets/{_slug}  [{mark}]', flush=True)
    _jrest = [s for s in _kaggle_attached_dataset_slugs() if s.startswith('jamesliebel/')]
    for _slug in _jrest:
        if _slug not in _JLB_MIRROR_SLUGS:
            print(f'  /datasets/{_slug}  [ATTACHED extra jamesliebel]', flush=True)
ALL_CONFIG_JSONS = [p for p in ALL_INPUT_FILES if p.endswith('/config.json')]
_PARSED_CONFIGS = {}


def _glob_to_re(pat):
    parts = pat.split('**/')
    re_parts = []
    for p in parts:
        s = fnmatch.translate(p)
        if s.startswith('(?s:') and s.endswith(r')\Z'):
            s = s[4:-3]
        re_parts.append(s)
    return re.compile(r'(?s)^' + r'(?:.+/)?'.join(re_parts) + r'\Z')


def input_glob(pattern):
    if not ALL_INPUT_FILES:
        full_pat = pattern if pattern.startswith('/kaggle/input') else '/kaggle/input/' + pattern.lstrip('/')
        return sorted(glob.glob(full_pat, recursive=True))
    # Support both `/kaggle/input/...` and `/tmp/recovered_legacy/...`
    clean = pattern
    if clean.startswith('/kaggle/input/'):
        clean = clean[len('/kaggle/input/'):]
    rx_input = _glob_to_re('/kaggle/input/' + clean.lstrip('/'))
    rx_tmp = _glob_to_re('/tmp/**/' + clean.lstrip('/'))
    return [f for f in ALL_INPUT_FILES if rx_input.match(f) or rx_tmp.match(f)]


def check_io_fast(dir_path, tag='', min_mb_s=20.0, probe_mb=24, max_probe_sec=2.0):
    """Probe un-cached sequential read throughput on the largest weight shard in `dir_path`.
    Aborts within `max_probe_sec` (~2s) if a remote GCS FUSE mount is throttled (<20 MB/s)
    so a throttled community dataset never stalls the notebook for hours."""
    if not dir_path or not os.path.exists(str(dir_path)):
        return False
    # Official Kaggle Models under /kaggle/input/models/ are local SSD mounts
    if str(dir_path).startswith('/kaggle/input/models/'):
        return True
    shards = sorted(
        glob.glob(os.path.join(str(dir_path), '*.safetensors'))
        + glob.glob(os.path.join(str(dir_path), '*.bin'))
    )
    if not shards:
        return True
    target_shard = max(shards, key=lambda p: os.path.getsize(p))
    fsize = os.path.getsize(target_shard)
    if fsize < 4 * 1024 * 1024:
        return True
    offset = min(64 * 1024 * 1024, fsize // 2)
    chunk_bytes = 1024 * 1024  # 1 MiB
    read_bytes = 0
    t_start = time.time()
    try:
        with open(target_shard, 'rb') as fp:
            fp.seek(offset)
            for _ in range(probe_mb):
                buf = fp.read(chunk_bytes)
                if not buf:
                    break
                read_bytes += len(buf)
                if (time.time() - t_start) >= max_probe_sec:
                    break
    except Exception as e:
        print(f'  [FUSE I/O Guard] {tag or dir_path}: read error ({e}); skipping', flush=True)
        return False
    elapsed = max(time.time() - t_start, 1e-4)
    mb_s = (read_bytes / (1024 * 1024)) / elapsed
    if mb_s < min_mb_s:
        print(f'  [FUSE I/O Guard] {tag or dir_path}: throttled GCS FUSE mount ({mb_s:.1f} MB/s < {min_mb_s:.0f} MB/s on {os.path.basename(target_shard)}); skipping to prevent multi-hour stall!', flush=True)
        return False
    return True
LABELS = sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3',
])
K = len(LABELS)
LAB2I = {l: i for i, l in enumerate(LABELS)}
FAMILY_IDX = {f: np.array([i for i, l in enumerate(LABELS) if l.startswith(f)]) for f in ('claude', 'gpt', 'gemini', 'glm')}

# ---- test-pool grouping
GROUP_THRESH, GROUP_LAYER, GROUP_MIN, GROUP_MAX = 0.60, 24, 2, 18
STYLE_GROUP_THRESH = 0.90
BRANCH_A_THRESH = 0.85  # content-word TF-IDF cosine threshold for Branch A (0.91-0.94 pair precision on sparse test pools)
GATES_ON = False        # hard StyleGram family gates disabled: Two-Stage LoRAs are more accurate within-family

# ---- L-BFGS OOF blend weights for Complementary Branch B (0.574 stack)
W = {
    'stylegram': 1.516,
    'stylometry_lgb': 0.063,
    'ultrabert': 0.095,
    'q3_8b': 0.0,
    'q25_7b': 0.0,
    'q3_4b': 0.0,
    'glm9b': 0.0,
    'debv3l': 0.05,
    'electl': 0.032,
    'desk': 0.132,
    'lora24_public': 0.177,
    'lora24_seed7': 0.113,
    'lora24_claude': 0.177,
    'lora20_q25_instyle': 0.17,
    'lora24_instyle': 0.17,
    'tokattn_q35': 0.153,
    'tokattn_deb': 0.185,
}
TWIN_W = {
    'q3_8b': 1.5 * 0.219,
    'q25_7b': 1.5 * 0.141,
    'q3_4b': 1.5 * 0.083,
    'glm9b': 1.5 * 0.110,
    'debv3l': 0.25,
}
LORA_TWIN_W = {
    'lora24_public': 0.15,
    'lora24_claude': 0.15,
    'lora24_instyle': 0.15,
    'lora20_q25_instyle': 0.05,
}
GATE_LAM = {'claude_style': 1.5, 'claude_lora': 1.0, 'family': 0.25}
BALANCE_ALPHA = 1.0     # Full 100-iteration Sinkhorn balancing
EXTRA_MIN_LABELS, EXTRA_SHARE = 12, 0.5

# ---- 4 Production-Calibrated Shared-Prompt Gaussian Group Heads for Branch B + Early Qwen3-4B Gaussian
GAUSS_HEADS = {
    'gauss_q3_8b_L22': dict(src='q3_8b', part='L22_mean', d=384, T1=2.351, Tg=2.306, w=TWIN_W['q3_8b']),
    'gauss_glm9b_L8': dict(src='glm9b', part='L8_mean', d=384, T1=2.722, Tg=2.596, w=TWIN_W['glm9b']),
    'gauss_q3_4b_L4': dict(src='q3_4b', part='L4_mean', d=384, T1=2.725, Tg=2.578, w=TWIN_W['q3_4b']),
    'gauss_debv3l_L24': dict(src='debv3l', part='L24_mean', d=384, T1=3.112, Tg=3.069, w=TWIN_W['debv3l']),
}
GAUSS_SETTING = dict(red='wpca', se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=3, inj=True, iters=5, repel=True, sp_scale=1.0)

# ---- member specifications
LM_HEADS = [
    ('glm9b', 'glm4', 4096, [(8, 'mean'), (3, 'mean')], [(GROUP_LAYER, 'mean')], 0.0025),
    ('q3_8b', 'qwen3', 4096, [(7, 'mean'), (22, 'mean')], [], 0.0025),
    ('q25_7b', 'qwen2', 3584, [(6, 'mean'), (20, 'mean')], [], 0.0025),
    ('q3_4b', 'qwen3', 2560, [(4, 'style'), (7, 'style')], [(4, 'mean')], 0.0025),
]
ENC_HEADS = [
    ('debv3l', 'deberta-v3-large', [(24, 'mean'), (6, 'mean')], 0.005),
    ('electl', 'electra-large-discriminator', [(21, 'mean'), (24, 'style')], 0.005),
    ('desk', 'desklib-detector', [(23, 'mean'), (23, 'style')], 0.005),
]
LORA_RUNS = [
    (('qwen3', 4096, 24), [2, 4, 6, 8, 12, 16, 20, 24], [
        ('lora24_public', '**/lora24/final/COMPLETE.json', 'heads.safetensors', 'anchor_features.npz'),
        ('lora24_seed7', '**/name-that-llm-train-lora24-s7/lora_out/job_final/COMPLETE.json', 'norms.safetensors', 'valid_features.npz'),
        ('lora24_instyle', '**/ntl-qwen3-8b-lora-instyle/**/final/COMPLETE.json', 'heads.safetensors', 'anchor_features.npz'),
        ('lora24_claude', '**/ntl-qwen3-8b-lora-claude-head/**/final/COMPLETE.json', 'heads.safetensors', 'anchor_features.npz'),
    ]),
    (('qwen2', 3584, 20), [2, 4, 6, 8, 10, 12, 16, 20], [
        ('lora20_q25_instyle', '**/ntl-train-lora-qwen25-instyle/lora_out/job_final/COMPLETE.json', 'norms.safetensors', 'valid_features.npz'),
    ]),
]
LORA_MAX_LEN, LORA_BS = 447, 8
TOKATTN_HEADS = [('tokattn_q35', 'tokattn_final.pt', 'qwen3_5'), ('tokattn_deb', 'tokattn_debl23_final.pt', 'deberta')]

# ---- data loading
if SMOKE:
    _data_root = os.environ.get('NTL_DATA', 'name-that-llm/samples')
    if not os.path.exists(_data_root + '/train.csv') and os.path.exists('samples/train.csv'):
        _data_root = 'samples'
    _all = pd.read_csv(_data_root + '/train.csv', dtype={'id': str})
    _p = _all['prompt_id'].drop_duplicates().sample(frac=1, random_state=0).tolist()
    train = _all[_all['prompt_id'].isin(_p[:30])].reset_index(drop=True)
    test = _all[_all['prompt_id'].isin(_p[30:42])].sample(frac=1, random_state=1).reset_index(drop=True)
    test = pd.concat([test[test['prompt_id'] == p].head(k) for p, k in zip(_p[30:42], [1, 1, 2, 2, 2, 3, 3, 4, 6, 9, 18, 18])]).reset_index(drop=True)
    if os.environ.get('NTL_TINY') == '1':
        test = test.head(3).reset_index(drop=True)
    SMOKE_Y = test['model'].map(LAB2I).to_numpy(dtype=int)
else:
    DATA_DIR = next(p for p in [
        pathlib.Path('/kaggle/input/competitions/name-that-llm'),
        pathlib.Path('/kaggle/input/name-that-llm'),
        pathlib.Path('name-that-llm/samples'),
        pathlib.Path('samples'),
    ] if (p / 'train.csv').exists())
    train = pd.read_csv(DATA_DIR / 'train.csv', dtype={'id': str})
    test = pd.read_csv(DATA_DIR / 'test.csv', dtype={'id': str})

train['text'] = train['text'].fillna('').astype(str)
test['id'] = test['id'].astype(str)
test['text'] = test['text'].fillna('').astype(str)
TR, TE = train['text'].tolist(), test['text'].tolist()
HAS_PART2 = len(input_glob('**/lora_qwen3_14b/meta.json')) > 0
HAS_V5_ADAPTERS = len(input_glob('**/q14v5/heads.pt')) > 0 or len(input_glob('**/q8v5/heads.pt')) > 0
DROP_Q35 = os.environ.get('NTL_DROP_Q35', '1') == '1'
if DROP_Q35:
    TOKATTN_HEADS = [t for t in TOKATTN_HEADS if t[0] != 'tokattn_q35']
y = train['model'].map(LAB2I).to_numpy(dtype=int)
PROMPT = train['prompt_id'].to_numpy(dtype=object)
TINY = len(TE) < 50
DEV = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'
if not _IS_AB_GPU_CHILD:
    print(f'train {train.shape}  test {test.shape}  gpus {torch.cuda.device_count() if torch is not None else 0}  smoke {SMOKE}  v5_adapters {HAS_V5_ADAPTERS}  drop_q35 {DROP_Q35}', flush=True)
PREFIT_ROOT = None
STYLE_PREFIT_ROOT = None


def _validate_submission_df(df):
    if not isinstance(df, pd.DataFrame):
        return False, 'not a DataFrame'
    if list(df.columns) != ['id', 'model']:
        return False, f'bad columns {list(df.columns)}'
    if len(df) != len(test):
        return False, f'len={len(df)} != len(test)={len(test)}'
    if not df['id'].notna().all() or not df['id'].astype(str).is_unique:
        return False, 'duplicate or null id'
    if not (df['id'].astype(str).to_numpy() == test['id'].astype(str).to_numpy()).all():
        return False, 'id ordering mismatch vs test.csv'
    if not df['model'].notna().all() or not df['model'].isin(LABELS).all():
        return False, 'null or unknown model label'
    return True, 'ok'


def _atomic_save_submission(preds_or_idx, tag='', dest='submission.parquet'):
    """Write `submission.parquet` atomically via temp file + read-back schema/row/label verification."""
    try:
        arr = list(preds_or_idx)
        if len(arr) == len(test) and len(arr) > 0 and isinstance(arr[0], (int, np.integer)):
            models = [LABELS[int(i) % K] for i in arr]
        else:
            models = [str(m) if str(m) in LAB2I else LABELS[0] for m in arr]
        sub_df = pd.DataFrame({'id': test['id'].astype(str).tolist(), 'model': models})
        ok, reason = _validate_submission_df(sub_df)
        if not ok:
            print(f'  [atomic_save warning:{tag}] refused invalid df ({reason})', flush=True)
            return False
        tmp_path = f'{dest}.tmp.{os.getpid()}'
        sub_df.to_parquet(tmp_path, index=False)
        chk_df = pd.read_parquet(tmp_path)
        ok_chk, reason_chk = _validate_submission_df(chk_df)
        if not ok_chk:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            print(f'  [atomic_save warning:{tag}] read-back failed ({reason_chk})', flush=True)
            return False
        os.replace(tmp_path, dest)
        return True
    except Exception as _as_err:
        print(f'  [atomic_save warning:{tag}] {_as_err}', flush=True)
        return False


def _atomic_replace_validated_parquet(candidate_path, tag='', dest='submission.parquet'):
    """Validate an externally written parquet candidate (`v1_stage.py`) before atomically swapping `dest`."""
    try:
        cand_p = pathlib.Path(candidate_path)
        if not cand_p.is_file() or cand_p.stat().st_size == 0:
            return False
        cand_df = pd.read_parquet(cand_p)
        cand_df['id'] = cand_df['id'].astype(str)
        ok, reason = _validate_submission_df(cand_df)
        if not ok:
            print(f'  [atomic_replace warning:{tag}] candidate invalid ({reason}); keeping existing {dest}', flush=True)
            return False
        return _atomic_save_submission(cand_df['model'].tolist(), tag=tag, dest=dest)
    except Exception as _ar_err:
        print(f'  [atomic_replace warning:{tag}] {_ar_err}; keeping existing {dest}', flush=True)
        return False


_EMERGENCY_ANCHOR_PATH = '/tmp/ntl_v26_emergency_anchor.parquet'
if not _IS_AB_GPU_CHILD and not SMOKE:
    try:
        _em_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), max_features=25000, sublinear_tf=True, dtype=np.float32)
        _X_em_tr = _em_vec.fit_transform(TR)
        _em_clf = LogisticRegression(C=2.0, max_iter=300).fit(_X_em_tr, y)
        _em_pred = _em_clf.classes_[_em_clf.decision_function(_em_vec.transform(TE)).argmax(1)]
        _atomic_save_submission(_em_pred, tag='sec3_emergency_anchor', dest=_EMERGENCY_ANCHOR_PATH)
        _atomic_save_submission(_em_pred, tag='sec3_emergency_anchor', dest='submission.parquet')
        del _em_vec, _X_em_tr, _em_clf, _em_pred
    except Exception as _em_err:
        _atomic_save_submission([0] * len(TE), tag='sec3_uniform_anchor', dest=_EMERGENCY_ANCHOR_PATH)
        _atomic_save_submission([0] * len(TE), tag='sec3_uniform_anchor', dest='submission.parquet')
        print(f'  [emergency_anchor fallback] {_em_err}', flush=True)

LOGIT = np.zeros((len(TE), K), dtype=np.float64)       # Branch B: Complementary 4-Gaussian + 5-LoRA + TokAttn + UltraBERT stack
LOGIT_A = np.zeros((len(TE), K), dtype=np.float64)     # Branch A: Main Stack (V5 + V6 Open-Pool + Part-Two + SVC4)
LP_A = {}                                              # Per-member vote matrices in Branch A for `sk_div=1` & V39 per-row active-member normalization
LOGIT_ORTHO = np.zeros((len(TE), K), dtype=np.float64) # Branch O: Orthogonal Experts
ORTHO_W_SUM = np.zeros((len(TE), 1), dtype=np.float64) # Per-row weight sum for temperature normalization of LOGIT_ORTHO
HAS_BRANCH_A = False
HAS_ORTHO = False
UNARY_LOGIT = np.zeros((len(TE), K), dtype=np.float64)
GAUSS_COUPLINGS = []
PHASE2_FAMILY_LOGITS = {fam: [] for fam in ('claude', 'gpt', 'gemini', 'glm')}
TRANSDUCTIVE_U_BANK = {}                               # {model_key: (U_tr [2699, 128], U_te [N_te, 128])} whitened PCA features for neural sibling & transductive adaptation


def add_member(key, prob, rows=None, weight=None, is_unary=True):
    """Add weight * log(prob) to Branch B (all rows, or the given row subset)."""
    w = W[key] if weight is None else weight
    lp = np.log(np.clip(prob, 1e-9, 1.0))
    if rows is None:
        LOGIT[:] += w * lp
        if is_unary:
            UNARY_LOGIT[:] += w * lp
    else:
        LOGIT[rows] += w * lp
        if is_unary:
            UNARY_LOGIT[rows] += w * lp
    print(f'  + [B] {key:20s} weight {w:.3f} on {len(TE) if rows is None else int(np.sum(rows))} rows  ({time.time() - T0:.0f}s)', flush=True)


def add_branch_a(key, prob, weight, rows=None, also_branch_b_weight=0.0, is_logprob=False):
    """Add weight * log(prob) (or weight * logprob directly when `is_logprob=True`) to Branch A and `LP_A[key]`."""
    global HAS_BRANCH_A
    HAS_BRANCH_A = True
    lp = np.asarray(prob, dtype=np.float64) if is_logprob else np.log(np.clip(prob, 1e-9, 1.0))
    mat = np.zeros((len(TE), K), dtype=np.float64)
    if rows is None:
        mat[:] = weight * lp
        LOGIT_A[:] += mat
        if also_branch_b_weight > 0:
            LOGIT[:] += also_branch_b_weight * lp
    else:
        mat[rows] = weight * lp
        LOGIT_A[rows] += weight * lp
        if also_branch_b_weight > 0:
            LOGIT[rows] += also_branch_b_weight * lp
    if key in LP_A:
        LP_A[key] = LP_A[key] + mat
    else:
        LP_A[key] = mat
    print(f'  + [A] {key:20s} weight {weight:.3f} on {len(TE) if rows is None else int(np.sum(rows))} rows  ({time.time() - T0:.0f}s)', flush=True)


def add_ortho(key, prob, weight, rows=None):
    """Add weight * log(prob) to the Orthogonal Expert Branch (`LOGIT_ORTHO`), which is temperature-normalized
    and blended in probability space so it never inflates `LOGIT_A` temperature or starves the `ATLAS` margin gate."""
    global HAS_ORTHO
    HAS_ORTHO = True
    lp = np.log(np.clip(prob, 1e-9, 1.0))
    if rows is None:
        LOGIT_ORTHO[:] += weight * lp
        ORTHO_W_SUM[:] += weight
    else:
        LOGIT_ORTHO[rows] += weight * lp
        ORTHO_W_SUM[rows] += weight
    print(f'  + [O] {key:20s} weight {weight:.3f} on {len(TE) if rows is None else int(np.sum(rows))} rows  ({time.time() - T0:.0f}s)', flush=True)


def softmax_rows(S):
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)


def log_softmax_rows(S):
    S = np.asarray(S, dtype=np.float64)
    S = S - S.max(1, keepdims=True)
    return S - np.log(np.exp(S).sum(1, keepdims=True))


def full_prob(P_part, classes):
    P = np.zeros((len(P_part), K))
    P[:, classes] = P_part
    return P


def group_centre_dense(X, groups):
    X = np.asarray(X, dtype=np.float32).copy()
    for g in np.unique(groups):
        i = groups == g
        X[i] -= X[i].mean(0)
    return X


def self_test_rows():
    idx = np.where(np.isin(PROMPT, pd.unique(PROMPT)[:3]))[0]
    return idx, np.unique(PROMPT[idx], return_inverse=True)[1]


# ============================================================ 1. grouping the test pool
def capped_agglo(S, cap=18, thr=0.15):
    """Lance-Williams average-linkage clustering that never merges past `cap` (18) members; stops when best avg cosine sim < `thr`."""
    n = len(S)
    A = S.astype(np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n, dtype=np.int32)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new
        A[:, i] = new
        A[i, i] = -np.inf
        A[j] = -np.inf
        A[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab


def recover_v27_test_prompts(texts, thr=0.15):
    if len(texts) < 2:
        return np.arange(len(texts), dtype=np.int32)
    try:
        v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
        Xc = v.fit_transform(texts)
        return capped_agglo((Xc @ Xc.T).toarray(), 18, thr)
    except ValueError:
        return np.arange(len(texts), dtype=np.int32)


def average_linkage_groups(D, thresh):
    if len(D) < 2:
        return np.ones(len(D), dtype=int)
    D = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(D, 0.0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), thresh, criterion='distance')


def content_cosine_distance(texts, max_features=None):
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=max_features, dtype=np.float32).fit_transform(texts)
    return np.clip(1.0 - (X @ X.T).toarray(), 0.0, 1.0)


def mixed_groups(texts, E, thresh=GROUP_THRESH):
    if len(texts) < 2:
        return np.ones(len(texts), dtype=int)
    Z = np.asarray(E, dtype=np.float64)
    Z = Z - Z.mean(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    D = 0.5 * (content_cosine_distance(texts) + np.clip(1.0 - Z @ Z.T, 0.0, 2.0))
    return average_linkage_groups(D, thresh)


def normalised_content_groups(texts, thresh=STYLE_GROUP_THRESH):
    if len(texts) < 2:
        return np.ones(len(texts), dtype=int)
    D = content_cosine_distance(texts, max_features=100_000)
    med = max(float(np.median(D[np.triu_indices(len(texts), 1)])), 1e-6)
    return average_linkage_groups(D / med, thresh)


def eligible(groups, lo=GROUP_MIN, hi=GROUP_MAX):
    size = np.bincount(groups)[groups]
    return (size >= lo) & (size <= hi)


def describe_groups(name, groups):
    size = np.bincount(groups)[groups]
    print(f'{name}: {len(groups)} rows | singletons {int((size == 1).sum())}  2-3: {int(((size >= 2) & (size <= 3)).sum())}'
          f'  4-18: {int(((size >= 4) & (size <= 18)).sum())}  >18: {int((size > 18).sum())}', flush=True)


G_TE, GROUP_ROWS = None, None
if _IS_AB_GPU_CHILD:
    G_A = np.ones(len(TE), dtype=int)
    ROWS_A = np.zeros(len(TE), dtype=bool)
else:
    try:
        G_A = recover_v27_test_prompts(TE, thr=0.15) if len(TE) >= 18 else (
            average_linkage_groups(content_cosine_distance(TE), BRANCH_A_THRESH) if len(TE) >= 2 else np.ones(len(TE), dtype=int)
        )
    except Exception as _ga_err:
        print(f'  [G_A fallback to singletons] {_ga_err}', flush=True)
        G_A = np.arange(1, len(TE) + 1, dtype=int)
    ROWS_A = eligible(G_A, GROUP_MIN, GROUP_MAX)
    describe_groups('Branch A capped content groups (cap=18, thr=0.15)', G_A)


# ============================================================ 2. style n-grams + 9,818-row in-style pool + centered twin + gates
FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose this these those it its "
    "they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with "
    "without for of by over under between through into about is are was were be been being have has had do does did "
    "can could will would shall should may might must not no nor all any some each every both either neither other "
    "another such only also just very too more most less least here there when where why how what whether then now "
    "still yet even much many few little".split()
)
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def shape_view(text):
    return re.sub(r"[^\W\d_]+", lambda m: 'X' if m[0].isupper() else 'x', text)


def function_view(text):
    return ' '.join(t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else 'CONTENT' for t in TOKEN_RE.findall(text))


class StyleGrams:
    VIEWS = [
        ('char', str, (3, 5), 250_000, 1.0),
        ('word', str, (1, 3), 180_000, 0.7),
        ('char', shape_view, (2, 6), 60_000, 0.5),
        ('word', function_view, (1, 3), 50_000, 0.5),
    ]

    def fit(self, texts):
        self.vecs = []
        for analyzer, view, ngr, maxf, w in self.VIEWS:
            opts = dict(analyzer=analyzer, ngram_range=ngr, lowercase=False, sublinear_tf=True, min_df=2, max_features=maxf, dtype=np.float64)
            if analyzer == 'word':
                opts['token_pattern'] = r"(?u)\b\w+\b|[^\w\s]"
            self.vecs.append((TfidfVectorizer(**opts).fit([view(t) for t in texts]), view, w))
        return self

    def transform(self, texts):
        return hstack([v.transform([view(t) for t in texts]) * w for v, view, w in self.vecs], format='csr')


def sparse_group_centre(X, groups, lo=GROUP_MIN, hi=GROUP_MAX):
    X = csr_matrix(X)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    keep = np.flatnonzero((cnt >= lo) & (cnt <= hi))
    if not len(keep):
        return X.copy()
    col = np.full(len(cnt), -1)
    col[keep] = np.arange(len(keep))
    rows = np.flatnonzero(col[inv] >= 0)
    M = csr_matrix((np.ones(len(rows)), (rows, col[inv][rows])), shape=(X.shape[0], len(keep)))
    means = diags(1.0 / cnt[keep]) @ (M.T @ X)
    return (X - M @ means).tocsr()


def svc_probs(svc, X):
    return full_prob(softmax_rows(svc.decision_function(X)), svc.classes_)


def _find_openpool_svc_root():
    for pat in ('**/openpool255k_svc/metadata.json', '**/ntl-svc-openpool/metadata.json'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _find_svc4_joblib_root():
    for pat in ('**/gsq120k-inference/svc4/linear_svc.joblib', '**/svc4/linear_svc.joblib'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _find_rare1516_svc_root():
    for pat in ('**/rare1516_svc/metadata.json', '**/ntl-rare-class-svc-1516/**/metadata.json'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _find_svc_v4n_root():
    for pat in ('**/ntl-svc-prefit-v5/readout.npz', '**/ntl-svc-prefit-pool-v4n/readout.npz'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _find_svc_ours2_root():
    for pat in ('**/svc_ours/readout.npz', '**/ntl-svc-ours-pool13/**/readout.npz'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _score_svc4_joblib(folder, texts):
    """Score pre-fitted 120k V5 `svc4` (`gsq120k-inference/svc4/linear_svc.joblib`) in ~3s."""
    import joblib
    folder = pathlib.Path(folder)
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    meta_labels = list(meta['labels'])
    col_perm = [meta_labels.index(l) for l in LABELS]
    view_prep = {'shape': shape_view, 'function': function_view, 'small': function_view, 'char': str, 'word': str}
    blocks = []
    for view, _lo, _hi, _mf, weight in meta['view_specs']:
        vec = joblib.load(folder / f'vectorizer-{view}.joblib')
        prep = view_prep.get(view, str)
        blocks.append(vec.transform([prep(t) for t in texts]) * float(weight))
    clf = joblib.load(folder / 'linear_svc.joblib')
    scores = clf.decision_function(hstack(blocks, format='csr'))[:, col_perm]
    assert scores.shape == (len(texts), K) and np.isfinite(scores).all()
    return scores


def _norm_text_key(value):
    import unicodedata
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value or ''))).strip()


def _passes_pool_guard(text, model_name):
    """Drop synthetic pool rows that violate zero-violation host train punctuation invariants."""
    if model_name.startswith(('claude', 'glm')) and '\u2019' in text:
        return False
    if model_name.startswith('gemini') and ' \u2014 ' in text:
        return False
    return True


def _find_prefit_root():
    for pat in (
        '**/ntl611-prefit/frozen_debv3l/plain.npz',
        '**/ntl611-prefit/frozen_glm9b/twin.npz',
        '**/ntl611-prefit/stylometry/booster.txt',
        '**/ntl611-prefit/frozen_glm9b/plain.npz',
        '**/ntl611-prefit/frozen_q3_8b/plain.npz',
    ):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent.parent
    return None


def _ensure_ntl660_prefit():
    """Extract `ntl660-prefit.part000..011.bin` (`comp/stylegram` + `comp/gates/{claude,gpt,gemini,glm}`)
    from `lightningv08/ntl-olmo2-native24-final-inference-assets` in ~2s, saving ~1,220s of CPU fitting."""
    if SMOKE or os.environ.get('NTL_DISABLE_NTL660_PREFIT') == '1':
        return None
    hits = input_glob('**/ntl660-prefit.part000.bin')
    if not hits:
        return None
    parts_root = pathlib.Path(hits[0]).parent
    part_paths = [parts_root / f'ntl660-prefit.part{i:03d}.bin' for i in range(12)]
    if not all(p.is_file() for p in part_paths):
        return None
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    target = work_base / 'ntl660-prefit'
    if (target / 'COMPLETE').is_file() and (target / 'comp' / 'stylegram' / 'metadata.json').is_file():
        return target
    archive_path = work_base / 'ntl660-prefit.zip'
    try:
        import zipfile
        shutil.rmtree(target, ignore_errors=True)
        with archive_path.open('wb') as out_f:
            for p in part_paths:
                with p.open('rb') as in_f:
                    while blk := in_f.read(16 * 1024 * 1024):
                        out_f.write(blk)
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(target)
        if (target / 'comp' / 'stylegram' / 'metadata.json').is_file():
            print(f'[Branch B] Extracted ntl660-prefit cache to {target} ({time.time() - T0:.1f}s)', flush=True)
            return target
    except Exception as _e660:
        print(f'  [ntl660-prefit notice] {_e660}', flush=True)
    finally:
        archive_path.unlink(missing_ok=True)
    return None


def _ensure_ntl666_prefit():
    """Extract `ntl666-prefit.part000..004.bin` (`core/svc4`, `core/tfidf`, `core/distort`)
    from `lightningv08/ntl-olmo2-native24-final-inference-assets` in ~2s, saving ~920s of CPU fitting."""
    if SMOKE or os.environ.get('NTL_DISABLE_NTL666_PREFIT') == '1':
        return None
    hits = input_glob('**/ntl666-cache-parts.json')
    if not hits:
        return None
    parts_root = pathlib.Path(hits[0]).parent
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    target = work_base / 'ntl666-prefit'
    if (target / 'COMPLETE').is_file() and (target / 'core' / 'svc4' / 'metadata.json').is_file():
        return target
    archive_path = work_base / 'ntl666-prefit.zip'
    try:
        import zipfile
        spec = json.loads(pathlib.Path(hits[0]).read_text(encoding='utf-8'))
        part_paths = [parts_root / p['name'] for p in spec.get('parts', [])]
        if not part_paths or not all(p.is_file() for p in part_paths):
            return None
        shutil.rmtree(target, ignore_errors=True)
        with archive_path.open('wb') as out_f:
            for p in part_paths:
                with p.open('rb') as in_f:
                    while blk := in_f.read(16 * 1024 * 1024):
                        out_f.write(blk)
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(work_base)
        if (target / 'core' / 'svc4' / 'metadata.json').is_file():
            print(f'[Branch A] Extracted ntl666-prefit cache to {target} ({time.time() - T0:.1f}s)', flush=True)
            return target
    except Exception as _e666:
        print(f'  [ntl666-prefit notice] {_e666}', flush=True)
    finally:
        archive_path.unlink(missing_ok=True)
    return None


def _ntl660_prepare(texts, view, keep=()):
    if view == 'shape':
        return [shape_view(t) for t in texts]
    if view == 'function':
        return [function_view(t) for t in texts]
    if view == 'distort':
        keep_s = set(keep)
        return [re.sub(r"[A-Za-z\u2019']+", lambda m: m[0] if m[0].lower() in keep_s else '*', t) for t in texts]
    return texts


class _Ntl660Readout:
    """Inference-only readout of pre-fitted `ntl660-prefit` / `ntl666-prefit` numeric states."""
    def __init__(self, folder):
        import joblib
        self.folder = pathlib.Path(folder)
        self.meta = json.loads((self.folder / 'metadata.json').read_text(encoding='utf-8'))
        if self.meta['labels'] != LABELS:
            raise ValueError('Unexpected canonical class order in prefit Readout')
        self.vectorizers = [joblib.load(self.folder / e['file']) for e in self.meta['views']]

    def matrix(self, texts):
        return hstack(
            [v.transform(_ntl660_prepare(texts, e['view'], self.meta.get('keep', []))) * e['weight']
             for v, e in zip(self.vectorizers, self.meta['views'])],
            format='csr',
        )

    def raw(self, X, state='model'):
        with np.load(self.folder / (state + '.npz'), allow_pickle=False) as z:
            scores = np.asarray(X @ z['coef'].T) + z['intercept']
            classes = z['classes'].copy()
        if len(classes) == 2 and scores.shape[1] == 1:
            scores = np.column_stack([-scores[:, 0], scores[:, 0]])
        return scores, classes

    def scores(self, texts, state='model'):
        return self.raw(self.matrix(texts), state)


def _has_native_qwen8_attached():
    if SMOKE:
        return False
    manifest_hits = input_glob('**/ntl-native-q8-multidepth-fivefold-0679/manifest.json')
    if not manifest_hits:
        return False
    for cand in ('/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/8b/1', '/kaggle/input/qwen-3-embedding/transformers/8b/1'):
        if pathlib.Path(cand, 'model.safetensors.index.json').is_file():
            return True
    for cfg_p in ALL_CONFIG_JSONS:
        if ('qwen-3-embedding' in cfg_p.lower() or 'qwen3-embedding' in cfg_p.lower()) and 'ntl-native-q8' not in cfg_p:
            if (pathlib.Path(cfg_p).parent / 'model.safetensors.index.json').is_file():
                return True
    return False


HAS_NATIVE_QWEN8 = _has_native_qwen8_attached()
# Run 22 (`0.687` Public LB) proved our pre-fitted Branch-B stack (`0.15` share alongside `0.85` Branch A)
# genuinely adds +0.003 LB over Branch-A-only (`0.684`) in a ~40m test-only pass (`ntl611-prefit` + `ntl660-prefit`).
ENABLE_BRANCH_B = os.environ.get('NTL_DISABLE_BRANCH_B', '0') != '1'
NTL660_PREFIT_ROOT = None if (_IS_AB_GPU_CHILD or not ENABLE_BRANCH_B) else _ensure_ntl660_prefit()
NTL666_PREFIT_ROOT = None if _IS_AB_GPU_CHILD else _ensure_ntl666_prefit()

_EXPECTED_GLM_SEG_BYTES = {
    'flash_iq3xxs-seg00-of-06-L0-8.gguf': 14879704352,
    'flash_iq3xxs-seg01-of-06-L8-16.gguf': 22864262976,
    'flash_iq3xxs-seg02-of-06-L16-24.gguf': 21821175680,
    'flash_iq3xxs-seg03-of-06-L24-32.gguf': 21821175680,
    'flash_iq3xxs-seg04-of-06-L32-40.gguf': 21821175680,
    'flash_iq3xxs-seg05-of-06-L40-45.gguf': 14407253632,
    'glm53_iq3xxs-seg00-of-19-L0-6.gguf': 12753355264,
    'glm53_iq3xxs-seg01-of-19-L6-10.gguf': 15651714688,
    'glm53_iq3xxs-seg02-of-19-L10-14.gguf': 14583346912,
    'glm53_iq3xxs-seg03-of-19-L14-18.gguf': 14583346912,
    'glm53_iq3xxs-seg04-of-19-L18-22.gguf': 14583346912,
    'glm53_iq3xxs-seg05-of-19-L22-26.gguf': 14583346912,
    'glm53_iq3xxs-seg06-of-19-L26-30.gguf': 14583346912,
    'glm53_iq3xxs-seg07-of-19-L30-34.gguf': 14583346912,
    'glm53_iq3xxs-seg08-of-19-L34-38.gguf': 14583346912,
    'glm53_iq3xxs-seg09-of-19-L38-42.gguf': 14583346912,
    'glm53_iq3xxs-seg10-of-19-L42-46.gguf': 14583346912,
    'glm53_iq3xxs-seg11-of-19-L46-50.gguf': 14583346912,
    'glm53_iq3xxs-seg12-of-19-L50-54.gguf': 14583346912,
    'glm53_iq3xxs-seg13-of-19-L54-58.gguf': 14583346912,
    'glm53_iq3xxs-seg14-of-19-L58-62.gguf': 14583346912,
    'glm53_iq3xxs-seg15-of-19-L62-66.gguf': 14583346912,
    'glm53_iq3xxs-seg16-of-19-L66-70.gguf': 14583346912,
    'glm53_iq3xxs-seg17-of-19-L70-74.gguf': 14583346912,
    'glm53_iq3xxs-seg18-of-19-L74-78.gguf': 16345433920,
}


def _resolve_dual_glm_segrun():
    """Auto-discover `estopadilla/ntl-glm-likelihood-train` (`ntl-segrun` + CUDA 13 `lib/`) and
    `jamesliebel`'s 6 `GLM-5.3-Flash` + 19 `GLM-5.3` IQ3_XXS layer-segment GGUF files (size-verified)."""
    if SMOKE or os.environ.get('NTL_DISABLE_DUAL_GLM') == '1':
        return None
    segrun_hits = input_glob('**/ntl-bin/ntl-segrun')
    if not segrun_hits:
        return None
    _VALID_SEGRUN_SHAS = (
        'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0',  # estopadilla/ntl-glm-prefix-ab
        '9c39e3afc77c64c1930f438fef50f297a6a8a649252ab4af9f618804be84cc8c',  # estopadilla/ntl-glm-likelihood-train
    )
    matched_bins = {}
    for p in segrun_hits:
        lib_dir = pathlib.Path(p).with_name('lib')
        if not all((lib_dir / so).is_file() for so in ('libcublas.so.13', 'libcublasLt.so.13', 'libcudart.so.13')):
            continue
        h = hashlib.sha256()
        with open(p, 'rb') as fp:
            for blk in iter(lambda: fp.read(1 << 20), b''):
                h.update(blk)
        digest = h.hexdigest()
        if digest in _VALID_SEGRUN_SHAS:
            matched_bins.setdefault(digest, p)
    ok_bin = next((matched_bins[s] for s in _VALID_SEGRUN_SHAS if s in matched_bins), None)
    if ok_bin is None:
        return None
    flash_map, glm53_map = {}, {}
    for p in ALL_INPUT_FILES:
        bn = os.path.basename(p)
        exp_sz = _EXPECTED_GLM_SEG_BYTES.get(bn)
        if exp_sz is None:
            continue
        try:
            if os.path.getsize(p) != exp_sz:
                continue
        except OSError:
            continue
        if bn.startswith('flash_iq3xxs-seg'):
            flash_map.setdefault(bn, p)
        elif bn.startswith('glm53_iq3xxs-seg'):
            glm53_map.setdefault(bn, p)
    if len(flash_map) != 6 or len(glm53_map) != 19:
        return None
    pb115_dir = None
    for p in input_glob('**/paired_token_features.parquet'):
        cand = pathlib.Path(p).parent
        if (cand / 'spec.json').is_file() and (cand / 'flash_features.csv').is_file() and (cand / 'glm53_features.csv').is_file():
            pb115_dir = str(cand)
            break
    return dict(
        bin_src=ok_bin,
        lib_dir=str(pathlib.Path(ok_bin).with_name('lib')),
        flash_segs=[flash_map[k] for k in sorted(flash_map)],
        glm53_segs=[glm53_map[k] for k in sorted(glm53_map)],
        pb115_dir=pb115_dir,
    )


DUAL_GLM_ASSETS = None if _IS_AB_GPU_CHILD else _resolve_dual_glm_segrun()
HAS_DUAL_GLM_SEGRUN = DUAL_GLM_ASSETS is not None
HAS_PB115 = bool(DUAL_GLM_ASSETS and DUAL_GLM_ASSETS.get('pb115_dir'))
if not _IS_AB_GPU_CHILD:
    print(
        f'[Inputs Check] native_q8={HAS_NATIVE_QWEN8}'
        f' | branch_b={ENABLE_BRANCH_B}'
        f' | oq4_clean={bool(input_glob("**/ntl-q14-lora-v4/heads.safetensors"))}'
        f' | open_pool={bool(input_glob("**/ntl_open_pool.parquet"))}'
        f' | nf4_27b={bool(input_glob("**/model-00001-of-00004.safetensors"))}'
        f' | pb115={HAS_PB115}'
        f' | dual_glm_segrun={HAS_DUAL_GLM_SEGRUN}',
        flush=True,
    )
    if not HAS_DUAL_GLM_SEGRUN and not SMOKE:
        _gguf_slugs = [
            s for s in _kaggle_attached_dataset_slugs()
            if any(k in s for k in ('glm53', 'flash-iq3', 'ntl-flash', 'ntl-glm53'))
        ]
        print(
            f'[Inputs Check] v30 Dual-GLM missing: GGUF datasets mounted={_gguf_slugs or "NONE"} | '
            f'ntl-segrun={len(input_glob("**/ntl-bin/ntl-segrun"))} | '
            f'lumibee PB-115={bool(input_glob("**/paired_token_features.parquet"))}',
            flush=True,
        )


def _compute_qwen_semantic_groups(texts, group_sim=0.70):
    """0.684 SOTA Dense Semantic Prompt Geometry (`qwen_groups.py`):
    Clusters test passages via normalized last-token `Qwen3-Embedding-8B` cosine similarity (`cap=18, thr=0.70`)
    using an isolated GPU subprocess so zero VRAM remains allocated in the parent process."""
    if SMOKE or not HAS_NATIVE_QWEN8 or len(texts) < 18 or os.environ.get('NTL_DISABLE_QWEN_GROUPS') == '1':
        return None
    if torch is None or not torch.cuda.is_available():
        return None
    manifest_hits = input_glob('**/ntl-native-q8-multidepth-fivefold-0679/manifest.json')
    if not manifest_hits:
        return None
    assets_dir = pathlib.Path(manifest_hits[0]).parent
    base_dir = None
    for cand in ('/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/8b/1', '/kaggle/input/qwen-3-embedding/transformers/8b/1'):
        if pathlib.Path(cand, 'model.safetensors.index.json').is_file():
            base_dir = pathlib.Path(cand)
            break
    if base_dir is None:
        for cfg_p in ALL_CONFIG_JSONS:
            if ('qwen-3-embedding' in cfg_p.lower() or 'qwen3-embedding' in cfg_p.lower()) and 'ntl-native-q8' not in cfg_p:
                if (pathlib.Path(cfg_p).parent / 'model.safetensors.index.json').is_file():
                    base_dir = pathlib.Path(cfg_p).parent
                    break
    if base_dir is None:
        return None
    import subprocess
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    work = work_base / 'ntl-qgroups-work'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        script_py = work / 'qwen_groups_worker.py'
        script_py.write_text('''import argparse, json, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

def stage(base, assets, work):
    base, assets, staged = Path(base), Path(assets), Path(work) / 'qgroup-base'
    staged.mkdir(parents=True, exist_ok=True)
    index = json.loads((assets / 'base' / 'model.safetensors.index.json').read_text())
    for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json'):
        target = staged / name
        if not target.exists():
            shutil.copyfile(assets / 'base' / name, target)
    for name in sorted(set(index['weight_map'].values())):
        source, target = base / name, staged / name
        assert source.is_file(), str(source)
        if not target.exists():
            try:
                os.symlink(source.resolve(), target)
            except OSError:
                shutil.copyfile(source, target)
    return staged

def main():
    p = argparse.ArgumentParser()
    for key in ('base', 'assets', 'query', 'out', 'work'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--max_len', type=int, default=512)
    p.add_argument('--tok_budget', type=int, default=8192)
    p.add_argument('--mem_frac', type=float, default=0.88)
    a = p.parse_args()
    t0 = time.time()
    frame = pd.read_csv(a.query, dtype={'id': str})
    texts = frame.text.fillna('').astype(str).tolist()
    staged = stage(a.base, a.assets, a.work)
    tok = AutoTokenizer.from_pretrained(staged, local_files_only=True)
    auto, plain = tok('hello')['input_ids'], tok('hello', add_special_tokens=False)['input_ids']
    eos = auto[-1] if (len(auto) > len(plain) and auto[-1] != plain[-1]) else (tok.eos_token_id if tok.eos_token_id is not None else 151643)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    gpus = torch.cuda.device_count()
    max_memory = {i: f'{int(torch.cuda.get_device_properties(i).total_memory * a.mem_frac / 2 ** 30)}GiB' for i in range(gpus)}
    model = AutoModel.from_pretrained(staged, local_files_only=True, dtype=torch.float16, device_map='auto', max_memory=max_memory).eval()
    first = next(model.parameters()).device
    ids = []
    for t in texts:
        x = tok(t, truncation=True, max_length=a.max_len - 1)['input_ids']
        ids.append((x if (x and x[-1] == eos) else (x + [eos])) if x else [eos])
    order = np.argsort([len(x) for x in ids], kind='stable')
    emb = np.zeros((len(texts), model.config.get_text_config().hidden_size), np.float16)
    budget, done, ooms = a.tok_budget, 0, 0
    with torch.inference_mode():
        while done < len(order):
            end = done + 1
            while end < len(order) and (end - done + 1) * len(ids[order[end]]) <= budget:
                end += 1
            idx = order[done:end]
            try:
                width = max(len(ids[i]) for i in idx)
                inp = torch.full((len(idx), width), pad, dtype=torch.long)
                att = torch.zeros((len(idx), width), dtype=torch.long)
                for r, i in enumerate(idx):
                    inp[r, :len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
                    att[r, :len(ids[i])] = 1
                hidden = model(input_ids=inp.to(first), attention_mask=att.to(first), use_cache=False).last_hidden_state
                vec = hidden[torch.arange(len(idx), device=hidden.device), (att.sum(1) - 1).to(hidden.device)].float()
                emb[idx] = torch.nn.functional.normalize(vec, dim=-1).cpu().numpy().astype(np.float16)
                done = end
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ooms += 1
                budget = max(len(ids[order[done]]), budget // 2)
    assert np.isfinite(emb).all()
    np.save(a.out, emb)
    print(f'  [qwen_groups] {len(texts)} rows embedded (dim={emb.shape[1]}, ooms={ooms}, {time.time() - t0:.1f}s)', flush=True)

if __name__ == '__main__':
    main()
''')
        query_csv = work / 'qgroup-query.csv'
        emb_npy = work / 'qgroup-emb.npy'
        pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(query_csv, index=False)
        child_env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        wheels = input_glob('**/qwen38-offline-linux/*.whl')
        if wheels:
            py_target = work / 'qgroup-py'
            try:
                subprocess.run(
                    [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check',
                     '--target', str(py_target), *wheels],
                    check=True, capture_output=True, text=True,
                )
                existing_pp = child_env.get('PYTHONPATH', '')
                child_env['PYTHONPATH'] = f"{py_target}" + (f":{existing_pp}" if existing_pp else '')
            except Exception:
                pass
        rc = subprocess.run(
            [sys.executable, '-u', str(script_py),
             '--base', str(base_dir), '--assets', str(assets_dir),
             '--query', str(query_csv), '--out', str(emb_npy), '--work', str(work)],
            env=child_env,
        ).returncode
        if rc == 0 and emb_npy.is_file():
            E_q = np.load(emb_npy, allow_pickle=False).astype(np.float32)
            if E_q.shape[0] == len(texts) and np.isfinite(E_q).all():
                G_q = capped_agglo(E_q @ E_q.T, 18, float(group_sim))
                assert np.bincount(G_q).max() <= 18
                return G_q
    except Exception as _qge:
        print(f'  [qwen_groups fallback to TF-IDF] {_qge}', flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return None


_G_QWEN_SEM = None if _IS_AB_GPU_CHILD else _compute_qwen_semantic_groups(TE, group_sim=0.70)
if _G_QWEN_SEM is not None:
    G_A = _G_QWEN_SEM
    ROWS_A = eligible(G_A, GROUP_MIN, GROUP_MAX)
    describe_groups('Branch A Qwen3-Embedding-8B semantic groups (cap=18, sim=0.70)', G_A)
    del _G_QWEN_SEM


def _find_style_prefit_root():
    for pat in ('**/ntl636-updated-style/plain.npz', '**/ntl636-updated-style/view0.json'):
        hits = input_glob(pat)
        if hits:
            return pathlib.Path(hits[0]).parent
    return None


def _prep_style_view(text, view):
    if view == 'shape':
        return shape_view(text)
    if view in ('function', 'small'):
        return function_view(text)
    return text


def _load_prefit_vectorizer(folder, index):
    folder = pathlib.Path(folder)
    record = json.loads((folder / f'view{index}.json').read_text(encoding='utf-8'))
    params = record['params']
    params['dtype'] = np.dtype(params['dtype']).type
    params['ngram_range'] = tuple(params['ngram_range'])
    vec = TfidfVectorizer(vocabulary=record['vocabulary'], **params)
    vec.idf_ = np.load(folder / f'view{index}.idf.npy', allow_pickle=False)
    return vec, record['view'], record['weight']


def _style_matrix_prefit(folder, texts):
    matrices = []
    for i in range(4):
        vec, view, weight = _load_prefit_vectorizer(folder, i)
        matrices.append(vec.transform([_prep_style_view(t, view) for t in texts]) * weight)
    return hstack(matrices, format='csr')


def _linear_probability_npz(path, X):
    with np.load(path, allow_pickle=False) as z:
        if 'mean' in z:
            X = np.array(X, copy=True)
            X -= z['mean'].astype(X.dtype)
            X /= z['scale'].astype(X.dtype)
        logits = np.asarray(X @ z['coef'].T) + z['intercept']
    logits -= logits.max(1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(1, keepdims=True)
    return logits


def _load_gaussian_prefit(path):
    with np.load(path, allow_pickle=False) as z:
        state = {k: z[k] for k in z.files}
    state.update(json.loads(pathlib.Path(path).with_suffix('.json').read_text(encoding='utf-8')))
    return state


PREFIT_ROOT = _find_prefit_root() if os.environ.get('NTL_DISABLE_PREFIT') != '1' else None
STYLE_PREFIT_ROOT = _find_style_prefit_root() if (not _IS_AB_GPU_CHILD and os.environ.get('NTL_USE_STYLE_PREFIT') == '1') else None
if PREFIT_ROOT is not None and not _IS_AB_GPU_CHILD:
    print(f'[Branch B] ntl611-prefit at {PREFIT_ROOT} (frozen plain/twin/gauss, train_fits=0)', flush=True)
if STYLE_PREFIT_ROOT is not None:
    print(f'[Branch B] ntl636-updated-style at {STYLE_PREFIT_ROOT} (pre-fitted stylegram)', flush=True)


def cached_svc_logits(root, texts):
    """Pre-fitted 4-view StyleGrams LinearSVC (`ntl-svc-prefit-pool-v4n` or `svc_ours`), aligned to `LABELS`."""
    root = pathlib.Path(root)
    meta = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    meta_labels = list(meta['labels'])
    if set(meta_labels) != set(LABELS) or len(meta_labels) != K:
        raise ValueError('Cached SVC label set differs')
    col_perm = [meta_labels.index(l) for l in LABELS]
    view_prep = {'shape': shape_view, 'small': function_view, 'function': function_view, 'char': str, 'word': str}
    matrices = []
    for view, lo, hi, _maximum, weight in meta['views']:
        vocabulary = json.loads((root / f'{view}-vocabulary.json').read_text(encoding='utf-8'))
        if isinstance(vocabulary, dict):
            vocab_map = {str(t): int(i) for t, i in vocabulary.items()}
        else:
            vocab_map = {t: i for i, t in enumerate(vocabulary)}
        prep = view_prep.get(view, str)
        analyzer = 'char' if view == 'shape' else 'word' if view in ('small', 'function') else view
        opts = dict(
            analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True,
            dtype=np.float32, vocabulary=vocab_map,
        )
        if analyzer == 'word':
            opts['token_pattern'] = r"(?u)\b\w+\b|[^\w\s]"
        vec = TfidfVectorizer(**opts)
        vec.idf_ = np.load(root / f'{view}-idf.npy', allow_pickle=False)
        matrices.append(vec.transform([prep(t) for t in texts]) * weight)
    with np.load(root / 'readout.npz', allow_pickle=False) as state:
        logits = (hstack(matrices, format='csr') @ state['coef'].T + state['intercept'])[:, col_perm]
    assert logits.shape == (len(texts), K) and np.isfinite(logits).all()
    return logits


def _append_glm_kimi_pool(pool_df):
    hits = input_glob('**/ntl_openrouter_glm_kimi.csv')
    if not hits:
        return pool_df
    extra = pd.read_csv(hits[0])
    label_col = 'model' if 'model' in extra.columns else 'label'
    extra = extra[extra[label_col].isin(LABELS)].copy()
    extra = extra.rename(columns={label_col: 'model'})[['text', 'model']]
    extra['text'] = extra['text'].astype(str)
    merged = pd.concat([pool_df, extra], ignore_index=True)
    print(f'[Branch A] Appended {len(extra)} GLM/Kimi rows from {os.path.basename(hits[0])} (pool now {len(merged)})', flush=True)
    return merged


def load_extra_passages():
    """Load public multi-model prompt-bank passages for Branch B (`stylegram` + family gates).
    Matches `omerfarukmerey/0-668-verifier-matched-rows-pool-prompts`:
    1) Pins `ntl_generations.csv`, `gen_passages.csv`, and `passages_clean.csv` to their verified 2026-10-30 batches (10,743 rows).
    2) Appends `ntl_open_pool.parquet` multi-model prompt groups (`op_`, >=12 models per prompt), expanding the bank to ~43,071 rows across 2,956 prompts."""
    sources = [
        ('**/ntl_extra_passages_claude.csv', 'model', None),
        ('**/gen_passages.csv', 'model', None),
        ('**/ntl_generations.csv', 'label', 'finish_reason'),
        ('**/ntl_proxy_generations.csv', 'label', None),
        ('**/ntl_generated*.csv', 'model', 'finish'),
        ('**/passages_clean.csv', 'model', None),
    ]
    if os.environ.get('NTL_EXTRA_GPT_PASSAGES') == '1':
        sources.append(('**/ntl_gpt_passages.csv', 'model', 'finish'))
    parts = []
    for pattern, label_col, finish_col in sources:
        for f in input_glob(pattern):
            d = pd.read_csv(f)
            _pin = {
                'ntl_generations.csv': lambda df_: df_['batch'].astype(str).isin(
                    {'b001', 'b001g', 'b003', 'b003a', 'd1028', 'd1029', 'd1030', 'pilot', 'pilot2', 'pilot3', 'pilotpro'}
                ),
                'gen_passages.csv': lambda df_: df_['batch'].astype(str).isin(
                    {f'b{i}' for i in (1, 2, *range(5, 16))} | {f'v2b{i:02d}' for i in range(1, 21)}
                ),
                'passages_clean.csv': lambda df_: pd.to_numeric(df_['dataset_version_added'], errors='coerce').isin([1, 2, 4, 5]),
            }.get(os.path.basename(f))
            if _pin is not None:
                try:
                    d = d[_pin(d)]
                except KeyError as _e:
                    print('extra-passage pin skipped for', f, repr(_e), flush=True)
            if finish_col and finish_col in d:
                d = d[d[finish_col].eq('stop')]
            if f.endswith('ntl_gpt_passages.csv'):
                d['prompt_id'] = d['source_prompt_id']
            d = d.rename(columns={label_col: 'model'})[['prompt_id', 'model', 'text']].copy()
            d['prompt_id'] = ('pv_' if f.endswith('passages_clean.csv') else '') + d['prompt_id'].astype(str)
            parts.append(d)
    for f in input_glob('**/ntl_open_pool.parquet')[:1]:
        try:
            d_op = pd.read_parquet(f, columns=['prompt_group', 'model', 'text']).rename(columns={'prompt_group': 'prompt_id'})
            d_op['prompt_id'] = 'op_' + d_op['prompt_id'].astype(str)
            parts.append(d_op)
        except Exception as _op_err:
            print('  [open-pool prompt_group skipped]', repr(_op_err), flush=True)
    if not parts:
        return pd.DataFrame(columns=['prompt_id', 'model', 'text'])
    x = pd.concat(parts, ignore_index=True)
    x = x[x['model'].isin(LABELS)].copy()
    x['text'] = x['text'].astype(str).map(lambda t: re.sub(r'\s+', ' ', re.sub(r'^\*\*(.*)\*\*$', r'\1', t.strip())).strip())
    x = x[x['text'].str.split().str.len().between(30, 300)].drop_duplicates(subset=['model', 'text'])
    x = x.drop_duplicates(subset=['prompt_id', 'model'])
    x = x[x.groupby('prompt_id')['model'].transform('nunique') >= EXTRA_MIN_LABELS].reset_index(drop=True)
    return x


def fit_svc(X, labels, C=0.5, **kw):
    return LinearSVC(C=C, random_state=42, max_iter=4000).fit(X, labels, **kw)


_ENABLE_LEGACY_PHASE2 = os.environ.get('NTL_ENABLE_LEGACY_PHASE2') == '1'
_svc_openpool_root = None if _IS_AB_GPU_CHILD else (_find_openpool_svc_root() if _ENABLE_LEGACY_PHASE2 else None)
_svc4_joblib_root = None if _IS_AB_GPU_CHILD else (_find_svc4_joblib_root() if os.environ.get('NTL_USE_SVC4_JOBLIB') == '1' else None)
_svc_rare_root = None if _IS_AB_GPU_CHILD else (_find_rare1516_svc_root() if _ENABLE_LEGACY_PHASE2 else None)
_svc_v4n_root = None if _IS_AB_GPU_CHILD else _find_svc_v4n_root()
_svc_ours2_root = None if _IS_AB_GPU_CHILD else _find_svc_ours2_root()
_HAS_PREFIT_DUAL_SVC = (_svc_v4n_root is not None) or (_svc_ours2_root is not None)
_pool_v5_hits = [] if _IS_AB_GPU_CHILD else input_glob('**/nlm_pool_v5.parquet')
_open_pool_hits = [] if _IS_AB_GPU_CHILD else input_glob('**/ntl_open_pool.parquet')
_matched_clean_hits = [] if _IS_AB_GPU_CHILD else input_glob('**/nlm_matched_clean.parquet')
_pool_hits = [] if _IS_AB_GPU_CHILD else (
    _open_pool_hits
    or _pool_v5_hits
    or input_glob('**/pool_v4.parquet')
    or input_glob('**/quality_pool_public.parquet')
    or input_glob('**/nlm_pool_v2.parquet')
    or input_glob('**/pool_v1.parquet')
)

if _IS_AB_GPU_CHILD or not ENABLE_BRANCH_B or NTL660_PREFIT_ROOT is not None:
    EXTRA = pd.DataFrame(columns=['prompt_id', 'model', 'text'])
    EX_T, EX_Y, EX_G = [], np.empty(0, dtype=int), np.empty(0, dtype=object)
else:
    EXTRA = load_extra_passages()
    EX_T, EX_Y, EX_G = EXTRA['text'].tolist(), EXTRA['model'].map(LAB2I).to_numpy(dtype=int), EXTRA['prompt_id'].to_numpy(dtype=object)
    print(f'extra passages: {len(EXTRA)} rows, {EXTRA["prompt_id"].nunique()} prompts', flush=True)


def extra_sample_weights():
    n_tr, n_ex = np.bincount(y, minlength=K).astype(float), np.bincount(EX_Y, minlength=K).astype(float)
    w_tr = np.where(n_ex[y] > 0, 1.0 - EXTRA_SHARE, 1.0)
    w_ex = EXTRA_SHARE * n_tr[EX_Y] / np.maximum(n_ex[EX_Y], 1.0)
    return np.concatenate([w_tr, w_ex])


if _IS_AB_GPU_CHILD or not ENABLE_BRANCH_B:
    grams, X_tr, X_ex, X_te = None, None, None, None
elif NTL660_PREFIT_ROOT is not None:
    grams, X_tr, X_ex, X_te = None, None, None, None
    _r_style = _Ntl660Readout(NTL660_PREFIT_ROOT / 'comp' / 'stylegram')
    _X_style = _r_style.matrix(TE)
    _d_style, _cls_style = _r_style.raw(_X_style, 'plain')
    assert _cls_style.tolist() == list(range(len(LABELS)))
    P_style = softmax_rows(_d_style)
    G_style = normalised_content_groups(TE)
    rows_style = eligible(G_style)
    describe_groups('stylegram groups', G_style)
    if rows_style.any():
        _d_twin, _ = _r_style.raw(sparse_group_centre(_X_style[rows_style], G_style[rows_style]), 'twin')
        P_style[rows_style] = softmax_rows(_d_twin)
    add_member('stylegram', P_style)
    del _r_style, _X_style, _d_style, P_style
elif STYLE_PREFIT_ROOT is not None:
    grams, X_tr, X_ex, X_te = None, None, None, None
    X_te_style = _style_matrix_prefit(STYLE_PREFIT_ROOT, TE)
    P_style = _linear_probability_npz(STYLE_PREFIT_ROOT / 'plain.npz', X_te_style)
    G_style = normalised_content_groups(TE)
    rows_style = eligible(G_style)
    describe_groups('stylegram groups', G_style)
    if rows_style.any():
        P_style[rows_style] = _linear_probability_npz(
            STYLE_PREFIT_ROOT / 'twin.npz', sparse_group_centre(X_te_style[rows_style], G_style[rows_style])
        )
    add_member('stylegram', P_style)
    del X_te_style, P_style
else:
    grams = StyleGrams().fit(TR + EX_T)
    X_tr, X_ex, X_te = grams.transform(TR), grams.transform(EX_T) if len(EX_T) else None, grams.transform(TE)
    if X_ex is not None:
        svc_plain = fit_svc(vstack([X_tr, X_ex]).tocsr(), np.concatenate([y, EX_Y]), sample_weight=extra_sample_weights())
    else:
        svc_plain = fit_svc(X_tr, y)
    P_style = svc_probs(svc_plain, X_te)

    X_tr_c = sparse_group_centre(X_tr, PROMPT)
    if X_ex is not None:
        svc_centred = fit_svc(
            vstack([X_tr_c, sparse_group_centre(X_ex, EX_G, GROUP_MIN, 10 ** 6)]).tocsr(),
            np.concatenate([y, EX_Y]),
            sample_weight=extra_sample_weights(),
        )
    else:
        svc_centred = fit_svc(X_tr_c, y)
    G_style = normalised_content_groups(TE)
    rows_style = eligible(G_style)
    describe_groups('stylegram groups', G_style)
    if rows_style.any():
        P_style[rows_style] = svc_probs(svc_centred, sparse_group_centre(X_te[rows_style], G_style[rows_style]))
    if TINY:
        st_idx, st_g = self_test_rows()
        acc = np.mean(svc_centred.classes_[svc_centred.decision_function(sparse_group_centre(X_tr[st_idx], st_g)).argmax(1)] == y[st_idx])
        print(f'  centred stylegram self-test on {len(st_idx)} training rows (seen in training): acc {acc:.2f}', flush=True)
    add_member('stylegram', P_style)
    del X_tr_c, svc_plain, svc_centred, P_style


# ---- Branch A: Lexical & Distortion Members (`ntl666-prefit` in 0.683 mode (`svc4=12.0, tfidf=0.25, distort=0.10`), or live Open Pool fallback)
_USE_TRIPLE_SVC = (not HAS_NATIVE_QWEN8 or os.environ.get('NTL_ENABLE_TRIPLE_SVC') == '1') and _HAS_PREFIT_DUAL_SVC
_W_SVC_MAIN = ((4.000 if _USE_TRIPLE_SVC else 12.000) if (_open_pool_hits or NTL666_PREFIT_ROOT is not None) else 1.500) if HAS_V5_ADAPTERS else 1.000
_EXTRA_CLEAN_DF = pd.DataFrame(columns=['text', 'model'])
_OPEN_POOL_CLEAN_DF = None
if HAS_V5_ADAPTERS and NTL666_PREFIT_ROOT is not None:
    for _key666, _vname666, _w666 in [('svc4', 'svc4', _W_SVC_MAIN), ('tfidf', 'tfidf_v31', 0.250), ('distort', 'distort_v31', 0.100)]:
        _r666 = _Ntl660Readout(NTL666_PREFIT_ROOT / 'core' / _key666)
        _sc666, _cls666 = _r666.scores(TE)
        assert _cls666.tolist() == list(range(len(LABELS)))
        add_branch_a(_vname666, log_softmax_rows(_sc666), weight=_w666, is_logprob=True)
        del _r666, _sc666
    gc.collect()
elif _open_pool_hits:
    try:
        _op_raw = pd.read_parquet(_open_pool_hits[0])
        if 'flag_train_prompt_regen' in _op_raw.columns:
            _op_raw = _op_raw[~_op_raw['flag_train_prompt_regen'].astype(bool)].copy()
        if 'gen_reasoning' in _op_raw.columns:
            # Open Pool v14 fidelity finding (Discussion 752766): real `kimi-k3` was generated with `gen_reasoning == 'high'`
            _op_raw = _op_raw[(_op_raw['model'] != 'kimi-k3') | (_op_raw['gen_reasoning'].astype(str) == 'high')].copy()
        _op_raw = _op_raw[_op_raw['model'].isin(LABELS)].copy()
        _op_raw['text'] = _op_raw['text'].fillna('').astype(str)
        _OPEN_POOL_CLEAN_DF = _op_raw[['text', 'model']].copy()
        print(f'[Branch A] Loaded Clean Open Pool ({os.path.basename(_open_pool_hits[0])}): {len(_OPEN_POOL_CLEAN_DF)} rows (svc_w={_W_SVC_MAIN:.1f})', flush=True)
        if 'match_weight' in _op_raw.columns:
            def _draw_by_match_weight(g, n):
                w = np.nan_to_num(g['match_weight'].to_numpy(dtype=np.float64))
                w = np.where(w > 0, w, 1e-12)
                idx = np.random.RandomState(0).choice(len(g), size=n, replace=False, p=w / w.sum()).astype(np.intp)
                return g.take(idx)
            if _matched_clean_hits:
                _mix_counts = pd.read_parquet(_matched_clean_hits[0], columns=['model'])['model'].value_counts()
            else:
                _mix_counts = pd.Series({m: 1358 for m in LABELS})
            _ex_drawn = pd.concat(
                [_draw_by_match_weight(g, min(len(g), int(1 * _mix_counts.get(m, 0)))) for m, g in _op_raw.groupby('model')],
                ignore_index=True,
            )
            _seen_tr = {_norm_text_key(t) for t in TR}
            _keep_ec = []
            for _t in _ex_drawn['text'].values:
                _k = _norm_text_key(_t)
                _ok = bool(_k) and _k not in _seen_tr
                _keep_ec.append(_ok)
                if _ok:
                    _seen_tr.add(_k)
            _EXTRA_CLEAN_DF = _ex_drawn.loc[_keep_ec, ['text', 'model']].reset_index(drop=True)
            print(f'[Branch A] Drawn 1x typography-matched Open Pool external rows: {len(_EXTRA_CLEAN_DF)} deduplicated rows', flush=True)
        del _op_raw
    except Exception as _op_load_err:
        print(f'  [open_pool load warning] {_op_load_err}', flush=True)

if NTL666_PREFIT_ROOT is None and len(_EXTRA_CLEAN_DF) == 0 and _matched_clean_hits:
    try:
        _ec = pd.read_parquet(_matched_clean_hits[0])
        _ec = _ec[_ec['model'].isin(LABELS)][['text', 'model']].copy()
        _ec['text'] = _ec['text'].fillna('').astype(str)
        _seen_tr = {_norm_text_key(t) for t in TR}
        _keep_ec = []
        for _t in _ec['text'].values:
            _k = _norm_text_key(_t)
            _ok = bool(_k) and _k not in _seen_tr
            _keep_ec.append(_ok)
            if _ok:
                _seen_tr.add(_k)
        _EXTRA_CLEAN_DF = _ec.loc[_keep_ec].reset_index(drop=True)
        print(f'[Branch A] Loaded nlm_matched_clean fallback: {len(_EXTRA_CLEAN_DF)} deduplicated rows', flush=True)
    except Exception as _ec_err:
        print(f'  [nlm_matched_clean warning] {_ec_err}', flush=True)

if NTL666_PREFIT_ROOT is None and HAS_V5_ADAPTERS and len(_EXTRA_CLEAN_DF) > 0:
    # V31 / 0.668 recipe: per-passage `tfidf` (w=0.25) and Stamatatos topic-masked `distort` (w=0.10) on train + matched external rows
    try:
        import collections
        _fit_t_v31 = np.concatenate([np.asarray(TR, dtype=object), _EXTRA_CLEAN_DF['text'].astype(str).values])
        _fit_y_v31 = np.concatenate([y, _EXTRA_CLEAN_DF['model'].map(LAB2I).values.astype(int)])
        _fit_w_v31 = np.concatenate([np.ones(len(TR), dtype=np.float32), np.full(len(_EXTRA_CLEAN_DF), 0.5, dtype=np.float32)])
        _mats_tr, _mats_te = [], []
        for _kw in [
            dict(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=60000),
            dict(token_pattern=r'\w+|[^\w\s]', ngram_range=(1, 2), min_df=3, max_features=30000),
        ]:
            _v = TfidfVectorizer(sublinear_tf=True, lowercase=False, **_kw).fit(_fit_t_v31)
            _mats_tr.append(_v.transform(_fit_t_v31))
            _mats_te.append(_v.transform(TE))
        _lp_tfidf = LogisticRegression(C=20, max_iter=3000).fit(
            hstack(_mats_tr).tocsr(), _fit_y_v31, sample_weight=_fit_w_v31
        ).predict_log_proba(hstack(_mats_te).tocsr())
        add_branch_a('tfidf_v31', _lp_tfidf, weight=0.250, is_logprob=True)
        del _mats_tr, _mats_te

        _wre = re.compile(r"[A-Za-z’']+")
        _cnt = collections.Counter(w.lower() for t in _fit_t_v31 for w in _wre.findall(t))
        _keep_w = {w for w, _ in _cnt.most_common(100)}
        _dist_fn = lambda arr: [_wre.sub(lambda m_: m_.group(0) if m_.group(0).lower() in _keep_w else '*', t) for t in arr]
        _Dtr, _Dte = _dist_fn(_fit_t_v31), _dist_fn(TE)
        _vs_d = [
            TfidfVectorizer(sublinear_tf=True, lowercase=False, analyzer='char', ngram_range=(2, 6), min_df=2),
            TfidfVectorizer(sublinear_tf=True, lowercase=True, token_pattern=r'[^\s]+', ngram_range=(1, 3), min_df=2),
        ]
        _Xa_d = hstack([v_.fit_transform(_Dtr) for v_ in _vs_d]).tocsr()
        _Xb_d = hstack([v_.transform(_Dte) for v_ in _vs_d]).tocsr()
        _lp_dist = LogisticRegression(C=10, max_iter=3000).fit(
            _Xa_d, _fit_y_v31, sample_weight=_fit_w_v31
        ).predict_log_proba(_Xb_d)
        add_branch_a('distort_v31', _lp_dist, weight=0.100, is_logprob=True)
        del _Dtr, _Dte, _vs_d, _Xa_d, _Xb_d, _fit_t_v31, _fit_y_v31, _fit_w_v31
        gc.collect()
    except Exception as _v31_err:
        print(f'  [V31 tfidf/distort skipped] {_v31_err}', flush=True)

_lp_svc_v5 = None
if NTL666_PREFIT_ROOT is not None and HAS_V5_ADAPTERS:
    pass
elif _svc4_joblib_root is not None and _OPEN_POOL_CLEAN_DF is None:
    print(f'[Branch A] Loading pre-fitted 120k V5 SVC4 from {_svc4_joblib_root}...', flush=True)
    _d_v5 = _score_svc4_joblib(_svc4_joblib_root, TE).astype(np.float64)
    _lp_svc_v5 = log_softmax_rows(_d_v5)
elif _OPEN_POOL_CLEAN_DF is not None or _pool_v5_hits:
    # Fit source-weighted deduplicated 4-view `svc4` on `train.csv` (1.0) + `_EXTRA_CLEAN_DF` (0.5) + Open Pool v11/v13 (0.35)
    # Matching `omerfarukmerey/0-668-verifier-matched-rows-pool-prompts` (`svc_w = 12.0`).
    _parts_svc = []
    _off_df = pd.DataFrame({'text': TR, 'model': train['model'].values, '_srcw': 1.0})
    _parts_svc.append(_off_df)
    _seen_svc = {_norm_text_key(t) for t in TR}
    if len(_EXTRA_CLEAN_DF) > 0:
        _ec_s = _EXTRA_CLEAN_DF.copy()
        _ec_s['_srcw'] = 0.50
        _keep_e = []
        for _t in _ec_s['text'].values:
            _k = _norm_text_key(_t)
            _ok = bool(_k) and _k not in _seen_svc
            _keep_e.append(_ok)
            if _ok:
                _seen_svc.add(_k)
        _ec_s = _ec_s.loc[_keep_e].copy()
        _parts_svc.append(_ec_s)
    if _OPEN_POOL_CLEAN_DF is not None:
        _pdf_list = [_OPEN_POOL_CLEAN_DF.copy()]
    else:
        _pdf_raw = pd.read_parquet(_pool_v5_hits[0])
        _pdf_raw = _pdf_raw[_pdf_raw['model'].isin(LABELS)][['text', 'model']].copy()
        _pdf_raw['text'] = _pdf_raw['text'].fillna('').astype(str)
        _pdf_list = [_pdf_raw]
    for _pdf in _pdf_list:
        if TINY and os.environ.get('KAGGLE_IS_COMPETITION_RERUN') is None and len(_pdf) > 25000:
            _pdf = _pdf.sample(25000, random_state=0).reset_index(drop=True)
        _keep_p = []
        for _t in _pdf['text'].values:
            _k = _norm_text_key(_t)
            _ok = bool(_k) and _k not in _seen_svc
            _keep_p.append(_ok)
            if _ok:
                _seen_svc.add(_k)
        _pdf = _pdf.loc[_keep_p].copy()
        _pdf['_srcw'] = 0.35
        _parts_svc.append(_pdf)
    _fitdf_svc = pd.concat(_parts_svc, ignore_index=True)
    _fit_texts = _fitdf_svc['text'].astype(str).tolist()
    _fit_y = _fitdf_svc['model'].map(LAB2I).to_numpy(dtype=int)
    _fit_sw = _fitdf_svc['_srcw'].to_numpy(dtype=float)
    print(f'[Branch A] Fitting source-weighted 0.668 SVC4 (w={_W_SVC_MAIN:.1f}) on {len(_fit_texts)} deduplicated rows (official={len(TR)}, extra_clean={len(_EXTRA_CLEAN_DF)})...', flush=True)
    _A_mat, _B_mat = [], []
    for _anz, _view, _ngr, _maxf, _w in StyleGrams.VIEWS:
        _opts = dict(analyzer=_anz, ngram_range=_ngr, lowercase=False, sublinear_tf=True, min_df=2, max_features=_maxf, dtype=np.float32)
        if _anz == 'word':
            _opts['token_pattern'] = r"(?u)\b\w+\b|[^\w\s]"
        _vec = TfidfVectorizer(**_opts)
        _A_mat.append(_vec.fit_transform([_view(t) for t in _fit_texts]) * _w)
        _B_mat.append(_vec.transform([_view(t) for t in TE]) * _w)
    _svc4 = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight='balanced').fit(
        hstack(_A_mat, format='csr'), _fit_y, sample_weight=_fit_sw
    )
    _d_svc4 = _svc4.decision_function(hstack(_B_mat, format='csr'))
    _lp_svc_v5 = log_softmax_rows(_d_svc4)
    del _parts_svc, _fitdf_svc, _fit_texts, _fit_y, _fit_sw, _A_mat, _B_mat, _svc4, _d_svc4, _OPEN_POOL_CLEAN_DF
    gc.collect()

if NTL666_PREFIT_ROOT is not None and HAS_V5_ADAPTERS:
    pass
elif _svc_openpool_root is not None:
    print(f'[Branch A] Loading pre-fitted 255k Open-Pool SVC from {_svc_openpool_root}...', flush=True)
    _d_op = cached_svc_logits(_svc_openpool_root, TE).astype(np.float64)
    _lp_op = log_softmax_rows(_d_op)
    if _lp_svc_v5 is not None:
        # Blend 75% V31/OpenPool-v10 SVC4 (w=1.125) + 25% pre-fitted 255k Open-Pool SVC4 (w=0.375) inside single `svc4` slot (Version 14 `0.658` recipe)
        _lp_svc_comb = 0.75 * _lp_svc_v5 + 0.25 * _lp_op
        add_branch_a('svc4', _lp_svc_comb, weight=_W_SVC_MAIN, is_logprob=True)
    else:
        add_branch_a('svc4', _lp_op, weight=_W_SVC_MAIN, is_logprob=True)
    gc.collect()
elif _lp_svc_v5 is not None:
    if _svc_rare_root is not None:
        _d_rare = cached_svc_logits(_svc_rare_root, TE).astype(np.float64)
        _lp_svc_v5 = 0.85 * _lp_svc_v5 + 0.15 * log_softmax_rows(_d_rare)
    add_branch_a('svc4', _lp_svc_v5, weight=_W_SVC_MAIN, is_logprob=True)
    gc.collect()
elif _svc_rare_root is not None:
    print(f'[Branch A] Loading pre-fitted rare-class SVC from {_svc_rare_root}...', flush=True)
    _d_rare = cached_svc_logits(_svc_rare_root, TE).astype(np.float64)
    add_branch_a('rare1516_svc', log_softmax_rows(_d_rare), weight=_W_SVC_MAIN, is_logprob=True)
    del _d_rare
    gc.collect()
elif _pool_hits:
    _pool_file = _pool_hits[0]
    _is_v4 = 'pool_v4' in _pool_file or 'quality_pool' in _pool_file or 'nlm_pool_v2' in _pool_file
    _w_svc_pool = _W_SVC_MAIN if _is_v4 else 1.021
    _pool_tag = 'svc_pool_v4' if _is_v4 else 'svc_pool_v1'
    _pool_df = pd.read_parquet(_pool_file)
    _pool_df = _pool_df[_pool_df['model'].isin(LABELS)].reset_index(drop=True)
    _pool_df = _append_glm_kimi_pool(_pool_df)
    print(f'[Branch A] Fitting Pool StyleGrams SVC ({_pool_tag}) on {len(TR)} official + {len(_pool_df)} pool rows ({os.path.basename(_pool_file)})...', flush=True)
    _fit_texts = TR + _pool_df['text'].astype(str).tolist()
    _fit_y = np.r_[y, _pool_df['model'].map(LAB2I).to_numpy(dtype=int)]
    _A_mat, _B_mat = [], []
    for _anz, _view, _ngr, _maxf, _w in StyleGrams.VIEWS:
        _opts = dict(analyzer=_anz, ngram_range=_ngr, lowercase=False, sublinear_tf=True, min_df=2, max_features=_maxf, dtype=np.float32)
        if _anz == 'word':
            _opts['token_pattern'] = r"(?u)\b\w+\b|[^\w\s]"
        _vec = TfidfVectorizer(**_opts)
        _A_mat.append(_vec.fit_transform([_view(t) for t in _fit_texts]) * _w)
        _B_mat.append(_vec.transform([_view(t) for t in TE]) * _w)
    _svc_pool = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight='balanced').fit(hstack(_A_mat, format='csr'), _fit_y)
    _P_svc_pool = full_prob(softmax_rows(_svc_pool.decision_function(hstack(_B_mat, format='csr'))), _svc_pool.classes_)
    add_branch_a(_pool_tag, _P_svc_pool, weight=_w_svc_pool)
    del _pool_df, _fit_texts, _fit_y, _A_mat, _B_mat, _svc_pool, _P_svc_pool
    gc.collect()
elif len(EX_T) > 0 and X_tr is not None:
    _svc_bal = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight='balanced').fit(
        vstack([X_tr, X_ex]).tocsr(), np.concatenate([y, EX_Y])
    )
    add_branch_a('svc_pool_fallback', svc_probs(_svc_bal, X_te), weight=1.000)
    del _svc_bal

# ---- 0.673 / 0.675 Dual / Triple Pre-Fit 4-View SVCs (`nuridudak/ntl-svc-prefit-pool-v4n` + `areebbb/ntl-svc-ours-pool13`)
#      Skipped when `HAS_NATIVE_QWEN8` is True (`0.681 / 0.682 / 0.683` contract: `additional_sparse = []`, `primary_svc_weight = 12.0`).
if HAS_V5_ADAPTERS and _USE_TRIPLE_SVC:
    _both_prefit_svc = (_svc_v4n_root is not None) and (_svc_ours2_root is not None)
    if _svc_v4n_root is not None:
        try:
            _w_v4n = 3.000 if _both_prefit_svc else 6.000
            print(f'[Branch A] Loading pre-fitted SVC v4n from {_svc_v4n_root} (w={_w_v4n:.1f})...', flush=True)
            _d_v4n = cached_svc_logits(_svc_v4n_root, TE).astype(np.float64)
            add_branch_a('ours_svc4n', log_softmax_rows(_d_v4n), weight=_w_v4n, is_logprob=True)
            del _d_v4n
        except Exception as _v4n_err:
            print(f'  [ours_svc4n skipped] {_v4n_err}', flush=True)
    if _svc_ours2_root is not None:
        try:
            _w_ours2 = 3.000 if _both_prefit_svc else 6.000
            print(f'[Branch A] Loading pre-fitted SVC ours_pool13 from {_svc_ours2_root} (w={_w_ours2:.1f})...', flush=True)
            _d_ours2 = cached_svc_logits(_svc_ours2_root, TE).astype(np.float64)
            add_branch_a('ours_svc2', log_softmax_rows(_d_ours2), weight=_w_ours2, is_logprob=True)
            del _d_ours2
        except Exception as _ours2_err:
            print(f'  [ours_svc2 skipped] {_ours2_err}', flush=True)


def family_gate(texts, labels, classes, C, sample_weight=None, balanced=False):
    g = StyleGrams().fit(texts)
    svc = LinearSVC(C=C, class_weight='balanced' if balanced else None, random_state=42, max_iter=4000).fit(
        g.transform(texts), labels, sample_weight=sample_weight
    )
    assert list(svc.classes_) == list(classes)
    d = svc.decision_function(g.transform(TE))
    return np.column_stack([-d, d]) if len(classes) == 2 else d


GATES = {}
if not SMOKE and NTL660_PREFIT_ROOT is not None:
    for fam in ('claude', 'gpt', 'gemini', 'glm'):
        _g_ro = _Ntl660Readout(NTL660_PREFIT_ROOT / 'comp' / 'gates' / fam)
        _d_g, _cls_g = _g_ro.scores(TE)
        assert _cls_g.tolist() == list(FAMILY_IDX[fam])
        GATES[fam] = _d_g
        del _g_ro
elif not SMOKE and len(EX_T) > 0:
    api_claude = input_glob('**/ntl_extra_passages_claude.csv')
    if api_claude:
        api = pd.read_csv(api_claude[0])
        m = np.isin(y, FAMILY_IDX['claude'])
        GATES['claude'] = family_gate(
            [t for t, k in zip(TR, m) if k] + api['text'].astype(str).tolist(),
            np.concatenate([y[m], api['model'].map(LAB2I).to_numpy(dtype=int)]),
            FAMILY_IDX['claude'], 0.5,
        )
        print(f'claude gate: {int(m.sum())} official + {len(api)} API rows', flush=True)
        del api
    for fam, C in [('gpt', 1.0), ('gemini', 1.0), ('glm', 0.5)]:
        m, me = np.isin(y, FAMILY_IDX[fam]), np.isin(EX_Y, FAMILY_IDX[fam])
        GATES[fam] = family_gate(
            [t for t, k in zip(TR, m) if k] + [t for t, k in zip(EX_T, me) if k],
            np.concatenate([y[m], EX_Y[me]]),
            FAMILY_IDX[fam], C,
            sample_weight=np.concatenate([np.ones(int(m.sum())), np.full(int(me.sum()), 0.25)]),
            balanced=True,
        )
        print(f'{fam} gate: {int(m.sum())} official + {int(me.sum())} extra rows', flush=True)
del grams, X_tr, X_ex, X_te
if NTL660_PREFIT_ROOT is not None:
    shutil.rmtree(NTL660_PREFIT_ROOT, ignore_errors=True)
if NTL666_PREFIT_ROOT is not None:
    shutil.rmtree(NTL666_PREFIT_ROOT, ignore_errors=True)
gc.collect()


# ============================================================ 3. stylometric features + LightGBM
PUNCT = list(',.;:!?()[]"\'-') + ['—', '–', '‘', '’', '“', '”', '…', '*', '/', '%']
STOPS = sorted(ENGLISH_STOP_WORDS)
SENT_RE, WORD_RE = re.compile(r'(?<=[.!?])\s+'), re.compile(r"[A-Za-z’']+")


def stylometry(t):
    words = WORD_RE.findall(t)
    low = [w.lower() for w in words]
    nw, nc = max(len(words), 1), max(len(t), 1)
    sents = [s for s in SENT_RE.split(t.strip()) if s]
    sl = np.array([len(WORD_RE.findall(s)) for s in sents] or [0], dtype=float)
    wl = np.array([len(w) for w in words] or [0], dtype=float)
    f = [
        np.log1p(nw), len(sents), sl.mean(), sl.std(), sl.max(), sl.min(), wl.mean(), wl.std(), (wl >= 9).mean(), len(set(low)) / nw,
        sum(c.isupper() for c in t) / nc, sum(c.isdigit() for c in t) / nc, sum(ord(c) > 127 for c in t) / nc,
        t.count(', ') / nw, t.count(' and ') / nw, t.count(' but ') / nw,
        sum(1 for s in sents if s[:1].isupper() and s.split()[0].lower() in ('this', 'these', 'it', 'they')) / max(len(sents), 1),
        sum(w.endswith('ly') for w in words) / nw, sum(w.endswith('ing') for w in words) / nw, sum(w.endswith('tion') for w in words) / nw,
    ]
    f += [t.count(q) / nw for q in PUNCT]
    counts = pd.Series(low).value_counts() if low else pd.Series(dtype=float)
    f += [counts.get(s, 0) / nw for s in STOPS]
    return f


if not _IS_AB_GPU_CHILD:
    if ENABLE_BRANCH_B:
        try:
            F_te = np.array([stylometry(t) for t in TE], dtype=np.float32)
            import lightgbm as lgb
            _prefit_lgb = (PREFIT_ROOT / 'stylometry' / 'booster.txt') if PREFIT_ROOT is not None else None
            if _prefit_lgb is not None and _prefit_lgb.is_file():
                booster = lgb.Booster(model_file=str(_prefit_lgb))
                add_member('stylometry_lgb', booster.predict(F_te))
                del booster
            else:
                F_tr = np.array([stylometry(t) for t in TR], dtype=np.float32)
                booster = lgb.LGBMClassifier(
                    n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                    random_state=0, verbose=-1, n_jobs=4,
                ).fit(F_tr, y)
                add_member('stylometry_lgb', full_prob(booster.predict_proba(F_te), booster.classes_))
                del booster, F_tr
            del F_te
        except ImportError:
            print('stylometry: lightgbm unavailable, stylometry member skipped', flush=True)
        except Exception as _lgb_err:
            print(f'  [stylometry_lgb skipped] {_lgb_err}', flush=True)
    if not SMOKE:
        if HAS_BRANCH_A and not ENABLE_BRANCH_B:
            _cpu_p = softmax_rows(LOGIT_A / max(1, len(LP_A)))
        elif HAS_BRANCH_A:
            _cpu_p = 0.85 * softmax_rows(LOGIT_A / max(1, len(LP_A))) + 0.15 * softmax_rows(LOGIT)
        else:
            _cpu_p = softmax_rows(LOGIT)
        _atomic_save_submission(_cpu_p.argmax(1), tag='sec50_cpu_stack')
        del _cpu_p


# ============================================================ 4a. shared-prompt Gaussian group head (PLDA + Pairwise CRF)
DEFAULT_GAUSS = {
    "red": "wpca", "d": 256, "se_shrink": "lw", "sp_shrink": "lw",
    "lam_floor": 1e-4, "n_exact": 3, "inj": True, "iters": 5, "repel": True, "sp_scale": 1.0,
}


def _lse(A, axis=None, keepdims=False):
    m = np.max(A, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True)) + m
    if keepdims:
        return out
    return np.squeeze(out, axis=axis) if axis is not None else float(out.item())


def log_softmax(L):
    return L - _lse(L, axis=1, keepdims=True)


def _lw_shrinkage(X):
    from sklearn.covariance import ledoit_wolf_shrinkage
    return float(ledoit_wolf_shrinkage(X, assume_centered=True))


def _shrunk(S, a):
    d = S.shape[0]
    return (1 - a) * S + a * (np.trace(S) / d) * np.eye(d)


def _two_way(Z, y, pinv, G, iters=4):
    P = np.zeros((G, Z.shape[1]))
    cnt_p = np.bincount(pinv, minlength=G).astype(float)
    cls = np.unique(y)
    mu = np.zeros((K, Z.shape[1]))
    for _ in range(iters):
        R = Z - P[pinv]
        for c in cls:
            mu[c] = R[y == c].mean(0)
        R = Z - mu[y]
        P = np.zeros_like(P)
        np.add.at(P, pinv, R)
        P /= cnt_p[:, None]
    return mu, P, cnt_p


def fit_gauss(X, y, prompts, cfg=None):
    c = dict(DEFAULT_GAUSS)
    c.update(cfg or {})
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    N, D = X.shape
    pu, pinv = np.unique(np.asarray(prompts), return_inverse=True)
    G = len(pu)
    mx = X.mean(0)
    sx = X.std(0)
    sx = np.where(sx > 1e-8, sx, 1.0)
    Xs = (X - mx) / sx
    if c["red"] == "none":
        V = np.eye(D)
    else:
        if c["red"] == "wpca":
            Pm = np.zeros((G, D))
            np.add.at(Pm, pinv, Xs)
            Pm /= np.bincount(pinv)[:, None]
            R = Xs - Pm[pinv]
        elif c["red"] == "pca":
            R = Xs
        else:
            raise ValueError(c["red"])
        d = int(min(c["d"], N - G - 1, D))
        if N < D:
            w, U = np.linalg.eigh(R @ R.T)
            o = np.argsort(w)[::-1][:d]
            w, U = np.clip(w[o], 1e-12, None), U[:, o]
            V = (R.T @ U) / np.sqrt(w)
        else:
            _, _, Vt = np.linalg.svd(R, full_matrices=False)
            V = Vt[:d].T
    Z = Xs @ V
    d = Z.shape[1]
    mu, P, ng = _two_way(Z, y, pinv, G)
    E = Z - mu[y] - P[pinv]
    dof = max(N - G - len(np.unique(y)) + 1, 1)
    Se_raw = E.T @ E / dof
    ae = _lw_shrinkage(E) if c["se_shrink"] == "lw" else float(c["se_shrink"])
    Se = _shrunk(Se_raw, ae)
    Pc = P - P.mean(0)
    Sp_raw = Pc.T @ Pc / max(G - 1, 1) - np.mean(1.0 / ng) * Se_raw
    ap = _lw_shrinkage(Pc) if c["sp_shrink"] == "lw" else float(c["sp_shrink"])
    tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se))
    Sp = (1 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)
    Sp *= c["sp_scale"]
    L = np.linalg.cholesky(Se)
    Li = np.linalg.inv(L)
    M = Li @ Sp @ Li.T
    M = 0.5 * (M + M.T)
    lam, Q = np.linalg.eigh(M)
    lam = np.clip(lam, c["lam_floor"], None)
    A = Q.T @ Li
    W_proj = V @ A.T
    return {
        "mx": mx, "sx": sx, "W": W_proj, "m": mu @ A.T, "lam": lam, "T1": 1.0, "Tg": 1.0,
        "info": {"d": int(d), "a_e": round(ae, 4), "a_p": round(ap, 4), "lam_pct": np.round(np.percentile(lam, [5, 50, 95, 100]), 3).tolist()},
        "cfg": c,
    }


def transform_gauss(X, prm):
    return ((np.asarray(X, dtype=np.float64) - prm["mx"]) / prm["sx"]) @ prm["W"]


_MASK = {}


def _inj_mask(n, C):
    if (n, C) not in _MASK:
        grids = np.meshgrid(*[np.arange(C)] * n, indexing="ij")
        bad = np.zeros([C] * n, bool)
        for i, j in itertools.combinations(range(n), 2):
            bad |= grids[i] == grids[j]
        _MASK[(n, C)] = bad
    return _MASK[(n, C)]


def singleton_ll(U, m, lam):
    R = U[:, None, :] - m[None]
    return -0.5 * (R ** 2 / (1 + lam)).sum(-1)


def joint_terms(U, m, lam):
    n = len(U)
    gam = lam / (1 + n * lam)
    R = U[:, None, :] - m[None]
    a = -0.5 * (R ** 2 * (1 - gam)).sum(-1)
    G = R * np.sqrt(gam)
    B = np.einsum("icd,jed->ijce", G, G)
    return a, B


def joint_table(a, B):
    n, C = a.shape
    Q = np.zeros([C] * n)
    for i in range(n):
        sh = [1] * n
        sh[i] = C
        Q = Q + a[i].reshape(sh)
    for i, j in itertools.combinations(range(n), 2):
        sh = [1] * n
        sh[i] = C
        sh[j] = C
        Q = Q + B[i, j].reshape(sh)
    return Q


def exact_marginals(Q, T=1.0, inj=True):
    n = Q.ndim
    C = Q.shape[0]
    Qt = Q / T
    if inj and n >= 2:
        Qt = np.where(_inj_mask(n, C), -np.inf, Qt)
    lz = _lse(Qt)
    out = np.empty((n, C))
    for i in range(n):
        ax = tuple(k for k in range(n) if k != i)
        out[i] = (_lse(Qt, axis=ax) if ax else Qt) - lz
    return out


def em_marginals(U, m, lam, T=1.0, iters=5, repel=False, q0=None):
    n = len(U)
    v = lam / (1 + (n - 1) * lam)
    L = singleton_ll(U, m, lam) / T if q0 is None else np.log(np.clip(q0, 1e-300, None))
    q = np.exp(log_softmax(L))
    for _ in range(iters):
        s = U - q @ m
        S = s.sum(0)
        Pm = (S[None] - s) * v
        R = U[:, None, :] - Pm[:, None, :] - m[None]
        L = -0.5 * (R ** 2 / (1 + v)).sum(-1) / T
        if repel:
            lo = np.log(np.clip(1 - q, 1e-6, None))
            L = L + (lo.sum(0)[None] - lo)
        q = np.exp(log_softmax(L))
    return log_softmax(L)


LAM_DIFF = 1000000.0


def lam_g(prm, cfg=None):
    c = dict(prm.get("cfg", DEFAULT_GAUSS))
    c.update(cfg or {})
    return np.full_like(prm["lam"], LAM_DIFF) if c.get("diff") else prm["lam"]


def group_logpost(U, prm, T1=None, Tg=None, cfg=None):
    c = dict(prm.get("cfg", DEFAULT_GAUSS))
    c.update(cfg or {})
    n = len(U)
    lg = lam_g(prm, cfg)
    T1 = prm["T1"] if T1 is None else T1
    Tg = prm["Tg"] if Tg is None else Tg
    if n == 1:
        return log_softmax(singleton_ll(U, prm["m"], prm["lam"]) / T1)
    if n <= c["n_exact"]:
        a, B = joint_terms(U, prm["m"], lg)
        return exact_marginals(joint_table(a, B), Tg, c["inj"])
    return em_marginals(U, prm["m"], lg, Tg, c["iters"], c["repel"])


def gauss_scores(X_pool, lab, prm, T1=None, Tg=None, cfg=None, U=None):
    U = transform_gauss(X_pool, prm) if U is None else U
    lab = np.asarray(lab)
    n = len(U)
    out = np.empty((n, prm["m"].shape[0]))
    sizes = np.bincount(lab)
    s1 = sizes[lab] == 1
    T1 = prm["T1"] if T1 is None else T1
    if s1.any():
        out[s1] = log_softmax(singleton_ll(U[s1], prm["m"], prm["lam"]) / T1)
    for g in np.where(sizes >= 2)[0]:
        ii = np.where(lab == g)[0]
        out[ii] = group_logpost(U[ii], prm, T1, Tg, cfg)
    return out


def coupling_tables(U, lab, prm, nmax=3):
    """Pairwise Woodbury coupling Psi(c) beyond independent singletons for detected groups of size 2..nmax."""
    lab = np.asarray(lab)
    sizes = np.bincount(lab)
    out = {}
    lg = prm["lam"]
    for gl in np.where((sizes >= 2) & (sizes <= nmax))[0]:
        ii = np.where(lab == gl)[0]
        a, B = joint_terms(U[ii], prm["m"], lg)
        out[int(gl)] = (ii, joint_table(a - singleton_ll(U[ii], prm["m"], lg), B) / prm["Tg"])
    return out


def crf_scores(unary, couplings, n_rows, t=1.0, beta=0.18):
    """Exact stack-level pairwise CRF log marginals for detected groups of size 2..3 under at-most-once constraint."""
    out = log_softmax(unary / t)
    if not couplings:
        return out
    for gl, (ii, _) in couplings[0].items():
        Q = joint_table(unary[ii] / t, np.zeros((len(ii), len(ii), K, K)))
        for cv in couplings:
            if gl in cv:
                Q = Q + beta * cv[gl][1]
        out[ii] = exact_marginals(Q, 1.0, True)
    return out


# ============================================================ 4b. frozen models: plain heads, centred twins, Gaussian group heads
if not SMOKE:
    from transformers import AutoConfig, AutoModel, AutoTokenizer
CACHED_PARTS = {}


def _read_cfg_cached(cfg_path):
    if cfg_path not in _PARSED_CONFIGS:
        try:
            with open(cfg_path) as _fp:
                _PARSED_CONFIGS[cfg_path] = json.load(_fp)
        except Exception:
            _PARSED_CONFIGS[cfg_path] = None
    return _PARSED_CONFIGS[cfg_path]


def find_checkpoint(model_type, hidden=None, dir_name=None):
    candidates = ALL_CONFIG_JSONS if ALL_CONFIG_JSONS else sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
    matches = []
    for cfg in candidates:
        if any(skip in cfg.lower() for skip in ('/recovered_legacy/', 'qwen-3-embedding', 'qwen3-embedding', 'ntl-native-q8')):
            continue
        if dir_name and not cfg.endswith(f'/{dir_name}/config.json'):
            continue
        c = _read_cfg_cached(cfg)
        if not isinstance(c, dict):
            continue
        if dir_name or (c.get('model_type') == model_type and (hidden is None or c.get('hidden_size') == hidden)):
            d = os.path.dirname(cfg)
            if glob.glob(d + '/*.safetensors') or glob.glob(d + '/*.bin'):
                matches.append(d)
    if not matches:
        return None
    if model_type == 'qwen3':
        base_matches = [m for m in matches if '-base' in m.lower()]
        if base_matches:
            return base_matches[0]
    return matches[0]


def load_truncated_decoder(path, keep, dtype):
    cfg = AutoConfig.from_pretrained(path)
    cfg.num_hidden_layers = keep
    if getattr(cfg, 'layer_types', None):
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, dtype=dtype)
    if DEV == 'cuda':
        kw['device_map'] = 'auto'
    return AutoModel.from_pretrained(path, **kw).eval()


def style_token_mask(tok, style_key=None):
    if style_key and PREFIT_ROOT is not None:
        mpath = PREFIT_ROOT / 'style_token_masks' / f'{style_key}.npy'
        if mpath.is_file():
            mask = np.load(mpath, allow_pickle=False)
            if mask.dtype == np.bool_ and mask.shape == (len(tok),):
                return torch.from_numpy(mask)
    pieces = [tok.decode([i]) for i in range(len(tok))]
    return torch.tensor([(p.strip().lower() in ENGLISH_STOP_WORDS) or bool(re.fullmatch(r'\s*[^\w\s]+\s*', p)) for p in pieces])


@torch.no_grad() if torch is not None else (lambda f: f)
def pooled_states(model, tok, texts, parts, decoder, bs, max_len=512, style_key=None):
    H = model.config.hidden_size
    out = {f'L{L}_{pool}': np.zeros((len(texts), H), dtype=np.float32) for L, pool in parts}
    smask = style_token_mask(tok, style_key=style_key) if any(pool == 'style' for _, pool in parts) else None
    dev = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    retried = 0

    def _run_sub_batch(sub_idx):
        nonlocal retried
        if decoder:
            batch = [(tok.bos_token or '') + texts[i] for i in sub_idx]
            batch = [text if text else (tok.eos_token or ' ') for text in batch]
            enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to(dev)
        else:
            enc = tok([texts[i] for i in sub_idx], return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(dev)
        hs = model(**enc, output_hidden_states=True).hidden_states
        if decoder and not all(torch.isfinite(hs[L]).all() for L, _ in parts):
            retried += 1
            try:
                model.to(torch.bfloat16)
                hs = model(**enc, output_hidden_states=True).hidden_states
            except Exception:
                pass
        m_all = enc['attention_mask'].float()
        for L, pool in parts:
            m = m_all * smask.to(m_all.device)[enc['input_ids']].float() if pool == 'style' else m_all
            m = m.unsqueeze(-1).to(hs[L].device)
            h_clean = torch.nan_to_num(hs[L].float(), nan=0.0, posinf=0.0, neginf=0.0)
            out[f'L{L}_{pool}'][sub_idx] = ((h_clean * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        del hs, enc

    for b0 in range(0, len(texts), bs):
        idx = order[b0:b0 + bs]
        if torch is not None and DEV == 'cuda':
            try:
                _run_sub_batch(idx)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for _i1 in idx:
                    _run_sub_batch([_i1])
        else:
            _run_sub_batch(idx)
    if retried:
        print(f'  {retried} batches redone in bf16', flush=True)
    return {k: np.nan_to_num(v) for k, v in out.items()}


def pseudo_parts(parts, dim=48):
    from sklearn.decomposition import TruncatedSVD
    tf = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), sublinear_tf=True, min_df=2).fit(TR + TE)
    out = {}
    for j, (L, pool) in enumerate(parts):
        svd = TruncatedSVD(dim, random_state=L + 7 * j).fit(tf.transform(TR))
        out[f'L{L}_{pool}'] = (svd.transform(tf.transform(TR)).astype(np.float32), svd.transform(tf.transform(TE)).astype(np.float32))
    return out


def extract_parts(key, parts, loader):
    global G_TE, GROUP_ROWS
    if SMOKE:
        return pseudo_parts(parts)
    model, tok, decoder, bs = loader()
    te = pooled_states(model, tok, TE, parts, decoder, bs, style_key=key)
    if key == 'glm9b' and G_TE is None:
        G_TE = mixed_groups(TE, te[f'L{GROUP_LAYER}_mean'])
        GROUP_ROWS = eligible(G_TE)
        describe_groups('test groups (content + GLM L24)', G_TE)
    has_prefit_member = PREFIT_ROOT is not None and (PREFIT_ROOT / f'frozen_{key}').is_dir()
    if has_prefit_member:
        tr = {k: np.zeros((len(TR), v.shape[1]), dtype=np.float32) for k, v in te.items()}
        print(f'  [{key}] using ntl611-prefit readouts (skipping 2,699-row TR forward pass; train_fits=0)', flush=True)
    elif W.get(key, 0) == 0 and (GROUP_ROWS is not None and not GROUP_ROWS.any()) and key != 'q3_4b':
        tr = {k: np.zeros((len(TR), v.shape[1]), dtype=np.float32) for k, v in te.items()}
        print(f'  [{key}] skipping 2,699-row train extraction (plain weight=0 and 0 eligible test groups on 3-row commit)', flush=True)
    else:
        tr = pooled_states(model, tok, TR, parts, decoder, bs, style_key=key)
    del model, tok
    gc.collect()
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    return {k: (tr[k], te[k]) for k in tr}


def decoder_loader(model_type, hidden, keep):
    def load():
        path = find_checkpoint(model_type, hidden)
        assert path, f'no {model_type} checkpoint with hidden size {hidden} under /kaggle/input'
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = 'right'
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return load_truncated_decoder(path, keep, torch.float16 if DEV == 'cuda' else torch.float32), tok, True, 8
    return load


def encoder_loader(dir_name):
    def load():
        path = find_checkpoint(None, dir_name=dir_name)
        assert path, f'encoder directory {dir_name} not found under /kaggle/input'
        staged = stage_checkpoint(path)
        return AutoModel.from_pretrained(staged, dtype=torch.float32).to(DEV).eval(), AutoTokenizer.from_pretrained(staged), False, 16
    return load


def concat_parts(cache, parts):
    return (np.concatenate([cache[f'L{L}_{p}'][0] for L, p in parts], 1), np.concatenate([cache[f'L{L}_{p}'][1] for L, p in parts], 1))


def plain_and_twin(key, Etr, Ete, C):
    frozen = (PREFIT_ROOT / f'frozen_{key}') if PREFIT_ROOT is not None else None
    use_prefit = frozen is not None and (frozen / 'plain.npz').is_file()
    if W[key] > 0:
        if use_prefit:
            path = frozen / 'plain.npz'
            if len(Ete) >= 2:
                Xte = (Ete - Ete.mean(0)) / (Ete.std(0) + 1e-6)
                with np.load(path, allow_pickle=False) as state:
                    add_member(key, softmax_rows(Xte @ state['coef'].T + state['intercept']), is_unary=True)
            else:
                add_member(key, _linear_probability_npz(path, Ete), is_unary=True)
        else:
            sc = StandardScaler().fit(Etr)
            clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Etr), y)
            Xte = (Ete - Ete.mean(0)) / (Ete.std(0) + 1e-6) if len(Ete) >= 2 else sc.transform(Ete)
            add_member(key, full_prob(clf.predict_proba(Xte), clf.classes_), is_unary=True)
    else:
        print(f'  {key}: plain head has weight 0 in the 0.574 blend, not fitted', flush=True)
    if key in TWIN_W and GROUP_ROWS.any():
        twin_path = (frozen / 'twin.npz') if frozen is not None else None
        if twin_path is not None and twin_path.is_file():
            values = group_centre_dense(Ete[GROUP_ROWS], G_TE[GROUP_ROWS])
            add_member(key + '_twin', _linear_probability_npz(twin_path, values), rows=GROUP_ROWS, weight=TWIN_W[key], is_unary=False)
        elif np.abs(Etr).max() > 0:
            csc = StandardScaler().fit(group_centre_dense(Etr, PROMPT))
            twin = LogisticRegression(C=C, max_iter=5000).fit(csc.transform(group_centre_dense(Etr, PROMPT)), y)
            pc = twin.predict_proba(csc.transform(group_centre_dense(Ete[GROUP_ROWS], G_TE[GROUP_ROWS])))
            add_member(key + '_twin', full_prob(pc, twin.classes_), rows=GROUP_ROWS, weight=TWIN_W[key], is_unary=False)
            if TINY:
                st_idx, st_g = self_test_rows()
                ps = twin.predict_proba(csc.transform(group_centre_dense(Etr[st_idx], st_g)))
                print(f'  {key} twin self-test on {len(st_idx)} training rows (seen in training): acc {np.mean(twin.classes_[ps.argmax(1)] == y[st_idx]):.2f}', flush=True)


def gaussian_group_head(name, spec, Xtr, Xte):
    frozen = (PREFIT_ROOT / f'frozen_{spec["src"]}') if PREFIT_ROOT is not None else None
    gpath = frozen / f'{name}.npz' if frozen is not None else None
    if gpath is not None and gpath.is_file():
        prm = _load_gaussian_prefit(gpath)
        prm.setdefault('T1', spec['T1'])
        prm.setdefault('Tg', spec['Tg'])
        print(f'  {name}: loaded pre-fitted Gaussian from {gpath.name}', flush=True)
    elif np.abs(Xtr).max() == 0:
        return
    else:
        prm = fit_gauss(Xtr, y, PROMPT, dict(GAUSS_SETTING, d=spec['d']))
        prm['T1'], prm['Tg'] = spec['T1'], spec['Tg']
        print(f'  {name}: d {prm["info"]["d"]}, shrinkage e/p {prm["info"]["a_e"]}/{prm["info"]["a_p"]}, lam pct {prm["info"]["lam_pct"]}', flush=True)
        if os.environ.get('NTL_ENABLE_EXPERIMENTAL_GATES') == '1':
            try:
                TRANSDUCTIVE_U_BANK[name] = (
                    transform_gauss(Xtr, prm).astype(np.float32),
                    transform_gauss(Xte, prm).astype(np.float32),
                )
            except Exception:
                pass
    if GROUP_ROWS is not None and GROUP_ROWS.any():
        U_grp = transform_gauss(Xte[GROUP_ROWS], prm)
        lab_grp = np.unique(G_TE[GROUP_ROWS], return_inverse=True)[1]
        LP = gauss_scores(None, lab_grp, prm, U=U_grp)
        add_member(name, np.exp(LP), rows=GROUP_ROWS, weight=spec['w'], is_unary=False)
    if TINY and np.abs(Xtr).max() > 0:
        st_idx, st_g = self_test_rows()
        LP = gauss_scores(Xtr[st_idx], st_g, prm)
        print(f'  {name} self-test on {len(st_idx)} training rows (seen in training): acc {np.mean(LP.argmax(1) == y[st_idx]):.2f}', flush=True)


def free_vram(tag='', clear_staged=True):
    gc.collect()
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'ipc_collect'):
            torch.cuda.ipc_collect()
        alloc_str = ', '.join(
            f'cuda:{i}={torch.cuda.memory_allocated(i) / 2**30:.2f}GiB'
            for i in range(torch.cuda.device_count())
        )
        if tag:
            print(f'  [VRAM after {tag}] {alloc_str}', flush=True)
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass
    if clear_staged and os.path.exists('/tmp/ntl_stage'):
        shutil.rmtree('/tmp/ntl_stage', ignore_errors=True)


def _save_ab_gpu_state(npz_path):
    lp_keys = list(LP_A.keys())
    gate_keys = list(GATES.keys())
    payload = dict(
        LOGIT=np.asarray(LOGIT, dtype=np.float64),
        UNARY_LOGIT=np.asarray(UNARY_LOGIT, dtype=np.float64),
        LOGIT_A=np.asarray(LOGIT_A, dtype=np.float64),
        LOGIT_ORTHO=np.asarray(LOGIT_ORTHO, dtype=np.float64),
        ORTHO_W_SUM=np.asarray(ORTHO_W_SUM, dtype=np.float64),
        flags=np.array([int(HAS_BRANCH_A), int(HAS_ORTHO), 1 if G_TE is not None else 0], dtype=np.int64),
        G_TE=np.asarray(G_TE, dtype=np.int64) if G_TE is not None else np.empty(0, dtype=np.int64),
        GROUP_ROWS=np.asarray(GROUP_ROWS, dtype=bool) if GROUP_ROWS is not None else np.empty(0, dtype=bool),
        G_A=np.asarray(G_A, dtype=np.int64),
        ROWS_A=np.asarray(ROWS_A, dtype=bool),
        lp_keys_u8=np.frombuffer(json.dumps(lp_keys).encode('utf-8'), dtype=np.uint8),
        gate_keys_u8=np.frombuffer(json.dumps(gate_keys).encode('utf-8'), dtype=np.uint8),
    )
    for _ik, _kn in enumerate(lp_keys):
        payload[f'lpa_{_ik}'] = np.asarray(LP_A[_kn], dtype=np.float64)
    for _ig, _gn in enumerate(gate_keys):
        payload[f'gate_{_ig}'] = np.asarray(GATES[_gn], dtype=np.float64)
    _tmp_npz = str(npz_path) + f'.tmp.{os.getpid()}.npz'
    np.savez(_tmp_npz, **payload)
    os.replace(_tmp_npz, str(npz_path))


def _load_ab_gpu_state(npz_path):
    global HAS_BRANCH_A, HAS_ORTHO, G_TE, GROUP_ROWS, G_A, ROWS_A
    with np.load(str(npz_path), allow_pickle=False) as _z:
        LOGIT[:] = np.nan_to_num(_z['LOGIT'], nan=0.0, posinf=0.0, neginf=0.0)
        UNARY_LOGIT[:] = np.nan_to_num(_z['UNARY_LOGIT'], nan=0.0, posinf=0.0, neginf=0.0)
        LOGIT_A[:] = np.nan_to_num(_z['LOGIT_A'], nan=0.0, posinf=0.0, neginf=0.0)
        LOGIT_ORTHO[:] = np.nan_to_num(_z['LOGIT_ORTHO'], nan=0.0, posinf=0.0, neginf=0.0)
        ORTHO_W_SUM[:] = np.nan_to_num(_z['ORTHO_W_SUM'], nan=0.0, posinf=0.0, neginf=0.0)
        _fl = _z['flags']
        HAS_BRANCH_A = bool(_fl[0])
        HAS_ORTHO = bool(_fl[1])
        if int(_fl[2]) == 1 and len(_z['G_TE']) == len(TE):
            G_TE = _z['G_TE'].astype(int)
            GROUP_ROWS = _z['GROUP_ROWS'].astype(bool)
        if len(_z['G_A']) == len(TE):
            G_A = _z['G_A'].astype(int)
            ROWS_A = _z['ROWS_A'].astype(bool)
        LP_A.clear()
        for _ik, _kn in enumerate(json.loads(_z['lp_keys_u8'].tobytes().decode('utf-8'))):
            LP_A[_kn] = np.nan_to_num(_z[f'lpa_{_ik}'].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        GATES.clear()
        for _ig, _gn in enumerate(json.loads(_z['gate_keys_u8'].tobytes().decode('utf-8'))):
            GATES[_gn] = np.nan_to_num(_z[f'gate_{_ig}'].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


_SKIP_INPROC_AB_GPU = False
_USE_AB_SUBPROC = (
    not _IS_AB_GPU_CHILD
    and ((not SMOKE and os.environ.get('NTL_DISABLE_AB_SUBPROC') != '1') or os.environ.get('NTL_FORCE_AB_SUBPROC') == '1')
    and '_V1_SEGRUN_PAYLOAD' in _SELF_SOURCE_CODE
)
if _USE_AB_SUBPROC:
    _ab_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    _ab_dir = _ab_base / 'ntl_v26_ab_subproc'
    shutil.rmtree(_ab_dir, ignore_errors=True)
    _ab_dir.mkdir(parents=True, exist_ok=True)
    _ab_in_npz = _ab_dir / 'ab_in.npz'
    _ab_out_npz = _ab_dir / 'ab_out.npz'
    _ab_worker_py = _ab_dir / 'ab_worker.py'
    try:
        _save_ab_gpu_state(_ab_in_npz)
        _ab_worker_py.write_text(_SELF_SOURCE_CODE, encoding='utf-8')
        _ab_env = dict(
            os.environ,
            NTL_AB_GPU_CHILD='1',
            NTL_AB_IN_NPZ=str(_ab_in_npz),
            NTL_AB_OUT_NPZ=str(_ab_out_npz),
            NTL_SUPERVISOR_T0=repr(T0),
            NTL_SUPERVISOR_T0_MONO=repr(T0_MONO),
        )
        _ab_timeout_s = max(120.0, (T0_MONO + 6.50 * 3600.0) - time.monotonic())
        print(f'[Supervisor] Spawning isolated Branch A+B GPU worker subprocess (timeout={_ab_timeout_s:.0f}s)...', flush=True)
        try:
            _ab_rc = subprocess.run([sys.executable, '-u', str(_ab_worker_py)], env=_ab_env, timeout=_ab_timeout_s).returncode
        except subprocess.TimeoutExpired:
            print('  [Supervisor] Branch A+B GPU worker hit 6.50h cap; recovering latest incremental state!', flush=True)
            _ab_rc = -9
        if _ab_out_npz.is_file():
            _load_ab_gpu_state(_ab_out_npz)
            _SKIP_INPROC_AB_GPU = True
            print(f'[Supervisor] Recovered isolated Branch A+B GPU state (rc={_ab_rc}, BranchA_votes={len(LP_A)}) — 100% GPU VRAM & RAM clean!', flush=True)
        else:
            print(f'  [Supervisor warning] ab_out.npz not produced (rc={_ab_rc}); continuing safely with CPU/Stage-C stack!', flush=True)
            _SKIP_INPROC_AB_GPU = True
    except Exception as _ab_sup_err:
        print(f'  [Supervisor fallback to in-process] {_ab_sup_err}', flush=True)
    finally:
        shutil.rmtree(_ab_dir, ignore_errors=True)
    if G_TE is None:
        G_TE = normalised_content_groups(TE)
        GROUP_ROWS = eligible(G_TE)
elif _IS_AB_GPU_CHILD:
    _load_ab_gpu_state(os.environ['NTL_AB_IN_NPZ'])
    _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])


if not _SKIP_INPROC_AB_GPU:
    if ENABLE_BRANCH_B:
        for key, model_type, hidden, parts, extra_parts, C in LM_HEADS:
            if G_TE is not None and not GROUP_ROWS.any() and W.get(key, 0) == 0:
                print(f'[{key}] skipping on 3-row commit (plain weight=0 and 0 eligible test groups)', flush=True)
                continue
            print(f'[{key}] {model_type} hidden {hidden} parts {parts + extra_parts}', flush=True)
            try:
                _lm_path = find_checkpoint(model_type, hidden) if not SMOKE else None
                if not SMOKE and not check_io_fast(_lm_path, key, min_mb_s=8.0):
                    if G_TE is None:
                        G_TE = normalised_content_groups(TE)
                        GROUP_ROWS = eligible(G_TE)
                        describe_groups('test groups (content fallback)', G_TE)
                    continue
                cache = extract_parts(key, parts + extra_parts, decoder_loader(model_type, hidden, max(L for L, _ in parts + extra_parts) + 1))
                if G_TE is None:
                    G_TE = mixed_groups(TE, cache[f'L{GROUP_LAYER}_mean'][1])
                    GROUP_ROWS = eligible(G_TE)
                    describe_groups('test groups (content + GLM L24)', G_TE)
                    if SMOKE:
                        same_g = G_TE[:, None] == G_TE[None, :]
                        same_p = test['prompt_id'].to_numpy(dtype=object)[:, None] == test['prompt_id'].to_numpy(dtype=object)[None, :]
                        off = ~np.eye(len(TE), dtype=bool)
                        print(f'  smoke grouping: pair precision {(same_g & same_p & off).sum() / max((same_g & off).sum(), 1):.2f} '
                              f'recall {(same_g & same_p & off).sum() / max((same_p & off).sum(), 1):.2f}', flush=True)
                CACHED_PARTS[key] = cache
                plain_and_twin(key, *concat_parts(cache, parts), C)
                for name, spec in GAUSS_HEADS.items():
                    if spec['src'] == key:
                        gaussian_group_head(name, spec, *cache[spec['part']])
                del cache
                CACHED_PARTS.pop(key, None)
            except Exception as _lm_err:
                print(f'  [{key} skipped] {_lm_err}', flush=True)
                CACHED_PARTS.pop(key, None)
                if G_TE is None:
                    G_TE = normalised_content_groups(TE)
                    GROUP_ROWS = eligible(G_TE)
                    describe_groups('test groups (content fallback)', G_TE)
            free_vram(key)
    if G_TE is None:
        G_TE = normalised_content_groups(TE)
        GROUP_ROWS = eligible(G_TE)

    if ENABLE_BRANCH_B:
        for key, dir_name, parts, C in ENC_HEADS:
            print(f'[{key}] {dir_name} parts {parts}', flush=True)
            try:
                _enc_path = find_checkpoint(None, dir_name=dir_name) if not SMOKE else None
                if not SMOKE and not check_io_fast(_enc_path, key, min_mb_s=8.0):
                    continue
                cache = extract_parts(key, parts, encoder_loader(dir_name))
                plain_and_twin(key, *concat_parts(cache, parts), C)
                for name, spec in GAUSS_HEADS.items():
                    if spec['src'] == key:
                        gaussian_group_head(name, spec, *cache[spec['part']])
                del cache
            except Exception as _enc_err:
                print(f'  [{key} skipped] {_enc_err}', flush=True)
            free_vram(key)
    if _IS_AB_GPU_CHILD:
        _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])


# ============================================================ 5. Public 5-LoRA Classifiers + Phase 2 & Two-Stage Auto-Discovery
@torch.no_grad() if torch is not None else (lambda f: f)
def score_lora_checkpoints(trunk_spec, pool_layers, checkpoints):
    import importlib.util as iu
    _find = iu.find_spec
    iu.find_spec = lambda name, *a, **k: None if name.split('.')[0] == 'torchao' else _find(name, *a, **k)
    from peft import PeftModel
    import peft.import_utils as pi
    pi.is_torchao_available = lambda *a, **k: False
    from safetensors.torch import load_file

    model_type, H, keep = trunk_spec
    base = find_checkpoint(model_type, H)
    assert base, f'no {model_type} base checkpoint under /kaggle/input'
    cfg = AutoConfig.from_pretrained(base)
    cfg.num_hidden_layers, cfg.use_cache = keep, False
    if getattr(cfg, 'layer_types', None) is not None:
        cfg.layer_types = cfg.layer_types[:keep]
    trunk = AutoModel.from_pretrained(base, config=cfg, dtype=torch.float16, device_map='auto').eval()

    has_lora24_public = len(input_glob('**/lora24/final/COMPLETE.json')) > 0
    for key, marker, norms_file, anchor_file in checkpoints:
        if key == 'lora24_instyle' and has_lora24_public and os.environ.get('NTL_FORCE_INSTYLE') != '1':
            continue
        hits = input_glob(marker)
        if not hits:
            print(f'  [{key}] checkpoint not attached ({marker}), skipping', flush=True)
            continue
        ck = pathlib.Path(stage_checkpoint(os.path.dirname(hits[0])))
        print(f'[{key}] {ck}', flush=True)
        lm = None
        try:
            tok = AutoTokenizer.from_pretrained(ck / 'tokenizer')
            tok.padding_side = 'right'
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            lm = PeftModel.from_pretrained(trunk, ck / 'adapter').eval()
            state = load_file(str(ck / norms_file))
            norms = torch.nn.ModuleList([torch.nn.LayerNorm(H) for _ in pool_layers])
            norms.load_state_dict({k[len('norms.'):]: v for k, v in state.items() if k.startswith('norms.')})
            ro = np.load(ck / 'readouts.npz')
            assert list(ro['classes']) == LABELS and list(ro['pool_layers']) == pool_layers
            dev = lm.get_input_embeddings().weight.device
            norms = norms.to(dev).float()

            def token_ids(texts):
                return [ids + [tok.eos_token_id] for ids in tok(list(texts), add_special_tokens=False, truncation=True, max_length=LORA_MAX_LEN)['input_ids']]

            def features(texts, bs):
                ids = token_ids(texts)
                Z = np.zeros((len(ids), H * len(pool_layers)), dtype=np.float32)
                order = np.argsort([len(t) for t in ids], kind='stable')

                def _lora_sub(sub_idx):
                    batch = tok.pad({'input_ids': [ids[i] for i in sub_idx]}, return_tensors='pt').to(dev)
                    with torch.autocast('cuda', dtype=torch.float16):
                        hs = lm(**batch, output_hidden_states=True, use_cache=False).hidden_states
                    m = batch['attention_mask'].unsqueeze(-1).float()
                    m[:, 0] = 0
                    den = m.sum(1).to(dev).clamp(min=1.0)
                    Z[sub_idx] = np.nan_to_num(torch.cat([
                        nm((hs[L].float() * m.to(hs[L].device)).sum(1).to(dev) / den)
                        for L, nm in zip(pool_layers, norms)
                    ], -1).cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
                    del hs, batch, den

                for b0 in range(0, len(order), bs):
                    idx = order[b0:b0 + bs]
                    try:
                        _lora_sub(idx)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        for _i1 in idx:
                            _lora_sub([_i1])
                return Z

            if (ck / anchor_file).exists():
                saved = np.load(ck / anchor_file)['features'].astype(np.float32)
                ours = features(TR[:3], 3)
                rel = float(np.abs(ours - saved).mean() / (np.abs(saved).mean() + 1e-9))
                print(f'  parity with the checkpoint anchors: max abs {float(np.abs(ours - saved).max()):.4f}, mean rel {rel:.5f}', flush=True)
                assert rel < 0.02, f'{key}: our features do not match the checkpoint'
            Z = features(TE, LORA_BS)
            if key == 'lora24_public' and os.environ.get('NTL_ENABLE_NIGHT24') == '1':
                # Note: `night24_readout_bank` (`synthetic4404.joblib`) is disabled by default when `HAS_V5_ADAPTERS` is True
                # because mixing 8% of a ~0.56 spectral bank after ATLAS caused a -0.003 LB regression in Version 15 (`0.658 -> 0.655`).
                _bank_hits = input_glob('**/synthetic4404.joblib') or input_glob('**/official_only.joblib')
                if _bank_hits:
                    try:
                        import joblib
                        _b_src = pathlib.Path(_bank_hits[0])
                        _ro_py = _b_src.parent / 'readouts.py'
                        if _ro_py.exists():
                            sys.path.insert(0, str(_b_src.parent))
                            import readouts as _n24_ro
                            sys.path.remove(str(_b_src.parent))
                            _bank = joblib.load(_b_src)
                            _hp, _ = _n24_ro.predict_bank(_bank, Z, TE)
                            _b_cols = [_bank['labels'].index(l) for l in LABELS]
                            global NIGHT24_PROB
                            NIGHT24_PROB = _hp[:, _b_cols]
                            print(f'  + [C] night24_readout_bank ({_b_src.name}) scored on {len(Z)} rows ({time.time() - T0:.0f}s)', flush=True)
                            del _bank, _hp
                    except Exception as _ne:
                        print(f'  [night24_readout_bank] skipped: {_ne}', flush=True)
            add_member(key, softmax_rows(Z @ ro['plain_coef'].T + ro['plain_intercept']), is_unary=True)
            if 'claude_coef' in ro.files:
                lc = Z @ ro['claude_coef'].T + ro['claude_intercept']
                GATES['claude_lora'] = lc - np.log(np.exp(lc - lc.max(1, keepdims=True)).sum(1, keepdims=True)) - lc.max(1, keepdims=True)
            if key in LORA_TWIN_W and GROUP_ROWS is not None and GROUP_ROWS.any():
                Zc = group_centre_dense(Z[GROUP_ROWS], G_TE[GROUP_ROWS])
                add_member(key + '_twin', softmax_rows(Zc @ ro['center_coef'].T + ro['center_intercept']), rows=GROUP_ROWS, weight=LORA_TWIN_W[key], is_unary=False)
            del norms, state, features, token_ids, Z
        except Exception as _lck_err:
            print(f'  [{key} skipped] {_lck_err}', flush=True)
        finally:
            if lm is not None:
                try:
                    trunk = lm.unload()
                except Exception:
                    pass
                del lm
            free_vram('', clear_staged=False)
    del trunk
    gc.collect()
    torch.cuda.empty_cache()


if not SMOKE and not _SKIP_INPROC_AB_GPU and ENABLE_BRANCH_B:
    for trunk_spec, pool_layers, checkpoints in LORA_RUNS:
        try:
            score_lora_checkpoints(trunk_spec, pool_layers, checkpoints)
        except Exception as _lr_err:
            print(f'  [LORA_RUNS:{trunk_spec[0]} skipped] {_lr_err}', flush=True)
        free_vram(f'LORA_RUNS:{trunk_spec[0]}')
    if os.path.exists('/tmp/recovered_legacy'):
        shutil.rmtree('/tmp/recovered_legacy', ignore_errors=True)
    if _IS_AB_GPU_CHILD:
        _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])


# ============================================================ 5b. Branch A & Phase 2 Two-Stage LoRAs + Token-Attention + UltraBERT
class TokenAttention(torch.nn.Module if torch is not None else object):
    def __init__(self, k, h=4096):
        super().__init__()
        self.drop, self.proj, self.score, self.out = (
            torch.nn.Dropout(0.2), torch.nn.Linear(h, 64), torch.nn.Linear(64, 1), torch.nn.Linear(128, k)
        )

    def forward(self, x, m):
        h = torch.tanh(self.proj(self.drop(x)))
        a = torch.softmax(self.score(h).squeeze(-1).masked_fill(~m, -1e4), -1).unsqueeze(-1)
        mf = m.unsqueeze(-1).float()
        return self.out(self.drop(torch.cat([(h * mf).sum(1) / mf.sum(1).clamp(min=1), (a * h).sum(1)], -1)))


@torch.no_grad() if torch is not None else (lambda f: f)
def _score_tokattn_with_model(lm, tok, d, texts, decoder=True, bs=8):
    H = d.get('hidden', 4096)
    net = TokenAttention(K, H)
    net.load_state_dict(d['state_dict'])
    dev = lm.get_input_embeddings().weight.device
    net, mu, sd = net.to(dev).eval(), d['mu'].float().to(dev), d['sd'].float().to(dev)
    ids = tok(list(texts), add_special_tokens=not decoder, truncation=True, max_length=d['max_len'])['input_ids']
    P = np.zeros((len(texts), K))
    order = np.argsort([len(t) for t in ids])
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        batch = tok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=decoder):
            out = lm(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], output_hidden_states=True)
        hs = (out.hidden_states if getattr(out, 'hidden_states', None) is not None else out.language_model_outputs.hidden_states)[d['layer']]
        n = batch['attention_mask'].sum(1)
        T = max(int(n.max()) - 1, 1)
        x = torch.zeros(len(idx), T, H, device=dev)
        m = torch.zeros(len(idx), T, dtype=torch.bool, device=dev)
        for r in range(len(idx)):
            k = int(n[r]) - 1
            if k > 0:
                x[r, :k] = ((torch.nan_to_num(hs[r, 1:k + 1].to(dev).float()).half().float() - mu) / sd).clamp(-8, 8)
                m[r, :k] = True
        P[idx] = torch.softmax(net(x, m), -1).cpu().numpy()
        del hs, out, batch, x, m
    del net, mu, sd
    return P


@torch.no_grad() if torch is not None else (lambda f: f)
def run_tokattn_head(key, head_file, backbone, bs=8):
    hits = input_glob('**/' + head_file)
    if not hits:
        print(f'  [{key}] {head_file} not attached; skipping', flush=True)
        return
    d = torch.load(hits[0], map_location='cpu')
    assert list(d['classes']) == LABELS
    decoder = d.get('decoder', True)
    path = find_checkpoint('qwen3_5') if backbone == 'qwen3_5' else find_checkpoint(None, dir_name='deberta-v3-large')
    if not path or not check_io_fast(path, key, min_mb_s=20.0 if backbone == 'qwen3_5' else 8.0):
        return
    if backbone == 'qwen3_5':
        path = str(stage_checkpoint(path, max_bytes=int(20 * 2**30)))
        if str(path).startswith('/kaggle/input/datasets/'):
            print(f'  [{key}] insufficient /tmp space to stage qwen3_5; skipping to avoid FUSE mmap stall', flush=True)
            return
    elif not decoder:
        path = str(stage_checkpoint(path))
    cfg = AutoConfig.from_pretrained(path)
    if decoder:
        tc = getattr(cfg, 'text_config', None) or cfg
        tc.num_hidden_layers = d['keep']
        if getattr(tc, 'layer_types', None):
            tc.layer_types = tc.layer_types[:d['keep']]
        lm = AutoModel.from_pretrained(path, config=cfg, dtype=torch.float16, device_map='auto').eval()
    else:
        lm = AutoModel.from_pretrained(path, dtype=torch.float32).to(DEV).eval()
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if TINY:
        combined = _score_tokattn_with_model(lm, tok, d, TR[:40] + list(TE), decoder=decoder, bs=bs)
        acc = float(np.mean(combined[:40].argmax(1) == y[:40]))
        print(f'  {key} in-sample check on 40 training rows: acc {acc:.2f}', flush=True)
        assert acc > 0.5, f'{key} does not reproduce its training fit'
        P = combined[40:]
    else:
        P = _score_tokattn_with_model(lm, tok, d, TE, decoder=decoder, bs=bs)
    del lm, tok, d
    free_vram(key)
    add_member(key, P)


@torch.no_grad() if torch is not None else (lambda f: f)
def ultrabert_probs(texts):
    from transformers import AutoModelForSequenceClassification
    folds = None
    ub_cfgs = [c for c in ALL_CONFIG_JSONS if '/ultrabert-380m-ntl/' in c and '/fold' in c]
    if len(ub_cfgs) >= 5:
        folds = sorted(os.path.dirname(c) for c in ub_cfgs[:5])
    else:
        for root in glob.glob('/kaggle/input/**/ultrabert-380m-ntl', recursive=True):
            fs = [f for f in sorted(glob.glob(os.path.join(root, 'fold*'))) if os.path.exists(os.path.join(f, 'config.json'))]
            if len(fs) == 5:
                folds = fs
                break
    if not folds:
        print('  [ultrabert] ultrabert-380m-ntl not attached; skipping', flush=True)
        return None
    first_staged = str(stage_checkpoint(folds[0]))
    tok = AutoTokenizer.from_pretrained(first_staged, trust_remote_code=True)
    ids = tok(texts, truncation=True, max_length=512)['input_ids']
    order = np.argsort([len(e) for e in ids])
    P = np.zeros((len(texts), K))
    n_done = 0
    for fp in folds:
        t_fold = time.time()
        fp_local = str(stage_checkpoint(fp))
        em = AutoModelForSequenceClassification.from_pretrained(fp_local, trust_remote_code=True, dtype=torch.float16, attn_implementation='sdpa').to(DEV).eval()
        cols = [LAB2I[em.config.id2label[i]] for i in range(len(em.config.id2label))]
        for b0 in range(0, len(order), 32):
            idx = order[b0:b0 + 32]
            b = tok.pad({'input_ids': [ids[j] for j in idx]}, return_tensors='pt').to(DEV)
            P[np.ix_(idx, cols)] += em(**b).logits.float().softmax(-1).cpu().numpy()
        del em
        n_done += 1
        free_vram('', clear_staged=True)
        if (time.time() - t_fold) > 120:
            print(f'  [FUSE I/O Guard] ultrabert fold took {time.time() - t_fold:.0f}s (>120s); stopping after {n_done} fold(s)', flush=True)
            break
    free_vram('ultrabert')
    return P / max(n_done, 1)


# Part-Two (`nishantdahal/ntl-handwriting-blend`) + Part-One (`nishantdahal/ntl-two-stage-lora`) Public Two-Stage LoRAs
PUBLIC_TWOSTAGE_LORAS = {
    'lora_qwen3_14b': dict(w=0.400, twin_w=0.100, gauss_w=0.080, bs=8, base=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40)),
    'lora_qwen25_14b': dict(w=0.200, twin_w=0.100, gauss_w=0.000, bs=8, base=dict(model_type='qwen2', hidden_size=5120, num_hidden_layers=48)),
    'lora8b_v1': dict(w=0.180, twin_w=0.065, gauss_w=0.080, bs=16, base=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36)),
    'lora14b_v1': dict(w=0.340, twin_w=0.120, gauss_w=0.110, bs=8, base=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40)),
}

# V5 120k-Pool (`dhruvtibarewal/nlm-l24-adapters-v5`, `nlm-q25-v5`) + V6 255k Open-Pool Multi-Fold LoRA24 Families
V5_L24_LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]
V5_MULTIFOLD_SPECS = [
    dict(
        name='q14v5', tag='q14v5', keep=27, layers=V5_L24_LAYERS,
        w=3.00, bs=8, max_len=384, twin=0.35, gauss=0.70, no_final_norm=False, eos_id=None,
        base=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40),
    ),
    dict(
        name='q8v5', tag='q8v5', keep=24, layers=V5_L24_LAYERS,
        w=2.00, bs=16, max_len=384, twin=0.35, gauss=0.44, no_final_norm=False, eos_id=None,
        dp=(os.environ.get('NTL_ENABLE_L24_DP') == '1'),
        base=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36),
    ),
    dict(
        name='ll8v5', tag='ll8v5', keep=24, layers=V5_L24_LAYERS,
        w=1.00, bs=16, max_len=384, twin=0.35, gauss=0.00, no_final_norm=False, eos_id=None,
        dp=(os.environ.get('NTL_ENABLE_L24_DP') == '1'),
        base=dict(model_type='llama', hidden_size=4096),
    ),
    dict(
        name='q25_14v5', tag='q25_14v5', keep=32, layers=[3, 5, 8, 11, 16, 21, 27, 32],
        w=0.40, bs=8, max_len=384, twin=0.35, gauss=0.00, no_final_norm=False, eos_id=None,
        base=dict(model_type='qwen2', hidden_size=5120, num_hidden_layers=48),
    ),
    # Auto-discovered V6 255k Open-Pool multi-fold adapters (when attached from our Phase-2 Open-Pool training notebook)
    dict(
        name='q14v6_openpool', tag='q14v6', keep=27, layers=V5_L24_LAYERS,
        w=1.50, bs=8, max_len=384, twin=0.35, gauss=0.35, no_final_norm=False, eos_id=None,
        base=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40),
    ),
    dict(
        name='q8v6_openpool', tag='q8v6', keep=24, layers=V5_L24_LAYERS,
        w=1.00, bs=16, max_len=384, twin=0.35, gauss=0.25, no_final_norm=False, eos_id=None,
        base=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36),
    ),
]

# Run fast local-SSD `gemma4_lora` (`/kaggle/input/models/google/gemma-4/...`) and `lora8b_2stage`!
# Note: When `HAS_V5_ADAPTERS` is True, `gemma4_lora` enters Branch A (`LP_A`) with `w=1.00, twin=0.35, gauss=0.35`
# and `lora8b_2stage` enters Branch A (`LP_A`) with `w=0.50, twin=0.175, gauss=0.15` (folded into `q8v5` if active).
PHASE2_LORAS = [
    ('gemma4_lora', '**/gemma4_lora_final/COMPLETE.json', 1.000 if HAS_V5_ADAPTERS else 0.250, 0.350 if HAS_V5_ADAPTERS else 0.100, 0.350 if HAS_V5_ADAPTERS else 0.100),
    ('qwen35_lora', '**/qwen35_lora_final/COMPLETE.json', 0.120, 0.050, 0.055),
    ('lora14b_2stage', '**/lora14b_2stage/COMPLETE.json', 0.340, 0.120, 0.125),
    ('lora8b_2stage', '**/lora8b_2stage/COMPLETE.json', 0.500 if HAS_V5_ADAPTERS else 0.180, 0.175 if HAS_V5_ADAPTERS else 0.065, 0.150 if HAS_V5_ADAPTERS else 0.085),
]
_TOKATTN_Q35_DONE = False


def _find_backbone_p2(match):
    candidates = ALL_CONFIG_JSONS if ALL_CONFIG_JSONS else sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
    matches = []
    for cfg_p in candidates:
        if any(skip in cfg_p.lower() for skip in ('/recovered_legacy/', 'qwen-3-embedding', 'qwen3-embedding', 'ntl-native-q8')):
            continue
        if 'path' in match:
            if f'/{match["path"]}/' in cfg_p or cfg_p.endswith(f'/{match["path"]}/config.json'):
                if glob.glob(os.path.dirname(cfg_p) + '/*.safetensors'):
                    matches.append(os.path.dirname(cfg_p))
            continue
        c = _read_cfg_cached(cfg_p)
        if not isinstance(c, dict):
            continue
        if all(c.get(k) == v for k, v in match.items()) and glob.glob(os.path.dirname(cfg_p) + '/*.safetensors'):
            matches.append(os.path.dirname(cfg_p))
    if not matches:
        return None
    if match.get('model_type') == 'qwen3':
        base_matches = [m for m in matches if '-base' in m.lower()]
        if base_matches:
            return base_matches[0]
    if match.get('model_type') == 'llama':
        # Prefer official Kaggle Models mount or verified 24-layer prefix cache (`llama31-prefix24` / `llama-3.1/8b`)
        model_mounts = [m for m in matches if m.startswith('/kaggle/input/models/')]
        if model_mounts:
            return model_mounts[0]
        prefix_mounts = [m for m in matches if 'llama31-prefix24' in m or '/llama-3.1/' in m.lower()]
        if prefix_mounts:
            return prefix_mounts[0]
    return matches[0]


def _find_multifold_adapters(tag):
    """Discover `[tag_f0, tag_f1, tag_f2, tag_f3, tag_f4, tag]` adapter directories under `/kaggle/input`."""
    fold_dirs = []
    for k in range(5):
        hits = input_glob(f'**/{tag}_f{k}/heads.pt') or input_glob(f'**/{tag}_f{k}/heads.safetensors')
        if hits:
            fold_dirs.append(os.path.dirname(hits[0]))
    full_hits = input_glob(f'**/{tag}/heads.pt') or input_glob(f'**/{tag}/heads.safetensors')
    if full_hits:
        fold_dirs.append(os.path.dirname(full_hits[0]))
    return fold_dirs


def _find_v5_gaussian_prefit(member_name):
    for pat in (f'**/gsq120k-inference/gaussian/{member_name}/parameters.npz', f'**/gaussian/{member_name}/parameters.npz'):
        hits = input_glob(pat)
        if hits:
            folder = pathlib.Path(hits[0]).parent
            meta_p = folder / 'metadata.json'
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding='utf-8'))
                    prm = dict(meta.get('parameters', {}))
                    with np.load(folder / 'parameters.npz', allow_pickle=False) as st:
                        prm.update({k: st[k] for k in st.files})
                    prm.setdefault('T1', 3.0)
                    prm.setdefault('Tg', 3.0)
                    return prm
                except Exception:
                    pass
    return None


@torch.no_grad() if torch is not None else (lambda f: f)
def _extract_v5_l24_LP(spec, base_dir, adapters, texts, groups, need_gauss, prefit_prm):
    """Isolated stack frame for scoring a multi-fold V5/V6 `l24` member (`q14v5`, `q8v5`, `ll8v5`, `q25_14v5`,
    `q14v6_openpool`, `q8v6_openpool`): loads the truncated base model ONCE across both T4 GPUs (`device_map='auto'`),
    merges and unmerges each fold adapter in-place, computes GPU-pooled multi-layer features, and returns pure CPU
    NumPy arrays so 100% of GPU tensors and Accelerate hook cycles are destroyed when this frame returns."""
    from safetensors.torch import load_file
    if str(base_dir).startswith('/kaggle/input/') and (
        not str(base_dir).startswith('/kaggle/input/models/')
        or 'llama' in str(base_dir).lower()
    ):
        base_dir = str(stage_checkpoint(base_dir, max_bytes=int(18 * 2**30)))
    staged_adapters = [str(stage_checkpoint(ad)) for ad in adapters]
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(base_dir)
    tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    tc.num_hidden_layers = spec['keep']
    tc.use_cache = False
    if getattr(tc, 'layer_types', None) is not None:
        tc.layer_types = tc.layer_types[:spec['keep']]
    L = spec['layers']
    eos_id = spec.get('eos_id')
    max_len = spec.get('max_len', 384)
    bs = spec.get('bs', 16)

    from concurrent.futures import ThreadPoolExecutor
    _ms = []
    if spec.get('dp') and torch.cuda.device_count() >= 2:
        try:
            for _d in range(2):
                _m_rep = AutoModel.from_pretrained(base_dir, config=cfg, dtype=torch.float16, device_map={'': _d}).eval()
                for _vn in ('vision_tower', 'multi_modal_projector'):
                    if getattr(_m_rep, _vn, None) is not None:
                        setattr(_m_rep, _vn, None)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(_d)
                with torch.inference_mode():
                    _m_rep(input_ids=torch.full((bs, max_len), tok.pad_token_id, dtype=torch.long, device=f'cuda:{_d}'),
                           output_hidden_states=True, use_cache=False)
                assert torch.cuda.max_memory_allocated(_d) < torch.cuda.get_device_properties(_d).total_memory - (1 << 30), 'under 1 GiB spare'
                _ms.append(_m_rep)
            print(f'  [l24 {spec["name"]}] Dual-T4 replica parallelism active (2 independent replicas on cuda:0 & cuda:1)', flush=True)
        except Exception as _dp_err:
            print(f'  [l24 {spec["name"]}] dp fallback to split copy: {_dp_err}', flush=True)
            _ms = []
            gc.collect()
            torch.cuda.empty_cache()
    if not _ms:
        kw = dict(config=cfg, dtype=torch.float16, device_map='auto')
        if getattr(tc, 'hidden_size', 4096) >= 5120 and torch.cuda.device_count() > 1:
            kw['max_memory'] = {i: '13GiB' for i in range(torch.cuda.device_count())}
        _ms = [AutoModel.from_pretrained(base_dir, **kw).eval()]
    m = _ms[0]
    if spec.get('no_final_norm'):
        for _mr in _ms:
            _mr.norm = torch.nn.Identity()
    mods = dict(m.named_modules())
    _mods_list = [dict(_mr.named_modules()) for _mr in _ms]

    def _tokenize(tx):
        if eos_id is not None:
            raw = tok(list(tx), truncation=True, max_length=max_len - 1)['input_ids']
            return [x + [int(eos_id)] for x in raw]
        return tok(list(tx), truncation=True, max_length=max_len)['input_ids']

    enc = _tokenize(texts)
    OVF = [0, 0]

    def _featurize(enc_, norms, hid):
        order_ = np.argsort([len(x) for x in enc_])
        Z_ = np.zeros((len(enc_), hid * len(L)), np.float32)
        batches = [order_[i:i + bs] for i in range(0, len(order_), bs)]

        def _run_batch_on(rep_idx, b):
            mm = _ms[rep_idx]
            dev = next(mm.parameters()).device
            Lm = max(len(enc_[j]) for j in b)
            ids = torch.full((len(b), Lm), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(b), Lm), dtype=torch.long)
            for r, j in enumerate(b):
                ids[r, :len(enc_[j])] = torch.tensor(enc_[j], dtype=torch.long)
                att[r, :len(enc_[j])] = 1
            hs = mm(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
            if not all(torch.isfinite(hs[l]).all() for l in L):
                mm.to(torch.bfloat16)
                hs = mm(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False).hidden_states
                mm.to(torch.float16)
                OVF[rep_idx] += 1
            mask = att.unsqueeze(-1).float()
            mask[:, 0] = 0
            _mg = {d_: mask.to(d_) for d_ in {hs[l].device for l in L}}
            Z_[b] = torch.cat([
                nm(((hs[l].float() * _mg[hs[l].device]).sum(1) / _mg[hs[l].device].sum(1).clamp(min=1)).cpu())
                for l, nm in zip(L, norms)
            ], -1).numpy()
            del hs, ids, att, mask, _mg

        def _safe_batch_on(rep_idx, b):
            try:
                _run_batch_on(rep_idx, b)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for j_single in b:
                    _run_batch_on(rep_idx, [j_single])

        if len(_ms) >= 2 and len(batches) >= 2:
            def _worker_rep(k):
                for b in batches[k::len(_ms)]:
                    _safe_batch_on(k, b)
            try:
                with ThreadPoolExecutor(max_workers=len(_ms)) as _ex:
                    for _fut in [_ex.submit(_worker_rep, k) for k in range(len(_ms))]:
                        _fut.result()
            except Exception as _dp_run_err:
                print(f'  [l24 {spec["name"]}] two-copy pass failed ({_dp_run_err!r:.100}); falling back to single copy', flush=True)
                del _ms[1:], _mods_list[1:]
                OVF[1] = 0
                gc.collect()
                torch.cuda.empty_cache()
                for b in batches:
                    _safe_batch_on(0, b)
        else:
            for b in batches:
                _safe_batch_on(0, b)
        return Z_

    P_acc, C_acc = 0.0, 0.0
    Z_final_te, Z_final_tr = None, None
    aw = spec.get('adapter_weights')
    if aw is None or len(aw) != len(staged_adapters):
        aw = [1.0 / len(staged_adapters)] * len(staged_adapters)

    for ai, ad in enumerate(staged_adapters):
        adp = os.path.join(ad, 'adapter') if os.path.exists(os.path.join(ad, 'adapter', 'adapter_config.json')) else ad
        acfg = json.load(open(os.path.join(adp, 'adapter_config.json')))
        scale = acfg['lora_alpha'] / acfg['r']
        sd = load_file(os.path.join(adp, 'adapter_model.safetensors'))
        deltas = []
        for k, v in sd.items():
            if '.lora_A.' not in k:
                continue
            name = k.replace('base_model.model.', '', 1).split('.lora_A.')[0]
            if name not in mods and ('model.' + name) in mods:
                name = 'model.' + name
            if name not in mods and 'layers.' in name:
                name = name[name.index('layers.'):]
            B_w = sd[k.replace('.lora_A.', '.lora_B.')]
            for _md in _mods_list:
                W_lin = _md[name].weight
                W_lin.add_(((B_w.to(W_lin.device, torch.float32) @ v.to(W_lin.device, torch.float32)) * scale).to(W_lin.dtype))
                deltas.append((W_lin, B_w, v))

        if os.path.exists(os.path.join(ad, 'heads.pt')):
            H = torch.load(os.path.join(ad, 'heads.pt'), map_location='cpu')
        else:
            H = dict(load_file(os.path.join(ad, 'heads.safetensors')))
        if os.path.exists(os.path.join(ad, 'meta.json')):
            _lab = json.load(open(os.path.join(ad, 'meta.json')))['labels']
            _perm = [_lab.index(l) for l in LABELS]
            for _p in ('plain', 'centered'):
                H[f'{_p}.weight'] = H[f'{_p}.weight'][_perm]
                H[f'{_p}.bias'] = H[f'{_p}.bias'][_perm]
        hid = H['norms.0.weight'].shape[0]
        norms = [torch.nn.LayerNorm(hid) for _ in L]
        for i, nm in enumerate(norms):
            nm.load_state_dict({'weight': H[f'norms.{i}.weight'], 'bias': H[f'norms.{i}.bias']})

        Z = _featurize(enc, norms, hid)
        if need_gauss and ai == len(staged_adapters) - 1:
            Z_final_te = Z.copy()
            if prefit_prm is None or sum(OVF) > 0:
                Z_final_tr = _featurize(_tokenize(TR), norms, hid)

        for W_lin, B_w, A_w in deltas:
            W_lin.sub_(((B_w.to(W_lin.device, torch.float32) @ A_w.to(W_lin.device, torch.float32)) * scale).to(W_lin.dtype))
        del deltas, sd
        gc.collect()
        torch.cuda.empty_cache()

        pw = H['plain.weight'].float().numpy()
        pb = H['plain.bias'].float().numpy()
        cw = H['centered.weight'].float().numpy()
        cb = H['centered.bias'].float().numpy()
        P_acc = P_acc + log_softmax_rows(Z @ pw.T + pb) * float(aw[ai])
        if groups is not None:
            Zc = Z.copy()
            for g in np.unique(groups):
                ii = groups == g
                Zc[ii] -= Zc[ii].mean(0)
            C_acc = C_acc + log_softmax_rows(Zc @ cw.T + cb) * float(aw[ai])
        print(f'  [l24 {spec["name"]}] adapter {ai + 1}/{len(staged_adapters)} ({os.path.basename(adapters[ai])}, w_ad={aw[ai]:.2f}) done (bf16_redo={sum(OVF)}, {time.time() - T0:.0f}s)', flush=True)
        del Z, H, norms

    del _ms, m, mods, _mods_list, tok, _featurize, _tokenize
    return P_acc, C_acc, Z_final_te, Z_final_tr, sum(OVF)


def _score_v5_l24_member(spec, base_dir, adapters, texts, groups):
    """Score a multi-fold V5/V6 `l24` member in an isolated frame and immediately verify VRAM release."""
    free_vram('', clear_staged=False)
    try:
        need_gauss = spec.get('gauss', 0) > 0 and ROWS_A.any()
        prefit_prm = _find_v5_gaussian_prefit(spec['name']) if (need_gauss and os.environ.get('NTL_DISABLE_GAUSS_PREFIT') != '1') else None
        P_acc, C_acc, Z_final_te, Z_final_tr, ovf_cnt = _extract_v5_l24_LP(
            spec, base_dir, adapters, texts, groups, need_gauss, prefit_prm
        )
    except Exception as _l24_err:
        print(f'  [l24 {spec["name"]} skipped after error] {_l24_err}', flush=True)
        free_vram(spec['name'])
        return
    free_vram(spec['name'])

    add_branch_a(spec['name'], P_acc, weight=spec['w'], is_logprob=True)
    if groups is not None and spec.get('twin', 0) > 0 and ROWS_A.any():
        twin_w = spec['w'] * spec['twin']
        add_branch_a(spec['name'] + '_twin', C_acc[ROWS_A], weight=twin_w, rows=ROWS_A, is_logprob=True)
    if need_gauss and Z_final_te is not None:
        if prefit_prm is not None and ovf_cnt == 0:
            prm = prefit_prm
            print(f'  [gauss_{spec["name"]}] loaded pre-fitted V5 Gaussian state (skipping 2,699-row TR pass)', flush=True)
        else:
            prm = fit_gauss(Z_final_tr, y, PROMPT, dict(GAUSS_SETTING, d=128))
            prm['T1'] = prm['Tg'] = 3.0
            print(f'  [gauss_{spec["name"]}] fitted d={prm["info"]["d"]}, shrinkage e/p={prm["info"]["a_e"]}/{prm["info"]["a_p"]}', flush=True)
            try:
                TRANSDUCTIVE_U_BANK[spec['name']] = (
                    transform_gauss(Z_final_tr, prm).astype(np.float32),
                    transform_gauss(Z_final_te, prm).astype(np.float32),
                )
            except Exception:
                pass
        lp_g = gauss_scores(Z_final_te[ROWS_A], np.unique(groups[ROWS_A], return_inverse=True)[1], prm)
        add_branch_a(spec['name'] + '_gauss', lp_g, weight=spec['gauss'], rows=ROWS_A, is_logprob=True)
    del Z_final_te, Z_final_tr
    gc.collect()


@torch.no_grad() if torch is not None else (lambda f: f)
def _extract_public_twostage_Z(ckpt_dir, base_dir, cfg_m, bs, col_perm, all_tx):
    """Isolated stack frame for loading one Public Two-Stage LoRA (`lora_qwen3_14b`, `lora_qwen25_14b`,
    `lora8b_v1`, or `lora14b_v1`), merging its adapter, using the checkpoint's training `eos_id`
    (fixing Kaggle's Qwen3-14B-Base chat tokenizer `151645` vs `151643` bug), and returning CPU NumPy arrays."""
    from safetensors.torch import load_file
    ckpt_dir = str(stage_checkpoint(ckpt_dir))
    keep, layers = cfg_m['keep'], cfg_m['layers']
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mcfg = AutoConfig.from_pretrained(base_dir)
    mcfg.num_hidden_layers, mcfg.use_cache = keep, False
    if getattr(mcfg, 'layer_types', None) is not None:
        mcfg.layer_types = mcfg.layer_types[:keep]
    hd = getattr(mcfg, 'head_dim', mcfg.hidden_size // mcfg.num_attention_heads)
    gib = 2 * (mcfg.vocab_size * mcfg.hidden_size + keep * (
        2 * mcfg.hidden_size * mcfg.num_attention_heads * hd
        + 2 * mcfg.hidden_size * mcfg.num_key_value_heads * hd
        + 3 * mcfg.hidden_size * mcfg.intermediate_size)) / 2 ** 30
    if gib > 13 and torch.cuda.device_count() > 1:
        mem = {i: '13GiB' for i in range(torch.cuda.device_count())}
        model = AutoModel.from_pretrained(base_dir, config=mcfg, dtype=dtype, device_map='auto', max_memory=mem).eval()
    else:
        model = AutoModel.from_pretrained(base_dir, config=mcfg, dtype=dtype).to('cuda:0').eval()
    model.norm = torch.nn.Identity()

    acfg = json.load(open(os.path.join(ckpt_dir, 'adapter', 'adapter_config.json')))
    scale = acfg['lora_alpha'] / acfg['r']
    sd = load_file(os.path.join(ckpt_dir, 'adapter', 'adapter_model.safetensors'))
    modules = dict(model.named_modules())
    for k, A_w in sd.items():
        if '.lora_A.' in k:
            mname = k.split('.lora_A.')[0]
            lin = modules[mname[mname.index('layers.'):]]
            B_w = sd[k.replace('.lora_A.', '.lora_B.')]
            lin.weight.add_(((B_w.float().to(lin.weight.device) @ A_w.float().to(lin.weight.device)) * scale).to(lin.weight.dtype))
    del sd, modules, lin

    heads = load_file(os.path.join(ckpt_dir, 'heads.safetensors'))
    H = model.config.hidden_size
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(H) for _ in layers]).to('cuda:0').float()
    norms.load_state_dict({k[len('norms.'):]: v for k, v in heads.items() if k.startswith('norms.')})
    plain_w = heads['plain.weight'].float().numpy()[col_perm].copy()
    plain_b = heads['plain.bias'].float().numpy()[col_perm].copy()
    cent_w = heads['centered.weight'].float().numpy()[col_perm].copy()
    cent_b = heads['centered.bias'].float().numpy()[col_perm].copy()
    del heads

    # CRITICAL FIX: Use `eos_id` saved in `meta.json['cfg']` (151643 `<|endoftext|>`), NOT Kaggle Qwen3-14B's chat `151645` (`<|im_end|>`)!
    eos_id = int(cfg_m.get('eos_id', tok.eos_token_id))
    print(f'  training eos_id={eos_id} (base tokenizer eos_token_id={tok.eos_token_id})', flush=True)
    ids = tok(list(all_tx), truncation=True, max_length=cfg_m['max_len'] - 1)['input_ids']
    ids = [x + [eos_id] for x in ids]
    order = np.argsort([len(x) for x in ids], kind='stable')
    all_Z = np.zeros((len(ids), H * len(layers)), np.float32)

    def _embed_batch(idx):
        enc = tok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to(model.embed_tokens.weight.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        if not all(torch.isfinite(hs[l]).all() for l in layers):
            model.to(torch.bfloat16)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            model.to(dtype)
        m = enc['attention_mask'].unsqueeze(-1).float().to('cuda:0')
        m[:, 0] = 0
        den = m.sum(1).clamp(min=1)
        all_Z[idx] = torch.cat([nm((hs[l].to('cuda:0').float() * m).sum(1) / den) for l, nm in zip(layers, norms)], -1).cpu().numpy()
        del hs, enc, m, den

    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        try:
            _embed_batch(idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for i_single in idx:
                _embed_batch([i_single])

    del model, norms, tok, _embed_batch
    return all_Z, plain_w, plain_b, cent_w, cent_b


@torch.no_grad() if torch is not None else (lambda f: f)
def _extract_phase2_Z(key, ck, meta, base_dir, texts, parity_texts, is_two_stage):
    """Isolated stack frame for loading one Phase-2 LoRA (`qwen35_lora` or `gemma4_lora`),
    optionally scoring `tokattn_q35` on the frozen Qwen3.5-9B trunk BEFORE attaching LoRA adapters,
    verifying anchor parity, and returning CPU NumPy feature matrices so 100% of GPU tensors are freed on return."""
    global _TOKATTN_Q35_DONE
    from safetensors.torch import load_file
    import torch.nn.functional as F

    class _InfLoRALinear(torch.nn.Module):
        def __init__(self, base, lora_A, lora_B, alpha, r):
            super().__init__()
            self.base = base
            self.lora_A = torch.nn.Parameter(lora_A.float(), requires_grad=False)
            self.lora_B = torch.nn.Parameter(lora_B.float(), requires_grad=False)
            self.scale = alpha / r

        def forward(self, x):
            out = self.base(x)
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
            return out + delta.to(out.dtype)

    if str(base_dir).startswith('/kaggle/input/datasets/'):
        base_dir = str(stage_checkpoint(base_dir, max_bytes=int(20 * 2**30)))
    ltok = AutoTokenizer.from_pretrained(base_dir)
    ltok.padding_side = 'right'
    if ltok.pad_token is None:
        ltok.pad_token = ltok.eos_token
    pad_id = ltok.pad_token_id if ltok.pad_token_id is not None else ltok.eos_token_id
    bos = meta.get('bos', [])
    max_len = meta.get('max_len', 448)
    pool_layers = meta['pool_layers']
    depth = meta['depth']
    H = meta['hidden_size']

    cfg = AutoConfig.from_pretrained(base_dir)
    tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
    tcfg.num_hidden_layers = depth
    if getattr(tcfg, 'layer_types', None) is not None:
        tcfg.layer_types = tcfg.layer_types[:depth]
    kw = dict(config=cfg, dtype=torch.float16, device_map='auto')
    if H >= 5120 and torch.cuda.device_count() > 1:
        kw['max_memory'] = {i: '13GiB' for i in range(torch.cuda.device_count())}
    full = AutoModel.from_pretrained(base_dir, **kw).eval()
    backbone = full.language_model if hasattr(full, 'language_model') else full
    if meta.get('identity_norm', False) and hasattr(backbone, 'norm'):
        backbone.norm = torch.nn.Identity()
    del full

    # Reuse the already-loaded frozen Qwen3.5-9B trunk to score `tokattn_q35` BEFORE attaching LoRA adapters!
    # This eliminates 2 redundant 18-GiB FUSE loads of `bbucxi/qwen35-9b-safetensors` (saving ~4.7 hours of I/O).
    P_tokattn = None
    if key == 'qwen35_lora' and not _TOKATTN_Q35_DONE:
        tk_hits = input_glob('**/tokattn_final.pt')
        if tk_hits and depth >= 19:
            d_tk = torch.load(tk_hits[0], map_location='cpu')
            if list(d_tk['classes']) == LABELS:
                if TINY:
                    acc_tk = float(np.mean(_score_tokattn_with_model(backbone, ltok, d_tk, TR[:40], decoder=True, bs=8).argmax(1) == y[:40]))
                    print(f'  tokattn_q35 in-sample check on 40 training rows: acc {acc_tk:.2f}', flush=True)
                    assert acc_tk > 0.5, 'tokattn_q35 does not reproduce its training fit'
                P_tokattn = _score_tokattn_with_model(backbone, ltok, d_tk, texts, decoder=True, bs=8)
                _TOKATTN_Q35_DONE = True
            del d_tk

    lora_sd = load_file(str(ck / 'lora_weights.safetensors'))
    for li, layer in enumerate(backbone.layers):
        for name, mod in list(layer.named_modules()):
            kA = f'layers.{li}.{name}.lora_A'
            kB = f'layers.{li}.{name}.lora_B'
            if isinstance(mod, torch.nn.Linear) and kA in lora_sd:
                parent = layer.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else layer
                dev_m = mod.weight.device
                setattr(parent, name.rsplit('.', 1)[-1],
                        _InfLoRALinear(mod, lora_sd[kA].to(dev_m), lora_sd[kB].to(dev_m), meta['alpha'], meta['r']))
    del lora_sd

    heads_sd = load_file(str(ck / 'heads.safetensors'))
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(H) for _ in pool_layers])
    norms.load_state_dict({k[len('norms.'):]: v for k, v in heads_sd.items() if k.startswith('norms.')})
    dev = backbone.get_input_embeddings().weight.device
    norms = norms.to(dev).float().eval()
    del heads_sd

    def encode_p2(tx):
        raw = ltok(list(tx), add_special_tokens=False, truncation=True, max_length=max_len - 1 - len(bos))['input_ids']
        return [bos + x + [ltok.eos_token_id] for x in raw]

    def embed_p2(id_list, bs):
        Z_out = np.zeros((len(id_list), H * len(pool_layers)), dtype=np.float32)
        order = np.argsort([-len(x) for x in id_list], kind='stable')
        for b0 in range(0, len(order), bs):
            idx = order[b0:b0 + bs]
            L_max = max(len(id_list[i]) for i in idx)
            x = torch.full((len(idx), L_max), pad_id, dtype=torch.long, device=dev)
            m = torch.zeros((len(idx), L_max), dtype=torch.long, device=dev)
            for r_i, s_i in enumerate(idx):
                seq = id_list[s_i]
                x[r_i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                m[r_i, :len(seq)] = 1
            with torch.autocast('cuda', dtype=torch.float16):
                hs = backbone(input_ids=x, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
            mm = m.unsqueeze(-1).float()
            mm[:, 0] = 0
            Z_out[idx] = torch.cat([
                nm((hs[l].float() * mm.to(hs[l].device)).sum(1).to(dev) / mm.sum(1).clamp(min=1).to(dev))
                for l, nm in zip(pool_layers, norms)
            ], -1).cpu().numpy()
            del hs, x, m, mm
        return np.nan_to_num(Z_out)

    if (ck / 'anchor_features.npz').exists():
        a = np.load(ck / 'anchor_features.npz')['features'].astype(np.float32)
        Za = embed_p2(encode_p2(parity_texts), 3)
        rel = float(np.abs(Za - a).mean() / (np.abs(a).mean() + 1e-9))
        print(f'  {key} parity vs saved anchor features: max abs {float(np.abs(Za - a).max()):.4f}, mean rel {rel:.5f}', flush=True)
        assert rel < 0.03, f'{key}: features do not match the checkpoint anchors (rel={rel:.4f})'

    if is_two_stage and ROWS_A.any() and key != 'qwen35_lora':
        all_Z_p2 = embed_p2(encode_p2(list(texts) + list(TR)), LORA_BS)
        Z, Z_tr_p2 = all_Z_p2[:len(texts)].copy(), all_Z_p2[len(texts):].copy()
        del all_Z_p2
    else:
        Z, Z_tr_p2 = embed_p2(encode_p2(texts), LORA_BS), None
    del backbone, norms, ltok, embed_p2, encode_p2
    return Z, Z_tr_p2, P_tokattn


@torch.no_grad() if torch is not None else (lambda f: f)
def _score_part_two_deberta(texts):
    """Score the fully fine-tuned Two-Stage `deberta_v3_large` (0.546 CV alone) from `nishantdahal/ntl-handwriting-blend`,
    and if `bgunshui/ntl-train-deberta-b` or `bgunshui/ntl-train-deberta` (`deb_pool/meta.json`, fine-tuned on Clean Open Pool v13)
    is also attached (and not in 0.683 `HAS_NATIVE_QWEN8` single-`deb` mode), average their log-probabilities inside the single `deberta_v3_large_2stage` slot (`w=1.0`)."""
    from safetensors.torch import load_file
    hits = input_glob('**/deberta_v3_large/meta.json')
    use_deb_pool = not HAS_NATIVE_QWEN8 or os.environ.get('NTL_ENABLE_DEB_POOL') == '1'
    pool_hits = input_glob('**/deb_pool/meta.json') if use_deb_pool else []
    all_hits = (hits[:1] if hits else []) + (pool_hits[:1] if pool_hits else [])
    if not all_hits:
        return None
    lp_acc = 0.0
    for h_path in all_hits:
        ck = str(stage_checkpoint(os.path.dirname(h_path)))
        meta = json.load(open(os.path.join(ck, 'meta.json')))
        col_perm = [list(meta['labels']).index(l) for l in LABELS]
        etok = AutoTokenizer.from_pretrained(os.path.join(ck, 'encoder'))
        enc = AutoModel.from_pretrained(os.path.join(ck, 'encoder'), dtype=torch.float32).to('cuda:0').eval()
        head = load_file(os.path.join(ck, 'head.safetensors'))
        W_d = head['weight'].float().numpy()[col_perm].copy()
        b_d = head['bias'].float().numpy()[col_perm].copy()
        del head
        ids = etok(list(texts), truncation=True, max_length=meta['max_len'])['input_ids']
        order = np.argsort([len(x) for x in ids], kind='stable')
        Z = np.zeros((len(ids), enc.config.hidden_size), np.float32)
        with torch.inference_mode():
            for s in range(0, len(order), 32):
                idx = order[s:s + 32]
                bt = etok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to('cuda:0')
                m = bt['attention_mask'].unsqueeze(-1).float()
                Z[idx] = ((enc(**bt).last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
                del bt, m
        del enc, etok
        free_vram('deberta_v3_large_2stage')
        lp_acc = lp_acc + log_softmax_rows(Z @ W_d.T + b_d) / len(all_hits)
    return lp_acc


@torch.no_grad() if torch is not None else (lambda f: f)
def _score_twostage_seqcls_encoder(enc_name, texts):
    """Score a Two-Stage `AutoModelForSequenceClassification` encoder (`modernbert` [0.569 CV] or `desklib` [0.523 CV])
    from `nuridudak/ntl-two-stage-encoders`, staging to `/tmp` first."""
    from transformers import AutoModelForSequenceClassification
    hits = [c for c in ALL_CONFIG_JSONS if c.endswith(f'/{enc_name}/config.json') and 'ntl-two-stage-encoders' in c]
    if not hits:
        hits = [c for c in input_glob(f'**/{enc_name}/config.json') if 'deberta-v3-large' not in c]
    if not hits:
        return None
    ck = str(stage_checkpoint(os.path.dirname(hits[0])))
    tok = AutoTokenizer.from_pretrained(ck)
    model = AutoModelForSequenceClassification.from_pretrained(ck, dtype=torch.float32).to('cuda:0').eval()
    ckpt_labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    col_perm = [ckpt_labels.index(l) for l in LABELS]
    ids = tok(list(texts), truncation=True, max_length=512)['input_ids']
    order = np.argsort([len(x) for x in ids], kind='stable')
    logits = np.zeros((len(texts), len(ckpt_labels)), np.float32)
    with torch.inference_mode():
        for s in range(0, len(order), 64):
            idx = order[s:s + 64]
            b = tok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to('cuda:0')
            with torch.autocast('cuda', dtype=torch.float16):
                lg = model(**b).logits.float()
            if not torch.isfinite(lg).all():
                lg = model(**b).logits.float()
            logits[idx] = lg.cpu().numpy()
            del b, lg
    del model, tok
    free_vram(f'twostage_{enc_name}')
    return softmax_rows(logits[:, col_perm].astype(np.float64))


@torch.no_grad() if torch is not None else (lambda f: f)
def _score_hf_cls_branch_a(name, ckpt_dir, texts, max_len=512, bs=16, extra_kw=None):
    """Score a fine-tuned sequence classifier (`ours_mbert` / `document-modernbert-07nov` or `deb_v3_cls` / `desklib`)
    in fp32 with `id2label` alignment and a 40-row in-sample sanity check, matching `areebbb` 0.673/0.675 (`hf_cls`)."""
    from transformers import AutoModelForSequenceClassification
    ck = str(stage_checkpoint(ckpt_dir))
    ctok = AutoTokenizer.from_pretrained(ck)
    kw = dict(dtype=torch.float32)
    if extra_kw:
        kw.update(extra_kw)
    cls_m = AutoModelForSequenceClassification.from_pretrained(ck, **kw).to('cuda:0').eval()
    ckpt_labels = [cls_m.config.id2label[i] for i in range(cls_m.config.num_labels)]
    col_perm = [ckpt_labels.index(l) for l in LABELS]

    def _cls_logits(tx_list):
        ids = ctok(list(tx_list), truncation=True, max_length=max_len)['input_ids']
        order = np.argsort([len(x) for x in ids], kind='stable')
        Z_out = np.zeros((len(ids), len(ckpt_labels)), np.float32)
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                bt = ctok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to('cuda:0')
                Z_out[idx] = cls_m(**bt).logits.float().cpu().numpy()
                del bt
        return Z_out[:, col_perm]

    acc40 = float((_cls_logits(TR[:40]).argmax(1) == y[:40]).mean())
    print(f'  [{name}] in-sample check on 40 training rows: acc {acc40:.3f}', flush=True)
    assert acc40 > 0.30, f'{name} failed in-sample sanity check (acc={acc40:.3f})'
    zz = _cls_logits(texts)
    del cls_m, ctok, _cls_logits
    free_vram(name)
    return log_softmax_rows(zz)


def run_phase2_checkpoints(texts, parity_texts):
    global _TOKATTN_Q35_DONE
    if DROP_Q35:
        _q35_fast = False
        _TOKATTN_Q35_DONE = True
    else:
        _q35_hits = input_glob('**/qwen35_lora_final/COMPLETE.json')
        _q35_fast = False
        if _q35_hits:
            _q35_meta = json.loads((pathlib.Path(os.path.dirname(_q35_hits[0])) / 'COMPLETE.json').read_text())
            _q35_base = _find_backbone_p2(_q35_meta['match'])
            if _q35_base and check_io_fast(_q35_base, 'qwen35-9b-safetensors', min_mb_s=20.0):
                _q35_fast = True
            else:
                _TOKATTN_Q35_DONE = True

    # 0) V5 120k-Pool (`q14v5`, `q8v5`, `ll8v5`) Multi-Fold LoRA24 Families
    for v5_spec in V5_MULTIFOLD_SPECS:
        if v5_spec['name'] not in ('q14v5', 'q8v5', 'll8v5') and not _ENABLE_LEGACY_PHASE2:
            continue
        adapters = _find_multifold_adapters(v5_spec['tag'])
        if not adapters:
            continue
        base_dir = _find_backbone_p2(v5_spec['base'])
        if base_dir is None:
            print(f'  [{v5_spec["name"]}] {len(adapters)} adapter(s) found, but base model {v5_spec["base"]} not attached; skipping', flush=True)
            continue
        print(f'[Branch A] Scoring multi-fold {v5_spec["name"]} ({len(adapters)} adapters) on base {base_dir}', flush=True)
        _score_v5_l24_member(v5_spec, base_dir, adapters, texts, G_A)

    # Detect whether Part-Two (`lora_qwen3_14b` from `nishantdahal/ntl-handwriting-blend`) is attached.
    _has_part2 = len(input_glob('**/lora_qwen3_14b/meta.json')) > 0

    # 1) Public Two-Stage LoRAs (`lora_qwen3_14b` / 3-adapter `n14b_proven` & `lora_qwen25_14b`, or fallback `lora8b_v1` & `lora14b_v1`)
    for ckpt_name, mc_raw in PUBLIC_TWOSTAGE_LORAS.items():
        if (_has_part2 or HAS_V5_ADAPTERS) and ckpt_name in ('lora8b_v1', 'lora14b_v1'):
            continue
        hits = input_glob(f'**/{ckpt_name}/meta.json')
        if not hits:
            continue
        mc = dict(mc_raw)
        base_dir = _find_backbone_p2(mc['base'])
        if base_dir is None:
            print(f'  [{ckpt_name}] meta.json found, but base model {mc["base"]} not attached; skipping', flush=True)
            continue
        ckpt_dir = os.path.dirname(hits[0])
        meta = json.load(open(os.path.join(ckpt_dir, 'meta.json')))
        cfg_m = meta['cfg']

        if HAS_V5_ADAPTERS and ckpt_name == 'lora_qwen3_14b':
            # In `0.684` SOTA (`HAS_NATIVE_QWEN8`), `n14b_clean` blends `[OQ4, N14B]` at `[0.72, 0.28]` (`w=2.50, twin=0.35`),
            # completely ablating the destructive legacy `v1` (`OQ1`) adapter.
            _oq4_hits = input_glob('**/ntl-q14-lora-v4/heads.safetensors')
            if HAS_NATIVE_QWEN8 and _oq4_hits and os.environ.get('NTL_DISABLE_N14B_CLEAN') != '1':
                _q14_clean_adapters = [os.path.dirname(_oq4_hits[0]), ckpt_dir]
                _n14b_clean_spec = dict(
                    name='n14b_clean', tag='n14b_clean',
                    keep=cfg_m['keep'], layers=cfg_m['layers'],
                    adapter_weights=[0.72, 0.28],
                    w=2.500, bs=mc['bs'], max_len=cfg_m['max_len'],
                    twin=0.350, gauss=0.0, no_final_norm=True, eos_id=cfg_m.get('eos_id', 151643),
                )
                print(f'[Branch A] Scoring 0.684 n14b_clean ([OQ4 0.72, N14B 0.28], w=2.50) on base {base_dir}', flush=True)
                _score_v5_l24_member(_n14b_clean_spec, base_dir, _q14_clean_adapters, texts, G_A)
                continue
            _use_n14b_3adapter = (not HAS_NATIVE_QWEN8) or os.environ.get('NTL_ENABLE_N14B_3ADAPTER') == '1'
            _oq1_hits = input_glob('**/ntl-q14-lora/heads.safetensors') if _use_n14b_3adapter else []
            _oq4_fb = _oq4_hits if _use_n14b_3adapter else []
            if _oq1_hits or _oq4_fb:
                _q14_adapters = [ckpt_dir]
                if _oq1_hits:
                    _q14_adapters.append(os.path.dirname(_oq1_hits[0]))
                if _oq4_fb:
                    _q14_adapters.append(os.path.dirname(_oq4_fb[0]))
                _n14b_spec = dict(
                    name='n14b_proven', tag='n14b_proven',
                    keep=cfg_m['keep'], layers=cfg_m['layers'],
                    w=2.800, bs=mc['bs'], max_len=cfg_m['max_len'],
                    twin=0.350, gauss=0.0, no_final_norm=True, eos_id=cfg_m.get('eos_id', 151643),
                )
                print(f'[Branch A] Scoring multi-adapter n14b_proven ({len(_q14_adapters)} adapters, w=2.80) on base {base_dir}', flush=True)
                _score_v5_l24_member(_n14b_spec, base_dir, _q14_adapters, texts, G_A)
                continue
            mc.update(w=2.500, twin_w=2.500 * 0.35, gauss_w=0.0)
        elif HAS_V5_ADAPTERS and ckpt_name == 'lora_qwen25_14b':
            mc.update(w=1.000, twin_w=1.000 * 0.35, gauss_w=0.0)

        ckpt_labels = list(meta['labels'])
        col_perm = [ckpt_labels.index(l) for l in LABELS]
        print(f'[Branch A] Loading {ckpt_name} from {ckpt_dir} (base: {base_dir})', flush=True)
        try:
            # Only run the 2,699-row TR pass when `ROWS_A.any()` is True (skips 2,699 rows on the 3-row commit!)
            need_gauss = bool(ROWS_A.any()) and mc.get('gauss_w', 0) > 0
            all_tx = (list(texts) + list(TR)) if need_gauss else list(texts)
            all_Z, plain_w, plain_b, cent_w, cent_b = _extract_public_twostage_Z(
                ckpt_dir, base_dir, cfg_m, mc['bs'], col_perm, all_tx
            )
            free_vram(ckpt_name)

            Z_te = all_Z[:len(texts)]
            add_branch_a(ckpt_name, log_softmax_rows(Z_te @ plain_w.T + plain_b), weight=mc['w'], is_logprob=True)
            if ROWS_A.any():
                Zc = group_centre_dense(Z_te[ROWS_A], G_A[ROWS_A])
                add_branch_a(ckpt_name + '_twin', log_softmax_rows(Zc @ cent_w.T + cent_b), weight=mc['twin_w'], rows=ROWS_A, is_logprob=True)
            if need_gauss:
                Z_tr = all_Z[len(texts):]
                prm_g = fit_gauss(Z_tr, y, PROMPT, dict(GAUSS_SETTING, d=128))
                prm_g['T1'] = prm_g['Tg'] = 3.0
                print(f'  gauss_{ckpt_name}: d {prm_g["info"]["d"]}, shrinkage e/p {prm_g["info"]["a_e"]}/{prm_g["info"]["a_p"]}, lam pct {prm_g["info"]["lam_pct"]}', flush=True)
                lp_g = gauss_scores(Z_te[ROWS_A], np.unique(G_A[ROWS_A], return_inverse=True)[1], prm_g)
                _gauss_fn = add_ortho if ckpt_name == 'lora_qwen3_14b' else add_branch_a
                _gauss_fn(f'gauss_{ckpt_name}', np.exp(lp_g), weight=mc['gauss_w'], rows=ROWS_A)
                del Z_tr, prm_g
            del all_Z, Z_te
        except Exception as _p2l_err:
            print(f'  [{ckpt_name} skipped] {_p2l_err}', flush=True)
            free_vram(ckpt_name)
        gc.collect()
        if _IS_AB_GPU_CHILD:
            _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])

    # 2) Two-Stage Fine-Tuned Bidirectional Encoders (`deberta_v3_large` [w=1.00] + fallback 0.675 Shared Sequence-Classifier Slot [`ours_mbert` 1.40 + `deb_v3_cls` 0.80])
    #    Note: In `0.681 / 0.682 / 0.683` (`HAS_NATIVE_QWEN8`), `sequence_classifiers = []` so `sk_div=1` divides `LOGIT_A` by the exact 16 active votes.
    try:
        _lp_deb2 = _score_part_two_deberta(texts)
        if _lp_deb2 is not None:
            _w_deb2 = 1.000 if HAS_V5_ADAPTERS else 0.250
            add_branch_a('deberta_v3_large_2stage', _lp_deb2, weight=_w_deb2, is_logprob=True)
            del _lp_deb2
    except Exception as _deb2_err:
        print(f'  [deberta_v3_large_2stage skipped] {_deb2_err}', flush=True)
        free_vram('deberta_v3_large_2stage')

    _use_hf_cls_slot = (not HAS_NATIVE_QWEN8 or os.environ.get('NTL_ENABLE_HF_CLS_SLOT') == '1') and os.environ.get('NTL_DISABLE_HF_CLS_SLOT') != '1'
    if HAS_V5_ADAPTERS and _use_hf_cls_slot:
        _mbert_hits = input_glob('**/ours_mbert/config.json') or input_glob('**/document-modernbert-07nov/**/final/config.json')
        _deb_cls_hits = [c for c in ALL_CONFIG_JSONS if c.endswith('/desklib/config.json') and 'ntl-two-stage-encoders' in c]
        if not _deb_cls_hits:
            _deb_cls_hits = input_glob('**/ntl-two-stage-encoders/desklib/config.json') or input_glob('**/document-deberta-07nov/**/final/config.json')
        if _mbert_hits and _deb_cls_hits:
            try:
                _lp_mbert = _score_hf_cls_branch_a('ours_mbert', os.path.dirname(_mbert_hits[0]), texts, max_len=512, bs=16, extra_kw={'attn_implementation': 'sdpa'})
                add_branch_a('ours_mbert', _lp_mbert, weight=1.400, is_logprob=True)
                del _lp_mbert
            except Exception as _mb_err:
                print(f'  [ours_mbert skipped] {_mb_err}', flush=True)
            try:
                _lp_dcls = _score_hf_cls_branch_a('deb_v3_cls', os.path.dirname(_deb_cls_hits[0]), texts, max_len=384, bs=16)
                add_branch_a('deb_v3_cls', _lp_dcls, weight=0.800, is_logprob=True)
                del _lp_dcls
            except Exception as _dc_err:
                print(f'  [deb_v3_cls skipped] {_dc_err}', flush=True)
        elif _mbert_hits:
            try:
                _lp_mbert = _score_hf_cls_branch_a('ours_mbert', os.path.dirname(_mbert_hits[0]), texts, max_len=512, bs=16, extra_kw={'attn_implementation': 'sdpa'})
                add_branch_a('ours_mbert', _lp_mbert, weight=2.200, is_logprob=True)
                del _lp_mbert
            except Exception as _mb_err:
                print(f'  [ours_mbert skipped] {_mb_err}', flush=True)
        elif _deb_cls_hits:
            try:
                _lp_dcls = _score_hf_cls_branch_a('deb_v3_cls', os.path.dirname(_deb_cls_hits[0]), texts, max_len=384, bs=16)
                add_branch_a('deb_v3_cls', _lp_dcls, weight=2.200, is_logprob=True)
                del _lp_dcls
            except Exception as _dc_err:
                print(f'  [deb_v3_cls skipped] {_dc_err}', flush=True)
    if os.environ.get('NTL_ENABLE_EXTRA_ENCODERS') == '1':
        for _enc2_name, _enc2_w in [('modernbert', 0.280), ('desklib', 0.050)]:
            try:
                _P_e2 = _score_twostage_seqcls_encoder(_enc2_name, texts)
                if _P_e2 is not None:
                    add_ortho(f'{_enc2_name}_2stage', _P_e2, weight=_enc2_w)
                    del _P_e2
            except Exception as _e2_err:
                print(f'  [{_enc2_name}_2stage] skipped: {_e2_err}', flush=True)

    # 3) Phase 2 Two-Stage LoRAs (only active when trained on Clean Open Pool v11/v13 or `NTL_ENABLE_LEGACY_PHASE2=1`)
    for key, marker, w_plain, w_twin, w_gauss in PHASE2_LORAS:
        if key == 'qwen35_lora' and not _q35_fast:
            continue
        hits = input_glob(marker)
        if not hits:
            continue
        ck = pathlib.Path(os.path.dirname(hits[0]))
        meta = json.loads((ck / 'COMPLETE.json').read_text())
        if HAS_V5_ADAPTERS and not (meta.get('clean_openpool_v13') or _ENABLE_LEGACY_PHASE2):
            continue
        if (time.time() - T0) > 25000:
            print(f'  {key}: skipping to preserve submission time budget ({time.time() - T0:.0f}s elapsed)', flush=True)
            continue
        base_dir = _find_backbone_p2(meta['match'])
        if base_dir is None or not check_io_fast(base_dir, key, min_mb_s=20.0):
            print(f'  {key}: base model {meta["match"]} unavailable or throttled; skipping', flush=True)
            continue
        is_two_stage = meta.get('recipe') == 'two_stage_same_prompt_triplet'
        eff_w_plain = w_plain if is_two_stage else min(w_plain, 0.050)
        eff_w_twin = w_twin if is_two_stage else min(w_twin, 0.040)
        eff_w_gauss = w_gauss
        print(f'[Phase 2] Loading {key} ({"Two-Stage Triplet" if is_two_stage else "v1 Legacy"}) from {ck} (base: {base_dir})', flush=True)
        W[key] = eff_w_plain
        LORA_TWIN_W[key] = eff_w_twin

        ro = np.load(ck / 'readouts.npz')
        ro_classes = [str(c) for c in ro['classes']]
        ro_perm = [ro_classes.index(l) for l in LABELS]

        Z, Z_tr_p2, P_tokattn = _extract_phase2_Z(key, ck, meta, base_dir, texts, parity_texts, is_two_stage)
        free_vram(key)
        if P_tokattn is not None:
            add_member('tokattn_q35', P_tokattn)
            del P_tokattn

        # Collect pre-fitted within-family neural specialist heads (`claude`, `gpt`, `gemini`, `glm`) from `readouts.npz`
        if ro_classes == LABELS:
            for _fam in ('claude', 'gpt', 'gemini', 'glm'):
                if f'{_fam}_coef' in ro.files and f'{_fam}_intercept' in ro.files:
                    _f_lg = Z @ ro[f'{_fam}_coef'].T + ro[f'{_fam}_intercept']
                    PHASE2_FAMILY_LOGITS[_fam].append((eff_w_plain, log_softmax_rows(_f_lg)))

        plain_coef = ro['plain_coef'][ro_perm]
        plain_int = ro['plain_intercept'][ro_perm]
        p_plain = softmax_rows(Z @ plain_coef.T + plain_int)
        if 'lr_plain_coef' in ro:
            lr_coef = ro['lr_plain_coef'][ro_perm]
            lr_int = ro['lr_plain_intercept'][ro_perm]
            p_plain = 0.85 * p_plain + 0.15 * softmax_rows(Z @ lr_coef.T + lr_int)

        if is_two_stage:
            if key == 'qwen35_lora':
                add_ortho(key, p_plain, weight=eff_w_plain)
            else:
                # Route `gemma4_lora` and `lora8b_2stage` directly into Branch A (`LP_A`) with log-probabilities (Version 14 `0.658` recipe)
                _slot = 'q8v5' if (key == 'lora8b_2stage' and 'q8v5' in LP_A) else key
                add_branch_a(_slot, np.log(np.clip(p_plain, 1e-9, 1.0)), weight=eff_w_plain, is_logprob=True)
            if ROWS_A.any():
                Zc_a = group_centre_dense(Z[ROWS_A], G_A[ROWS_A])
                c_coef = ro['center_coef'][ro_perm]
                c_int = ro['center_intercept'][ro_perm]
                p_ca = softmax_rows(Zc_a @ c_coef.T + c_int)
                if 'chunk_coef' in ro:
                    k_coef = ro['chunk_coef'][ro_perm]
                    k_int = ro['chunk_intercept'][ro_perm]
                    p_ca = 0.85 * p_ca + 0.15 * softmax_rows(Zc_a @ k_coef.T + k_int)
                if key == 'qwen35_lora':
                    add_ortho(key + '_twin', p_ca, weight=eff_w_twin, rows=ROWS_A)
                else:
                    add_branch_a(_slot + '_twin', np.log(np.clip(p_ca, 1e-9, 1.0)), weight=eff_w_twin, rows=ROWS_A, is_logprob=True)
            if Z_tr_p2 is not None and ROWS_A.any():
                prm_p2 = fit_gauss(Z_tr_p2, y, PROMPT, dict(GAUSS_SETTING, d=128))
                prm_p2['T1'] = prm_p2['Tg'] = 3.0
                print(f'  gauss_{key}: d {prm_p2["info"]["d"]}, shrinkage e/p {prm_p2["info"]["a_e"]}/{prm_p2["info"]["a_p"]}, lam pct {prm_p2["info"]["lam_pct"]}', flush=True)
                try:
                    TRANSDUCTIVE_U_BANK[key] = (
                        transform_gauss(Z_tr_p2, prm_p2).astype(np.float32),
                        transform_gauss(Z, prm_p2).astype(np.float32),
                    )
                except Exception:
                    pass
                lp_p2 = gauss_scores(Z[ROWS_A], np.unique(G_A[ROWS_A], return_inverse=True)[1], prm_p2)
                if key == 'qwen35_lora':
                    add_ortho(f'gauss_{key}', np.exp(lp_p2), weight=eff_w_gauss, rows=ROWS_A)
                else:
                    add_branch_a(_slot + '_gauss', lp_p2, weight=eff_w_gauss, rows=ROWS_A, is_logprob=True)
                del prm_p2
            del Z_tr_p2
        else:
            add_member(key, p_plain, is_unary=True)
            if key in LORA_TWIN_W and GROUP_ROWS.any():
                Zc = group_centre_dense(Z[GROUP_ROWS], G_TE[GROUP_ROWS])
                lc = Zc @ ro['center_coef'][ro_perm].T + ro['center_intercept'][ro_perm]
                p_c = softmax_rows(lc)
                if 'chunk_coef' in ro:
                    lk = Zc @ ro['chunk_coef'][ro_perm].T + ro['chunk_intercept'][ro_perm]
                    p_c = 0.65 * p_c + 0.35 * softmax_rows(lk)
                add_member(key + '_twin', p_c, rows=GROUP_ROWS, weight=LORA_TWIN_W[key], is_unary=False)

        del ro, Z
        gc.collect()

    # Check for pre-fitted Qwen3-14B-Base frozen heads (only if no 14B Two-Stage LoRA ran)
    q14_hits = input_glob('**/qwen14_heads/COMPLETE.json')
    if q14_hits and 'lora14b_2stage' not in W and not input_glob('**/lora_qwen3_14b/meta.json') and not input_glob('**/lora14b_v1/meta.json') and (time.time() - T0) < 4200:
        ck14 = pathlib.Path(os.path.dirname(q14_hits[0]))
        meta14 = json.loads((ck14 / 'COMPLETE.json').read_text())
        q14_dir = _find_backbone_p2(dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40))
        if q14_dir is not None:
            print(f'[Phase 2] Running pre-fitted Qwen3-14B-Base heads from {ck14}', flush=True)
            W['qwen14_heads'] = 0.05
            TWIN_W['qwen14_heads'] = 0.08
            lays14 = meta14['layers']
            tok14 = AutoTokenizer.from_pretrained(q14_dir)
            tok14.padding_side = 'right'
            if tok14.pad_token is None:
                tok14.pad_token = tok14.eos_token
            cfg14 = AutoConfig.from_pretrained(q14_dir)
            cfg14.num_hidden_layers = max(lays14) + 1
            if getattr(cfg14, 'layer_types', None) is not None:
                cfg14.layer_types = cfg14.layer_types[:max(lays14) + 1]
            model14 = AutoModel.from_pretrained(
                q14_dir, config=cfg14, dtype=torch.float16, device_map='auto', max_memory={0: '13GiB', 1: '13GiB'}
            ).eval()
            H14 = cfg14.hidden_size
            dev14 = model14.get_input_embeddings().weight.device
            Ete14 = np.zeros((len(texts), len(lays14) * H14), dtype=np.float32)
            order14 = np.argsort([len(t) for t in texts])
            for b0 in range(0, len(texts), 8):
                idx = order14[b0:b0 + 8]
                batch = [(tok14.bos_token + texts[i]) if tok14.bos_token else texts[i] for i in idx]
                enc = tok14(batch, return_tensors='pt', padding=True, truncation=True, max_length=512,
                            add_special_tokens=False).to(dev14)
                hs = model14(**enc, output_hidden_states=True, use_cache=False).hidden_states
                m = enc['attention_mask'].unsqueeze(-1).float()
                m[:, 0] = 0
                for li, L in enumerate(lays14):
                    h = hs[L].float()
                    mm = m.to(h.device)
                    Ete14[idx, li * H14:(li + 1) * H14] = ((h * mm).sum(1) / mm.sum(1).clamp(min=1)).cpu().numpy()
                del hs, enc
            Ete14 = np.nan_to_num(Ete14)
            del model14, tok14
            free_vram('qwen14_heads')
            ro14 = np.load(ck14 / 'readouts.npz')
            if len(Ete14) >= 2:
                mu14 = Ete14.mean(0, keepdims=True)
                sd14 = Ete14.std(0, keepdims=True) + 1e-6
                Ete14_plain = ((Ete14 - mu14) / sd14) * ro14['train_std'][None, :] + ro14['train_mean'][None, :]
            else:
                Ete14_plain = Ete14
            add_member('qwen14_heads', softmax_rows(Ete14_plain @ ro14['plain_coef'].T + ro14['plain_intercept']), is_unary=True)
            if GROUP_ROWS.any():
                Zc14 = group_centre_dense(Ete14[GROUP_ROWS], G_TE[GROUP_ROWS])
                p14_c = softmax_rows(Zc14 @ ro14['center_coef'].T + ro14['center_intercept'])
                if 'chunk_coef' in ro14:
                    p14_c = 0.65 * p14_c + 0.35 * softmax_rows(Zc14 @ ro14['chunk_coef'].T + ro14['chunk_intercept'])
                add_member('qwen14_heads_twin', p14_c, rows=GROUP_ROWS, weight=TWIN_W['qwen14_heads'], is_unary=False)


def _apply_conditional_family_gate(gate_key, family, lam, scores_are_logprob=False):
    """V31 confidence-aware within-family gate: reranks siblings when top-2 margin < 0.45 while preserving total family mass."""
    score = GATES.get(gate_key)
    if score is None:
        return
    idx = FAMILY_IDX[family]
    score = np.asarray(score, dtype=np.float64)
    if score.shape != (len(TE), len(idx)):
        return
    if scores_are_logprob:
        gate_lp = log_softmax_rows(score)
    else:
        score = score - score.mean(axis=1, keepdims=True)
        scale = np.sqrt(np.mean(score * score, axis=1, keepdims=True))
        score = score / np.maximum(scale, 0.25)
        gate_lp = log_softmax_rows(score)
    base = LOGIT[:, idx].copy()
    base_lp = log_softmax_rows(base)
    base_p = np.exp(base_lp)
    sp = np.sort(base_p, axis=1)
    margin = sp[:, -1] - sp[:, -2]
    confidence_gate = np.clip((0.45 - margin) / 0.45, 0.0, 1.0)
    strength = min(0.45, float(lam) / (1.0 + float(lam))) * confidence_gate
    mixed_lp = log_softmax_rows((1.0 - strength[:, None]) * base_lp + strength[:, None] * gate_lp)
    family_mass = _lse(base, axis=1)
    LOGIT[:, idx] = family_mass[:, None] + mixed_lp
    print(f'  + [B] family_gate:{gate_key:10s} mean_strength={strength.mean():.4f} active_rows={int((strength > 0).sum())}', flush=True)


if not _SKIP_INPROC_AB_GPU:
    if not SMOKE:
        try:
            run_phase2_checkpoints(TE, TR[:3])
        except Exception as _rp2_err:
            print(f'  [run_phase2_checkpoints warning] {_rp2_err}', flush=True)
            free_vram('run_phase2_checkpoints')
        if _IS_AB_GPU_CHILD:
            _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])
        if ENABLE_BRANCH_B:
            # Run `tokattn_deb` (and `tokattn_q35` only if `DROP_Q35` is False and `qwen35_lora` didn't already run it)
            for _tk_key, _tk_file, _tk_bb in TOKATTN_HEADS:
                if _tk_bb == 'qwen3_5' and (_TOKATTN_Q35_DONE or DROP_Q35):
                    continue
                try:
                    run_tokattn_head(_tk_key, _tk_file, _tk_bb)
                except Exception as _tk_err:
                    print(f'  [{_tk_key} skipped] {_tk_err}', flush=True)
                    free_vram(_tk_key)
            try:
                _P_ub = ultrabert_probs(TE)
                if _P_ub is not None:
                    add_member('ultrabert', _P_ub)
            except Exception as _ub_err:
                print(f'  [ultrabert skipped] {_ub_err}', flush=True)
                free_vram('ultrabert')
            # Apply V31 confidence-aware within-family mass-preserving gates inside Branch B
            try:
                _apply_conditional_family_gate('claude', 'claude', GATE_LAM['claude_style'])
                _apply_conditional_family_gate('claude_lora', 'claude', GATE_LAM['claude_lora'], scores_are_logprob=True)
                for _fam in ('gpt', 'gemini', 'glm'):
                    _apply_conditional_family_gate(_fam, _fam, GATE_LAM['family'])
            except Exception as _fg_err:
                print(f'  [family_gate skipped] {_fg_err}', flush=True)
    if _IS_AB_GPU_CHILD:
        _save_ab_gpu_state(os.environ['NTL_AB_OUT_NPZ'])
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


# ============================================================ 7. Stage C Fusion: 85/15 Mix + ATLAS + Night24 + Ortho + Qwen27B + 300-Iter Sinkhorn
@torch.no_grad() if torch is not None else (lambda f: f)
def _score_atlas_margin(texts, rows, budget_sec, bs=4, chunk=3):
    """Score source-conditioned token likelihoods using `josephadamski91/ntl-atlas-qwen3-8b-v1`
    on uncertain rows (`top1_prob - top2_prob < 0.30`), staging the 441 MB bundle to `/tmp` first."""
    from safetensors.torch import load_file as _lf
    bundles = input_glob('**/atlas_bundle.json')
    if not bundles:
        return None
    base_dir = _find_backbone_p2(dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36))
    if not base_dir:
        return None
    bundle_dir = str(stage_checkpoint(os.path.dirname(bundles[0])))
    sys.path.insert(0, bundle_dir)
    for _m in [m_ for m_ in list(sys.modules) if m_.startswith(('ntl_atlas', 'ntl_rlcd'))]:
        del sys.modules[_m]
    from ntl_atlas.model import load_model as _atlas_load
    from ntl_rlcd.data import LABELS as _alab
    sys.path.remove(bundle_dir)

    _cfg = json.load(open(os.path.join(bundle_dir, 'atlas_bundle.json')))['training_config']
    _am, _atok = _atlas_load(base_dir, _alab, _cfg, device='auto')
    try:
        _am.load_trainable(_lf(os.path.join(bundle_dir, 'adapters.safetensors')))
        _am.eval()
        _sub_texts = [texts[int(r)] for r in rows]
        _enc = _atok(_sub_texts, truncation=True, max_length=_cfg['max_length'])['input_ids']
        _ord = np.argsort([len(t) for t in _enc], kind='stable')
        out = np.zeros((len(rows), 18), np.float32)
        scored = np.zeros(len(rows), dtype=bool)
        _t1 = time.time()
        _ctok = np.cumsum(np.array([max(len(_enc[int(i)]), 1) for i in _ord], np.float64))
        for _b in range(0, len(_ord), bs):
            if _b and (time.time() - T0) >= (budget_sec - 120):
                print(f'  [ATLAS] budget checkpoint reached: preserving {int(scored.sum())}/{len(rows)} completed predictions', flush=True)
                break
            _idx = _ord[_b:_b + bs]
            _pk = _atok.pad({'input_ids': [_enc[int(i)] for i in _idx]}, padding=True, return_tensors='pt').to(_am.device)
            with torch.inference_mode():
                _p, _ = _am.score(_pk['input_ids'], _pk['attention_mask'], source_chunk=chunk)
            _batch = _p.float().cpu().numpy()
            if not np.isfinite(_batch).all() or not np.allclose(_batch.sum(1), 1.0, atol=1e-3):
                print(f'  [ATLAS] invalid scores in batch {_b}; keeping {int(scored.sum())} completed rows', flush=True)
                break
            out[_idx] = _batch
            scored[_idx] = True
            _done = _b + len(_idx)
            if _b % (25 * bs) == 0 and _done > 0:
                _proj = (time.time() - T0) + (time.time() - _t1) / max(float(_ctok[_done - 1]), 1.0) * float(_ctok[-1] - _ctok[_done - 1]) * 1.1
                print(f'  [ATLAS] {_done}/{len(_ord)} rows scored | projected finish {_proj:.0f}s (budget {budget_sec:.0f}s)', flush=True)
        assert not scored.any() or np.isfinite(out[scored]).all()
        print(f'  [ATLAS] completed {int(scored.sum())}/{len(rows)} rows before budget', flush=True)
        return out[:, [_alab.index(l) for l in LABELS]], scored
    finally:
        del _am, _atok
        free_vram('atlas')


def _sinkhorn_balance(P_in, iters=300):
    """300-iteration multiplicative column/row Sinkhorn scaling to uniform class marginals."""
    P_out = np.asarray(P_in, dtype=np.float64).copy()
    c = np.ones(K, dtype=np.float64)
    target = np.full(K, len(P_out) / K, dtype=np.float64)
    for _ in range(iters):
        R = P_out * c
        R /= R.sum(1, keepdims=True) + 1e-12
        c *= target / (R.sum(0) + 1e-12)
    R = P_out * c
    return R / (R.sum(1, keepdims=True) + 1e-12)


def _v31_soft_sinkhorn_and_typography(P_in, sinkhorn_strength=0.30, sinkhorn_target_mix=0.35, typo_scale=1.35, verbose=True):
    """0.668 Damped Target-Shrunk Soft Sinkhorn (`sinkhorn=0.30, sinkhorn_target_mix=0.35`)
    + 37-Marker Hierarchical Beta-Bernoulli Typography (`v2`, `_kappa=24.0`, `1.35 * _evidence`, 3-way confidence*length*coverage gate)."""
    P_clean = np.clip(np.asarray(P_in, dtype=np.float64), 1e-12, 1.0)
    P_clean /= P_clean.sum(1, keepdims=True)
    if sinkhorn_strength > 0 and len(P_clean) >= 18:
        _old_pre_sink = P_clean.argmax(1).copy()
        _rho = float(np.clip(sinkhorn_target_mix, 0.0, 1.0))
        _pred_marg = np.clip(P_clean.mean(0), 1e-6, None)
        _pred_marg /= _pred_marg.sum()
        _train_prior = np.bincount(y, minlength=K).astype(np.float64) + 1.0
        _train_prior /= _train_prior.sum()
        _target = (1.0 - _rho) * _pred_marg + _rho * _train_prior
        _target = np.clip(_target, 1e-6, None)
        _target /= _target.sum()
        Q = P_clean.copy()
        for _ in range(100):
            Q *= (len(Q) * _target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
            Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
        tot = (1.0 - sinkhorn_strength) * np.log(P_clean + 1e-12) + sinkhorn_strength * np.log(Q + 1e-12)
        if verbose:
            print(f'V31 Damped Soft Sinkhorn (strength={sinkhorn_strength:.2f}, target_mix={_rho:.2f}) changed',
                  int((tot.argmax(1) != _old_pre_sink).sum()), 'of', len(P_clean), 'predictions', flush=True)
    else:
        tot = np.log(P_clean + 1e-12)

    if SMOKE or float(typo_scale) <= 0.0:
        return tot

    _marks = [
        ' \u2014 ', '\u2014', '\u2013', '\u2019', '\u2018', '\u201c', '\u201d', '\u00ab', '\u00bb', '"',
        ';', ':', '(', ')', '[', ']', '**', '`', '\u2026', '\u2022',
        '\n', '\n\n', 'e.g.', 'i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,', 'Moreover,',
        '\t', ' - ', ' = ', '\n- ', '\n1.', '###', '```', '> ',
    ]
    _Xtr = np.array([[float(_m in _t) for _m in _marks] for _t in TR], dtype=np.float32)
    _Xte = np.array([[float(_m in _t) for _m in _marks] for _t in TE], dtype=np.float32)
    _freq = np.bincount(y, minlength=K).astype(np.float64)
    _hits = np.stack([_Xtr[y == _k].sum(axis=0) for _k in range(K)], axis=0).astype(np.float64)
    _global_rate = (_Xtr.sum(axis=0) + 2.0) / (len(_Xtr) + 4.0)
    _kappa = 24.0
    _rate = (_hits + _kappa * _global_rate[None, :]) / (_freq[:, None] + _kappa)
    _rate = np.clip(_rate, 0.01, 0.99)
    _global_rate = np.clip(_global_rate, 0.01, 0.99)
    _log_rate = np.log(_rate)
    _log_not_rate = np.log1p(-_rate)
    _base_log_rate = np.log(_global_rate)
    _base_log_not_rate = np.log1p(-_global_rate)
    _signal = np.sqrt(np.mean((_rate - _global_rate[None, :]) ** 2, axis=0))
    _fw = _signal / max(float(np.median(_signal[_signal > 0])) if np.any(_signal > 0) else 1.0, 1e-6)
    _fw = np.clip(_fw, 0.25, 2.0)
    _evidence = (_Xte * _fw[None, :]) @ _log_rate.T + ((1.0 - _Xte) * _fw[None, :]) @ _log_not_rate.T
    _evidence -= (((_Xte * _fw[None, :]) @ _base_log_rate) + (((1.0 - _Xte) * _fw[None, :]) @ _base_log_not_rate))[:, None]
    _evidence -= _evidence.mean(axis=1, keepdims=True)
    _evidence = np.clip(float(typo_scale) * _evidence / max(float(_fw.sum()), 1e-6), -0.30, 0.30)
    _probs = softmax_rows(tot)
    _sorted = np.sort(_probs, axis=1)
    _margin = _sorted[:, -1] - _sorted[:, -2]
    _confidence_gate = np.clip((0.60 - _margin) / 0.60, 0.0, 1.0)
    _word_count = np.array([len(re.findall(r'\b\w+\b', str(_t))) for _t in TE], dtype=np.float32)
    _length_gate = np.clip(np.sqrt(np.maximum(_word_count, 1.0) / 80.0), 0.40, 1.0)
    _active_markers = _Xte.sum(axis=1)
    _coverage_gate = np.clip(np.sqrt((_active_markers + 1.0) / 4.0), 0.45, 1.0)
    _gate = _confidence_gate * _length_gate * _coverage_gate
    _old_pre_bayes = tot.argmax(1).copy()
    safe_logits = tot + _gate[:, None] * _evidence
    if verbose:
        print(f'[Stage C] V31 37-marker hierarchical Bayesian typography (scale={typo_scale:.2f}, 3-way gate) changed {int((safe_logits.argmax(1) != _old_pre_bayes).sum())} of {len(tot)} predictions', flush=True)
    return safe_logits


def _apply_v40a_sibling_style_residual(logits, max_alpha=0.10, verbose=True):
    """Stage 7 (`0.668` / Sovereign Gold Apex `sibling_style.py`):
    OOF-calibrated, mass-preserving within-family style residual (`claude`, `gemini`, `gpt`, `glm`)."""
    if SMOKE:
        return logits
    try:
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import balanced_accuracy_score
        from scipy.special import logsumexp, softmax

        _markers = [
            ',', '.', ';', ':', '!', '?', '—', '–', '-', '’', '‘', '“', '”', '"', "'",
            '(', ')', '[', ']', '{', '}', '*', '`', '•', '…', '/', '\\', ':',
            '\n', '\n\n', '\n-', '\n1.', '\n2.', '##', '```', '**', '> ', '\t',
            ' = ', ' e.g.', ' i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,', 'Moreover,', 'First,', 'Finally,',
            ' - ', ': ', ' ; ', '  ',
        ]
        _words = [
            'the', 'and', 'but', 'that', 'which', 'with', 'into', 'from', 'for', 'you', 'your', 'our', 'we', 'I',
            'it', 'its', 'they', 'their', 'there', 'this', 'these', 'those', 'however', 'therefore', 'moreover',
            'although', 'because', 'perhaps', 'might', 'would', 'could', 'should', 'like', 'such', 'just', 'very',
            'also', 'not', 'if', 'or', 'as', 'so', 'by', 'of', 'to', 'in', 'on', 'at', 'is', 'are', 'be', 'was',
            'were', 'have', 'has', 'had', 'may', 'must', 'all', 'any', 'each', 'every', 'many', 'some', 'more',
            'most', 'only', 'even', 'still', 'then', 'when', 'where', 'why', 'how', 'what', 'who',
        ]
        _wre = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?")
        _sre = re.compile(r'(?<=[.?!])\s+')

        def _row_feat(t):
            t = str(t)
            s = _wre.findall(t)
            lo = [z.lower() for z in s]
            n = max(len(s), 1)
            nt = max(len(t), 1)
            ns = max(len(t.splitlines()), 1)
            lens = np.array([len(z) for z in s] or [0])
            sent_lens = np.array([len(_wre.findall(z)) for z in _sre.split(t) if z.strip()] or [0])
            base = [
                np.log1p(n), np.log1p(nt), nt / n, ns / n, len(set(lo)) / n,
                float(np.mean(lens)), float(np.std(lens)),
                float(np.mean(sent_lens)), float(np.std(sent_lens)), float(np.max(sent_lens)),
                float(np.mean(lens >= 8)),
                sum(c.isupper() for c in t) / nt,
                sum(c.isdigit() for c in t) / nt,
                sum(ord(c) > 127 for c in t) / nt,
                sum(c.isspace() for c in t) / nt,
                sum(c == '\n' for c in t) / nt,
            ]
            base += [min(t.count(m) / n, 3) for m in _markers]
            cnt = {}
            for w in lo:
                cnt[w] = cnt.get(w, 0) + 1
            base += [cnt.get(w, 0) / n for w in _words]
            return np.array(base, dtype=np.float32)

        Xt = np.stack([_row_feat(t) for t in TR])
        Xq = np.stack([_row_feat(t) for t in TE])
        out = np.asarray(logits, dtype=np.float64).copy()
        lab = np.asarray(LABELS)
        yy = np.asarray(y)
        g = np.asarray(PROMPT)
        pre_pred = out.argmax(1).copy()

        for family, C_val in [('claude', 0.003), ('gemini', 0.003), ('gpt', 0.003), ('glm', 0.03)]:
            cols = np.flatnonzero(np.char.startswith(lab.astype(str), family))
            if len(cols) < 2:
                continue
            train_mask = np.isin(yy, cols)
            inds = np.flatnonzero(train_mask)
            X_f = Xt[inds]
            target = np.searchsorted(cols, yy[inds])
            grp = g[inds]
            oof = np.empty(len(target), dtype=np.int32)
            for a_i, b_i in GroupKFold(n_splits=5).split(X_f, target, groups=grp):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=400, class_weight='balanced'))
                model.fit(X_f[a_i], target[a_i])
                oof[b_i] = model.predict(X_f[b_i])
            bacc = float(balanced_accuracy_score(target, oof))
            chance = 1.0 / len(cols)
            reliability = float(np.clip((bacc - chance) / 0.15, 0.0, 1.0))
            if reliability <= 0:
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=400, class_weight='balanced'))
            model.fit(X_f, target)
            style_p = np.maximum(model.predict_proba(Xq), 1e-8)
            old_logits = out[:, cols].copy()
            old_p = softmax(old_logits, axis=1)
            margin = np.partition(old_p, -2, axis=1)[:, -1] - np.partition(old_p, -2, axis=1)[:, -2]
            gate = np.clip((0.65 - margin) / 0.65, 0.0, 1.0)
            strength = (max_alpha * reliability) * gate
            mix = (1.0 - strength[:, None]) * old_p + strength[:, None] * style_p
            out[:, cols] = logsumexp(old_logits, axis=1, keepdims=True) + np.log(np.maximum(mix, 1e-12))
            if verbose:
                print(f'  + [C] v40a_sibling:{family:6s} oof_bacc={bacc:.3f} rel={reliability:.2f} mean_alpha={strength.mean():.4f}', flush=True)

        if verbose:
            print(f'[Stage C] V40A sibling-style residual changed {int((out.argmax(1) != pre_pred).sum())} of {len(out)} predictions', flush=True)
        return out
    except Exception as _v40a_err:
        print(f'  [V40A sibling-style skipped] {_v40a_err}', flush=True)
        return logits


def _run_and_apply_v34_pairwise_verifier(logits, strength=0.10, margin_thr=0.35, verbose=True):
    """Stage 8 (`0.668` / `v34_pairwise.py` with global query index fix):
    Builds exact evidence quote prototypes (`A`) with Prompt-Grouped 5-fold OOF and weak prompt-structure labels (`B`)
    from `mercurydust/ntllm-chatgpt-a-b` (Revision 03), fits a 10-feature pairwise same-author verifier across 36,000 pairs,
    and applies confidence-gated log-probability evidence (`margin < 0.35`, `strength = 0.10`)."""
    if SMOKE:
        return logits
    ab_root = None
    for mf in input_glob('**/data_manifest.json'):
        d = pathlib.Path(mf).parent
        try:
            m = json.loads(d.joinpath('data_manifest.json').read_text(encoding='utf-8'))
            req = [
                'inputs/train.csv', 'dataset_A_surface_observations.csv',
                'dataset_A_semantic_fingerprint_candidates.csv', 'dataset_A_cue_spans.csv',
                'dataset_B_prompt_structure.csv',
            ]
            if str(m.get('revision')) == '03' and all((d / f).is_file() for f in req):
                ab_root = d
                break
        except Exception:
            pass
    if ab_root is None:
        if verbose:
            print('[Stage C] V34.1 A/B Revision03 dataset (`mercurydust/ntllm-chatgpt-a-b`) not attached; skipping pairwise verifier', flush=True)
        return logits

    try:
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import normalize
        from scipy.special import softmax
        import scipy.sparse as _sp

        t0_p = time.time()
        rng = np.random.default_rng(20261101)
        tr_df = train.fillna({'text': ''})
        te_df = test.fillna({'text': ''})
        n = len(tr_df)
        y_codes = pd.Categorical(tr_df['model'], categories=LABELS).codes
        groups = tr_df['prompt_id'].astype(str).to_numpy()
        texts = tr_df['text'].astype(str).tolist()
        test_texts = te_df['text'].astype(str).tolist()

        surf = pd.read_csv(ab_root / 'dataset_A_surface_observations.csv', low_memory=False)
        sem = pd.read_csv(ab_root / 'dataset_A_semantic_fingerprint_candidates.csv', low_memory=False)
        cues = pd.concat([surf, sem], ignore_index=True)
        cues = cues.dropna(subset=['cue_id', 'feature_name_normalized', 'feature_family'])
        cues['feature_key'] = (
            cues['observation_layer'].astype(str) + '|'
            + cues['feature_family'].astype(str) + '|'
            + cues['feature_name_normalized'].astype(str)
        )
        spans = pd.read_csv(ab_root / 'dataset_A_cue_spans.csv', low_memory=False)
        spans = spans[spans['quote_validation'].astype(str).eq('exact_match')].copy()
        spans = spans.merge(cues[['cue_id', 'feature_key', 'prompt_id', 'observation_confidence']], on='cue_id', how='inner')
        spans = spans[spans['exact_quote'].fillna('').astype(str).str.len().between(5, 240)]
        spans = spans.drop_duplicates(['id', 'feature_key', 'exact_quote']).reset_index(drop=True)

        global_support = spans.groupby('feature_key')['id'].nunique()
        keys = sorted(global_support[global_support >= 8].index.tolist())
        key_to_i = {k: i for i, k in enumerate(keys)}
        qvec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, max_features=90000, sublinear_tf=True, dtype=np.float32)
        qvec.fit(spans['exact_quote'].astype(str).tolist() + texts + test_texts)
        qX = normalize(qvec.transform(spans['exact_quote'].astype(str).tolist()), norm='l2')
        textX = normalize(qvec.transform(texts + test_texts), norm='l2')
        spans['_row'] = np.arange(len(spans), dtype=np.int32)
        A_tr = np.zeros((n, len(keys)), dtype=np.float32)
        A_te = np.zeros((len(te_df), len(keys)), dtype=np.float32)

        for it, iv in GroupKFold(n_splits=5).split(np.zeros(n), y_codes, groups):
            allowed_ids = set(tr_df.iloc[it]['id'].astype(str))
            fs = spans[spans['id'].astype(str).isin(allowed_ids)]
            proto_map = {}
            for k, g_s in fs.groupby('feature_key', sort=False):
                if k not in key_to_i or g_s['id'].astype(str).nunique() < 6:
                    continue
                pv = qX[g_s['_row'].to_numpy()].mean(axis=0)
                pv = _sp.csr_matrix(np.asarray(pv).reshape(1, -1), dtype=np.float32)
                proto_map[k] = normalize(pv, norm='l2')
            if proto_map:
                proto = _sp.vstack([proto_map.get(k, _sp.csr_matrix((1, qX.shape[1]), dtype=np.float32)) for k in keys], format='csr')
                A_tr[iv] = (textX[iv] @ proto.T).toarray().astype(np.float32)

        full_map = {}
        for k, g_s in spans.groupby('feature_key', sort=False):
            if k not in key_to_i or g_s['id'].astype(str).nunique() < 8:
                continue
            pv = qX[g_s['_row'].to_numpy()].mean(axis=0)
            pv = _sp.csr_matrix(np.asarray(pv).reshape(1, -1), dtype=np.float32)
            full_map[k] = normalize(pv, norm='l2')
        if full_map:
            proto_full = _sp.vstack([full_map.get(k, _sp.csr_matrix((1, qX.shape[1]), dtype=np.float32)) for k in keys], format='csr')
            A_te = (textX[n:] @ proto_full.T).toarray().astype(np.float32)
        A_tr = np.clip(A_tr, 0, 1)
        A_te = np.clip(A_te, 0, 1)
        a_prof = np.vstack([A_tr, A_te]).astype(np.float32)

        b_cols = ['primary_task', 'coarse_domain', 'structure_family', 'structure_explicitness']
        bdf = pd.read_csv(ab_root / 'dataset_B_prompt_structure.csv', low_memory=False).drop_duplicates('prompt_id').set_index('prompt_id')
        b_targets = np.asarray(
            [[str(bdf.loc[p, c]) if pd.notna(bdf.loc[p, c]) else '__UNK__' for c in b_cols] for p in groups],
            dtype=object,
        )
        bv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=85000, sublinear_tf=True, dtype=np.float32, strip_accents='unicode')
        BX = bv.fit_transform(texts + test_texts)
        BXtr, BXte = BX[:n], BX[n:]
        b_oof = np.empty((n, len(b_cols)), dtype=object)
        b_test = np.empty((len(te_df), len(b_cols)), dtype=object)
        gkf = GroupKFold(n_splits=5)
        for j, _ in enumerate(b_cols):
            target = b_targets[:, j]
            for it, iv in gkf.split(BXtr, target, groups):
                clf = LinearSVC(C=0.5, max_iter=3000, class_weight='balanced', random_state=20261101)
                clf.fit(BXtr[it], target[it])
                b_oof[iv, j] = clf.predict(BXtr[iv])
            clf = LinearSVC(C=0.5, max_iter=3000, class_weight='balanced', random_state=20261101)
            clf.fit(BXtr, target)
            b_test[:, j] = clf.predict(BXte)

        cv = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, max_features=120000, sublinear_tf=True, dtype=np.float32)
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True, dtype=np.float32, strip_accents='unicode')
        C_mat = normalize(cv.fit_transform(texts + test_texts), norm='l2')
        W_mat = normalize(wv.fit_transform(texts + test_texts), norm='l2')
        Ctr, Cte = C_mat[:n], C_mat[n:]
        Wtr, Wte = W_mat[:n], W_mat[n:]

        fam = np.array([
            ('claude' if x.startswith('claude') else 'gpt' if x.startswith('gpt') else 'gemini' if x.startswith('gemini') else 'glm' if x.startswith('glm') else x)
            for x in tr_df['model']
        ])
        lengths = np.array([max(1, len(x.split())) for x in texts], dtype=np.float32)
        punct = np.array([[x.count(z) for z in ['.', ',', ';', ':', '!', '?', '—', '"', "'", '(', ')']] for x in texts], dtype=np.float32)
        punct = punct / (punct.sum(1, keepdims=True) + 1)

        idx_by_model = {k: np.where(y_codes == k)[0] for k in range(len(LABELS))}
        pos_i, pos_j, neg_i, neg_j = [], [], [], []
        P_cnt = 18000
        for k, idx in idx_by_model.items():
            for _ in range(P_cnt // len(LABELS) + 1):
                ii, jj = rng.choice(idx, 2, replace=False)
                tries = 0
                while groups[ii] == groups[jj] and tries < 20:
                    jj = rng.choice(idx)
                    tries += 1
                if groups[ii] != groups[jj]:
                    pos_i.append(ii)
                    pos_j.append(jj)
        pos_i = np.asarray(pos_i[:P_cnt], int)
        pos_j = np.asarray(pos_j[:P_cnt], int)
        prompt_to_idx = {g_p: np.where(groups == g_p)[0] for g_p in np.unique(groups)}
        for _ in range(P_cnt):
            g_p = rng.choice(list(prompt_to_idx))
            ix = prompt_to_idx[g_p]
            if len(ix) < 2:
                continue
            ii, jj = rng.choice(ix, 2, replace=False)
            if y_codes[ii] != y_codes[jj]:
                neg_i.append(ii)
                neg_j.append(jj)
        for _ in range(P_cnt):
            ii = int(rng.integers(n))
            candidates = np.where((fam == fam[ii]) & (y_codes != y_codes[ii]) & (groups != groups[ii]))[0]
            if len(candidates):
                neg_i.append(ii)
                neg_j.append(int(rng.choice(candidates)))
        for _ in range(P_cnt):
            ii = int(rng.integers(n))
            candidates = np.where((fam != fam[ii]) & (groups != groups[ii]))[0]
            if len(candidates):
                neg_i.append(ii)
                neg_j.append(int(rng.choice(candidates)))
        ni = np.asarray(neg_i, int)
        nj = np.asarray(neg_j, int)

        def _train_pair_features(i, j):
            cs = np.asarray(Ctr[i].multiply(Ctr[j]).sum(axis=1)).ravel()
            ws = np.asarray(Wtr[i].multiply(Wtr[j]).sum(axis=1)).ravel()
            ap = np.sum(A_tr[i] * A_tr[j], axis=1) / (np.linalg.norm(A_tr[i], axis=1) * np.linalg.norm(A_tr[j], axis=1) + 1e-6)
            ad = np.mean(np.abs(A_tr[i] - A_tr[j]), axis=1)
            eq = (b_oof[i] == b_oof[j]).astype(np.float32)
            lr = np.minimum(lengths[i], lengths[j]) / (np.maximum(lengths[i], lengths[j]) + 1e-6)
            ps = 1.0 - np.minimum(1.0, np.abs(punct[i] - punct[j]).sum(1) * 0.5)
            return np.column_stack([cs, ws, ap, ad, eq[:, 0], eq[:, 1], eq[:, 2], eq[:, 3], lr, ps]).astype(np.float32)

        Xp = _train_pair_features(pos_i, pos_j)
        Xn = _train_pair_features(ni, nj)
        Xpair = np.vstack([Xp, Xn])
        ypair = np.r_[np.ones(len(Xp), dtype=np.int8), np.zeros(len(Xn), dtype=np.int8)]
        verifier = LogisticRegression(C=0.35, max_iter=1000, class_weight='balanced')
        verifier.fit(Xpair, ypair)

        R = 6
        scores = np.zeros((len(te_df), len(LABELS)), dtype=np.float32)
        for start in range(0, len(te_df), 128):
            stop = min(len(te_df), start + 128)
            ci = Cte[start:stop] @ Ctr.T
            wi = Wte[start:stop] @ Wtr.T
            sim = 0.55 * ci.toarray() + 0.45 * wi.toarray()
            for k, idx in idx_by_model.items():
                loc = np.argsort(sim[:, idx], axis=1)[:, -R:]
                ref = idx[loc].reshape(-1)
                q = np.repeat(np.arange(start, stop), R)
                # Global query index lookup (`Cte[q]`, `Wte[q]`, `test_texts[z]`)
                cs = np.asarray(Cte[q].multiply(Ctr[ref]).sum(axis=1)).ravel()
                ws = np.asarray(Wte[q].multiply(Wtr[ref]).sum(axis=1)).ravel()
                ap = np.sum(a_prof[n + q] * A_tr[ref], axis=1) / (np.linalg.norm(a_prof[n + q], axis=1) * np.linalg.norm(A_tr[ref], axis=1) + 1e-6)
                ad = np.mean(np.abs(a_prof[n + q] - A_tr[ref]), axis=1)
                eq = (b_test[q] == b_oof[ref]).astype(np.float32)
                lr = np.minimum(np.array([max(1, len(test_texts[z].split())) for z in q]), lengths[ref]) / (
                    np.maximum(np.array([max(1, len(test_texts[z].split())) for z in q]), lengths[ref]) + 1e-6
                )
                ptest = np.array(
                    [[x.count(z) for z in ['.', ',', ';', ':', '!', '?', '—', '"', "'", '(', ')']] for x in [test_texts[z] for z in q]],
                    dtype=np.float32,
                )
                ptest = ptest / (ptest.sum(1, keepdims=True) + 1)
                ps = 1.0 - np.minimum(1.0, np.abs(ptest - punct[ref]).sum(1) * 0.5)
                XF = np.column_stack([cs, ws, ap, ad, eq[:, 0], eq[:, 1], eq[:, 2], eq[:, 3], lr, ps]).astype(np.float32)
                pp = verifier.predict_proba(XF)[:, 1].reshape(stop - start, R)
                scores[start:stop, k] = np.sort(pp, axis=1)[:, -min(3, R):].mean(axis=1)

        pair_probs = softmax((scores - np.mean(scores, axis=1, keepdims=True)) * 5.0, axis=1).astype(np.float64)
        pair_probs = np.clip(pair_probs, 1e-8, None)
        pair_probs /= pair_probs.sum(axis=1, keepdims=True)

        out_logits = np.asarray(logits, dtype=np.float64).copy()
        pre_pred = out_logits.argmax(1).copy()
        base_prob = softmax(out_logits, axis=1)
        ordered = np.sort(base_prob, axis=1)
        margin = ordered[:, -1] - ordered[:, -2]
        gate = np.clip((margin_thr - margin) / margin_thr, 0.0, 1.0)
        pair_log = np.log(pair_probs)
        pair_log -= pair_log.mean(axis=1, keepdims=True)
        out_logits = out_logits + float(strength) * gate[:, None] * pair_log
        if verbose:
            print(f'[Stage C] V34.1 Pairwise Verifier applied ({time.time() - t0_p:.1f}s): {int((gate > 0).sum())} disputed rows (mean gate={gate.mean():.3f}), changed {int((out_logits.argmax(1) != pre_pred).sum())} predictions', flush=True)
        return out_logits
    except Exception as _v34_err:
        print(f'  [V34.1 Pairwise Verifier skipped] {_v34_err}', flush=True)
        return logits


def _apply_neural_family_gates(P_in, max_alpha=0.10):
    """Multi-Backbone Neural Within-Family Specialist Gates:
    Uses the joint whitened PCA neural representations across all extracted backbones (`TRANSDUCTIVE_U_BANK`)
    plus the pre-fitted full-dimension within-family heads from `PHASE2_FAMILY_LOGITS` (`gemma4_lora` + `lora8b_2stage`),
    validated by 5-fold `GroupKFold(prompt_id)` OOF, to resolve sibling confusions (`claude`, `gpt`, `gemini`, `glm`)
    while mathematically conserving 100% of each provider family's probability mass."""
    if SMOKE:
        return P_in
    try:
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import balanced_accuracy_score
        log_p = np.log(np.clip(np.asarray(P_in, dtype=np.float64), 1e-12, 1.0))
        has_u = len(TRANSDUCTIVE_U_BANK) > 0
        if has_u:
            u_keys = sorted(TRANSDUCTIVE_U_BANK.keys())
            U_tr = np.hstack([TRANSDUCTIVE_U_BANK[k][0] for k in u_keys])
            U_te = np.hstack([TRANSDUCTIVE_U_BANK[k][1] for k in u_keys])
            sc_u = StandardScaler().fit(U_tr)
            X_tr_u = sc_u.transform(U_tr)
            X_te_u = sc_u.transform(U_te)
        else:
            X_tr_u, X_te_u = None, None

        for fam in ('claude', 'gpt', 'gemini', 'glm'):
            cols = FAMILY_IDX[fam]
            if len(cols) < 2:
                continue
            gate_lp_parts = []
            oof_bacc = 0.0
            chance = 1.0 / len(cols)

            # 1. Pre-fitted full-dimension neural family heads from `gemma4_lora` / `lora8b_2stage`
            if PHASE2_FAMILY_LOGITS.get(fam):
                w_sum_f = sum(w for w, _ in PHASE2_FAMILY_LOGITS[fam])
                p2_lp = sum(w * lp for w, lp in PHASE2_FAMILY_LOGITS[fam]) / max(w_sum_f, 1e-9)
                gate_lp_parts.append((0.55, log_softmax_rows(p2_lp)))

            # 2. Multi-backbone whitened neural specialist with 5-fold GroupKFold(prompt_id) OOF calibration
            if X_tr_u is not None:
                f_mask = np.isin(y, cols)
                X_f = X_tr_u[f_mask]
                y_f = np.searchsorted(cols, y[f_mask])
                g_f = PROMPT[f_mask]
                oof_pred = np.zeros(len(y_f), dtype=np.int64)
                C_fam = 0.02 if len(cols) > 2 else 0.05
                for tr_i, va_i in GroupKFold(n_splits=5).split(X_f, y_f, groups=g_f):
                    clf_f = LogisticRegression(C=C_fam, max_iter=1000, class_weight='balanced').fit(X_f[tr_i], y_f[tr_i])
                    oof_pred[va_i] = clf_f.predict(X_f[va_i])
                oof_bacc = float(balanced_accuracy_score(y_f, oof_pred))
                if oof_bacc > chance + 0.03:
                    clf_full = LogisticRegression(C=C_fam, max_iter=1000, class_weight='balanced').fit(X_f, y_f)
                    u_lp = np.log(np.clip(clf_full.predict_proba(X_te_u), 1e-8, 1.0))
                    gate_lp_parts.append((0.45 if gate_lp_parts else 1.0, log_softmax_rows(u_lp)))

            if not gate_lp_parts:
                continue
            w_tot = sum(w for w, _ in gate_lp_parts)
            comb_gate_lp = log_softmax_rows(sum(w * lp for w, lp in gate_lp_parts) / max(w_tot, 1e-9))

            rel = np.clip((oof_bacc - chance) / 0.20, 0.35, 1.0) if oof_bacc > 0 else 0.65
            old_logits = log_p[:, cols].copy()
            old_lp = log_softmax_rows(old_logits)
            old_p = np.exp(old_lp)
            sp = np.sort(old_p, axis=1)
            margin = sp[:, -1] - sp[:, -2]
            conf_gate = np.clip((0.50 - margin) / 0.50, 0.0, 1.0)
            strength = (max_alpha * rel) * conf_gate
            mixed_lp = log_softmax_rows((1.0 - strength[:, None]) * old_lp + strength[:, None] * comb_gate_lp)
            fam_mass = _lse(old_logits, axis=1)
            log_p[:, cols] = fam_mass[:, None] + mixed_lp
            print(f'  + [C] neural_sibling:{fam:6s} oof_bacc={oof_bacc:.3f} (chance={chance:.2f}) mean_strength={strength.mean():.4f}', flush=True)

        return softmax_rows(log_p)
    except Exception as _ns_err:
        print(f'  [neural_sibling skipped] {_ns_err}', flush=True)
        return P_in


def _apply_transductive_adaptation(P_in, share=0.05):
    """Test-Time Transductive Prototype Adaptation on the Joint Multi-Backbone Neural Space:
    Selects class-balanced high-confidence test passages (`margin >= 0.35`, capped per class) after `ATLAS`
    and refits a regularized multi-backbone neural readout on `2,699` official train rows + confident test pseudo-labels."""
    if SMOKE or len(P_in) < 50 or len(TRANSDUCTIVE_U_BANK) < 2:
        return P_in
    try:
        u_keys = sorted(TRANSDUCTIVE_U_BANK.keys())
        U_tr = np.hstack([TRANSDUCTIVE_U_BANK[k][0] for k in u_keys])
        U_te = np.hstack([TRANSDUCTIVE_U_BANK[k][1] for k in u_keys])
        sc_u = StandardScaler().fit(np.vstack([U_tr, U_te]))
        X_tr_u = sc_u.transform(U_tr)
        X_te_u = sc_u.transform(U_te)

        sp = np.sort(P_in, axis=1)
        margins = sp[:, -1] - sp[:, -2]
        pred_cls = P_in.argmax(1)
        max_per_cls = max(12, min(60, len(P_in) // (2 * K)))
        pseudo_rows = []
        for c in range(K):
            cand = np.flatnonzero((pred_cls == c) & (margins >= 0.35))
            if len(cand) > max_per_cls:
                cand = cand[np.argsort(-margins[cand])[:max_per_cls]]
            pseudo_rows.extend(cand.tolist())
        pseudo_rows = np.asarray(sorted(pseudo_rows), dtype=np.int64)
        if len(pseudo_rows) < 90 or len(np.unique(pred_cls[pseudo_rows])) < 12:
            return P_in

        X_fit = np.vstack([X_tr_u, X_te_u[pseudo_rows]])
        y_fit = np.concatenate([y, pred_cls[pseudo_rows]])
        w_pseudo = 0.25 * np.clip(margins[pseudo_rows], 0.35, 0.90)
        w_fit = np.concatenate([np.ones(len(y), dtype=np.float32), w_pseudo.astype(np.float32)])

        clf_tr = LogisticRegression(C=0.03, max_iter=1000, class_weight='balanced').fit(X_fit, y_fit, sample_weight=w_fit)
        P_trans = full_prob(clf_tr.predict_proba(X_te_u), clf_tr.classes_)
        P_out = (1.0 - share) * P_in + share * P_trans
        P_out /= P_out.sum(1, keepdims=True)
        print(f'  + [C] transductive_lora  weight {share:.3f} fitted on {len(y)} official + {len(pseudo_rows)} confident test rows ({len(u_keys)} backbones)', flush=True)
        return P_out
    except Exception as _tr_err:
        print(f'  [transductive_lora skipped] {_tr_err}', flush=True)
        return P_in


def _ortho_probability():
    if not HAS_ORTHO or float(ORTHO_W_SUM.max()) <= 0:
        return None
    return softmax_rows(LOGIT_ORTHO / np.maximum(ORTHO_W_SUM, 1e-9))


def _write_fulltext_qwen_runtime(ft_root):
    """Write self-contained full-text Qwen3.8-27B NF4 worker modules to `ft_root` so Kaggle notebook execution
    never depends on external local files or `__file__`."""
    ft_root = pathlib.Path(ft_root)
    ft_root.mkdir(parents=True, exist_ok=True)
    (ft_root / 'stage_dataset_weights.py').write_text('''"""Sequential, explicit-file Dataset staging for local random reads."""
import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

NF4_FILES = {
    'LICENSE': 11544, 'README.md': 27108, 'chat_template.jinja': 8952, 'config.json': 4222,
    'generation_config.json': 202, 'merges.txt': 3353259,
    'model-00001-of-00007.safetensors': 2542796928, 'model-00002-of-00007.safetensors': 3967729339,
    'model-00003-of-00007.safetensors': 3973498949, 'model-00004-of-00007.safetensors': 3992447326,
    'model-00005-of-00007.safetensors': 4000148996, 'model-00006-of-00007.safetensors': 98537568,
    'model-00007-of-00007.safetensors': 849400424, 'model.safetensors.index.json': 396308,
    'tokenizer.json': 12809320, 'tokenizer_config.json': 17928, 'vocab.json': 6722759,
}


@contextmanager
def staged_dataset_tree(source, files, *, label, input_root='/kaggle/input', temp_root='/tmp'):
    source = Path(source)
    input_root = Path(input_root)
    temp_root = Path(temp_root)
    assert source.is_dir() and source.resolve().is_relative_to(input_root.resolve())
    assert label and label.replace('-', '').isalnum()
    assert files and all('/' not in name and '..' not in name and size > 0 for name, size in files.items())
    total = sum(files.values())
    for name, size in files.items():
        item = source / name
        assert item.is_file() and item.stat().st_size == size, (label, name, size)
    free = shutil.disk_usage(temp_root).free
    if free <= total + 512 * 2**20 and Path('/kaggle/temp').is_dir():
        alt_free = shutil.disk_usage('/kaggle/temp').free
        if alt_free > free:
            temp_root = Path('/kaggle/temp')
            free = alt_free
    assert free > total + 512 * 2**20, ('Insufficient scratch disk for explicit staging', label, total, free)
    destination = Path(tempfile.mkdtemp(prefix='ntl-stage-' + label + '-', dir=temp_root))
    assert destination.resolve().is_relative_to(temp_root.resolve())
    start = time.monotonic()
    try:
        for name, size in files.items():
            target = destination / name
            with (source / name).open('rb') as reader, target.open('wb') as writer:
                while block := reader.read(16 * 1024 * 1024):
                    writer.write(block)
            assert target.stat().st_size == size
            print(json.dumps({
                'stage': label, 'file': name, 'bytes': size,
                'elapsed_seconds': round(time.monotonic() - start, 2),
            }), flush=True)
        yield destination
    finally:
        assert destination.resolve().is_relative_to(temp_root.resolve())
        shutil.rmtree(destination, ignore_errors=True)
        print(json.dumps({'stage': label, 'event': 'STAGING_CLEANED'}), flush=True)
''', encoding='utf-8')

    (ft_root / 'fulltext_pooling.py').write_text('''"""Keep eight pooled readouts, without retaining every layer's token states."""
from contextlib import nullcontext
import torch
from torch import nn


class MeanPoolHooks:
    def __init__(self, model, depths, norms, attention_mask):
        assert isinstance(model.norm, nn.Identity)
        assert len(depths) == len(norms)
        self.model, self.depths, self.norms = model, list(depths), norms
        self.mask = attention_mask.unsqueeze(-1).float()
        self.den = self.mask.sum(1)
        assert (self.den > 0).all()
        self.values, self.handles = {}, []

    def hook_for(self, depth, norm):
        def hook(module, inputs, output):
            assert isinstance(output, torch.Tensor) and output.ndim == 3
            assert output.shape[:2] == self.mask.shape[:2] and depth not in self.values
            context = torch.autocast('cuda', enabled=False) if output.is_cuda else nullcontext()
            with context:
                self.values[depth] = norm((output.float() * self.mask).sum(1) / self.den)
        return hook

    def __enter__(self):
        for depth, norm in zip(self.depths, self.norms):
            assert 1 <= depth <= len(self.model.layers)
            self.handles.append(self.model.layers[depth - 1].register_forward_hook(self.hook_for(depth, norm)))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def features(self):
        assert set(self.values) == set(self.depths)
        return torch.cat([self.values[depth] for depth in self.depths], dim=-1)
''', encoding='utf-8')

    (ft_root / 'qwen_nf4_loader.py').write_text('''"""Read-only inference for the trained full64 NF4 Qwen classifier."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import json, math, struct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from accelerate.utils import set_module_tensor_to_device
from bitsandbytes.functional import QuantState, dequantize_4bit
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qmodel


class HostEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight_cpu = weight

    def forward(self, ids):
        return F.embedding(ids.cpu(), self.weight_cpu).to(ids.device)


class NF4InferenceLinear(nn.Module):
    def __init__(self, packed, state, shape, rank, device, resident):
        super().__init__()
        self.packed = packed.to(device) if resident else packed
        self.state, self.compute_device = state, device
        self.in_features, self.out_features = shape
        if rank:
            self.lora_A = nn.Parameter(torch.empty(rank, shape[0], device=device, dtype=torch.float32), requires_grad=False)
            self.lora_B = nn.Parameter(torch.empty(shape[1], rank, device=device, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter('lora_A', None)
            self.register_parameter('lora_B', None)

    def forward(self, value):
        original_device = value.device
        value = value.to(self.compute_device)
        weight = dequantize_4bit(self.packed.to(self.compute_device), self.state).to(value.dtype)
        base = F.linear(value, weight)
        del weight
        if self.lora_A is not None:
            with torch.autocast('cuda', dtype=value.dtype):
                extra = F.linear(F.linear(value, self.lora_A), self.lora_B)
            base = base + 2.0 * extra.to(base.dtype)
        return base.to(original_device)


class NF4BackboneClassifier:
    def __init__(self, base, adapter, *, portable=False, resident=False):
        started = time.perf_counter()
        self.base = Path(base)
        self.device = torch.device('cuda:0')
        self.dtype = torch.float16 if portable else torch.bfloat16
        self.portable = portable
        torch.set_num_threads(8)
        conf = json.loads((self.base / 'config.json').read_text())
        cfg = Qwen3_5TextConfig(**conf['text_config'])
        assert cfg.num_hidden_layers == 64 and cfg.hidden_size == 5120
        cfg._attn_implementation = 'sdpa'
        cfg.use_cache = False
        with torch.device('meta'):
            self.model = qmodel.Qwen3_5TextModel(cfg)
        self.model.norm = nn.Identity()
        self.index = json.loads((self.base / 'model.safetensors.index.json').read_text())['weight_map']
        self.headers, self.maps = {}, {}
        prefix = 'model.language_model.'
        ngpu = torch.cuda.device_count() if resident else 1
        count = 0
        for name, module in list(self.model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            layer = int(name.split('.')[1])
            device = torch.device(f'cuda:{layer * ngpu // 64}')
            key = prefix + name + '.weight'
            state = QuantState.from_dict({k: self.tensor(k) for k in self.index if k.startswith(key + '.')}, device=device)
            assert tuple(state.shape) == (module.out_features, module.in_features)
            assert module.bias is None
            replacement = NF4InferenceLinear(self.tensor(key), state, (module.in_features, module.out_features), 16 if layer >= 56 else 0, device, resident)
            parent, _, attribute = name.rpartition('.')
            setattr(self.model.get_submodule(parent), attribute, replacement)
            count += 1
        self.model.embed_tokens = HostEmbedding(self.tensor(prefix + 'embed_tokens.weight'))
        self.model.rotary_emb = qmodel.Qwen3_5TextRotaryEmbedding(cfg, device=self.device)
        for name, parameter in self.model.named_parameters():
            if '.lora_A' in name or '.lora_B' in name:
                continue
            value = self.tensor(prefix + name)
            set_module_tensor_to_device(self.model, name, self.device, value=value, dtype=value.dtype)
        assert not any(p.is_meta for p in self.model.parameters())
        assert not any(b.is_meta for b in self.model.buffers())
        if portable:
            for layer in self.model.layers:
                if hasattr(layer, 'linear_attn'):
                    layer.linear_attn.chunk_gated_delta_rule = qmodel.torch_chunk_gated_delta_rule
                    layer.linear_attn.recurrent_gated_delta_rule = qmodel.torch_recurrent_gated_delta_rule
                    layer.linear_attn.causal_conv1d_fn = None
                    layer.linear_attn.causal_conv1d_update = None
        self.depths = [8, 16, 24, 32, 40, 48, 56, 64]
        self.norms = nn.ModuleList([nn.LayerNorm(5120) for _ in self.depths]).to(self.device)
        self.plain = nn.Linear(40960, 18).to(self.device)
        self.centered = nn.Linear(40960, 18).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.base, local_files_only=True)
        self.tokenizer.pad_token_id = 248044
        self.tokenizer.padding_side = 'right'
        self.reload(adapter)
        self.model.eval()
        self.norms.eval()
        self.plain.eval()
        self.centered.eval()
        print(json.dumps(dict(event='QWEN38_INFERENCE_LOADED', seconds=round(time.perf_counter() - started, 2), linears=count, layers=64, portable=portable, resident=resident, gpu_count=ngpu)), flush=True)

    def tensor(self, key):
        path = self.base / self.index[key]
        if path not in self.headers:
            with path.open('rb') as f:
                size = struct.unpack('<Q', f.read(8))[0]
                assert size < 16 * 2**20
                self.headers[path] = (8 + size, json.loads(f.read(size)))
            self.maps[path] = np.memmap(path, dtype=np.uint8, mode='r')
        offset, header = self.headers[path]
        item = header[key]
        lo, hi = item['data_offsets']
        dtype = {'U8': torch.uint8, 'F16': torch.float16, 'BF16': torch.bfloat16, 'F32': torch.float32, 'I64': torch.int64}[item['dtype']]
        assert hi - lo == math.prod(item['shape']) * torch.empty((), dtype=dtype).element_size()
        return torch.frombuffer(self.maps[path][offset + lo:offset + hi], dtype=dtype).reshape(item['shape'])

    def reload(self, adapter):
        adapter = Path(adapter)
        metadata = json.loads(adapter.with_suffix('.json').read_text())
        assert metadata['native_decoder_layers'] == metadata['executed_decoder_layers'] == 64
        assert metadata['lora_target_layer_indices'] == list(range(56, 64))
        assert metadata['source_revision'] == '26157380225e427827263c34df23018a1e28dff5'
        self.labels = metadata['labels']
        assert len(set(self.labels)) == 18
        saved = load_file(str(adapter), device='cpu')
        wanted = {f'backbone.{n}': p for n, p in self.model.named_parameters() if '.lora_A' in n or '.lora_B' in n}
        for prefix, module in [('norms', self.norms), ('plain', self.plain), ('centered', self.centered)]:
            wanted.update({f'{prefix}.{n}': p for n, p in module.named_parameters()})
        assert set(saved) == set(wanted), (set(saved) - set(wanted), set(wanted) - set(saved))
        with torch.no_grad():
            for key, param in wanted.items():
                assert saved[key].shape == param.shape and torch.isfinite(saved[key]).all(), key
                param.copy_(saved[key])
        del saved
''', encoding='utf-8')

    (ft_root / 'qwen_fulltext_inference.py').write_text('''"""Full-passage inference for the new NF4-trained own classifier."""
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
from qwen_nf4_loader import NF4BackboneClassifier as NF4Classifier
from fulltext_pooling import MeanPoolHooks


class FullTextClassifier(NF4Classifier):
    def __init__(self, *args, **kwargs):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        super().__init__(*args, **kwargs)

    def reload(self, adapter):
        metadata = json.loads(Path(adapter).with_suffix('.json').read_text())
        if metadata.get('text_truncation') is not False or metadata.get('inference_max_length', 'absent') is not None:
            raise ValueError('Expected the new full-text trained adapter, not the historical cropped checkpoint')
        super().reload(adapter)

    @torch.inference_mode()
    def predict(self, texts, batch_size=3, return_features=False):
        if not texts:
            raise ValueError('Empty prediction request')
        raw = self.tokenizer(list(texts), add_special_tokens=False, truncation=False)['input_ids']
        tokens = [ids + [248044] for ids in raw]
        if any(len(ids) > self.model.config.max_position_embeddings for ids in tokens):
            raise ValueError('Passage exceeds native context; do not silently crop it')
        lengths = np.asarray([len(ids) for ids in tokens])
        order = np.argsort(lengths, kind='stable')
        output = np.empty((len(tokens), 18), dtype=np.float32)
        features = np.empty((len(tokens), 40960), dtype=np.float32) if return_features else None

        def batch_predict(rows):
            selected = [tokens[i] for i in rows]
            batch = self.tokenizer.pad({'input_ids': selected}, padding=True, pad_to_multiple_of=64, return_tensors='pt').to(self.device)
            assert batch.attention_mask.sum(1).tolist() == [len(ids) for ids in selected]
            with MeanPoolHooks(self.model, self.depths, self.norms, batch.attention_mask) as readouts:
                with torch.autocast('cuda', dtype=self.dtype):
                    self.model(inputs_embeds=self.model.embed_tokens(batch.input_ids), attention_mask=batch.attention_mask, output_hidden_states=False, use_cache=False)
                z = readouts.features()
                value = self.plain(z)
                if not torch.isfinite(value).all() or not torch.isfinite(z).all():
                    raise FloatingPointError('Nonfinite full-text Qwen output')
                output[rows] = value.float().cpu().numpy()
                if return_features:
                    features[rows] = z.float().cpu().numpy()

        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            began = time.perf_counter()
            oom = False
            try:
                batch_predict(rows)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                gc.collect()
                torch.cuda.empty_cache()
                for i in rows:
                    batch_predict([i])
            torch.cuda.synchronize()
            print(json.dumps(dict(
                event='OWN_QWEN_FULLTEXT_BATCH',
                done=min(start + batch_size, len(order)),
                total=len(order),
                seconds=round(time.perf_counter() - began, 3),
                max_text_tokens=int(lengths[rows].max() - 1),
                truncated=False,
            )), flush=True)
        return (output, features) if return_features else output

    @torch.inference_mode()
    def predict_dual_probabilities(self, texts, groups=None, batch_size=3):
        """Compute plain probabilities + confidence-gated prompt-centered twin probabilities on eligible groups (2..18)."""
        plain_logits, feats = self.predict(texts, batch_size=batch_size, return_features=True)
        plain_f64 = plain_logits.astype(np.float64)
        plain_f64 -= plain_f64.max(1, keepdims=True)
        plain_prob = np.exp(plain_f64)
        plain_prob /= plain_prob.sum(1, keepdims=True)

        if groups is None:
            groups = np.arange(len(texts), dtype=np.int64)
        else:
            groups = np.asarray(groups, dtype=np.int64)
        assert len(groups) == len(texts)
        sizes = np.bincount(groups)[groups] if len(groups) > 0 else np.zeros(0, dtype=np.int64)
        valid = (sizes >= 2) & (sizes <= 18)
        centered_logits = plain_logits.copy()
        dual_prob = plain_prob.copy()
        if valid.any():
            for g in np.unique(groups[valid]):
                rows = np.flatnonzero(groups == g)
                feats[rows] -= feats[rows].mean(axis=0, keepdims=True)
            sel = np.flatnonzero(valid)
            for start in range(0, len(sel), 64):
                r = sel[start:start + 64]
                z = torch.from_numpy(np.asarray(feats[r], dtype=np.float32)).to(self.device)
                centered_logits[r] = self.centered(z).float().cpu().numpy()
                del z
            if not np.isfinite(centered_logits).all():
                raise FloatingPointError('Nonfinite centered 27B logits')
            cent_f64 = centered_logits[valid].astype(np.float64)
            cent_f64 -= cent_f64.max(1, keepdims=True)
            cent_prob = np.exp(cent_f64)
            cent_prob /= cent_prob.sum(1, keepdims=True)
            agree = plain_prob[valid].argmax(1) == cent_prob.argmax(1)
            dense = sizes[valid] >= 4
            alpha = np.where(dense & agree, 0.30, np.where(dense | agree, 0.18, 0.10))[:, None]
            dual_prob[valid] = (1.0 - alpha) * plain_prob[valid] + alpha * cent_prob
            dual_prob[valid] /= dual_prob[valid].sum(1, keepdims=True)
        del feats
        gc.collect()
        return dual_prob, plain_logits, centered_logits, valid
''', encoding='utf-8')

    (ft_root / 'own_qwen_worker.py').write_text('''"""Run the full-text 64-layer NF4 Qwen3.8-27B dual-head classifier in an isolated worker process."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from qwen_fulltext_inference import FullTextClassifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--query', required=True)
    p.add_argument('--paths', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--groups', default='')
    a = p.parse_args()
    paths = json.loads(Path(a.paths).read_text())
    assert torch.cuda.device_count() == 2, 'Resident full-text Qwen uses both T4 GPUs'
    frame = pd.read_csv(a.query, dtype={'id': str})
    texts = frame.text.fillna('').astype(str).tolist()
    groups = np.load(a.groups, allow_pickle=False) if a.groups and Path(a.groups).is_file() else None
    started = time.monotonic()
    model = FullTextClassifier(paths['own_nf4_base'], paths['own_fulltext_adapter'], portable=True, resident=True)
    dual_prob, plain_logits, centered_logits, valid = model.predict_dual_probabilities(texts, groups=groups, batch_size=3)
    assert dual_prob.shape == (len(frame), 18) and np.isfinite(dual_prob).all()
    np.savez_compressed(
        a.out,
        ids=frame.id.to_numpy(dtype=str),
        labels=np.asarray(model.labels, dtype=str),
        probabilities=dual_prob.astype(np.float64),
        logits=plain_logits,
        centered_logits=centered_logits,
        centered_valid=valid.astype(np.uint8),
    )
    Path(a.out + '.json').write_text(json.dumps(dict(
        rows=len(frame),
        centered_rows=int(valid.sum()),
        seconds=round(time.monotonic() - started, 2),
        truncation=False,
        decoder_layers=64,
        adapter_layers=list(range(56, 64)),
        peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(2)],
    ), indent=2))


if __name__ == '__main__':
    main()
''', encoding='utf-8')
    return ft_root


def _write_gsq_qwen_runtime(gsq_root):
    """Write self-contained GSQ3 64-layer Qwen3.8-27B worker modules to `gsq_root`."""
    gsq_root = pathlib.Path(gsq_root)
    gsq_root.mkdir(parents=True, exist_ok=True)
    (gsq_root / 'gsq_infer_layers.py').write_text('''"""Authentic GSQ packed weights with bounded FP16 T4 inference."""
import math
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def unpack3_kernel(P,S,W,N:tl.constexpr,K:tl.constexpr,PACKED_COLS:tl.constexpr,GROUPS:tl.constexpr,BLOCK:tl.constexpr):
    element=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=element<N*K
    row=element//K;col=element%K
    bit=col*3;word=bit//32;shift=bit%32
    low=tl.load(P+row*PACKED_COLS+word,mask=valid,other=0).to(tl.uint32)
    crosses=shift>29
    high=tl.load(P+row*PACKED_COLS+word+1,mask=valid&crosses,other=0).to(tl.uint32)
    unsigned=((low>>shift)|(high<<((32-shift)&31)))&7
    signed=unsigned.to(tl.int32)-4
    scale=tl.load(S+row*GROUPS+col//128,mask=valid,other=0).to(tl.float32)
    tl.store(W+element,signed.to(tl.float32)*scale,mask=valid)


def dequantize(packed,scales):
    n,groups=scales.shape;k=groups*128
    output=torch.empty((n,k),device=packed.device,dtype=torch.float16)
    unpack3_kernel[(triton.cdiv(n*k,512),)](packed,scales,output,n,k,packed.shape[1],groups,512)
    return output


class GSQLinear(nn.Module):
    def __init__(self,packed,scales,in_features,out_features,rank):
        super().__init__()
        assert packed.dtype==torch.int32 and scales.dtype==torch.float32
        assert tuple(packed.shape)==(out_features,in_features*3//32)
        assert tuple(scales.shape)==(out_features,in_features//128)
        self.register_buffer("packed",packed,persistent=False)
        self.register_buffer("scales",scales,persistent=False)
        self.in_features,self.out_features=in_features,out_features
        self.bias=None
        initialize_lora(self,rank)
    def forward(self,value):
        base=F.linear(value,dequantize(self.packed,self.scales))
        return add_lora(self,value,base)


class DenseFrozenLinear(nn.Module):
    def __init__(self,weight,in_features,out_features,rank):
        super().__init__()
        assert tuple(weight.shape)==(out_features,in_features)
        self.register_buffer("base_weight",weight,persistent=False)
        self.in_features,self.out_features=in_features,out_features
        self.bias=None
        initialize_lora(self,rank)
    def forward(self,value):
        return add_lora(self,value,F.linear(value,self.base_weight))


def initialize_lora(module,rank):
    module.scale=2.
    module.dropout=nn.Identity()
    if rank:
        module.lora_A=nn.Parameter(torch.empty(rank,module.in_features,device="cuda",dtype=torch.float32))
        module.lora_B=nn.Parameter(torch.zeros(module.out_features,rank,device="cuda",dtype=torch.float32))
        nn.init.kaiming_uniform_(module.lora_A,a=math.sqrt(5))
    else:
        module.register_parameter("lora_A",None);module.register_parameter("lora_B",None)


def add_lora(module,value,base):
    if module.lora_A is None:return base
    with torch.autocast("cuda",dtype=torch.float16):
        extra=F.linear(F.linear(module.dropout(value),module.lora_A),module.lora_B)
    return base+module.scale*extra.to(base.dtype)
''', encoding='utf-8')

    (gsq_root / 'delta_turing.py').write_text('''"""Qwen/Hugging Face DeltaNet reference with batched triangular solve on T4."""
import torch
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

def triangular_chunk_gated_delta_rule(
    query, key, value, g, beta, chunk_size=64, initial_state=None,
    output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        identity = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        coefficient = identity - attn.float()
        identity = identity.expand_as(coefficient)
        attn = torch.linalg.solve_triangular(coefficient, identity, upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
''', encoding='utf-8')

    (gsq_root / 'gsq_infer_model.py').write_text('''"""Full 64-layer GSQ inference on one T4; exact base weights, FP16 compute."""
import json, math, struct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from accelerate.utils import set_module_tensor_to_device
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
from gsq_infer_layers import GSQLinear, DenseFrozenLinear
from delta_turing import triangular_chunk_gated_delta_rule

REVISION="b5ce0b76f60020a875dee4f6ec9d934cca4121e4"

class TensorReader:
    def __init__(self,base):
        self.base=Path(base)
        self.index=json.loads((self.base/"model.safetensors.index.json").read_text())["weight_map"]
        self.headers,self.maps={},{}
        for shard in sorted(set(self.index.values())):
            path=self.base/shard
            assert path.is_file(),f"Missing exact GSQ shard: {path}"
            with path.open("rb") as stream:
                size=struct.unpack("<Q",stream.read(8))[0];assert size<2**21
                self.headers[shard]=(8+size,json.loads(stream.read(size)))
            self.maps[shard]=np.memmap(path,dtype=np.uint8,mode="r")
        missing=[key for key,shard in self.index.items() if key not in self.headers[shard][1]]
        assert all(key.startswith("mtp.") for key in missing),missing
        self.stale_mtp_keys=missing

    def has(self,key):
        return key in self.index and key in self.headers[self.index[key]][1]

    def array(self,key):
        assert self.has(key),f"Required actual GSQ tensor is missing: {key}"
        shard=self.index[key];offset,header=self.headers[shard];item=header[key]
        lo,hi=item["data_offsets"]
        dtype={"I32":"<i4","I64":"<i8","BF16":"<u2","F16":"<f2","F32":"<f4"}[item["dtype"]]
        value=self.maps[shard][offset+lo:offset+hi].view(dtype).reshape(item["shape"])
        return value,item["dtype"]

    def tensor(self,key,device="cuda",bf16_dtype=None):
        value,dtype=self.array(key)
        if dtype=="BF16":
            assert bf16_dtype in (torch.float16,torch.float32)
            fp32=(value.astype(np.uint32)<<16).view(np.float32)
            result=torch.from_numpy(fp32).to(bf16_dtype)
        else:
            result=torch.from_numpy(value.copy())
        return result.to(device)

class QuantizedCPUEmbedding(nn.Module):
    def __init__(self,reader):
        super().__init__()
        prefix="model.language_model.embed_tokens."
        self.packed,dtype=reader.array(prefix+"weight_packed");assert dtype=="I32"
        self.scale_bits,dtype=reader.array(prefix+"weight_scale");assert dtype=="BF16"
        assert self.packed.shape==(248320,640) and self.scale_bits.shape==(248320,80)
        self.cpu_packed_bytes=self.packed.nbytes+self.scale_bits.nbytes
        self.last_lookup={}

    @torch.no_grad()
    def forward(self,ids):
        began=time.perf_counter()
        assert ids.device.type=="cpu"
        flat=ids.numpy().reshape(-1)
        unique,inverse=np.unique(flat,return_inverse=True)
        words=self.packed[unique].astype(np.uint32,copy=False)
        shifts=np.arange(8,dtype=np.uint32)*4
        q=((words[:,:,None]>>shifts)&15).reshape(len(unique),5120).astype(np.int16)-8
        scales=(self.scale_bits[unique].astype(np.uint32)<<16).view(np.float32)
        values=(q.reshape(len(unique),80,64).astype(np.float32)*scales[:,:,None]).reshape(len(unique),5120)
        decoded=torch.from_numpy(values).to(torch.float16)
        selected=decoded.index_select(0,torch.from_numpy(inverse)).reshape(*ids.shape,5120)
        result=selected.to("cuda",non_blocking=False)
        self.last_lookup=dict(unique_rows=len(unique),requested_rows=len(flat),
            transferred_bytes=selected.numel()*selected.element_size(),seconds=time.perf_counter()-began)
        return result

class GSQClassifier(nn.Module):
    def __init__(self,base,*,pad_multiple=8):
        super().__init__();began=time.perf_counter()
        assert torch.cuda.device_count()==1
        self.pad_multiple=pad_multiple
        self.depths=[8,16,24,32,40,48,56,64]
        config=json.loads((Path(base)/"config.json").read_text())
        cfg=Qwen3_5TextConfig(**config["text_config"])
        assert cfg.num_hidden_layers==64 and cfg.hidden_size==5120
        cfg._attn_implementation="sdpa";cfg.use_cache=False
        self.cfg=cfg
        delta=triangular_chunk_gated_delta_rule
        qm.FusedRMSNormGated=None
        with torch.device("meta"):self.model=qm.Qwen3_5TextModel(cfg)
        self.model.norm=nn.Identity()
        self.reader=TensorReader(base)
        prefix="model.language_model."
        packed_count=dense_count=packed_gpu_bytes=0
        for name,module in list(self.model.named_modules()):
            if not isinstance(module,nn.Linear):continue
            assert name.startswith("layers.") and module.bias is None
            layer=int(name.split(".")[1]);rank=16 if layer>=56 else 0
            key=prefix+name+"."
            if self.reader.has(key+"weight_packed"):
                shape,_=self.reader.array(key+"weight_shape")
                assert tuple(shape)==(module.out_features,module.in_features)
                packed=self.reader.tensor(key+"weight_packed")
                scales=self.reader.tensor(key+"weight_scale",bf16_dtype=torch.float32)
                replacement=GSQLinear(packed,scales,module.in_features,module.out_features,rank)
                packed_count+=1;packed_gpu_bytes+=packed.numel()*packed.element_size()+scales.numel()*scales.element_size()
            else:
                assert ".linear_attn.in_proj_a" in name or ".linear_attn.in_proj_b" in name,name
                replacement=DenseFrozenLinear(self.reader.tensor(key+"weight",bf16_dtype=torch.float16),module.in_features,module.out_features,rank)
                dense_count+=1
            parent,_,attribute=name.rpartition(".");setattr(self.model.get_submodule(parent),attribute,replacement)
        self.model.embed_tokens=QuantizedCPUEmbedding(self.reader)
        self.model.rotary_emb=qm.Qwen3_5TextRotaryEmbedding(cfg,device="cuda")
        for name,parameter in list(self.model.named_parameters()):
            if ".lora_A" in name or ".lora_B" in name:continue
            value=self.reader.tensor(prefix+name,bf16_dtype=torch.float16)
            set_module_tensor_to_device(self.model,name,"cuda",value=value,dtype=value.dtype)
        for name,parameter in self.model.named_parameters():parameter.requires_grad_(".lora_A" in name or ".lora_B" in name)
        for layer in self.model.layers:
            if hasattr(layer,"linear_attn"):
                layer.linear_attn.chunk_gated_delta_rule=delta
                layer.linear_attn.causal_conv1d_fn=None
        self.norms=nn.ModuleList([nn.LayerNorm(5120) for _ in self.depths]).to("cuda")
        self.plain=nn.Linear(40960,18).to("cuda");self.centered=nn.Linear(40960,18).to("cuda")
        self.tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
        self.tokenizer.pad_token_id=248044;self.tokenizer.padding_side="right"
        self.load_report=dict(revision=REVISION,seconds=time.perf_counter()-began,packed_linears=packed_count)

    def forward(self,token_rows):
        assert all(ids and ids[-1]==248044 for ids in token_rows)
        batch=self.tokenizer.pad({"input_ids":token_rows},padding=True,pad_to_multiple_of=self.pad_multiple,return_tensors="pt")
        raw=[]
        with torch.no_grad():
            hidden=self.model.embed_tokens(batch.input_ids)
            attention=batch.attention_mask.to("cuda")
            pos=torch.arange(hidden.shape[1],device="cuda")[None].expand(hidden.shape[0],-1)
            kwargs=dict(config=self.cfg,inputs_embeds=hidden,attention_mask=attention,past_key_values=None,position_ids=pos)
            masks={"full_attention":qm.create_causal_mask(**kwargs),"linear_attention":qm.create_recurrent_attention_mask(**kwargs)}
            rope=self.model.rotary_emb(hidden,pos[None].expand(3,-1,-1))
            mask=attention.unsqueeze(-1).float();denominator=mask.sum(1)
            for index in range(56):
                with torch.autocast("cuda",dtype=torch.float16):
                    hidden=self.model.layers[index](hidden,position_embeddings=rope,
                        attention_mask=masks[self.cfg.layer_types[index]],position_ids=pos,past_key_values=None,use_cache=False)
                if index+1 in self.depths:raw.append((hidden.float()*mask).sum(1)/denominator)
        for index in range(56,64):
            layer=self.model.layers[index]
            with torch.autocast("cuda",dtype=torch.float16):
                hidden=layer(hidden,position_embeddings=rope,attention_mask=masks[self.cfg.layer_types[index]],
                             position_ids=pos,past_key_values=None,use_cache=False)
        raw.append((hidden.float()*mask).sum(1)/denominator)
        features=torch.cat([norm(value) for norm,value in zip(self.norms,raw)],-1)
        return features
''', encoding='utf-8')

    (gsq_root / 'adapter.py').write_text('''"""Exact final GSQ adapter contract."""
import json
from pathlib import Path
import torch
from safetensors import safe_open

def load_final(model, final_file, metadata_file, complete_file):
    final_file, metadata_file, complete_file = map(Path, (final_file, metadata_file, complete_file))
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    expected = {name: param for name, param in model.named_parameters() if param.requires_grad}
    export_keys = {"backbone." + name.removeprefix("model.") if name.startswith("model.") else name: name
                   for name in expected}
    with safe_open(str(final_file), framework="pt", device="cpu") as weights:
        with torch.no_grad():
            for key, name in export_keys.items():
                source = weights.get_tensor(key)
                target = expected[name]
                target.copy_(source.to(target.device))
    model.eval()
    return metadata
''', encoding='utf-8')

    (gsq_root / 'infer.py').write_text('''"""Two isolated T4 workers for full-text GSQ features and exact row reassembly."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

def read_rows(path, text_column):
    frame = pd.read_parquet(path).reset_index(drop=True)
    texts = frame[text_column].astype(str).tolist()
    return frame, texts

def worker(args):
    import torch
    from adapter import load_final
    from gsq_infer_model import GSQClassifier
    torch.set_grad_enabled(False)
    frame, texts = read_rows(args.input, args.text_column)
    indices = np.arange(len(texts), dtype=np.int64)[args.worker_id::2]
    model = GSQClassifier(args.base)
    metadata = load_final(model, args.final, args.metadata, args.complete)
    tokenizer = model.tokenizer
    features = np.empty((len(indices), 40960), dtype=np.float32)
    plain = np.empty((len(indices), 18), dtype=np.float32)
    for begin in range(0, len(indices), args.batch_size):
        batch_ids = indices[begin:begin + args.batch_size]
        token_rows = tokenizer([texts[int(i)] for i in batch_ids], add_special_tokens=False, truncation=False)["input_ids"]
        token_rows = [ids + [248044] for ids in token_rows]
        with torch.inference_mode():
            value = model(token_rows)
            score = model.plain(value)
        stop = begin + len(batch_ids)
        features[begin:stop] = value.float().cpu().numpy()
        plain[begin:stop] = score.float().cpu().numpy()
        del value, score
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, row_index=indices, features=features, plain_logits=plain)
    print(json.dumps(dict(worker=args.worker_id, rows=len(indices), labels=metadata["labels"], load_report=model.load_report)), flush=True)

def combine(args, outputs):
    from safetensors import safe_open
    frame, _ = read_rows(args.input, args.text_column)
    n = len(frame)
    features = np.empty((n, 40960), dtype=np.float32)
    plain = np.empty((n, 18), dtype=np.float32)
    for path in outputs:
        with np.load(path, allow_pickle=False) as item:
            ids = item["row_index"]
            features[ids] = item["features"]
            plain[ids] = item["plain_logits"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    with safe_open(str(args.final), framework="pt", device="cpu") as weights:
        kernel = weights.get_tensor("centered.weight").numpy().astype(np.float32)
        bias = weights.get_tensor("centered.bias").numpy().astype(np.float32)
    groups = np.load(args.groups, allow_pickle=False)
    centered = plain.copy()
    valid_centered = np.zeros(n, dtype=bool)
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        if len(ids) == 1:
            continue
        centered[ids] = (features[ids] - features[ids].mean(0, keepdims=True)) @ kernel.T + bias
        valid_centered[ids] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, row_index=np.arange(n, dtype=np.int64), features=features,
             plain_logits=plain, centered_logits=centered, valid_centered=valid_centered,
             group_code=groups, labels=np.asarray(metadata["labels"]))

def parent(args):
    _, texts = read_rows(args.input, args.text_column)
    worker_count = min(2, len(texts))
    outputs = [args.work_dir / f"gsq-worker-{i}.npz" for i in range(worker_count)]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    children = []
    for device in range(worker_count):
        command = [sys.executable, str(Path(__file__).resolve()), "--worker-id", str(device),
                   "--base", str(args.base), "--final", str(args.final), "--metadata", str(args.metadata),
                   "--complete", str(args.complete), "--input", str(args.input), "--output", str(outputs[device]),
                   "--text-column", args.text_column, "--batch-size", str(args.batch_size)]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(device), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        children.append(subprocess.Popen(command, env=env))
    codes = [child.wait() for child in children]
    if any(code != 0 for code in codes):
        raise RuntimeError(f"GSQ workers failed: exit codes {codes}")
    combine(args, outputs)

def main():
    p = argparse.ArgumentParser()
    for name in ("base", "final", "metadata", "complete", "input", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--text-column", default="text")
    p.add_argument("--groups", type=Path)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--worker-id", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.worker_id is None:
        parent(args)
    else:
        worker(args)

if __name__ == "__main__":
    main()
''', encoding='utf-8')
    return gsq_root


def _resolve_v9_qwen38_paths():
    wheels = sorted(set(input_glob('**/qwen38-offline-linux/*.whl')))
    if len(wheels) < 4:
        return None
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    # Prefer the new 120k-trained GSQ3 Qwen3.8-27B (`qwen38-27b-gsq3` + `gsq120k-inference/gsq/final.safetensors`) if attached
    gsq_base_hits = input_glob('**/qwen38-27b-gsq3/config.json')
    gsq_final_hits = input_glob('**/gsq120k-inference/gsq/final.safetensors')
    if gsq_base_hits and gsq_final_hits:
        gsq_dir = pathlib.Path(gsq_final_hits[0]).parent
        ft_root = _write_fulltext_qwen_runtime(work_base / 'ntl-v9-qwen' / 'fulltext_qwen')
        gsq_root = _write_gsq_qwen_runtime(work_base / 'ntl-v9-qwen' / 'gsq')
        return dict(
            mode='gsq3',
            gsq_base=str(pathlib.Path(gsq_base_hits[0]).parent),
            gsq_final=str(gsq_final_hits[0]),
            gsq_metadata=str(gsq_dir / 'final.json'),
            gsq_complete=str(gsq_dir / 'COMPLETE.json'),
            wheels=wheels,
            ft_root=str(ft_root),
            gsq_root=str(gsq_root),
            work=str(work_base / 'ntl-v9-qwen'),
        )
    nf4_hits = input_glob('**/qwen38-27b-nf4/config.json')
    adapter_hits = input_glob('**/ntl627-own-fulltext/final.safetensors')
    if not nf4_hits or not adapter_hits:
        return None
    ft_root = _write_fulltext_qwen_runtime(work_base / 'ntl-v9-qwen' / 'fulltext_qwen')
    return dict(
        mode='nf4',
        nf4=str(pathlib.Path(nf4_hits[0]).parent),
        adapter=adapter_hits[0],
        wheels=wheels,
        ft_root=str(ft_root),
        work=str(work_base / 'ntl-v9-qwen'),
    )


def _blend_v9_fulltext_qwen38(P, texts, groups, share=0.150):
    import subprocess
    if SMOKE or torch is None or not torch.cuda.is_available():
        return P
    reserve_s = 900
    if (time.time() - T0) > (TIME_BUDGET_S - reserve_s):
        print(f'[Stage C] Skipping full-text Qwen3.8-27B (~{reserve_s}s reserve; {(TIME_BUDGET_S - (time.time() - T0)):.0f}s left)', flush=True)
        return P
    if torch.cuda.device_count() < 2:
        print('[Stage C] Full-text Qwen3.8-27B skipped (requires 2× T4)', flush=True)
        return P
    paths = _resolve_v9_qwen38_paths()
    if paths is None:
        print('[Stage C] Full-text Qwen3.8-27B assets not attached; skipping', flush=True)
        return P
    free_vram('pre_qwen38_fulltext', clear_staged=True)
    work = pathlib.Path(paths['work'])
    work.mkdir(parents=True, exist_ok=True)
    py_target = work / 'qwen-py'
    try:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check',
             '--target', str(py_target), *paths['wheels']],
            check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as err:
        tail = (err.stderr or err.stdout or str(err))[-800:]
        print(f'[Stage C] Qwen offline wheel install failed: {tail}', flush=True)
        return P
    if paths['ft_root'] not in sys.path:
        sys.path.insert(0, paths['ft_root'])
    try:
        from stage_dataset_weights import NF4_FILES, staged_dataset_tree
        if paths.get('mode') == 'gsq3':
            gsq_inv = {
                'config.json': 5038, 'merges.txt': 3353259, 'model.safetensors.index.json': 198539,
                'tokenizer.json': 12809320, 'tokenizer_config.json': 17928, 'vocab.json': 6722759,
                'model-00001-of-00003.safetensors': 2272369784, 'model-00002-of-00003.safetensors': 4777704120,
                'model-00003-of-00003.safetensors': 4777704376,
            }
            query_pq = work / 'gsq-query.parquet'
            groups_npy = work / 'gsq-groups.npy'
            out_npz = work / 'gsq-out.npz'
            pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_parquet(query_pq, index=False)
            np.save(groups_npy, np.asarray(groups, dtype=np.int64), allow_pickle=False)
            with staged_dataset_tree(paths['gsq_base'], gsq_inv, label='gsq3-base') as local_gsq:
                worker_py = pathlib.Path(paths['gsq_root']) / 'infer.py'
                child_env = dict(os.environ)
                existing_pp = child_env.get('PYTHONPATH', '')
                child_env['PYTHONPATH'] = f"{py_target}:{paths['gsq_root']}" + (f":{existing_pp}" if existing_pp else '')
                print(f'[Stage C] Spawning Full-text GSQ3 Qwen3.8-27B dual-T4 workers on {len(texts)} rows...', flush=True)
                proc = subprocess.Popen(
                    [sys.executable, '-u', str(worker_py),
                     '--base', str(local_gsq), '--final', paths['gsq_final'],
                     '--metadata', paths['gsq_metadata'], '--complete', paths['gsq_complete'],
                     '--input', str(query_pq), '--groups', str(groups_npy),
                     '--output', str(out_npz), '--work-dir', str(work / 'gsq-workers'), '--batch-size', '1'],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace', env=child_env,
                )
                for line in proc.stdout:
                    print('  [gsq38] ' + line, end='', flush=True)
                ret = proc.wait(timeout=5400)
                if ret != 0:
                    raise RuntimeError(f'gsq/infer.py exited with status {ret}')
            with np.load(out_npz, allow_pickle=False) as state:
                saved_labels = state['labels'].astype(str).tolist()
                assert set(saved_labels) == set(LABELS) and len(saved_labels) == K
                col_perm = [saved_labels.index(l) for l in LABELS]
                comp = softmax_rows(state['plain_logits'][:, col_perm].astype(np.float64))
                n_cent = 0
        else:
            query_csv = work / 'qwen-query.csv'
            groups_npy = work / 'qwen-groups.npy'
            paths_json = work / 'qwen-paths.json'
            out_npz = work / 'qwen-out.npz'
            pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(query_csv, index=False)
            np.save(groups_npy, np.asarray(groups, dtype=np.int64), allow_pickle=False)
            with staged_dataset_tree(paths['nf4'], NF4_FILES, label='own-nf4') as local_nf4:
                paths_json.write_text(json.dumps({
                    'own_nf4_base': str(local_nf4),
                    'own_fulltext_adapter': paths['adapter'],
                }), encoding='utf-8')
                worker_py = pathlib.Path(paths['ft_root']) / 'own_qwen_worker.py'
                child_env = dict(os.environ)
                existing_pp = child_env.get('PYTHONPATH', '')
                child_env['PYTHONPATH'] = f"{py_target}:{paths['ft_root']}" + (f":{existing_pp}" if existing_pp else '')
                child_env['CUDA_VISIBLE_DEVICES'] = '0,1'
                print(f'[Stage C] Spawning Full-text Qwen3.8-27B NF4 dual-head worker on {len(texts)} rows (staged at {local_nf4})...', flush=True)
                proc = subprocess.Popen(
                    [sys.executable, '-u', str(worker_py),
                     '--query', str(query_csv),
                     '--paths', str(paths_json),
                     '--groups', str(groups_npy),
                     '--out', str(out_npz)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace', env=child_env,
                )
                for line in proc.stdout:
                    print('  [qwen38] ' + line, end='', flush=True)
                ret = proc.wait()
                if ret != 0:
                    raise RuntimeError(f'own_qwen_worker exited with status {ret}')
            with np.load(out_npz, allow_pickle=False) as state:
                saved_ids = state['ids'].astype(str).tolist()
                saved_labels = state['labels'].astype(str).tolist()
                assert saved_ids == test['id'].astype(str).tolist(), 'Qwen worker ID ordering mismatch'
                assert set(saved_labels) == set(LABELS) and len(saved_labels) == K, 'Qwen worker label mismatch'
                col_perm = [saved_labels.index(l) for l in LABELS]
                comp = state['probabilities'][:, col_perm].astype(np.float64)
                n_cent = int(state['centered_valid'].sum()) if 'centered_valid' in state.files else 0
        comp = np.maximum(comp, 1e-12)
        comp /= comp.sum(1, keepdims=True)
        out = (1.0 - share) * P + share * comp
        out /= out.sum(1, keepdims=True)
        print(f'  + [C] qwen38_fulltext    weight {share:.3f} on {len(P)} rows (mode={paths.get("mode")}, centered_rows={n_cent})  ({time.time() - T0:.0f}s)', flush=True)
        return out
    except Exception as exc:
        print(f'[Stage C] Full-text Qwen3.8-27B skipped: {exc}', flush=True)
        return P
    finally:
        if paths['ft_root'] in sys.path:
            sys.path.remove(paths['ft_root'])
        shutil.rmtree(work, ignore_errors=True)


def _write_native_qwen8_worker(work_dir):
    """Write CHEN Han's (`concyclics/0-679` / `lightningv08/0-680`) 5-fold 36-layer `Qwen3-Embedding-8B`
    covering-window multi-depth TaskLoRA worker (`native_embedding_worker.py`)."""
    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_py = work_dir / 'native_embedding_worker.py'
    worker_py.write_text('''"""CHEN Han's trained eight-depth Qwen3-Embedding expert, with covering windows."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

INSTRUCTION = 'Instruct: Identify the language model that generated the text based on its writing style.\\nQuery: '
DEPTHS = (3, 6, 9, 12, 18, 24, 30, 36)
SUFFIXES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


class TaskLoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        device = base.weight.device
        self.a = nn.Linear(base.in_features, 16, bias=False, device=device, dtype=torch.float32)
        self.b = nn.Linear(16, base.out_features, bias=False, device=device, dtype=torch.float32)

    def forward(self, x):
        result = self.base_layer(x)
        delta = self.b(self.a(x.float())) * 2.0
        return (result + delta).to(result.dtype)


class NativeQwen:
    def __init__(self, base, assets, work):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        for key in ('allow_tf32', 'allow_fp16_reduced_precision_reduction', 'allow_bf16_reduced_precision_reduction'):
            setattr(torch.backends.cuda.matmul, key, False)
        assert torch.cuda.device_count() == 2, 'The native expert uses both T4 devices'
        self.assets = Path(assets)
        self.labels = json.loads((self.assets / 'manifest.json').read_text())['classes']
        origin = Path(base)
        index = json.loads((origin / 'model.safetensors.index.json').read_text())
        shards = sorted(set(index['weight_map'].values()))
        names = ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
                 'merges.txt', 'vocab.json'] + shards
        sources = {name: (origin / name if name in shards else self.assets / 'base' / name) for name in names}
        for name in names:
            assert sources[name].is_file(), str(sources[name])
        for fold in range(5):
            assert (self.assets / f'fold{fold}/trainables.safetensors').is_file()
        self.staged = Path(work) / 'native-q8-base'
        self.staged.mkdir(parents=True, exist_ok=True)
        for name in names:
            destination = self.staged / name
            if not destination.exists():
                if name in shards:
                    try:
                        os.symlink(sources[name].resolve(), destination)
                    except OSError:
                        shutil.copyfile(sources[name], destination)
                else:
                    shutil.copyfile(sources[name], destination)
            assert destination.stat().st_size == sources[name].stat().st_size
        cfg = json.loads((self.staged / 'config.json').read_text())
        assert cfg['num_hidden_layers'] == 36 and cfg['hidden_size'] == 4096
        self.tokenizer = AutoTokenizer.from_pretrained(self.staged, local_files_only=True)
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        placement = {'embed_tokens': 0, 'norm': 1, 'rotary_emb': 1}
        placement.update({f'layers.{i}': 0 if i < 16 else 1 for i in range(36)})
        loaded = AutoModel.from_pretrained(
            self.staged, local_files_only=True,
            dtype=torch.float16, device_map=placement, attn_implementation='sdpa',
            output_loading_info=True,
        )
        if isinstance(loaded, tuple):
            self.model, info = loaded
            assert not any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')), info
            assert not info.get('unexpected_keys'), info
        else:
            self.model = loaded
        shutil.rmtree(self.staged, ignore_errors=True)
        self.model.config.use_cache = False
        self.modules = {}
        for name, layer in list(self.model.named_modules()):
            if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in SUFFIXES:
                wrapped = TaskLoRA(layer)
                parent, attr = name.rsplit('.', 1)
                setattr(self.model.get_submodule(parent), attr, wrapped)
                self.modules[name] = wrapped
        assert len(self.modules) == 252, len(self.modules)
        self.norms = nn.ModuleList([nn.LayerNorm(4096, device='cuda:0', dtype=torch.float32) for _ in DEPTHS])
        self.plain = nn.Linear(32768, 18, device='cuda:0', dtype=torch.float32)
        self.centered = nn.Linear(32768, 18, device='cuda:0', dtype=torch.float32)
        self.model.requires_grad_(False).eval()
        for module in (self.norms, self.plain, self.centered):
            module.requires_grad_(False).eval()
        self.current = None
        self.expected = {}
        for name, module in self.modules.items():
            for suffix, parameter in [('lora_A.default.weight', module.a.weight), ('lora_B.default.weight', module.b.weight)]:
                self.expected['encoder.backbone.base_model.model.' + name + '.' + suffix] = parameter
        for prefix, module in [('norms', self.norms), ('plain', self.plain), ('centered', self.centered)]:
            self.expected.update({prefix + '.' + name: parameter for name, parameter in module.named_parameters()})
        assert len(self.expected) == 524

    @torch.inference_mode()
    def load_fold(self, fold, assets_override=None):
        target_assets = Path(assets_override) if assets_override is not None else self.assets
        tag_key = (str(target_assets), int(fold))
        if self.current == tag_key:
            return
        state = load_file(str(target_assets / f'fold{fold}/trainables.safetensors'))
        assert set(state) == set(self.expected), (set(state) - set(self.expected), set(self.expected) - set(state))
        for name, parameter in self.expected.items():
            assert state[name].shape == parameter.shape and state[name].dtype == torch.float32, name
            assert torch.isfinite(state[name]).all(), name
            parameter.copy_(state[name].to(parameter.device))
        del state
        gc.collect()
        self.current = tag_key

    def windows(self, texts):
        prefix = self.tokenizer(INSTRUCTION, add_special_tokens=False)['input_ids']
        terminal = self.tokenizer('', add_special_tokens=True)['input_ids']
        assert terminal == [151643], 'The training tokenizer appends its native end-of-text token'
        capacity = 512 - len(prefix) - len(terminal)
        assert capacity > 0
        full = self.tokenizer([INSTRUCTION + str(t) for t in texts], truncation=False, add_special_tokens=False)['input_ids']
        windows, owners, weights, lengths = [], [], [], []
        for row, tokens in enumerate(full):
            if not tokens:
                tokens = prefix[:]
            first_capacity = 512 - len(terminal)
            windows.append(tokens[:first_capacity] + terminal)
            owners.append(row)
            weights.append(max(1, min(len(tokens), first_capacity) - len(prefix)))
            position = first_capacity
            while position < len(tokens):
                content = tokens[position:position + capacity]
                windows.append(prefix + content + terminal)
                owners.append(row)
                weights.append(len(content))
                position += len(content)
            lengths.append(len(tokens) + len(terminal))
        return windows, np.asarray(owners), np.asarray(weights, dtype=np.float64), lengths

    @torch.inference_mode()
    def _forward_features(self, windows, chosen):
        batch = self.tokenizer.pad({'input_ids': [windows[i] for i in chosen]}, padding=True, return_tensors='pt').to('cuda:0')
        output = self.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        assert len(output.hidden_states) == 37
        positions = batch['attention_mask'].sum(1) - 1
        parts = []
        for depth, norm in zip(DEPTHS, self.norms):
            hidden = output.last_hidden_state if depth == 36 else output.hidden_states[depth]
            pooled = hidden[torch.arange(len(chosen), device=hidden.device), positions.to(hidden.device)].float()
            if depth == 36:
                pooled = F.normalize(pooled, dim=-1)
            parts.append(norm(pooled.to('cuda:0')))
        feats = torch.cat(parts, dim=-1)
        del output, parts, batch
        return feats

    @torch.inference_mode()
    def predict(self, texts, folds=range(5), batch_size=4, assets_override=None, deadline=0.0, tag='native_q8', cached_win=None):
        windows, owners, weights, lengths = cached_win if cached_win is not None else self.windows(texts)
        order = sorted(range(len(windows)), key=lambda i: (len(windows[i]), windows[i]))
        outputs = {'plain': [], 'centered': [], 'centered_bias': [], 'folds': []}
        finite = np.ones(len(texts), dtype=bool)
        timings = []
        for fold in folds:
            if deadline > 0.0 and time.time() > deadline:
                print(json.dumps(dict(tag=tag, stopped_before_fold=int(fold), reason='stack_deadline_for_dual_glm')), flush=True)
                break
            self.load_fold(fold, assets_override=assets_override)
            began = time.monotonic()
            values = {name: np.zeros((len(texts), 18), dtype=np.float64) for name in ('plain', 'centered')}
            for start in range(0, len(order), batch_size):
                chosen = order[start:start + batch_size]
                try:
                    features = self._forward_features(windows, chosen)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    features = torch.cat([self._forward_features(windows, [c_i]) for c_i in chosen], dim=0)
                ok = torch.isfinite(features).all(dim=1).cpu().numpy()
                if not ok.all():
                    for c_i, good in zip(chosen, ok):
                        if not good:
                            finite[owners[c_i]] = False
                    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
                for name, head in [('plain', self.plain), ('centered', self.centered)]:
                    scores = np.nan_to_num(head(features).cpu().numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                    np.add.at(values[name], owners[chosen], scores * weights[chosen, None])
                del features
            denominator = np.bincount(owners, weights=weights, minlength=len(texts))[:, None]
            for name in values:
                outputs[name].append(np.nan_to_num(values[name] / denominator, nan=0.0, posinf=0.0, neginf=0.0))
            outputs['centered_bias'].append(self.centered.bias.cpu().numpy().copy())
            outputs['folds'].append(int(fold))
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            timings.append(dict(fold=int(fold), seconds=time.monotonic() - began))
            print(json.dumps(dict(tag=tag, completed_fold=int(fold), documents=len(texts), windows=len(windows), nonfinite_rows=int((~finite).sum()), seconds=round(timings[-1]['seconds'], 2))), flush=True)
        if not outputs['folds']:
            return None, dict(documents=len(texts), windows=len(windows), fold_timings=timings), (windows, owners, weights, lengths)
        for key in ('plain', 'centered', 'centered_bias'):
            outputs[key] = np.stack(outputs[key])
            assert np.isfinite(outputs[key]).all(), key
        outputs['folds'] = np.asarray(outputs['folds'], dtype=np.int64)
        outputs['finite'] = finite
        return outputs, dict(documents=len(texts), windows=len(windows), discarded_tokens=0, nonfinite_rows=int((~finite).sum()), fold_timings=timings), (windows, owners, weights, lengths)


def main():
    parser = argparse.ArgumentParser()
    for name in ('base', 'assets', 'query', 'out', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--extra-assets', type=str, default='')
    parser.add_argument('--extra-out', type=str, default='')
    parser.add_argument('--extra-deadline', type=float, default=0.0)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    frame = pd.read_csv(args.query, dtype={'id': str})
    assert frame.id.is_unique and len(frame)
    texts = frame.text.fillna('').astype(str).tolist()
    began = time.monotonic()
    model = NativeQwen(args.base, args.assets, args.work)
    values, report, win_cache = model.predict(texts, folds=range(5), batch_size=args.batch_size, tag='native_q8')
    np.savez(args.out, ids=frame.id.to_numpy(dtype=str), labels=np.asarray(model.labels), **values)
    report['seconds_including_load_and_staging'] = time.monotonic() - began
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2))
    if args.extra_assets and args.extra_out:
        extra_labels = json.loads((Path(args.extra_assets) / 'manifest.json').read_text())['classes']
        # Prioritize strongest OOF folds first (`4, 2, 1, 3, 0`) in case stack_deadline trims tail folds on a slow T4 node
        ex_vals, ex_rep, _ = model.predict(
            texts, folds=(4, 2, 1, 3, 0), batch_size=args.batch_size,
            assets_override=args.extra_assets, deadline=args.extra_deadline, tag='own_q8_v14', cached_win=win_cache,
        )
        if ex_vals is not None and len(ex_vals['folds']) > 0:
            np.savez(args.extra_out, ids=frame.id.to_numpy(dtype=str), labels=np.asarray(extra_labels), **ex_vals)
            Path(args.extra_out).with_suffix('.json').write_text(json.dumps(ex_rep, indent=2))


if __name__ == '__main__':
    main()
''')
    return worker_py


def _resolve_native_qwen8_paths():
    manifest_hits = input_glob('**/ntl-native-q8-multidepth-fivefold-0679/manifest.json')
    if not manifest_hits:
        return None
    assets_dir = pathlib.Path(manifest_hits[0]).parent
    if not all((assets_dir / f'fold{f}/trainables.safetensors').is_file() and (assets_dir / f'calibration/fold{f}.json').is_file() for f in range(5)):
        return None
    base_dir = None
    for cand in ('/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/8b/1', '/kaggle/input/qwen-3-embedding/transformers/8b/1'):
        if pathlib.Path(cand, 'model.safetensors.index.json').is_file():
            base_dir = pathlib.Path(cand)
            break
    if base_dir is None:
        for cfg_p in ALL_CONFIG_JSONS:
            if ('qwen-3-embedding' in cfg_p.lower() or 'qwen3-embedding' in cfg_p.lower()) and 'ntl-native-q8' not in cfg_p:
                d_cand = pathlib.Path(cfg_p).parent
                if (d_cand / 'model.safetensors.index.json').is_file():
                    base_dir = d_cand
                    break
    if base_dir is None:
        return None
    wheels = input_glob('**/qwen38-offline-linux/*.whl')
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').exists() else pathlib.Path('/tmp')
    return dict(
        base=str(base_dir),
        assets=str(assets_dir),
        wheels=wheels,
        work=str(work_base / 'ntl-native-q8-work'),
    )


def _write_wemm4_worker(work_dir):
    """Write CHEN Han's (`concyclics/0-679` / `lightningv08/0-680`) 5-fold `Tencent WeMM-Embedding-4B`
    covering-window multi-depth TaskLoRA worker (`wemm_embedding_worker.py`)."""
    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_py = work_dir / 'wemm_embedding_worker.py'
    worker_py.write_text('''"""Full-document windowed WeMM-4B, CHEN Han trained folds; portable T4 loader."""
import argparse
import gc
import inspect
import json
import math
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5

LORA_SUFFIXES = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj',
                 'in_proj_a', 'in_proj_b', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'query', 'key', 'value', 'dense'}
RELATIVE_DEPTHS = (2, 4, 6, 8, 12, 16, 20, 24)
PREFIX = 'encoder.backbone.base_model.model.'
MAX_LENGTH, MAX_BATCH, TOKEN_BUDGET = 512, 4, 2048


def selected_depths(layers):
    values = tuple(math.ceil(depth * layers / 24) for depth in RELATIVE_DEPTHS)
    assert len(set(values)) == 8 and values[-1] == layers, values
    return values


class TaskLoRA(nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base_layer = base
        self.scale = scale
        self.a = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)

    def forward(self, x):
        result = self.base_layer(x)
        delta = self.b(self.a(x.float())) * self.scale
        return (result + delta).to(result.dtype)


@contextmanager
def portable_context():
    names = ['torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule', 'causal_conv1d_fn', 'causal_conv1d_update']
    original = {name: getattr(modeling_qwen3_5, name, None) for name in names}
    keys = ('allow_tf32', 'allow_fp16_reduced_precision_reduction', 'allow_bf16_reduced_precision_reduction')
    previous = {key: getattr(torch.backends.cuda.matmul, key) for key in keys}
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        if kwargs.pop('enable_gqa', False):
            repetitions = query.shape[-3] // key.shape[-3]
            key = key.repeat_interleave(repetitions, dim=-3)
            value = value.repeat_interleave(repetitions, dim=-3)
        return sdpa(query, key, value, *args, **kwargs)

    try:
        for name, function in original.items():
            if callable(function):
                fallback = inspect.unwrap(function)
                if getattr(fallback, '__module__', None) == modeling_qwen3_5.__name__:
                    setattr(modeling_qwen3_5, name, fallback)
        for key in keys:
            setattr(torch.backends.cuda.matmul, key, False)
        torch.nn.functional.scaled_dot_product_attention = attention
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = sdpa
        for key, value in previous.items():
            setattr(torch.backends.cuda.matmul, key, value)
        for name, function in original.items():
            setattr(modeling_qwen3_5, name, function)


class NativeWeMM:
    def __init__(self, base, assets, work):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        assert torch.cuda.device_count() >= 1
        self.assets = Path(assets)
        self.manifest = json.loads((self.assets / 'manifest.json').read_text())
        self.labels = self.manifest['classes']
        controls = json.loads((self.assets / 'study.json').read_text())['controls']
        self.rank, self.scale = int(controls['lora_rank']), controls['lora_alpha'] / controls['lora_rank']
        receipt = json.loads((self.assets / 'base/download_complete.json').read_text())
        self.staged = Path(work) / 'wemm4-base'
        self.staged.mkdir(parents=True, exist_ok=True)
        required_names = ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors')
        by_name = {item['name']: item for item in receipt['files']}
        for name in required_names:
            item = by_name[name]
            source = Path(base) / name if name == 'model.safetensors' else self.assets / 'base' / name
            assert source.is_file() and source.stat().st_size == item['bytes'], str(source)
            destination = self.staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                if name == 'model.safetensors':
                    destination.symlink_to(source.resolve())
                else:
                    shutil.copyfile(source, destination)
        self.tokenizer = AutoTokenizer.from_pretrained(self.staged, local_files_only=True)
        self.tokenizer.padding_side = 'right'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(self.staged, local_files_only=True, trust_remote_code=False)
        text_config = config.text_config
        text_config.use_cache = False
        backbone, info = modeling_qwen3_5.Qwen3_5TextModel.from_pretrained(
            self.staged, config=text_config, key_mapping={r'^model\\.language_model\\.': ''}, dtype=torch.bfloat16,
            local_files_only=True, output_loading_info=True, attn_implementation='sdpa',
        )
        assert not any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')), info
        self.layers = int(text_config.num_hidden_layers)
        self.depths = selected_depths(self.layers)
        self.hidden = int(text_config.hidden_size)
        self.modules = {}
        for name, layer in list(backbone.named_modules()):
            if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in LORA_SUFFIXES and 'layers.' in name:
                wrapped = TaskLoRA(layer, self.rank, self.scale)
                parent, attribute = name.rsplit('.', 1)
                setattr(backbone.get_submodule(parent), attribute, wrapped)
                self.modules[name] = wrapped
        for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers()):
            if value.dtype == torch.bfloat16:
                value.data = value.data.to(torch.float16)
        self.backbone = backbone.to('cuda:0').requires_grad_(False).eval()
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden) for _ in range(8)]).to('cuda:0', torch.float32)
        self.plain = nn.Linear(8 * self.hidden, 18).to('cuda:0', torch.float32)
        self.centered = nn.Linear(8 * self.hidden, 18).to('cuda:0', torch.float32)
        for module in (self.norms, self.plain, self.centered):
            module.requires_grad_(False).eval()
        self.expected = {}
        for name, module in self.modules.items():
            self.expected[PREFIX + name + '.lora_A.default.weight'] = module.a.weight
            self.expected[PREFIX + name + '.lora_B.default.weight'] = module.b.weight
        for prefix, module in (('norms', self.norms), ('plain', self.plain), ('centered', self.centered)):
            self.expected.update({prefix + '.' + n: p for n, p in module.named_parameters()})
        self.current = None

    @torch.inference_mode()
    def load_fold(self, fold):
        if self.current == fold:
            return
        state = load_file(str(self.assets / f'fold{fold}/trainables.safetensors'))
        for name, parameter in self.expected.items():
            parameter.copy_(state[name].to(parameter.device))
        del state
        gc.collect()
        self.current = fold

    def windows(self, texts):
        prefix = self.tokenizer.encode('<|im_start|>user\\n', add_special_tokens=False)
        suffix = self.tokenizer.encode('<|im_end|><embedding>', add_special_tokens=False)
        capacity = MAX_LENGTH - len(prefix) - len(suffix)
        full = self.tokenizer(['<|im_start|>user\\n' + str(t) for t in texts], add_special_tokens=False, truncation=False)['input_ids']
        windows, owners, weights = [], [], []
        for row, tokens in enumerate(full):
            first = MAX_LENGTH - len(suffix)
            pieces = [tokens[:first]]
            tail = tokens[first:]
            pieces += [prefix + tail[i:i + capacity] for i in range(0, len(tail), capacity)]
            for part in pieces:
                windows.append(part + suffix)
                owners.append(row)
                weights.append(max(1, len(part) - len(prefix)))
        return windows, np.asarray(owners), np.asarray(weights, dtype=np.float64)

    @staticmethod
    def plan(lengths, rows):
        order = sorted(rows, key=lambda r: (lengths[r], r))
        pending, longest = [], 0
        for row in order:
            following = max(longest, lengths[row])
            if pending and (len(pending) == MAX_BATCH or (len(pending) + 1) * following > TOKEN_BUDGET):
                yield pending
                pending, longest = [], 0
            pending.append(row)
            longest = max(longest, lengths[row])
        if pending:
            yield pending

    @torch.inference_mode()
    def score(self, tokens, rows, fold):
        self.load_fold(fold)
        lengths = [len(t) for t in tokens]
        plain = np.zeros((len(tokens), 18), dtype=np.float32)
        centered = np.zeros_like(plain)
        with portable_context():
            for chosen in self.plan(lengths, rows):
                batch = self.tokenizer.pad({'input_ids': [tokens[r] for r in chosen]}, padding=True, return_tensors='pt')
                ids, mask = batch['input_ids'].to('cuda:0'), batch['attention_mask'].to('cuda:0')
                output = self.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False, return_dict=True)
                states = output.hidden_states
                positions = (torch.arange(mask.shape[1], device=mask.device)[None] * mask).max(dim=1).values
                index = torch.arange(len(chosen), device=mask.device)
                parts = [states[d].float()[index, positions] for d in self.depths[:-1]]
                parts.append(F.normalize(output.last_hidden_state.float()[index, positions], dim=-1))
                values = torch.cat([norm(part) for norm, part in zip(self.norms, parts)], dim=-1)
                plain[chosen] = self.plain(values).cpu().numpy()
                centered[chosen] = self.centered(values).cpu().numpy()
                del output, states, parts, values
        return plain, centered


def main():
    parser = argparse.ArgumentParser()
    for name in ('base', 'assets', 'query', 'out', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--folds', default='0,1,2,3,4')
    parser.add_argument('--ready', type=Path, default=None)
    args = parser.parse_args()
    folds = [int(f) for f in args.folds.split(',')]
    began = time.monotonic()
    model = NativeWeMM(args.base, args.assets, args.work)
    if args.ready is not None:
        gc.collect()
        args.ready.write_text(json.dumps({'loaded_seconds': time.monotonic() - began}))
    frame = pd.read_csv(args.query, dtype={'id': str})
    tokens, owners, weights = model.windows(frame.text.fillna('').astype(str).tolist())
    rows = list(range(len(tokens)))
    denominator = np.bincount(owners, weights=weights, minlength=len(frame))[:, None]
    outputs = {'plain': [], 'centered': [], 'centered_bias': []}
    for fold in folds:
        fb = time.monotonic()
        plain, centered = model.score(tokens, rows, fold)
        for name, values in [('plain', plain), ('centered', centered)]:
            combined = np.zeros((len(frame), 18), dtype=np.float64)
            np.add.at(combined, owners, values * weights[:, None])
            outputs[name].append(combined / denominator)
        outputs['centered_bias'].append(model.centered.bias.detach().cpu().numpy().astype(np.float64).copy())
        torch.cuda.synchronize(0)
        print(json.dumps({'completed_fold': fold, 'rows': len(frame), 'seconds': round(time.monotonic() - fb, 2)}), flush=True)
    np.savez(args.out, ids=frame.id.to_numpy(dtype=str), labels=np.asarray(model.labels), folds=np.asarray(folds),
             **{k: np.stack(v) for k, v in outputs.items()})


if __name__ == '__main__':
    main()
''')
    return worker_py


def _resolve_native_wemm4_paths():
    manifest_hits = input_glob('**/ntl-native-wemm4-fivefold-0679/manifest.json')
    if not manifest_hits:
        return None
    assets_dir = pathlib.Path(manifest_hits[0]).parent
    if not all((assets_dir / f'fold{f}/trainables.safetensors').is_file() and (assets_dir / f'fold{f}/calibration.json').is_file() for f in range(5)):
        return None
    base_dir = None
    for cand in (
        '/kaggle/input/models/dangkhoa2016/tencent-wemm-embedding-4b/transformers/default/1',
        '/kaggle/input/tencent-wemm-embedding-4b/transformers/default/1',
    ):
        if pathlib.Path(cand, 'model.safetensors').is_file():
            base_dir = pathlib.Path(cand)
            break
    if base_dir is None:
        for cfg_p in ALL_CONFIG_JSONS:
            if 'wemm' in cfg_p.lower() and 'ntl-native-wemm4' not in cfg_p:
                d_cand = pathlib.Path(cfg_p).parent
                if (d_cand / 'model.safetensors').is_file():
                    base_dir = d_cand
                    break
    if base_dir is None:
        return None
    return dict(base=str(base_dir), assets=str(assets_dir))


def _run_native_wemm4_logp(texts, groups, work, child_env_base):
    """Run CHEN Han's 5-fold covering-window `Tencent WeMM-Embedding-4B` expert across both T4 GPUs in parallel
    (GPU 0: folds 0,2,4; GPU 1: folds 1,3) if `dangkhoa2016/tencent-wemm-embedding-4b/Transformers/default/1` is attached."""
    import subprocess
    wemm_paths = _resolve_native_wemm4_paths()
    if wemm_paths is None or (time.time() - T0) > (TIME_BUDGET_S - 600):
        return None
    try:
        from stage_dataset_weights import staged_dataset_tree
        worker_py = _write_wemm4_worker(work)
        query_csv = work / 'wemm-query.csv'
        pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(query_csv, index=False)
        archives = [work / 'wemm-even.npz', work / 'wemm-odd.npz']
        ready = work / 'wemm-first-ready.json'
        ready.unlink(missing_ok=True)
        print(f'[Stage C] Spawning 5-Fold Tencent WeMM-Embedding-4B Dual-T4 Covering-Window Expert on {len(texts)} rows...', flush=True)
        with staged_dataset_tree(wemm_paths['base'], {'model.safetensors': 10347541240}, label='wemm4-base') as staged_base:
            procs = []
            for gpu, folds in [(0, '0,2,4'), (1, '1,3')]:
                env_g = dict(child_env_base, CUDA_VISIBLE_DEVICES=str(gpu))
                cmd = [
                    sys.executable, '-u', str(worker_py),
                    '--base', str(staged_base), '--assets', wemm_paths['assets'],
                    '--query', str(query_csv), '--out', str(archives[gpu]),
                    '--work', str(work / f'wemm-gpu{gpu}'), '--folds', folds,
                ]
                if gpu == 0:
                    cmd += ['--ready', str(ready)]
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace', env=env_g)
                procs.append((gpu, p))
                if gpu == 0:
                    while not ready.exists():
                        if p.poll() is not None:
                            raise RuntimeError('WeMM GPU 0 replica exited before ready')
                        time.sleep(1)
            for gpu, p in procs:
                for line in p.stdout:
                    print(f'  [wemm4-gpu{gpu}] ' + line, end='', flush=True)
            codes = [p.wait() for _, p in procs]
            if any(codes):
                raise RuntimeError(f'WeMM workers failed: {codes}')

        parts = {}
        for arch in archives:
            with np.load(arch, allow_pickle=False) as z:
                saved_labels = z['labels'].astype(str).tolist()
                order_cols = [saved_labels.index(l) for l in LABELS]
                for idx_f, fold in enumerate(z['folds'].tolist()):
                    parts[int(fold)] = (
                        z['plain'][idx_f][:, order_cols].astype(np.float64),
                        z['centered'][idx_f][:, order_cols].astype(np.float64),
                        z['centered_bias'][idx_f][order_cols].astype(np.float64),
                    )
        folds_sorted = sorted(parts)
        assert folds_sorted == list(range(5))
        groups_arr = np.asarray(groups, dtype=np.int64)
        _, inv = np.unique(groups_arr, return_inverse=True)
        cnt = np.bincount(inv)
        eligible_rows = (cnt[inv] >= 2) & (cnt[inv] <= 18)
        assets_p = pathlib.Path(wemm_paths['assets'])
        wemm_lps = []
        for fold in folds_sorted:
            pl_f, ct_f, bi_f = parts[fold]
            sel = json.loads((assets_p / f'fold{fold}/calibration.json').read_text(encoding='utf-8'))
            state = sel[f'fold{fold}_four']['models']['wemm4']
            means = np.zeros((len(cnt), K), dtype=np.float64)
            np.add.at(means, inv, ct_f)
            means /= cnt[:, None]
            relative = ct_f - means[inv] + bi_f
            a_lp = log_softmax_rows(pl_f * float(state['plain_scale']))
            b_lp = log_softmax_rows(relative * float(state['centered_scale']))
            w_cent = float(state['selected_centered_weight'])
            frac = np.where(eligible_rows, w_cent, 0.0)[:, None]
            wemm_lps.append(log_softmax_rows((1.0 - frac) * a_lp + frac * b_lp))
        return np.stack(wemm_lps)
    except Exception as _we:
        print(f'  [wemm4 skipped] {_we}', flush=True)
        return None
    finally:
        free_vram('wemm4', clear_staged=False)


def _resolve_custom_native_q8_v14_paths():
    """Auto-discover our own trained 5-fold v14 Fidelity-Filtered `Qwen3-Embedding-8B` expert
    (`ntl-own-q8-v14-fivefold/manifest.json`) if attached as a dataset or notebook output."""
    manifest_hits = input_glob('**/ntl-own-q8-v14-fivefold/manifest.json')
    if not manifest_hits:
        return None
    assets_dir = pathlib.Path(manifest_hits[0]).parent
    if not all((assets_dir / f'fold{f}/trainables.safetensors').is_file() and (assets_dir / f'calibration/fold{f}.json').is_file() for f in range(5)):
        return None
    return str(assets_dir)


def _run_glm53_flash_fold_logp(texts, base_probs, work_dir):
    """Auto-discover and run our 5-fold Native `GLM-5.3-Flash` Token-Likelihood Expert
    (`glm53_calibrator.json` + `GLM-5.3-Flash-UD-IQ2_XXS` GGUF) as a SINGLE dual-GPU (`CUDA0+CUDA1`)
    process (`-c 256 -ub 8192 -ns 56 --layer-major 6 --hc-f16 --pf-io 4`, `max_words=72`) on the
    GLM/Claude candidate rows (~900–1,000 passages -> ~38 min on hidden rerun, zero RAM thrashing)."""
    if SMOKE or HAS_DUAL_GLM_SEGRUN or os.environ.get('NTL_DISABLE_GLM53') == '1':
        return None, None, 0.0
    cal_hits = input_glob('**/glm53_calibrator.json')
    gguf_hits = input_glob('**/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf')
    bin_hits = input_glob('**/llama-glm-score')
    if not (cal_hits and gguf_hits and bin_hits):
        return None, None, 0.0
    if (time.time() - T0) > (TIME_BUDGET_S - 4500):  # Ensure >=75m headroom for gated GLM-5.3-Flash
        print(f'  [glm53_flash skipped: <75m remaining ({(TIME_BUDGET_S - (time.time() - T0)):.0f}s left)]', flush=True)
        return None, None, 0.0
    import subprocess
    gwork = pathlib.Path(work_dir) / 'glm53-infer'
    shutil.rmtree(gwork, ignore_errors=True)
    (gwork / 'bin').mkdir(parents=True, exist_ok=True)
    try:
        cal = json.loads(pathlib.Path(cal_hits[0]).read_text(encoding='utf-8'))
        max_words = int(cal.get('max_words', 72))
        gate_thr = float(cal.get('gate_prob_threshold', 0.06))
        raw_w = min(float(cal.get('recommended_weight', 0.14)), 0.15)
        rec_w = float(os.environ.get('NTL_GLM53_SHARE', str(raw_w)))

        bin_src_dir = pathlib.Path(bin_hits[0]).parent
        for fn in os.listdir(bin_src_dir):
            sf = bin_src_dir / fn
            if sf.is_file():
                shutil.copy(sf, gwork / 'bin' / fn)
        bin_exe = gwork / 'bin' / 'llama-glm-score'
        os.chmod(bin_exe, 0o755)
        shim_so = gwork / 'bin' / 'noprefetch.so'
        if not shim_so.is_file():
            shim_c = gwork / 'bin' / 'noprefetch.c'
            shim_c.write_text(
                '#define _GNU_SOURCE\n#include <dlfcn.h>\n#include <stddef.h>\n#include <sys/mman.h>\n#include <sys/types.h>\n'
                'static void *(*rm)(void*,size_t,int,int,int,off_t); static void *(*rm64)(void*,size_t,int,int,int,off_t);\n'
                'static int (*rpm)(void*,size_t,int); static int (*rma)(void*,size_t,int);\n'
                '__attribute__((constructor)) static void si(void){rm=dlsym(RTLD_NEXT,"mmap");rm64=dlsym(RTLD_NEXT,"mmap64");rpm=dlsym(RTLD_NEXT,"posix_madvise");rma=dlsym(RTLD_NEXT,"madvise");}\n'
                'void *mmap(void *a,size_t l,int p,int f,int fd,off_t o){if(!rm)rm=dlsym(RTLD_NEXT,"mmap");return rm(a,l,p,fd>=0?(f&~MAP_POPULATE):f,fd,o);}\n'
                'void *mmap64(void *a,size_t l,int p,int f,int fd,off_t o){if(!rm64)rm64=dlsym(RTLD_NEXT,"mmap64");return rm64(a,l,p,fd>=0?(f&~MAP_POPULATE):f,fd,o);}\n'
                'int posix_madvise(void *a,size_t l,int adv){if(adv==POSIX_MADV_WILLNEED)return 0;if(!rpm)rpm=dlsym(RTLD_NEXT,"posix_madvise");return rpm(a,l,adv);}\n'
                'int madvise(void *a,size_t l,int adv){if(adv==MADV_WILLNEED)return 0;if(!rma)rma=dlsym(RTLD_NEXT,"madvise");return rma(a,l,adv);}\n'
            )
            subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-o', str(shim_so), str(shim_c), '-ldl'], check=True)

        env_glm = {
            **os.environ, 'CUDA_VISIBLE_DEVICES': '0,1',
            'LD_LIBRARY_PATH': str(gwork / 'bin') + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
            'LD_PRELOAD': str(shim_so),
        }

        # Fast 15-second Dual-T4 CUDA + GGUF + Calibrator verification on 3-row public Commit
        if len(texts) < 18 and not os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
            t_chk = time.time()
            mf = subprocess.run(
                [str(bin_exe), '-m', str(gguf_hits[0]), '--memfit', '--no-prefetch', '-c', '256', '-ub', '8192', '-ns', '56', '-t', '4'],
                input='x\t00\t00\n', capture_output=True, text=True, timeout=600, env=env_glm,
            )
            assert mf.returncode == 0, f'GLM-5.3-Flash --memfit failed (rc={mf.returncode}): {mf.stderr[-800:]}'
            saved_cls = cal['classes']
            perm = [saved_cls.index(l) for l in LABELS]
            for fm in cal['folds']:
                _ = (np.zeros((1, 16)) @ np.asarray(fm['plain_coef']).T + np.asarray(fm['plain_intercept']))[:, perm]
            print(f'  + [C] glm53_flash commit check PASSED (CUDA0+CUDA1 memfit + 4 GGUF shards + 5-fold calibrator w={rec_w:.2f} verified in {time.time() - t_chk:.1f}s; full gated scoring runs on competition rerun)', flush=True)
            return None, None, 0.0

        glm_cols = [LABELS.index(c) for c in ('glm-5.3', 'glm-5.3-flash', 'claude-fable-5', 'claude-opus-5') if c in LABELS]
        cl_mass = np.asarray(base_probs, dtype=np.float64)[:, glm_cols].sum(axis=1)
        cand_rows = np.flatnonzero(cl_mass > gate_thr)
        if len(cand_rows) > 1008:
            cand_rows = cand_rows[np.argsort(-cl_mass[cand_rows])[:1008]]
        cand_rows = np.sort(cand_rows)
        if len(cand_rows) == 0:
            return None, None, 0.0

        def _trunc(txt):
            s = str(txt)
            ws = s.split()
            if len(ws) <= max_words:
                return s, len(ws)
            pos = 0
            for _ in range(max_words):
                while pos < len(s) and s[pos].isspace():
                    pos += 1
                while pos < len(s) and not s[pos].isspace():
                    pos += 1
            return s[:pos], len(ws)

        ids_list = test['id'].astype(str).tolist()
        in_p, out_p, log_p = gwork / 'in.tsv', gwork / 'out.tsv', gwork / 'log.txt'
        lines = []
        for idx_r in cand_rows:
            snip, wc = _trunc(texts[int(idx_r)])
            pfx = f'[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about {wc} words, with no title or headings.<|assistant|><think></think>'
            lines.append(f'{ids_list[int(idx_r)]}\t{pfx.encode("utf-8").hex()}\t{snip.encode("utf-8").hex()}')
        in_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        cmd = [str(bin_exe), '-m', str(gguf_hits[0]), '-c', '256', '-ub', '8192', '-ns', '56', '-t', '4', '--layer-major', '6', '--hc-f16', '--pf-io', '4']
        print(f'[Stage C] Spawning Dual-T4 Native GLM-5.3-Flash Token-Likelihood Expert on {len(cand_rows)}/{len(texts)} GLM/Claude candidate rows (max_words={max_words}, w={rec_w:.2f})...', flush=True)
        with open(in_p, 'r') as fin, open(out_p, 'w') as fout, open(log_p, 'w') as ferr:
            rc_ = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=ferr, env=env_glm).returncode
        if rc_ != 0:
            raise RuntimeError(f'GLM-5.3-Flash failed rc={rc_}')

        fmap = {}
        for ln in out_p.read_text(encoding='utf-8').splitlines():
            ps = ln.split('\t')
            if len(ps) >= 9 and ps[1].isdigit() and int(ps[2]) >= 1:
                lp = np.fromstring(ps[4], sep=',', dtype=np.float64)
                en = np.fromstring(ps[5], sep=',', dtype=np.float64)
                vr = np.fromstring(ps[6], sep=',', dtype=np.float64)
                t1 = np.fromstring(ps[8], sep=',', dtype=np.float64)
                if len(lp):
                    k32 = min(32, len(lp))
                    f32, l32 = float(lp[:k32].mean()), float(lp[-k32:].mean())
                    fmap[ps[0]] = np.array([
                        float(lp.mean()), float(lp.std()), float(np.percentile(lp, 10)), float(np.percentile(lp, 25)),
                        float(np.percentile(lp, 50)), float(np.percentile(lp, 75)), float(np.percentile(lp, 90)),
                        f32, l32, l32 - f32, float(en.mean()), float(en.std()), float(vr.mean()),
                        float(t1.mean()), float(lp.mean() / max(en.mean(), 0.25)), float(np.log1p(int(ps[2]))),
                    ], dtype=np.float64)
        cand_ids = [ids_list[int(r)] for r in cand_rows]
        X = np.zeros((len(cand_ids), 16), dtype=np.float64)
        ok = np.array([rid in fmap for rid in cand_ids], dtype=bool)
        if not ok.any():
            return None, None, 0.0
        for i, rid in enumerate(cand_ids):
            if rid in fmap:
                X[i] = fmap[rid]
        if not ok.all():
            X[~ok] = np.median(X[ok], axis=0)

        saved_cls = cal['classes']
        perm = [saved_cls.index(l) for l in LABELS]
        fold_lps = []
        for fm in cal['folds']:
            xp = (X - np.asarray(fm['plain_mean'])) / np.asarray(fm['plain_scale'])
            lp_p = log_softmax_rows((xp @ np.asarray(fm['plain_coef']).T + np.asarray(fm['plain_intercept']))[:, perm])
            fold_lps.append(lp_p)
        return np.stack(fold_lps), cand_rows, rec_w
    except Exception as _ge:
        print(f'  [glm53_flash skipped] {_ge}', flush=True)
        return None, None, 0.0
    finally:
        shutil.rmtree(gwork, ignore_errors=True)


def _run_and_blend_native_qwen3_embedding_8b(P_parent, texts, groups, share=0.40, sinkhorn_target_mix=0.35, typo_scale=0.0):
    """Run CHEN Han's (`concyclics/0-679` / `0.684` SOTA) 5-fold 36-layer `Qwen3-Embedding-8B`
    covering-window multi-depth TaskLoRA expert (`share=0.40` geometric mixture), plus optional
    v14 Fidelity-Filtered 5-fold `Qwen3-Embedding-8B` expert if attached (`ntl-own-q8-v14-fivefold`),
    apply per-fold Soft Sinkhorn (`strength=0.30, target_mix=0.35`), and return the 5-fold averaged log-probabilities."""
    import subprocess
    if SMOKE or torch is None or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return None
    reserve_s = 360
    if (time.time() - T0) > (TIME_BUDGET_S - reserve_s):
        print(f'[Stage C] Skipping 5-fold Qwen3-Embedding-8B (~{reserve_s}s reserve; {(TIME_BUDGET_S - (time.time() - T0)):.0f}s left)', flush=True)
        return None
    paths = _resolve_native_qwen8_paths()
    if paths is None:
        print('[Stage C] 5-fold Qwen3-Embedding-8B assets or base model (`qwen-lm/qwen-3-embedding/Transformers/8b/1`) not attached; skipping', flush=True)
        return None
    free_vram('pre_native_qwen8', clear_staged=True)
    work = pathlib.Path(paths['work'])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        worker_py = _write_native_qwen8_worker(work)
        child_env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='0,1')
        if paths['wheels']:
            py_target = work / 'qwen-py'
            try:
                subprocess.run(
                    [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check',
                     '--target', str(py_target), *paths['wheels']],
                    check=True, capture_output=True, text=True,
                )
                existing_pp = child_env.get('PYTHONPATH', '')
                child_env['PYTHONPATH'] = f"{py_target}" + (f":{existing_pp}" if existing_pp else '')
            except Exception as _whl_err:
                print(f'  [native_q8 wheels notice] {_whl_err}', flush=True)

        def _calibrate_npz(o_npz_path, assets_dir_str, tag_label):
            with np.load(o_npz_path, allow_pickle=False) as z_:
                saved_ids_ = z_['ids'].astype(str).tolist()
                assert saved_ids_ == test['id'].astype(str).tolist(), f'{tag_label} ID ordering mismatch'
                saved_labels_ = z_['labels'].astype(str).tolist()
                assert set(saved_labels_) == set(LABELS) and len(saved_labels_) == K
                ord_cols = [saved_labels_.index(l) for l in LABELS]
                pl_ = z_['plain'][:, :, ord_cols].astype(np.float64)
                ct_ = z_['centered'][:, :, ord_cols].astype(np.float64)
                bi_ = z_['centered_bias'][:, ord_cols].astype(np.float64)
                folds_done = z_['folds'].astype(int).tolist() if 'folds' in z_ else list(range(len(pl_)))
                fin_mask = z_['finite'].astype(bool) if 'finite' in z_ else np.ones(len(saved_ids_), dtype=bool)
            a_path = pathlib.Path(assets_dir_str)
            g_arr = np.asarray(groups, dtype=np.int64)
            _, inv_ = np.unique(g_arr, return_inverse=True)
            cnt_ = np.bincount(inv_)
            elig_ = (cnt_[inv_] >= 2) & (cnt_[inv_] <= 18) & fin_mask
            fold_map = {}
            for r_i, f_idx in enumerate(folds_done):
                sel_ = json.loads((a_path / f'calibration/fold{int(f_idx)}.json').read_text(encoding='utf-8'))
                st_ = sel_['models']['qwen8']
                mns = np.zeros((len(cnt_), K), dtype=np.float64)
                cnt_fin = np.bincount(inv_, weights=fin_mask.astype(np.float64), minlength=len(cnt_))[:, None]
                np.add.at(mns, inv_, np.where(fin_mask[:, None], ct_[r_i], 0.0))
                mns /= np.maximum(cnt_fin, 1.0)
                rel_ = ct_[r_i] - mns[inv_] + bi_[r_i]
                a_lp_ = log_softmax_rows(pl_[r_i] * float(st_['plain_scale']))
                b_lp_ = log_softmax_rows(rel_ * float(st_['centered_scale']))
                w_c_ = float(st_['selected_centered_weight'])
                fr_ = np.where(elig_, w_c_, 0.0)[:, None]
                fold_map[int(f_idx)] = log_softmax_rows((1.0 - fr_) * a_lp_ + fr_ * b_lp_)
            return fold_map, fin_mask

        # By default in Version 27 (`0.702+` SOTA), `public_q8` retains its full optimal `0.40` share
        # (`alexchilton` measured -0.006 LB when reducing `public_q8` from 0.40 to 0.30).
        own_v14_assets = _resolve_custom_native_q8_v14_paths() if os.environ.get('NTL_ENABLE_OWN_Q8') == '1' else None
        q_csv = work / 'native-query.csv'
        pub_npz = work / 'native-q8.npz'
        own_npz = work / 'own-q8-v14.npz'
        pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(q_csv, index=False)

        # Reserve >=2.30h before 8.75h (`stack_deadline = T0 + 6.45h`) when Dual-GLM is active so Dual-GLM
        # ALWAYS gets its full 20-26% sweet-spot coverage and never hits `fallback_s10`!
        stack_deadline_h = float(os.environ.get('NTL_STACK_DEADLINE_H', '6.45' if HAS_DUAL_GLM_SEGRUN else '8.20'))
        extra_deadline_ts = T0 + stack_deadline_h * 3600.0
        q8_bs = int(os.environ.get('NTL_NATIVE_Q8_BS', '4'))
        cmd_q8 = [
            sys.executable, '-u', str(worker_py),
            '--base', paths['base'], '--assets', paths['assets'],
            '--query', str(q_csv), '--out', str(pub_npz), '--work', str(work / 'q8_shared'),
            '--batch-size', str(q8_bs),
        ]
        if own_v14_assets is not None and (time.time() < extra_deadline_ts - 120.0):
            cmd_q8 += ['--extra-assets', own_v14_assets, '--extra-out', str(own_npz), '--extra-deadline', repr(extra_deadline_ts)]
            print(f'[Stage C] Spawning Unified Single-Load 5-Fold Qwen3-Embedding-8B (public_q8 + own_q8_v14, bs={q8_bs}, stack_deadline={stack_deadline_h:.2f}h) on {len(texts)} rows...', flush=True)
        else:
            print(f'[Stage C] Spawning 5-Fold 36-Layer Qwen3-Embedding-8B (public_q8, bs={q8_bs}) on {len(texts)} rows...', flush=True)

        proc_ = subprocess.Popen(cmd_q8, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace', env=child_env)
        for ln in proc_.stdout:
            print('  [qwen8_5fold] ' + ln, end='', flush=True)
        rc_ = proc_.wait()
        if rc_ != 0:
            raise RuntimeError(f'native_embedding_worker exited with status {rc_}')

        pub_map, pub_fin = _calibrate_npz(pub_npz, paths['assets'], 'native_q8')
        assert sorted(pub_map) == list(range(5)), sorted(pub_map)
        native_logp = np.stack([pub_map[f] for f in range(5)])

        own_map, own_fin = None, np.ones(len(texts), dtype=bool)
        if own_npz.is_file():
            try:
                own_map, own_fin = _calibrate_npz(own_npz, own_v14_assets, 'own_q8_v14')
            except Exception as _oe:
                print(f'  [own_q8_v14 skipped] {_oe}', flush=True)
                own_map = None

        parent_clean = np.clip(np.asarray(P_parent, dtype=np.float64), 1e-15, 1.0)
        parent_clean /= parent_clean.sum(1, keepdims=True)
        par_lp = np.log(parent_clean)
        if own_map and len(own_map) > 0:
            full_own_w = float(os.environ.get('NTL_OWN_Q8_SHARE', '0.12'))
            tot_q8_w = float(os.environ.get('NTL_TOT_Q8_SHARE', str(share)))
            eff_own_w = full_own_w * (len(own_map) / 5.0)
            eff_pub_w = max(0.0, tot_q8_w - eff_own_w)
            own_mean_lp = log_softmax_rows(np.mean(list(own_map.values()), axis=0))
            w_pub_r = np.where(pub_fin, eff_pub_w, 0.0)[:, None]
            w_own_r = np.where(own_fin, eff_own_w, 0.0)[:, None]
            w_par_r = 1.0 - w_pub_r - w_own_r
            base_fold_lps = [
                log_softmax_rows(w_par_r * par_lp + w_pub_r * native_logp[f] + w_own_r * own_map.get(f, own_mean_lp))
                for f in range(5)
            ]
            print(f'  + [C] Dual 5-Fold Native Qwen3-Embedding-8B ({len(own_map)}/5 own folds completed; parent={1.0 - tot_q8_w:.3f}, public_q8={eff_pub_w:.3f}, own_v14_q8={eff_own_w:.3f})', flush=True)
        else:
            w_pub_r = np.where(pub_fin, share, 0.0)[:, None]
            base_fold_lps = [log_softmax_rows((1.0 - w_pub_r) * par_lp + w_pub_r * native_logp[f]) for f in range(5)]

        # Save immediate pre-GLM 0.684+ checkpoint before optional GLM-5.3-Flash runs
        mixed_folds_q8 = [softmax_rows(base_fold_lps[f]) for f in range(5)]
        final_fold_probs = [
            softmax_rows(_v31_soft_sinkhorn_and_typography(
                mixed_folds_q8[f],
                sinkhorn_strength=0.35,
                sinkhorn_target_mix=sinkhorn_target_mix,
                typo_scale=typo_scale,
                verbose=(f == 0),
            ))
            for f in range(5)
        ]
        P_avg = np.mean(final_fold_probs, axis=0)
        P_avg /= P_avg.sum(1, keepdims=True)
        _atomic_save_submission(P_avg.argmax(1), tag='native_qwen8_pre_glm')

        # Optional gated Dual-T4 Native GLM-5.3-Flash Exact Token-Likelihood Expert (~38 min on candidate GLM/Claude rows)
        glm_logp, glm_rows, glm_w = _run_glm53_flash_fold_logp(texts, P_avg, work)
        if glm_logp is not None and glm_rows is not None and glm_w > 0.0:
            for f in range(5):
                upd_lp = base_fold_lps[f].copy()
                upd_lp[glm_rows] = (1.0 - glm_w) * upd_lp[glm_rows] + glm_w * glm_logp[f]
                mixed_folds_q8[f] = softmax_rows(upd_lp)
            final_fold_probs = [
                softmax_rows(_v31_soft_sinkhorn_and_typography(
                    mixed_folds_q8[f],
                    sinkhorn_strength=0.30,
                    sinkhorn_target_mix=sinkhorn_target_mix,
                    typo_scale=typo_scale,
                    verbose=False,
                ))
                for f in range(5)
            ]
            P_avg = np.mean(final_fold_probs, axis=0)
            P_avg /= P_avg.sum(1, keepdims=True)
            _atomic_save_submission(P_avg.argmax(1), tag='native_qwen8_single_glm')
            print(f'  + [C] Native GLM-5.3-Flash 5-Fold Exact Token-Likelihood Expert blended on {len(glm_rows)} rows at share={glm_w:.2f}', flush=True)

        wemm_logp = _run_native_wemm4_logp(texts, groups, work, child_env) if os.environ.get('NTL_ENABLE_WEMM4') == '1' else None
        if wemm_logp is not None:
            q8_share = 0.40
            wemm_share = 0.07
            mixed_folds_wemm = [
                softmax_rows((1.0 - wemm_share) * ((1.0 - q8_share) * np.log(parent_clean) + q8_share * native_logp[f]) + wemm_share * wemm_logp[f])
                for f in range(5)
            ]
            final_fold_probs = [
                softmax_rows(_v31_soft_sinkhorn_and_typography(
                    mixed_folds_wemm[f],
                    sinkhorn_strength=0.30,
                    sinkhorn_target_mix=sinkhorn_target_mix,
                    typo_scale=typo_scale,
                    verbose=False,
                ))
                for f in range(5)
            ]
            P_avg = np.mean(final_fold_probs, axis=0)
            P_avg /= P_avg.sum(1, keepdims=True)
        print(f'  + [C] native_qwen3_emb_8b (5 folds, geometric share={share:.2f}, target_mix={sinkhorn_target_mix:.2f}, typo={typo_scale:.2f}) blended & calibrated on {len(P_avg)} rows  ({time.time() - T0:.0f}s)', flush=True)
        return np.log(np.maximum(P_avg, 1e-15))
    except Exception as exc:
        print(f'[Stage C] 5-fold Qwen3-Embedding-8B skipped: {exc}', flush=True)
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)
        free_vram('native_qwen8', clear_staged=False)


# 7a) Branch-A / Branch-B Fusion:
#     In `0.702` SOTA (`not ENABLE_BRANCH_B`), `COMP_W = 0.0` (`P = P_A`, exact `sk_div=1` across active Branch-A votes).
P_B = softmax_rows(LOGIT)
if HAS_BRANCH_A and np.abs(LOGIT_A).max() > 0:
    has_twostage_lora = any(
        len(input_glob(pat)) > 0
        for pat in (
            '**/lora_qwen3_14b/meta.json', '**/lora_qwen25_14b/meta.json',
            '**/lora8b_v1/meta.json', '**/lora14b_v1/meta.json',
            '**/gemma4_lora_final/COMPLETE.json', '**/qwen35_lora_final/COMPLETE.json',
        )
    )
    w_a = 1.00 if not ENABLE_BRANCH_B else (0.85 if (HAS_V5_ADAPTERS or HAS_PART2 or has_twostage_lora) else 0.35)
    if HAS_V5_ADAPTERS and len(LP_A) > 0:
        _lp_members = [np.asarray(v, dtype=np.float64) for v in LP_A.values() if np.isfinite(v).all() and np.any(np.abs(v) > 1e-12)]
        _global_count = max(1, len(_lp_members))
        P_A = softmax_rows(LOGIT_A / _global_count)
        print(f'[Stage C] sk_div=1 active-vote normalization across {_global_count} Branch-A vote matrices', flush=True)
    else:
        P_A = softmax_rows(LOGIT_A)
    P = P_A.copy() if w_a >= 1.0 else (w_a * P_A + (1.0 - w_a) * P_B)
    P /= P.sum(1, keepdims=True)
    print(f'BLEND Branch A ({w_a:.2f}) + Branch B ({1.0 - w_a:.2f}) complete', flush=True)
else:
    P = P_B

# 7a-ii) Optional Multi-Backbone Neural Within-Family Specialist Gates (disabled by default in 0.668 mode)
if os.environ.get('NTL_ENABLE_EXPERIMENTAL_GATES') == '1':
    P = _apply_neural_family_gates(P, max_alpha=0.10)

# Save an immediate calibrated anchor submission before optional Stage-C helpers (ATLAS) run
_DEFAULT_TM = 0.35
_DEFAULT_TYPO = 0.0 if HAS_NATIVE_QWEN8 else 1.35
_logits_anchor = _v31_soft_sinkhorn_and_typography(P, sinkhorn_strength=0.30, sinkhorn_target_mix=_DEFAULT_TM, typo_scale=_DEFAULT_TYPO, verbose=False)
_atomic_save_submission(_logits_anchor.argmax(1), tag='stagec_7a_anchor')

# 7b) Margin-Gated ATLAS Source-Conditioned Token Likelihoods (`josephadamski91/ntl-atlas-qwen3-8b-v1`: disabled in 0.684 SOTA mode unless `NTL_ENABLE_ATLAS=1`; w=0.20 in fallback mode)
_USE_ATLAS_STAGE = (not HAS_NATIVE_QWEN8) or os.environ.get('NTL_ENABLE_ATLAS') == '1'
_ATLAS_MARGIN = 0.30 if HAS_NATIVE_QWEN8 else 0.32
if not SMOKE and _USE_ATLAS_STAGE and (time.time() - T0) < (TIME_BUDGET_S - 600):
    _sorted_p = np.sort(P, axis=1)
    _margins = _sorted_p[:, -1] - _sorted_p[:, -2]
    _atlas_rows = np.flatnonzero(_margins < _ATLAS_MARGIN) if len(P) >= 50 else np.arange(len(P))
    if len(_atlas_rows) > 0 and len(input_glob('**/atlas_bundle.json')) > 0:
        try:
            _w_atlas = 0.10 if HAS_NATIVE_QWEN8 else 0.20
            print(f'[Stage C] Scoring ATLAS on {len(_atlas_rows)}/{len(P)} low-margin rows (top2_margin < {_ATLAS_MARGIN:.2f}, w={_w_atlas:.2f})...', flush=True)
            _atlas_res = _score_atlas_margin(TE, _atlas_rows, budget_sec=TIME_BUDGET_S)
            if _atlas_res is not None:
                _P_atlas, _scored_mask = _atlas_res
                _comp_rows = _atlas_rows[_scored_mask]
                if len(_comp_rows) > 0:
                    P[_comp_rows] = (1.0 - _w_atlas) * P[_comp_rows] + _w_atlas * _P_atlas[_scored_mask]
                    P /= P.sum(1, keepdims=True)
                    print(f'  + [C] atlas_qwen3_8b     weight {_w_atlas:.3f} on {len(_comp_rows)}/{len(_atlas_rows)} rows  ({time.time() - T0:.0f}s)', flush=True)
        except Exception as _ae:
            print(f'  [ATLAS skipped] {_ae}', flush=True)

# 7c) Optional Transductive Test-Time Prototype Adaptation (disabled by default in 0.668 mode)
if os.environ.get('NTL_ENABLE_EXPERIMENTAL_GATES') == '1':
    P = _apply_transductive_adaptation(P, share=0.05)

# 7d) Orthogonal expert probability blend before full-text Qwen (only active when non-Branch-A ortho members exist)
_P_ortho = _ortho_probability()
if _P_ortho is not None:
    _w_ortho = 0.04 if HAS_V5_ADAPTERS else 0.06
    P = (1.0 - _w_ortho) * P + _w_ortho * _P_ortho
    P /= P.sum(1, keepdims=True)
    print(f'  + [C] ortho_experts      weight {_w_ortho:.3f} on {len(P)} rows  ({time.time() - T0:.0f}s)', flush=True)

# Save updated calibrated submission after ATLAS (before optional Full-Text Qwen3.8-27B runs)
_logits_pre_qwen = _v31_soft_sinkhorn_and_typography(P, sinkhorn_strength=0.30, sinkhorn_target_mix=_DEFAULT_TM, typo_scale=_DEFAULT_TYPO, verbose=False)
_atomic_save_submission(_logits_pre_qwen.argmax(1), tag='stagec_7d_pre_qwen27')

def _resolve_all64_qwen27b_nf4_soup():
    """Auto-discover standard 4-bit NF4 Qwen3.8-27B shards (`tbn12321/ntl-pub27` or `nischaydnk/ntl-27b-nf4-shard1..4`)
    plus all-64-layer SEQ_CLS LoRA adapters (`tarunnn123/ntl-run6a-closest-fold0` 0.711 OOF, `ntl-run6a-final` 0.671 OOF,
    or Phase-2 `ntl-phase2-27b*` adapters)."""
    if SMOKE or os.environ.get('NTL_DISABLE_ALL64_27B') == '1':
        return None
    wheels = sorted(set(input_glob('**/qwen38-offline-linux/*.whl')))
    if len(wheels) < 4:
        return None
    expected_shards = {
        'model-00001-of-00004.safetensors': 3967729345,
        'model-00002-of-00004.safetensors': 3973498935,
        'model-00003-of-00004.safetensors': 3992447327,
        'model-00004-of-00004.safetensors': 3177373561,
    }
    shard_paths = {}
    for p in ALL_INPUT_FILES:
        bn = os.path.basename(p)
        if bn in expected_shards:
            try:
                if os.path.getsize(p) == expected_shards[bn]:
                    shard_paths.setdefault(bn, p)
            except OSError:
                pass
    if len(shard_paths) != 4:
        return None

    cfg_path, tok_dir = None, None
    for cand_name in ('base_config.json', 'config.json'):
        for p in input_glob(f'**/{cand_name}'):
            try:
                if os.path.getsize(p) > 200000:
                    continue
                txt = pathlib.Path(p).read_text(encoding='utf-8', errors='ignore')
                if 'Qwen3_5ForSequenceClassification' in txt and '"nf4"' in txt:
                    d = pathlib.Path(p).parent
                    if (d / 'tokenizer.json').is_file():
                        cfg_path, tok_dir = p, str(d)
                        break
            except Exception:
                pass
        if cfg_path is not None:
            break
    if cfg_path is None or tok_dir is None:
        return None

    adapters = []
    for ac_p in input_glob('**/adapter_config.json'):
        try:
            ac = json.loads(pathlib.Path(ac_p).read_text(encoding='utf-8'))
            if ac.get('task_type') != 'SEQ_CLS' or 'Qwen3.8-27B' not in str(ac.get('base_model_name_or_path', '')):
                continue
            st_p = pathlib.Path(ac_p).with_name('adapter_model.safetensors')
            if not st_p.is_file() or st_p.stat().st_size < 350_000_000:
                continue
            low = ac_p.lower()
            if 'phase2' in low:
                tag, w = 'phase2_27b', 1.0
            elif 'closest' in low:
                tag, w = 'run6a_closest', 0.65
            elif 'run6a' in low:
                tag, w = 'run6a_final', 0.35
            else:
                tag, w = pathlib.Path(ac_p).parent.name, 0.50
            adapters.append({'tag': tag, 'dir': str(pathlib.Path(ac_p).parent), 'weight': w})
        except Exception:
            continue
    if not adapters:
        return None
    # If Phase-2 custom 27B adapters are attached, prefer them (or blend cleanly)
    p2_only = [a for a in adapters if a['tag'] == 'phase2_27b']
    chosen = p2_only if p2_only else adapters
    tot_w = sum(a['weight'] for a in chosen)
    for a in chosen:
        a['weight'] = float(a['weight'] / tot_w)
    return dict(
        wheels=wheels,
        shards=[shard_paths[k] for k in sorted(expected_shards)],
        cfg_path=cfg_path,
        tok_dir=tok_dir,
        adapters=chosen,
    )


def _blend_all64_qwen27b_nf4_soup(P, texts, share=0.120):
    """Run all-64-layer 4-bit NF4 `Qwen3.8-27B` SEQ_CLS LoRA-Soup (`Run 6A closest` 0.711 OOF + `Run 6A final` 0.671 OOF)
    in an isolated Dual-T4 subprocess (~3.5m parallel preread + ~48m single-pass rank-32 LoRA-Soup forward hooks)."""
    if SMOKE or torch is None or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return P, False
    spec = _resolve_all64_qwen27b_nf4_soup()
    if spec is None:
        return P, False
    deadline_ts = min(time.time() + 4800.0, T0 + 5.30 * 3600.0)
    if deadline_ts - time.time() < 900.0:
        print('[Stage 7e] Skipping All-64L Qwen3.8-27B NF4 (<15m before 5.30h Stage-1 budget).', flush=True)
        return P, False
    free_vram('pre_all64_qwen27b_nf4', clear_staged=True)
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    work = work_base / 'ntl-all64-q27-nf4'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    py_target = work / 'qwen-py'
    try:
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check',
             '--quiet', '--target', str(py_target), *spec['wheels']],
            check=True, capture_output=True, text=True,
        )
        worker_py = work / 'run6a_soup_worker.py'
        worker_py.write_text('''import argparse, gc, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

def triangular_chunk_gated_delta_rule(
    query, key, value, g, beta, chunk_size=64, initial_state=None,
    output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size)); key = F.pad(key, (0, 0, 0, pad_size)); value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size)); g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1.0 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1); k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size).cumsum(dim=-1)
    mask0 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask0, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        eye = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        attn = torch.linalg.solve_triangular(eye - attn.float(), eye.expand_as(attn), upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device) if initial_state is None else initial_state.to(value)
    out = torch.zeros_like(value)
    for i in range(total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        a_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + a_i @ v_new
        state = state * g[:, :, i, -1, None, None].exp() + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length].transpose(1, 2).contiguous().to(initial_dtype)
    return out, (state if output_final_state else None)

def preread(paths):
    def _rd(job):
        p, off, n = job
        done = 0
        with open(p, "rb", buffering=0) as f:
            f.seek(off)
            while done < n:
                b = f.read(min(16 << 20, n - done))
                if not b: break
                done += len(b)
        return done
    try:
        t0 = time.time()
        jobs = [(Path(p), off, min(256 << 20, Path(p).stat().st_size - off))
                for p in paths for off in range(0, Path(p).stat().st_size, 256 << 20)]
        with ThreadPoolExecutor(8) as ex:
            tot = sum(ex.map(_rd, jobs))
        print(f"preread {tot/1e9:.1f} GB in {time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(f"preread notice: {e}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    args = ap.parse_args()
    sp = json.loads(Path(args.spec).read_text())
    preread(sp["shards"])
    base_dir = Path(args.out).parent / "nf4_base"
    base_dir.mkdir(parents=True, exist_ok=True)
    wmap = {}
    for p_str in sp["shards"]:
        p = Path(p_str)
        with p.open("rb") as f:
            hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for k in set(hdr) - {"__metadata__"}:
            wmap[k] = p.name
        if not (base_dir / p.name).exists():
            (base_dir / p.name).symlink_to(p)
    (base_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    (base_dir / "config.json").write_bytes(Path(sp["cfg_path"]).read_bytes())

    cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    parent_cls = AutoModelForSequenceClassification._model_mapping[type(cfg)]
    class TextOnly(parent_cls):
        def __init__(self, c):
            super().__init__(c)
            if hasattr(self.model, "visual"):
                del self.model.visual
    dmap = {"model.language_model.embed_tokens": 0, "model.language_model.rotary_emb": 0, "model.language_model.norm": 1, "score": 1}
    dmap.update({f"model.language_model.layers.{i}": int(i >= 30) for i in range(64)})
    qwen.FusedRMSNormGated = None
    model, info = TextOnly.from_pretrained(base_dir, config=cfg, local_files_only=True, device_map=dmap,
                                           dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True)
    assert model.is_loaded_in_4bit
    model.eval().requires_grad_(False)
    for lyr in model.model.language_model.layers:
        if hasattr(lyr, "linear_attn"):
            lyr.linear_attn.causal_conv1d_fn = None
            lyr.linear_attn.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule

    # Attach single-pass exact block-diagonal LoRA-Soup across all discovered SEQ_CLS adapters
    canon_labels = None
    mod_a, mod_b = {}, {}
    head_soup = None
    for ad in sp["adapters"]:
        ad_dir = Path(ad["dir"])
        w_ad = float(ad["weight"])
        acfg = json.loads((ad_dir / "adapter_config.json").read_text())
        lbls = list(acfg["labels"])
        if canon_labels is None:
            canon_labels = lbls
        perm = [lbls.index(c) for c in canon_labels]
        r = int(acfg["r"])
        sc_lora = float(acfg["lora_alpha"]) / float(r)
        st = load_file(str(ad_dir / "adapter_model.safetensors"))
        for k in sorted(x for x in st if x.endswith(".lora_A.weight")):
            mname = k.removesuffix(".lora_A.weight").replace("base_model.model.model.", "model.", 1)
            mod = model.get_submodule(mname)
            dev = mod.weight.device
            mod_a.setdefault(mname, []).append(st[k].to(dev, torch.float32))
            mod_b.setdefault(mname, []).append((w_ad * sc_lora) * st[k.replace(".lora_A.", ".lora_B.")].to(dev, torch.float32))
        h_w = st["base_model.model.score.weight"][perm].to(model.score.weight.device, torch.float32)
        head_soup = (w_ad * h_w) if head_soup is None else (head_soup + w_ad * h_w)
        del st
    for mname in mod_a:
        mod = model.get_submodule(mname)
        a_cat = torch.cat(mod_a[mname], dim=0).contiguous()
        b_cat = torch.cat(mod_b[mname], dim=1).contiguous()
        mod.register_forward_hook(lambda m, inp, out, a=a_cat, b=b_cat: (out.float() + F.linear(F.linear(inp[0].float(), a), b)).to(out.dtype))
    del mod_a, mod_b
    gc.collect(); torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(sp["tok_dir"], local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qdf = pd.read_csv(args.query, dtype={"id": str})
    raw_texts = qdf["text"].fillna("").astype(str).tolist()
    tok_ids = [x or [tok.eos_token_id] for x in tok(raw_texts, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]]
    order = np.argsort([-len(x) for x in tok_ids], kind="stable")
    logits = np.zeros((len(tok_ids), len(canon_labels)), dtype=np.float32)
    scored = np.zeros(len(tok_ids), dtype=bool)
    bs, i, t_run, last_log = 4, 0, time.time(), time.time()
    while i < len(order):
        if time.time() > args.deadline:
            print(f"deadline reached at {i}/{len(order)}", flush=True)
            break
        idx = order[i:i + bs]
        try:
            with torch.inference_mode():
                batch = tok.pad({"input_ids": [tok_ids[j] for j in idx]}, padding=True, return_tensors="pt")
                inp, msk = batch.input_ids.to("cuda:0"), batch.attention_mask.to("cuda:0")
                hid = model.model.language_model(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
                last = hid[torch.arange(len(hid), device=hid.device), (msk.sum(1) - 1).to(hid.device)]
                logits[idx] = F.linear(last.to(head_soup.device, torch.float32), head_soup).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"OOM -> bs={bs}", flush=True)
            continue
        scored[idx] = True
        i += len(idx)
        if time.time() - last_log > 120 or i == len(order):
            rate = (time.time() - t_run) / max(i, 1)
            print(f"scored {i}/{len(order)} ({rate:.2f}s/row)", flush=True)
            last_log = time.time()
    bad = scored & ~np.isfinite(logits).all(1)
    scored &= ~bad
    logits[bad] = 0.0
    np.savez_compressed(args.out, ids=qdf["id"].to_numpy(dtype=str), labels=np.asarray(canon_labels, dtype=str), logits=logits, scored=scored)
    print(f"done: {int(scored.sum())}/{len(order)} finite rows", flush=True)

if __name__ == "__main__":
    main()
''', encoding='utf-8')
        spec_json = work / 'spec.json'
        query_csv = work / 'query.csv'
        out_npz = work / 'out.npz'
        spec_json.write_text(json.dumps(spec), encoding='utf-8')
        pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(query_csv, index=False)
        child_env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0,1')
        existing_pp = child_env.get('PYTHONPATH', '')
        child_env['PYTHONPATH'] = f"{py_target}" + (f":{existing_pp}" if existing_pp else '')
        ad_desc = '+'.join(f"{a['tag']}:{a['weight']:.2f}" for a in spec['adapters'])
        print(f'[Stage 7e] Spawning All-64L Qwen3.8-27B NF4 LoRA-Soup ({ad_desc}) on {len(texts)} rows...', flush=True)
        proc = subprocess.Popen(
            [sys.executable, '-u', str(worker_py), '--spec', str(spec_json), '--query', str(query_csv),
             '--out', str(out_npz), '--deadline', repr(deadline_ts)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace', env=child_env,
        )
        for line in proc.stdout:
            print('  [run6a_27b] ' + line, end='', flush=True)
        rc = proc.wait(timeout=5100)
        if rc != 0 or not out_npz.is_file():
            raise RuntimeError(f'run6a_soup_worker exited rc={rc}')
        with np.load(out_npz, allow_pickle=False) as z:
            assert z['ids'].astype(str).tolist() == test['id'].astype(str).tolist()
            s_lbls = z['labels'].astype(str).tolist()
            perm = [s_lbls.index(c) for c in LABELS]
            lg = z['logits'][:, perm].astype(np.float64)
            sc_mask = z['scored'].astype(bool)
        if not sc_mask.any():
            return P, False
        eff_share = float(os.environ.get('NTL_RUN6A_SHARE', str(share)))
        probs_27 = softmax_rows(lg)
        out = P.copy()
        out[sc_mask] = (1.0 - eff_share) * P[sc_mask] + eff_share * probs_27[sc_mask]
        out /= out.sum(1, keepdims=True)
        print(f'  + [C] all64_qwen27b_nf4  weight {eff_share:.3f} on {int(sc_mask.sum())}/{len(P)} rows ({ad_desc})  ({time.time() - T0:.0f}s)', flush=True)
        return out, True
    except Exception as exc:
        print(f'[Stage 7e] All-64L Qwen3.8-27B NF4 skipped cleanly (falling back to GSQ3): {exc}', flush=True)
        return P, False
    finally:
        shutil.rmtree(work, ignore_errors=True)
        free_vram('post_all64_qwen27b_nf4', clear_staged=False)


def _blend_phase2_custom_readers(P, texts):
    """Plug-and-play isolated worker hook for Phase-2 5-fold readers (`manifest_phase2_reader.json`)
    trained via `train_phase2_matched_readers.py` on the Dec 5-6 Claude 24k / Gemini / OpenPool v19 datasets."""
    if SMOKE or torch is None or not torch.cuda.is_available():
        return P
    manifests = input_glob('**/manifest_phase2_reader.json')
    if not manifests:
        return P
    if (time.time() - T0) > 5.65 * 3600.0:
        print('[Stage 7e2] Skipping Phase-2 custom reader (>5.65h elapsed).', flush=True)
        return P
    m_path = pathlib.Path(manifests[0])
    m_dir = m_path.parent
    worker_src = m_dir / 'infer_phase2_worker.py'
    if not worker_src.is_file():
        return P
    free_vram('pre_phase2_custom_reader', clear_staged=False)
    work_base = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
    work = work_base / 'ntl-phase2-infer'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        meta = json.loads(m_path.read_text(encoding='utf-8'))
        share = float(os.environ.get('NTL_PHASE2_SHARE', str(meta.get('recommended_share', 0.12))))
        q_csv = work / 'query.csv'
        o_npz = work / 'out.npz'
        pd.DataFrame({'id': test['id'].astype(str), 'text': list(texts)}).to_csv(q_csv, index=False)
        deadline_ts = min(time.time() + 2700.0, T0 + 6.00 * 3600.0)
        proc = subprocess.Popen(
            [sys.executable, '-u', str(worker_src), '--manifest', str(m_path),
             '--query', str(q_csv), '--out', str(o_npz), '--deadline', repr(deadline_ts)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace',
            env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
        )
        for ln in proc.stdout:
            print('  [phase2_reader] ' + ln, end='', flush=True)
        rc = proc.wait(timeout=2900)
        if rc != 0 or not o_npz.is_file():
            raise RuntimeError(f'infer_phase2_worker exited rc={rc}')
        with np.load(o_npz, allow_pickle=False) as z:
            assert z['ids'].astype(str).tolist() == test['id'].astype(str).tolist()
            s_lbls = z['labels'].astype(str).tolist()
            perm = [s_lbls.index(c) for c in LABELS]
            pr = softmax_rows(z['logits'][:, perm].astype(np.float64))
            sc_m = z['scored'].astype(bool) if 'scored' in z.files else np.ones(len(P), dtype=bool)
        out = P.copy()
        out[sc_m] = (1.0 - share) * P[sc_m] + share * pr[sc_m]
        out /= out.sum(1, keepdims=True)
        print(f'  + [C] phase2_reader      weight {share:.3f} on {int(sc_m.sum())}/{len(P)} rows  ({time.time() - T0:.0f}s)', flush=True)
        return out
    except Exception as exc:
        print(f'[Stage 7e2] Phase-2 custom reader skipped cleanly: {exc}', flush=True)
        return P
    finally:
        shutil.rmtree(work, ignore_errors=True)
        free_vram('post_phase2_custom_reader', clear_staged=False)


# 7e) Full-Text 64-Layer Qwen3.8-27B: prefers Dec 6 All-64L NF4 LoRA-Soup (`0.711` OOF, `share=0.120`),
#     falling back automatically to `0.730` v22 `GSQ3` (`share=0.0325`), plus optional Phase-2 custom 5-fold reader hook!
_qwen_groups = G_A if 'G_A' in globals() and len(G_A) == len(TE) else np.ones(len(TE), dtype=int)
if not SMOKE and (time.time() - T0) < (TIME_BUDGET_S - 900):
    P, _ran_all64_27b = _blend_all64_qwen27b_nf4_soup(P, TE, share=0.120)
    if not _ran_all64_27b:
        _w_qwen27 = (0.0325 if HAS_NATIVE_QWEN8 else 0.070) if HAS_V5_ADAPTERS else 0.100
        P = _blend_v9_fulltext_qwen38(P, TE, _qwen_groups, share=_w_qwen27)
    P = _blend_phase2_custom_readers(P, TE)

# Save pre-NativeQwen fallback submission before 5-Fold Qwen3-Embedding-8B runs
if not SMOKE:
    try:
        _fallback_logP = _v31_soft_sinkhorn_and_typography(P, sinkhorn_strength=0.30, sinkhorn_target_mix=_DEFAULT_TM, typo_scale=_DEFAULT_TYPO, verbose=False)
        if not HAS_NATIVE_QWEN8:
            _fallback_logP = _apply_v40a_sibling_style_residual(_fallback_logP, max_alpha=0.10, verbose=False)
            _fallback_logP = _run_and_apply_v34_pairwise_verifier(_fallback_logP, strength=0.10, margin_thr=0.35, verbose=False)
        _atomic_save_submission(_fallback_logP.argmax(1), tag='stagec_7e_pre_nativeq8')
    except Exception:
        pass

# 7f) 5-Fold 36-Layer Qwen3-Embedding-8B Multi-Depth Covering-Window Expert (`share=0.40, target_mix=0.35, typo_scale=0.0` — exact `0.684` SOTA recipe!)
_native_logP = _run_and_blend_native_qwen3_embedding_8b(
    P, TE, _qwen_groups, share=0.40, sinkhorn_target_mix=0.35, typo_scale=0.0
) if not SMOKE else None
if _native_logP is not None:
    logP = _native_logP
else:
    logP = _v31_soft_sinkhorn_and_typography(P, sinkhorn_strength=0.30, sinkhorn_target_mix=_DEFAULT_TM, typo_scale=_DEFAULT_TYPO, verbose=True)
    # 7g/7h) Apply V40A & V34.1 only in fallback mode when 5-fold Qwen3-Embedding-8B did not run
    logP = _apply_v40a_sibling_style_residual(logP, max_alpha=0.10, verbose=True)
    logP = _run_and_apply_v34_pairwise_verifier(logP, strength=0.10, margin_thr=0.35, verbose=True)

if not SMOKE:
    # Save `submission_0651_post.parquet` diagnostic (5 zero-violation typography guards + dense-cluster Hungarian on 12..18)
    try:
        from scipy.optimize import linear_sum_assignment as _lsa
        _tot_post = logP.copy()
        _GUARDS_5 = [
            (' \u2014 ', {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}),
            ('\u2019', {l for l in LABELS if not l.startswith(('claude', 'glm'))}),
            ('"', {'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'kimi-k3'}),
            ('\u201c', {'gemini-3.8-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max'}),
            ('\u2013', {'claude-opus-5', 'gemini-3.1-pro-preview', 'glm-5.3-flash', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'kimi-k3'}),
        ]
        for _mark, _allowed in _GUARDS_5:
            _forb = np.array([l not in _allowed for l in LABELS])
            for _i, _t in enumerate(TE):
                if _mark in _t and LABELS[int(_tot_post[_i].argmax())] not in _allowed:
                    _tot_post[_i, _forb] = -1e9
        _sz_a = np.bincount(G_A)[G_A]
        for _g in np.unique(G_A[(_sz_a >= 12) & (_sz_a <= 18)]):
            _ii = np.where(G_A == _g)[0]
            _r, _c = _lsa(-_tot_post[_ii])
            _tot_post[_ii[_r]] = -1e9
            _tot_post[_ii[_r], _c] = 0.0
        pd.DataFrame({'id': test['id'], 'model': [LABELS[int(i)] for i in _tot_post.argmax(1)]}).to_parquet('submission_0651_post.parquet', index=False)
    except Exception as _post_err:
        print(f'  [submission_0651_post skipped] {_post_err}', flush=True)

pred = logP.argmax(1)

# 7g) Optional Within-Family Specialist Gates (disabled by default when GATES_ON=False)
if GATES_ON:
    for fam in ('claude', 'gpt', 'gemini', 'glm'):
        if fam not in GATES:
            continue
        idx = FAMILY_IDX[fam]
        score = logP[:, idx] + (GATE_LAM['claude_style'] if fam == 'claude' else GATE_LAM['family']) * GATES[fam]
        if fam == 'claude' and 'claude_lora' in GATES:
            score = score + GATE_LAM['claude_lora'] * GATES['claude_lora']
        inside = np.isin(pred, idx)
        new = idx[score.argmax(1)]
        print(f'{fam} gate changed', int((new[inside] != pred[inside]).sum()), 'of', int(inside.sum()), f'{fam} predictions', flush=True)
        pred[inside] = new[inside]

if SMOKE:
    from sklearn.metrics import balanced_accuracy_score
    print(f'smoke pseudo-test balanced accuracy {balanced_accuracy_score(SMOKE_Y, pred):.3f} ({len(TE)} rows from 12 held-out prompts)')

_atomic_save_submission(pred, tag='stagec_7f_pre_dual_glm')


# 7i) `0.730` `PB-115` 160-Token User-Prefix Shrinkable Dual-GLM (`GLM-5.3` 19-seg + `GLM-5.3-Flash` 6-seg)
#     Bundles S14 `segio.py`, `features.py`, `run_pipeline.py` (`--shrink-min`), `v1_token_features.py` (61 paired
#     token features), `v1_stage.py` (`PB-115` LR+LGB + `0.50->0.60` ramp + `54-feat conditional_glm_vote`),
#     and `160-token` `{n_words}` user-prefix `ll_model.json` (`C=0.05`, `W=1.5`).
_V1_SEGRUN_PAYLOAD = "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"
_V1_SEGRUN_SHA256 = "4dfd875d7fa40bd2b385b1192edd87e67481cfd90e0c4ab4ec19ecc019c865d5"


def _select_largest_free_work_base():
    """Choose whichever scratch mount (`/kaggle/temp` vs `/tmp`) has more free disk space so S14 `run_pipeline.py`
    keeps all ~1,600 selected passages in 1 chunk (`can_shrink=True`)."""
    cands = []
    if pathlib.Path('/kaggle').is_dir():
        try:
            kt = pathlib.Path('/kaggle/temp')
            kt.mkdir(parents=True, exist_ok=True)
            cands.append((shutil.disk_usage(str(kt)).free, kt))
        except Exception:
            pass
    tp = pathlib.Path('/tmp')
    cands.append((shutil.disk_usage(str(tp)).free, tp))
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def _run_dual_glm_segrun_stage(base_logp):
    """Run `0.730` `PB-115` 160-token User-Prefix Shrinkable Dual-GLM (`GLM-5.3` + `GLM-5.3-Flash`)
    with `55% LR + 45% 3-seed LightGBM` on 115 paired token features, `0.50 -> 0.60` queue ramp at `40%`
    coverage, and `lightningv08` v22 `54-feature conditional_glm_vote`.
    Returns `(post_glm_logp, post_glm_pred_idx, dual_glm_applied, sel_mask)` while preserving pre-GLM on error."""
    base_lp = np.asarray(base_logp, dtype=np.float64)
    empty_sel = np.zeros(len(base_lp), dtype=bool)
    if SMOKE or not HAS_DUAL_GLM_SEGRUN or DUAL_GLM_ASSETS is None:
        return base_lp.copy(), base_lp.argmax(1), False, empty_sel
    import base64, io, tarfile
    free_vram('pre_dual_glm_segrun', clear_staged=True)
    work_base = _select_largest_free_work_base()
    v1_dir = work_base / 'v1_segrun_code'
    v1_bin = work_base / 'v1_segrun_bin'
    v1_work = work_base / 'v1_segrun_work'
    v1_out = pathlib.Path('/kaggle/working/v1_dual_glm') if pathlib.Path('/kaggle/working').is_dir() else (work_base / 'v1_segrun_out')
    shutil.rmtree(v1_dir, ignore_errors=True)
    shutil.rmtree(v1_work, ignore_errors=True)
    for d in (v1_dir, v1_bin, v1_work, v1_out):
        d.mkdir(parents=True, exist_ok=True)
    try:
        raw_tar = base64.b64decode(_V1_SEGRUN_PAYLOAD)
        assert hashlib.sha256(raw_tar).hexdigest() == _V1_SEGRUN_SHA256
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode='r:gz') as _tf:
            try:
                _tf.extractall(v1_dir, filter='data')
            except TypeError:
                _tf.extractall(v1_dir)
        bin_dst = v1_bin / 'ntl-segrun'
        shutil.copyfile(DUAL_GLM_ASSETS['bin_src'], bin_dst)
        bin_dst.chmod(0o755)
        v1_env = dict(os.environ)
        v1_env['LD_LIBRARY_PATH'] = DUAL_GLM_ASSETS['lib_dir'] + (':' + v1_env['LD_LIBRARY_PATH'] if v1_env.get('LD_LIBRARY_PATH') else '')

        # Symlink all 6 Flash + 19 GLM-5.3 GGUFs into clean glob directories expected by S14 `run_pipeline.py`
        segs_flash_dir = v1_work / 'segs_flash'
        segs_glm53_dir = v1_work / 'segs_glm53'
        segs_flash_dir.mkdir(parents=True, exist_ok=True)
        segs_glm53_dir.mkdir(parents=True, exist_ok=True)
        for sp in DUAL_GLM_ASSETS['flash_segs']:
            dst_link = segs_flash_dir / os.path.basename(sp)
            if not dst_link.exists():
                dst_link.symlink_to(sp)
        for sp in DUAL_GLM_ASSETS['glm53_segs']:
            dst_link = segs_glm53_dir / os.path.basename(sp)
            if not dst_link.exists():
                dst_link.symlink_to(sp)

        # Verify 160-token User-Prefix `ll_model.json` (`W=1.5`)
        ll_meta = json.loads((v1_dir / 'll_model.json').read_text())
        assert ll_meta.get('max_text_tokens') == 160 and ll_meta.get('W') == 1.5 and '{user}' in ll_meta.get('prefix', ''), ll_meta.get('max_text_tokens')

        pb115_dir = DUAL_GLM_ASSETS.get('pb115_dir')
        train_csv_hits = input_glob('**/name-that-llm/train.csv') or input_glob('**/train.csv')
        train_csv_path = train_csv_hits[0] if train_csv_hits else ''

        # Fast cold-FUSE-safe commit smoke check (3-row public `test.csv`):
        # Verifies 25 GGUF sizes, Flash seg0 tokenizer + CUDA-13 `--split-mid` (`timeout=600` for cold FUSE mmap), AND PB-115 LR+LGB+54vote!
        is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN', ''))
        if len(TE) < 18 and not is_rerun:
            if str(v1_dir) not in sys.path:
                sys.path.insert(0, str(v1_dir))
            import segio as _segio
            import v1_stage as _v1s
            _prefix = '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about 100 words, with no title or headings.<|assistant|><think></think>'
            _smk_txt = v1_work / 'smoke_texts.bin'
            _smk_tok = v1_work / 'smoke_flash_tokens.bin'
            _smk_st = v1_work / 'smoke_state0.bin'
            _segio.write_texts(str(_smk_txt), [str(x) for x in TE[:min(3, len(TE))]])
            subprocess.run(
                [str(bin_dst), 'tokenize', '--model', DUAL_GLM_ASSETS['flash_segs'][0], '--texts', str(_smk_txt),
                 '--out', str(_smk_tok), '--max-text-tokens', '160', '--prefix', _prefix],
                env=v1_env, check=True, timeout=600,
            )
            _r_run = subprocess.run(
                [str(bin_dst), 'run', '--model', DUAL_GLM_ASSETS['flash_segs'][0],
                 '--tokens', str(_smk_tok), '--out', str(_smk_st),
                 '--seq-batch', '8', '--state-dtype', 'f32', '--split-mid'],
                capture_output=True, text=True, env=v1_env, timeout=360,
            )
            assert _r_run.returncode == 0 and 'state max |x|' in (_r_run.stdout + _r_run.stderr), (
                f'run rc={_r_run.returncode}: {(_r_run.stdout + _r_run.stderr)[-800:]}'
            )
            if pb115_dir and train_csv_path:
                _rng = np.random.default_rng(7)
                _pf = pd.read_csv(os.path.join(pb115_dir, 'flash_features.csv'), dtype={'id': str}).head(4)
                _pg = pd.read_csv(os.path.join(pb115_dir, 'glm53_features.csv'), dtype={'id': str}).head(4)
                _sids = _pf['id'].tolist()
                _sc = np.column_stack([
                    -np.abs(_rng.normal(size=80)), np.abs(_rng.normal(size=80)) + 1.0,
                    np.abs(_rng.normal(size=80)) + 5.0, _rng.integers(0, 20, size=80).astype(np.float32),
                ]).astype(np.float32)
                _off = np.array([0, 20, 40, 60, 80], dtype=np.int64)
                np.savez(v1_work / 'flash_scores.npz', ids=np.asarray(_sids, dtype='U'), offsets=_off, scores=_sc)
                np.savez(v1_work / 'glm53_scores.npz', ids=np.asarray(_sids, dtype='U'), offsets=_off, scores=_sc * 0.95)
                _ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(
                    pb115_dir, train_csv_path,
                    {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')},
                    _sids, v1_work / 'flash_scores.npz', v1_work / 'glm53_scores.npz', ll_meta['classes'],
                )
                assert _ll_pb.shape == (4, 18) and np.isfinite(_ll_pb).all()
            print(
                f'  + [Stage 7i] Commit smoke passed: 25 size-verified live GGUFs + 160-tok User-Prefix CUDA-13 seg0 '
                f'({os.path.getsize(_smk_st) / 1e6:.2f} MB state) + PB-115={bool(pb115_dir)}',
                flush=True,
            )
            return base_lp.copy(), base_lp.argmax(1), False, empty_sel

        deadline_mono = T0_MONO + 8.80 * 3600.0
        rem_s = deadline_mono - time.monotonic()
        if rem_s < 2100.0:
            print(f'[Stage 7i] Skipping Dual-GLM segrun (only {rem_s:.0f}s left before 8.80h deadline).', flush=True)
            return base_lp.copy(), base_lp.argmax(1), False, empty_sel

        base_probs = softmax_rows(base_lp)
        final_logits_s10 = np.log(np.maximum(base_probs, 1e-15))

        logits_npz = v1_work / 'final_logits_s10.npz'
        post_npz = v1_out / 'post-glm.npz'
        test_csv_clean = v1_work / 'test_v1.csv'
        v1_sub_out = v1_work / 'submission_v1_glm.parquet'
        v1_report = v1_out / 'v1_report.json'
        pd.DataFrame({'id': test['id'].astype(str), 'text': TE}).to_csv(test_csv_clean, index=False)
        np.savez(
            logits_npz,
            ids=test['id'].astype(str).to_numpy(),
            labels=np.asarray(LABELS, dtype=str),
            logits=final_logits_s10,
        )
        cmd = [
            sys.executable, str(v1_dir / 'v1_stage.py'),
            '--test-csv', str(test_csv_clean),
            '--final-logits', str(logits_npz),
            '--post-logits', str(post_npz),
            '--hybrid-alpha', '0.50',
            '--max-cover', '0.40',
            '--out', str(v1_sub_out),
            '--report', str(v1_report),
            '--bin', str(v1_bin),
            '--pipeline', str(v1_dir / 'run_pipeline.py'),
            '--flash-segs', str(segs_flash_dir / '*.gguf'),
            '--glm53-segs', str(segs_glm53_dir / '*.gguf'),
            '--model', str(v1_dir / 'll_model.json'),
            '--work', str(v1_work / 'run'),
            '--outdir', str(v1_out),
            '--deadline-mono', repr(deadline_mono),
            '--seq-batch', '8',
            '--ubatch-div', '1',
            '--priority-order',
            '--shrink',
            '--fixed-s-flash', '638.4',
            '--row-s-flash', '0.01172',
            '--fixed-s-glm53', '1325.7',
            '--row-s-glm53', '0.019489',
        ]
        if pb115_dir and train_csv_path:
            cmd += ['--pb115-dir', str(pb115_dir), '--train-csv', str(train_csv_path)]
        # Outer safety timeout sits 7m AFTER internal `deadline_mono` (8.80h) so S14 `--shrink` always finishes cleanly!
        hard_timeout_s = max(1200.0, (T0_MONO + 8.92 * 3600.0) - time.monotonic())
        print(
            f'[Stage 7i] Launching 0.730 PB-115 Shrinkable Dual-GLM (`GLM-5.3-Flash` 6-seg + `GLM-5.3` 19-seg, '
            f'pb115={bool(pb115_dir)}, max_cover=0.40, ramp=0.50->0.60, rem={rem_s:.0f}s)...',
            flush=True,
        )
        proc = subprocess.run(cmd, env=v1_env, timeout=hard_timeout_s)
        rep = json.loads(v1_report.read_text()) if v1_report.is_file() else {}
        if proc.returncode == 0 and rep.get('status') == 'applied' and v1_sub_out.is_file() and post_npz.is_file():
            with np.load(post_npz, allow_pickle=False) as _pf:
                _p_labels = _pf['labels'].astype(str).tolist()
                _col_order = [_p_labels.index(c) for c in LABELS]
                post_lp = _pf['logits'].astype(np.float64)[:, _col_order]
                sel_mask = _pf['sel_mask'].astype(bool) if 'sel_mask' in _pf.files else ~np.isclose(post_lp, log_softmax_rows(final_logits_s10), atol=1e-5).all(axis=1)
            sub_v1 = pd.read_parquet(v1_sub_out)
            lbl_to_idx = {c: i for i, c in enumerate(LABELS)}
            pred_v1 = np.array([lbl_to_idx[m] for m in sub_v1['model'].astype(str)], dtype=int)
            _atomic_save_submission(pred_v1, tag='stagec_7i_dual_glm_pb115')
            print(
                f'  + [Stage 7i] PB-115 Dual-GLM applied on {rep.get("n_blended", 0)}/{len(TE)} passages '
                f'(mode={rep.get("member_mode")}, changed={rep.get("changed", 0.0):.2%}, '
                f'T={rep.get("temperature", 1.0):.3f}, total={rep.get("total_s", 0.0):.0f}s)',
                flush=True,
            )
            return post_lp, pred_v1, True, sel_mask
        print(f'[Stage 7i] Dual-GLM returned rc={proc.returncode} status={rep.get("status")}; keeping pre-GLM S10.', flush=True)
        return final_logits_s10, final_logits_s10.argmax(1), False, empty_sel
    except Exception as exc:
        print(f'[Stage 7i] Dual-GLM skipped cleanly (pre-GLM submission preserved): {exc}', flush=True)
        return base_lp.copy(), base_lp.argmax(1), False, empty_sel
    finally:
        shutil.rmtree(v1_work, ignore_errors=True)
        free_vram('post_dual_glm_segrun', clear_staged=False)


_PNGY_MARKERS = (",", ".", ";", ":", "!", "?", "\u2014", "\u2013", "\u2019", "\u201c", "\u201d",
                 "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
_PNGY_FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
                   "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
_PNGY_WORDS = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")


def _pngy_features(texts):
    """51-dim structural, punctuation, and function-word stylistic vector (`pngy_residual.py`)."""
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in _PNGY_MARKERS], dtype=np.float64)
        tokens = _PNGY_WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(value)), chars / n,
            len(set(lower)) / n, lengths.mean(), lengths.std(),
            sum(c.isupper() for c in value) / chars, sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars, sum(c.isspace() for c in value) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in _PNGY_FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def _pngy_refine(log_probability, evidence, families, strength=0.10):
    """Margin-gated family mass-preserving stylistic refinement (`pngy_residual.py`)."""
    from scipy.special import logsumexp as _lse, softmax as _smax
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = _smax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = _lse(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


def _apply_apex_0730_postprocessing(base_logp, post_glm_logp, post_glm_pred_idx, dual_glm_applied, sel_mask=None, texts_eval=None):
    """2,699-Row Honest OOF Winner (`0.7250` OOF / `0.730+` LB — `lightningv08` v22 + `dennis6886` ±2.5 Sibling Odds):
    1. Fits `pngy_residual` (`strength=0.10`) on pre-GLM `base_lp`.
    2. Protects all GLM winners AND all `PB-115` transitions away from GLM (`All-GLM-Out` `fable_return`).
    3. Applies clipped `Sibling Odds` (`0.55 * clip(within - mean, -2.5, 2.5)`, `gap < 0.8`) inside `claude-`, `gpt-`, `gemini-`.
    4. Aligns posterior probabilities on `sel_mask` with `softmax(post_glm_logp[sel_mask])`.
    5. Applies joint 3-rule typographic invariant masks (`' — '`, curly quotes `’‘“”`, bare `'—'`) simultaneously."""
    if SMOKE:
        return np.asarray(post_glm_pred_idx, dtype=int)
    try:
        from scipy.special import log_softmax as _lsmax, softmax as _smax
        from sklearn.linear_model import LogisticRegression as _ApexLR
        from sklearn.pipeline import make_pipeline as _make_pipe
        from sklearn.preprocessing import StandardScaler as _ApexScaler

        labels = list(LABELS)
        lookup = {x: i for i, x in enumerate(labels)}
        eval_texts = [str(x) if isinstance(x, str) else '' for x in (TE if texts_eval is None else texts_eval)]
        base_probs = softmax_rows(np.asarray(base_logp, dtype=np.float64))
        base_lp = _lsmax(np.log(np.maximum(base_probs, 1e-15)), axis=1)
        post_lp = np.asarray(post_glm_logp, dtype=np.float64) if dual_glm_applied else base_lp
        current_preds = np.asarray([labels[int(i)] for i in post_glm_pred_idx], dtype=object).copy()
        orig_preds = current_preds.copy()

        tr_texts = train['text'].fillna('').astype(str)
        tr_target = np.asarray(train['model'])
        x_tr = _pngy_features(tr_texts)
        families = [
            np.array([i for i, label in enumerate(labels) if label.startswith(f + '-')])
            for f in ('claude', 'gpt', 'gemini', 'glm')
        ]
        models = []
        for columns in families:
            if len(columns) < 2:
                continue
            selected = np.isin(tr_target, np.asarray(labels)[columns])
            est = _make_pipe(_ApexScaler(), _ApexLR(C=0.03, max_iter=500, class_weight='balanced', random_state=166))
            est.fit(x_tr[selected], tr_target[selected])
            models.append((columns, est))

        x_te = _pngy_features(eval_texts)
        evidence = np.ones_like(base_lp)
        for columns, est in models:
            prediction = est.predict_proba(x_te)
            for j, label in enumerate(est.classes_):
                evidence[:, lookup[label]] = prediction[:, j]

        refined_lp = _pngy_refine(base_lp, evidence, families, strength=0.10)
        refined_preds = np.asarray(labels)[refined_lp.argmax(1)].astype(object).copy()

        glm_cols = [lookup['glm-5.3'], lookup['glm-5.3-flash']]
        protect_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])
        sib_changed = 0
        if dual_glm_applied:
            # All-GLM-Out protection: preserve PB-115 transitions out of GLM (e.g. GLM -> claude-fable-5)
            fable_out = np.isin(base_lp.argmax(1), glm_cols) & (~np.isin(post_lp.argmax(1), glm_cols))
            protect_mask |= fable_out
            # Clipped Sibling Odds (±2.5, gap < 0.8) across Claude, GPT, and Gemini families
            before_sib = refined_preds.copy()
            try:
                delta = post_lp - base_lp
                adjusted = refined_lp.copy()
                for prefix in ('claude-', 'gpt-', 'gemini-'):
                    grp = np.flatnonzero([l.startswith(prefix) for l in labels])
                    within = delta[:, grp]
                    adjusted[:, grp] += 0.55 * np.clip(within - within.mean(axis=1, keepdims=True), -2.5, 2.5)
                win = refined_lp.argmax(1)
                oth = adjusted.argmax(1)
                fam_arr = np.asarray([l.split('-')[0] for l in labels])
                top2 = np.sort(refined_lp, axis=1)
                keep_sib = (fam_arr[win] == fam_arr[oth]) & ((top2[:, -1] - top2[:, -2]) < 0.8)
                refined_preds[keep_sib] = np.asarray(labels)[oth[keep_sib]]
                sib_changed = int((refined_preds != before_sib).sum())
            except Exception as _sib_err:
                refined_preds = before_sib
                print(f'  [Stage 7j sibling odds skipped] {_sib_err}', flush=True)
            current_preds[~protect_mask] = refined_preds[~protect_mask]
        else:
            current_preds = refined_preds.copy()

        P_final = _smax(refined_lp, axis=1)
        if dual_glm_applied:
            P_post = _smax(post_lp, axis=1)
            eff_sel = (
                np.asarray(sel_mask, dtype=bool)
                if sel_mask is not None and len(sel_mask) == len(P_final)
                else ~np.isclose(post_lp, base_lp, atol=1e-5).all(axis=1)
            )
            if eff_sel.any():
                P_final[eff_sel] = P_post[eff_sel]

        spaced_allowed = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
        spaced_forb = np.array([l not in spaced_allowed for l in labels])
        no_curly = np.array([l.startswith(('claude-', 'glm-')) for l in labels])
        no_gemini = np.array([l.startswith('gemini-') for l in labels])
        typo_fixed = 0
        for i, text in enumerate(eval_texts):
            has_spaced = ' \u2014 ' in text
            has_curly = any(c in text for c in ('\u2019', '\u2018', '\u201c', '\u201d'))
            has_em = '\u2014' in text
            cur_m = str(current_preds[i])
            violates = (
                (has_spaced and cur_m not in spaced_allowed)
                or (has_curly and cur_m.startswith(('claude-', 'glm-')))
                or (has_em and cur_m.startswith('gemini-'))
            )
            if not violates:
                continue
            masked = P_final[i].copy()
            if has_spaced:
                masked[spaced_forb] = 0.0
            if has_curly:
                masked[no_curly] = 0.0
            if has_em:
                masked[no_gemini] = 0.0
            if masked.sum() > 0:
                P_final[i] = masked / masked.sum()
                current_preds[i] = labels[int(P_final[i].argmax())]
                typo_fixed += 1

        final_idx = np.array([lookup[str(m)] for m in current_preds], dtype=int)
        if texts_eval is None:
            print(
                f'  + [Stage 7j] 0.730 Apex V2 post-processing complete: dual_glm={dual_glm_applied}, '
                f'protected={int(protect_mask.sum())}, sib_odds_changed={sib_changed}, '
                f'typo_fixed={typo_fixed}, total_changed={int((current_preds != orig_preds).sum())}',
                flush=True,
            )
        return final_idx
    except Exception as exc:
        print(f'[Stage 7j] 0.730 Apex V2 post-processing skipped cleanly: {exc}', flush=True)
        return np.asarray(post_glm_pred_idx, dtype=int)


if not SMOKE:
    _post_glm_logP, _post_glm_pred, _dual_glm_ok, _v1_sel_mask = _run_dual_glm_segrun_stage(logP)
    # On 3-row commit preview, smoke-verify `_apply_apex_0730_postprocessing` on synthetic post-GLM arrays!
    if len(TE) < 18 and not bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN', '')):
        _ = _apply_apex_0730_postprocessing(logP, logP, pred, True, sel_mask=np.ones(len(TE), dtype=bool), texts_eval=TE)
        print('  + [Stage 7j] Commit smoke verified 0.730 Apex V2 post-processing (All-GLM-Out + Sibling Odds + Joint Typo)', flush=True)
    pred = _apply_apex_0730_postprocessing(logP, _post_glm_logP, _post_glm_pred, _dual_glm_ok, sel_mask=_v1_sel_mask)

assert _atomic_save_submission(pred, tag='final'), 'final atomic submission write failed!'
sub = pd.read_parquet('submission.parquet')
assert len(sub) == len(test) and list(sub.columns) == ['id', 'model'] and set(sub.model) <= set(LABELS) and not sub.isna().any().any()
_n_gpus = torch.cuda.device_count() if torch is not None else 0
print(f'wrote submission.parquet {sub.shape} in {time.time()-T0:.1f}s ({_n_gpus} GPU); top classes:', sub.model.value_counts().head(6).to_dict(), flush=True)
