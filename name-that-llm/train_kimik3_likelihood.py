# ==============================================================================
# Name That LLM — Helper Kernel: Build Patched `ntl-segrun` & Fit `Kimi-K3` (2.8T) Calibrator
# ==============================================================================
# Kaggle Notebook Settings:
#   - Accelerator : GPU T4 x2
#   - Internet    : ON  (required once to clone unslothai/llama.cpp dsv41-mxfp8-pin;
#                        outputs offline `ntl-kimi-bin/` + CUDA 13 libs for Internet-OFF submission!)
#
# Exact Inputs to Attach:
#   - Competition (1): `name-that-llm`
#   - Datasets    (4):
#       1. `xerneas/kimik3-q1-ntl-segs-a`          (segs 00..07 + ntl-kimi-k3-segrun.patch)
#       2. `xerneas/kimik3-q1-ntl-segs-b`          (segs 08..15)
#       3. `xerneas/kimik3-q1-ntl-segs-c`          (segs 16..22)
#       4. `nakagawaren0805/nllm-glm-logits-train` (pre-computed GLM-5.3 & Flash train features)
#
# Output Artifacts Written to `/kaggle/working/`:
#   - `ntl-kimi-bin/ntl-segrun` + `ntl-kimi-bin/lib/libcu*.so.13`  (unified Kimi-K3 + GLM-5.3 + Flash binary)
#   - `out/kimik3_features.csv` + `out/kimik3_scores.npz` + `out/kimik3_timing.json`
#   - `out/kimik3_calibrator.json`        (standalone Kimi-K3 18-class likelihood head, 5-fold GroupKFold tuned)
#   - `out/kimik3_glm_joint_calibrator.json` (3-model Flash + GLM-5.3 + Kimi-K3 contrastive likelihood head)
# ==============================================================================

import glob
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

T0 = time.time()

# ---- Tunable Knobs ----
MAX_TEXT_TOKENS = int(os.environ.get('NTL_KIMI_MAX_TOKENS', '160'))  # matches 160-token Dual-GLM protocol
SEQ_BATCH = int(os.environ.get('NTL_KIMI_SEQ_BATCH', '8'))
PACK = os.environ.get('NTL_KIMI_PACK', '1') == '1'
UBATCH_DIV = int(os.environ.get('NTL_KIMI_UBATCH_DIV', '2'))
STATE_DTYPE = os.environ.get('NTL_KIMI_STATE_DTYPE', 'bf16')         # bf16 avoids f16 overflow across 8 res-checkpoints
LIMIT = int(os.environ.get('NTL_KIMI_LIMIT', '-1'))                  # -1 = all 2,699 train.csv rows
SESSION_LIMIT_S = float(os.environ.get('NTL_SESSION_LIMIT_H', '11.4')) * 3600.0

# Exact Kimi-K3 XTML chat prefix with thinking channel enabled (Open Pool v14 proved host `kimi-k3` used reasoning ON)
KIMI_PREFIX = (
    '<|open|>message role="user"<|sep|><|close|>message<|sep|><|end_of_msg|>'
    '<|open|>message role="assistant"<|sep|><|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>'
)

WORK_ROOT = pathlib.Path('/kaggle/temp') if pathlib.Path('/kaggle/temp').is_dir() else pathlib.Path('/tmp')
BUILD_WS = WORK_ROOT / 'ntl_kimi_ws'
WORK_STATE = WORK_ROOT / 'ntl_kimi_state'
OUT_ROOT = pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').is_dir() else pathlib.Path('./kimi_working')
BIN_OUT = OUT_ROOT / 'ntl-kimi-bin'
FEAT_OUT = OUT_ROOT / 'out'
for _d in (BUILD_WS, WORK_STATE, BIN_OUT, FEAT_OUT):
    _d.mkdir(parents=True, exist_ok=True)


def sh(cmd, check=False):
    print(f'$ {cmd}', flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout[-5000:], end='' if r.stdout.endswith('\n') else '\n', flush=True)
    if r.stderr:
        print(r.stderr[-3000:], end='' if r.stderr.endswith('\n') else '\n', flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'Command failed (rc={r.returncode}): {cmd}')
    return r


print('=== 1. ENVIRONMENT & INPUT CHECK ===', flush=True)
sh('nvidia-smi; nproc; free -g; df -h /kaggle/working /tmp /kaggle/temp 2>/dev/null; which nvcc; nvcc --version | tail -2; cmake --version | head -1')

# Locate competition `train.csv`
train_candidates = [
    p for p in [
        pathlib.Path('/kaggle/input/competitions/name-that-llm/train.csv'),
        pathlib.Path('/kaggle/input/name-that-llm/train.csv'),
        *map(pathlib.Path, sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))),
        pathlib.Path('samples/train.csv'),
        pathlib.Path('name-that-llm/samples/train.csv'),
    ]
    if p.is_file()
]
assert train_candidates, 'train.csv not found! Attach competition `name-that-llm`.'
TRAIN_CSV = train_candidates[0]

# Locate all 23 Kimi-K3 GGUF segments + patch
seg_map = {}
for p in sorted(glob.glob('/kaggle/input/**/kimik3-q1-seg*-of-23-*.gguf', recursive=True)):
    seg_map.setdefault(os.path.basename(p), p)
KIMI_SEGS = [seg_map[k] for k in sorted(seg_map)]

patch_hits = sorted(glob.glob('/kaggle/input/**/ntl-kimi-k3-segrun.patch', recursive=True))
glm_train_flash = sorted(glob.glob('/kaggle/input/**/glm53flash_train_part000_features.csv', recursive=True))
glm_train_53 = sorted(glob.glob('/kaggle/input/**/glm53_train_part000_features.csv', recursive=True))

print(f'TRAIN_CSV       : {TRAIN_CSV}', flush=True)
print(f'KIMI_SEGS found : {len(KIMI_SEGS)} / 23', flush=True)
print(f'PATCH found     : {patch_hits[0] if patch_hits else "MISSING"}', flush=True)
print(f'GLM train feats : flash={bool(glm_train_flash)} | glm53={bool(glm_train_53)}', flush=True)

assert len(KIMI_SEGS) == 23, (
    f'Expected 23 Kimi-K3 segments, found {len(KIMI_SEGS)}! '
    'Attach all 3 datasets: xerneas/kimik3-q1-ntl-segs-a, -b, and -c.'
)
assert patch_hits, 'ntl-kimi-k3-segrun.patch not found! Attach xerneas/kimik3-q1-ntl-segs-a.'
PATCH_PATH = pathlib.Path(patch_hits[0])


# ==============================================================================
# 2. Write Helper Python Modules (`segio.py`, `features.py`, `run_kimi_pipeline.py`)
# ==============================================================================
PY_SRC_DIR = BUILD_WS / 'py_segrun'
PY_SRC_DIR.mkdir(parents=True, exist_ok=True)

(PY_SRC_DIR / 'segio.py').write_text('''"""Binary I/O helpers for ntl-segrun."""
import struct
import numpy as np


def write_texts(path, texts):
    with open(path, 'wb') as f:
        f.write(b'NTLT')
        f.write(struct.pack('<I', len(texts)))
        for t in texts:
            b = str(t).encode('utf-8')
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def write_tokens(path, seqs):
    with open(path, 'wb') as f:
        f.write(b'NTLK')
        f.write(struct.pack('<I', len(seqs)))
        for ids, n_prefix in seqs:
            ids = np.asarray(ids, dtype='<i4')
            f.write(struct.pack('<II', len(ids), n_prefix))
            f.write(ids.tobytes())


def read_tokens(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLK'
        (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            nt, npre = struct.unpack('<II', f.read(8))
            ids = np.frombuffer(f.read(4 * nt), dtype='<i4')
            out.append((ids, npre))
    return out


def read_scores(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLP'
        n, nf = struct.unpack('<II', f.read(8))
        for _ in range(n):
            (ns,) = struct.unpack('<I', f.read(4))
            out.append(np.frombuffer(f.read(4 * ns * nf), dtype='<f4').reshape(ns, nf))
    return out
''', encoding='utf-8')

(PY_SRC_DIR / 'features.py').write_text('''"""24 per-passage token-likelihood features matching estopadilla's L160 schema."""
import numpy as np
import pandas as pd


def one(s, n_chars):
    lp, h, m2, rank = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64), s[:, 3]
    n = len(lp)
    if n == 0:
        return {
            'n_tok': 0, 'lp_mean': 0.0, 'lp_std': 0.0,
            'lp_q05': 0.0, 'lp_q10': 0.0, 'lp_q25': 0.0, 'lp_q50': 0.0, 'lp_q75': 0.0, 'lp_q90': 0.0,
            'lp_min': 0.0, 'ent_mean': 0.0, 'ent_std': 0.0, 'fdg': 0.0, 'surprise_mean': 0.0, 'z_mean': 0.0,
            'logrank_mean': 0.0, 'top1': 0.0, 'top5': 0.0, 'top20': 0.0, 'rank_ge100': 0.0,
            'lp_mean_first': 0.0, 'lp_mean_second': 0.0, 'bpc': 0.0, 'tok_per_char': 0.0,
        }
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        'n_tok': n,
        'lp_mean': float(lp.mean()),
        'lp_std': float(lp.std()),
        'lp_q05': float(q[0]), 'lp_q10': float(q[1]), 'lp_q25': float(q[2]),
        'lp_q50': float(q[3]), 'lp_q75': float(q[4]), 'lp_q90': float(q[5]),
        'lp_min': float(lp.min()),
        'ent_mean': float(h.mean()),
        'ent_std': float(h.std()),
        'fdg': float((lp + h).sum() / np.sqrt(var.sum())),
        'surprise_mean': float((-lp - h).mean()),
        'z_mean': float(((lp + h) / np.sqrt(var)).mean()),
        'logrank_mean': float(np.log1p(rank).mean()),
        'top1': float((rank == 0).mean()),
        'top5': float((rank < 5).mean()),
        'top20': float((rank < 20).mean()),
        'rank_ge100': float((rank >= 100).mean()),
        'lp_mean_first': float(lp[:half].mean()),
        'lp_mean_second': float(lp[half:].mean() if n > half else lp.mean()),
        'bpc': float(-lp.sum() / max(n_chars, 1) / np.log(2)),
        'tok_per_char': float(n / max(n_chars, 1)),
    }


def text_features(scores, texts):
    return pd.DataFrame([one(s, len(t)) for s, t in zip(scores, texts)])
''', encoding='utf-8')

(PY_SRC_DIR / 'run_kimi_pipeline.py').write_text('''"""Layer-segment runner supporting Kimi-K3 (variable banked-checkpoint state width), GLM-5.3, and GLM-5.3-Flash."""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features
import segio


def seg_index(path):
    m = re.search(r'seg(\\d+)-of-(\\d+)', os.path.basename(path))
    assert m, path
    return int(m.group(1)), int(m.group(2))


def gguf_kv_u32(path, key):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        _ver, _nt, nkv = struct.unpack('<IQQ', f.read(20))

        def rstr():
            (n,) = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf-8', 'replace')

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                it, n = struct.unpack('<IQ', f.read(12))
                if it in sizes:
                    f.seek(sizes[it] * n, 1)
                else:
                    for _ in range(n):
                        skip(it)
            else:
                f.seek(sizes[t], 1)

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack('<I', f.read(4))
            if k == key:
                assert t == 4, (key, t)
                return struct.unpack('<I', f.read(4))[0]
            skip(t)
    return None


class EarlyFailure(RuntimeError):
    pass


_PREFETCHED = {}


def prefetch(path):
    path = os.path.realpath(path)
    if path in _PREFETCHED:
        return
    info = _PREFETCHED[path] = {'s': None}

    def _reader():
        t0 = time.time()
        try:
            with open(path, 'rb', buffering=0) as f:
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except (AttributeError, OSError):
                    pass
                buf = bytearray(16 << 20)
                while f.readinto(buf):
                    pass
        except Exception:
            pass
        info['s'] = round(time.time() - t0, 1)

    threading.Thread(target=_reader, daemon=True).start()


def run_segrun(cmd, log_path, on_ready=None):
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    lines = []
    for line in p.stdout:
        lines.append(line)
        if on_ready is not None and 'context ready' in line:
            on_ready()
            on_ready = None
    p.wait()
    out = ''.join(lines)
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\\n' + out + '\\n')
    dt = time.time() - t0
    if p.returncode != 0:
        print('\\n'.join(out.splitlines()[-40:]), flush=True)
        err_cls = EarlyFailure if 'context ready' not in out else RuntimeError
        raise err_cls(f'ntl-segrun failed (rc={p.returncode}): {" ".join(cmd)}')
    return dt


def peak_state_width(seg0_path):
    k3_emb = gguf_kv_u32(seg0_path, 'kimi-k3.embedding_length')
    if k3_emb is not None:
        res_bs = gguf_kv_u32(seg0_path, 'kimi-k3.attn_res.block_size') or 12
        n_lay = gguf_kv_u32(seg0_path, 'kimi-k3.block_count') or 93
        mult = 1 + ((n_lay + res_bs - 1) // res_bs if res_bs > 0 else 0)
        return k3_emb * mult, n_lay
    g5n_emb = gguf_kv_u32(seg0_path, 'glm5-next.embedding_length')
    if g5n_emb is not None:
        hc = gguf_kv_u32(seg0_path, 'glm5-next.hyper_connection.count') or 4
        n_lay = gguf_kv_u32(seg0_path, 'glm5-next.block_count') or 45
        return g5n_emb * hc, n_lay
    g5_emb = gguf_kv_u32(seg0_path, 'glm-dsa.embedding_length')
    n_lay = gguf_kv_u32(seg0_path, 'glm-dsa.block_count') or 78
    assert g5_emb is not None, f'Unknown GGUF architecture in {seg0_path}'
    return g5_emb, n_lay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--segs-json', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='kimik3')
    ap.add_argument('--work', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--max-text-tokens', type=int, default=160)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--state-dtype', default='bf16')
    ap.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--disk-frac', type=float, default=0.38, help='ping-pong state uses 2 files during transition')
    ap.add_argument('--pack', action='store_true')
    ap.add_argument('--ubatch-div', type=int, default=2)
    ap.add_argument('--prefetch', action='store_true')
    a = ap.parse_args()

    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log_path = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')

    segs = sorted(json.loads(a.segs_json), key=lambda p: seg_index(p)[0])
    n_seg = seg_index(segs[0])[1]
    assert len(segs) == n_seg and [seg_index(p)[0] for p in segs] == list(range(n_seg))
    ranges = [(gguf_kv_u32(p, 'ntl.layer_start'), gguf_kv_u32(p, 'ntl.layer_end')) for p in segs]
    for (s0, e0), (s1, _e1) in zip(ranges, ranges[1:]):
        assert e0 == s1, ranges
    print(f'[{a.tag}] {n_seg} segments verified, layer ranges {ranges[0]} .. {ranges[-1]}', flush=True)

    df = pd.read_csv(a.csv, dtype={'id': str})
    if a.limit > 0:
        df = df.iloc[:a.limit].reset_index(drop=True)
    texts = df['text'].fillna('').astype(str).tolist()
    tx_bin = os.path.join(a.work, f'{a.tag}_texts.bin')
    tk_bin = os.path.join(a.work, f'{a.tag}_tok.bin')
    segio.write_texts(tx_bin, texts)
    run_segrun([segrun, 'tokenize', '--model', segs[0], '--texts', tx_bin, '--out', tk_bin,
                '--prefix', a.prefix, '--max-text-tokens', str(a.max_text_tokens)], log_path)
    seqs = segio.read_tokens(tk_bin)
    n_rows = np.array([len(ids) for ids, _ in seqs])
    order = np.argsort(-n_rows, kind='stable') if a.pack else np.arange(len(seqs))
    print(f'[{a.tag}] {len(seqs)} texts, {int(n_rows.sum())} total token rows, max_len={int(n_rows.max())}, prefix_tokens={seqs[0][1]}', flush=True)

    max_width, n_layers_total = peak_state_width(segs[0])
    free_bytes = shutil.disk_usage(a.work).free
    el_bytes = 2 if a.state_dtype in ('f16', 'bf16') else 4
    max_rows_per_chunk = max(int(n_rows.max()) + 1, int(free_bytes * a.disk_frac / (max_width * el_bytes)))
    chunks, cur, cur_rows = [], [], 0
    for i in order:
        r = int(n_rows[i])
        if cur and cur_rows + r > max_rows_per_chunk:
            chunks.append(cur)
            cur, cur_rows = [], 0
        cur.append(int(i))
        cur_rows += r
    if cur:
        chunks.append(cur)
    print(f'[{a.tag}] peak_state_width={max_width} ({a.state_dtype}, {el_bytes}B), free_disk={free_bytes/2**30:.1f} GiB -> {len(chunks)} chunk(s)', flush=True)

    multi_gpu = False
    try:
        smi = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        multi_gpu = smi.count('GPU ') > 1
    except Exception:
        pass

    all_scores = [None] * len(seqs)
    timing = {
        'tag': a.tag, 'n_texts': len(seqs), 'n_rows': int(n_rows.sum()),
        'prefix_tokens': int(seqs[0][1]), 'max_text_tokens': a.max_text_tokens,
        'state_dtype': a.state_dtype, 'pack': a.pack, 'ubatch_div': a.ubatch_div, 'chunks': [],
    }

    for ci, idx in enumerate(chunks):
        ctk = os.path.join(a.work, f'{a.tag}_tok_c{ci}.bin')
        segio.write_tokens(ctk, [seqs[i] for i in idx])
        sc_out = os.path.join(a.work, f'{a.tag}_scores_c{ci}.bin')
        st_prev = None
        seg_times = []

        for k, seg_p in enumerate(segs):
            s_l, e_l = ranges[k]
            st_next = sc_out if (k == n_seg - 1) else os.path.join(a.work, f'{a.tag}_state_c{ci}_s{k % 2}.bin')
            cur_sb = a.seq_batch
            # On the 5-layer + output final segment (`seg22`, 24.44 GiB), allow automatic 1-layer CPU spill if 999 OOMs
            ngl_candidates = [999, (n_layers_total + 1 - s_l) - 1] if (e_l - s_l >= 5) else [999]
            dt = None
            for ngl_val in ngl_candidates:
                cur_sb_try = cur_sb
                while True:
                    cmd = [
                        segrun, 'run', '--model', seg_p, '--tokens', ctk,
                        '--threads', str(a.threads), '--seq-batch', str(cur_sb_try),
                        '--state-dtype', a.state_dtype, '--ngl', str(ngl_val),
                    ]
                    if multi_gpu:
                        cmd.append('--split-mid')
                    if a.pack:
                        cmd.append('--pack')
                    if a.ubatch_div > 1:
                        cmd += ['--ubatch-div', str(a.ubatch_div)]
                    if k > 0:
                        cmd += ['--state-in', st_prev]
                    cmd += ['--out', st_next]

                    nxt_seg = segs[k + 1] if (k + 1 < n_seg) else (segs[0] if ci + 1 < len(chunks) else '')
                    ready_cb = (lambda f=nxt_seg: prefetch(f)) if (a.prefetch and nxt_seg) else None
                    try:
                        dt = run_segrun(cmd, log_path, on_ready=ready_cb)
                        break
                    except EarlyFailure:
                        if os.path.exists(st_next):
                            os.remove(st_next)
                        if cur_sb_try == 1:
                            print(f'[{a.tag}] seg {k+1}/{n_seg} EarlyFailure at seq_batch=1 with ngl={ngl_val}', flush=True)
                            break
                        cur_sb_try = max(1, cur_sb_try // 2)
                        print(f'[{a.tag}] seg {k+1}/{n_seg} retrying with seq_batch={cur_sb_try} (ngl={ngl_val})...', flush=True)
                if dt is not None:
                    break
            if dt is None:
                raise RuntimeError(f'[{a.tag}] segment {k+1}/{n_seg} failed all batch/ngl retries')

            if st_prev is not None and os.path.exists(st_prev):
                os.remove(st_prev)
            st_prev = st_next
            seg_times.append(round(dt, 2))
            print(f'[{a.tag}] chunk {ci+1}/{len(chunks)} seg {k+1:02d}/{n_seg} {os.path.basename(seg_p)}: {dt:.1f}s (elapsed {time.time() - t_start:.0f}s)', flush=True)
            with open(os.path.join(a.out, f'{a.tag}_progress.json'), 'w', encoding='utf-8') as pf:
                json.dump({'chunk': ci + 1, 'n_chunks': len(chunks), 'completed_seg': k + 1, 'n_segs': n_seg, 'seg_seconds': seg_times, 'elapsed_s': round(time.time() - t_start, 1)}, pf, indent=1)

        for i_orig, sc_arr in zip(idx, segio.read_scores(sc_out)):
            all_scores[i_orig] = sc_arr
        for f_cleanup in (ctk, sc_out):
            if f_cleanup and os.path.exists(f_cleanup):
                os.remove(f_cleanup)
        timing['chunks'].append({'n_texts': len(idx), 'seg_seconds': seg_times})

    ok = [i for i, s in enumerate(all_scores) if s is not None]
    off = np.zeros(len(ok) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(all_scores[i]) for i in ok])
    np.savez_compressed(
        os.path.join(a.out, f'{a.tag}_scores.npz'),
        ids=df['id'].astype(str).values[ok],
        scores=np.concatenate([all_scores[i] for i in ok]).astype(np.float32),
        offsets=off,
        n_prefix=np.array([seqs[i][1] for i in ok], dtype=np.int32),
        tokens=np.concatenate([seqs[i][0][seqs[i][1]:] for i in ok]).astype(np.int32),
    )
    f_df = features.text_features([all_scores[i] for i in ok], [texts[i] for i in ok])
    f_df.insert(0, 'id', df['id'].astype(str).values[ok])
    f_df.to_csv(os.path.join(a.out, f'{a.tag}_features.csv'), index=False)

    timing['total_s'] = round(time.time() - t_start, 1)
    timing['n_done'] = len(ok)
    if a.prefetch:
        timing['prefetch_s'] = {os.path.basename(k): v['s'] for k, v in _PREFETCHED.items()}
    with open(os.path.join(a.out, f'{a.tag}_timing.json'), 'w', encoding='utf-8') as tf:
        json.dump(timing, tf, indent=1)
    print(f'[{a.tag}] COMPLETE: {len(ok)}/{len(seqs)} texts scored in {timing["total_s"]:.0f}s!', flush=True)


if __name__ == '__main__':
    main()
''', encoding='utf-8')


# ==============================================================================
# 3. Clone `unslothai/llama.cpp` (`dsv41-mxfp8-pin`), Apply Patch + `--ngl` Split Fix, & Compile
# ==============================================================================
print('\n=== 2. BUILD UNIFIED `ntl-segrun` BINARY FOR T4 (sm_75) ===', flush=True)
t_build = time.time()
PATCH_BYTES = PATCH_PATH.read_bytes()
PATCH_SHA = hashlib.sha256(PATCH_BYTES + b':v2_ngl_split_fix').hexdigest()

prebuilt_dirs = [
    pathlib.Path(p).parent
    for p in sorted(glob.glob('/kaggle/input/**/ntl-kimi-bin/ntl-segrun', recursive=True))
    if (pathlib.Path(p).parent / 'PATCH_SHA256').is_file()
    and (pathlib.Path(p).parent / 'PATCH_SHA256').read_text().strip() == PATCH_SHA
    and (pathlib.Path(p).parent / 'lib' / 'libcublasLt.so.13').is_file()
]

if prebuilt_dirs:
    src_bin_dir = prebuilt_dirs[0]
    print(f'Reusing verified prebuilt ntl-kimi-bin from {src_bin_dir}!', flush=True)
    shutil.copytree(src_bin_dir, BIN_OUT, dirs_exist_ok=True)
    os.chmod(BIN_OUT / 'ntl-segrun', 0o755)
else:
    llama_dir = BUILD_WS / 'llama.cpp'
    shutil.rmtree(llama_dir, ignore_errors=True)
    sh(f'git clone -q --depth 1 --branch dsv41-mxfp8-pin https://github.com/unslothai/llama.cpp "{llama_dir}"', check=True)
    sh(f'cd "{llama_dir}" && git apply "{PATCH_PATH}"', check=True)

    # Enhance `--split-mid` in `ntl-segrun.cpp` so `--ngl < n_slots` (e.g. 1-layer CPU spill on 24.4GB seg22)
    # splits the GPU-resident layers evenly across both T4 GPUs instead of skewing f0 by CPU layers.
    segrun_cpp = llama_dir / 'tools' / 'ntl-segrun' / 'ntl-segrun.cpp'
    cpp_txt = segrun_cpp.read_text(encoding='utf-8')
    old_split = (
        '        const int m = s + (e - s + 1)/2;\n'
        '        const float f0 = (m - 0.5f)/n_slots;'
    )
    new_split = (
        '        const int act_gl = std::min(a.ngl, n_slots);\n'
        '        const int gpu_s  = std::max(n_slots - a.ngl, 0);\n'
        '        const int eff_s  = std::max(s, gpu_s);\n'
        '        const int m      = eff_s + (e - eff_s + 1)/2;\n'
        '        const float f0   = float(m - gpu_s - 0.5f)/float(std::max(act_gl, 1));'
    )
    assert old_split in cpp_txt, 'Expected split-mid block not found in ntl-segrun.cpp'
    segrun_cpp.write_text(cpp_txt.replace(old_split, new_split, 1), encoding='utf-8')

    if shutil.which('cmake') is None:
        sh('pip install -q cmake ninja', check=True)

    sh(
        f'cd "{llama_dir}" && cmake -S . -B build '
        '-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 '
        '-DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=OFF '
        '-DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF '
        '-DCMAKE_BUILD_TYPE=Release > /tmp/cmake_kimi.log 2>&1; tail -n 10 /tmp/cmake_kimi.log',
        check=True,
    )
    sh(
        f'cd "{llama_dir}" && cmake --build build -j$(nproc) --target ntl-segrun > /tmp/build_kimi.log 2>&1; '
        'tail -n 12 /tmp/build_kimi.log',
        check=True,
    )
    built_bin = llama_dir / 'build' / 'bin' / 'ntl-segrun'
    assert built_bin.is_file(), 'ntl-segrun binary missing after build!'
    shutil.copyfile(built_bin, BIN_OUT / 'ntl-segrun')
    os.chmod(BIN_OUT / 'ntl-segrun', 0o755)
    (BIN_OUT / 'PATCH_SHA256').write_text(PATCH_SHA + '\n', encoding='utf-8')

    # Bundle CUDA 13 shared runtime libraries so offline submission kernels work on any Kaggle container image
    def _ldd_cuda_deps(binary_path):
        out = subprocess.run(['ldd', str(binary_path)], capture_output=True, text=True).stdout
        return dict(re.findall(r'(libcu\w+\.so\.\d+)\s*=>\s*(\S+)', out))

    libs = _ldd_cuda_deps(BIN_OUT / 'ntl-segrun')
    for k_lib, p_lib in list(libs.items()):
        if k_lib.startswith('libcublas.'):
            libs.update({k2: p2 for k2, p2 in _ldd_cuda_deps(p_lib).items() if k2.startswith('libcublasLt')})
    lib_dir = BIN_OUT / 'lib'
    lib_dir.mkdir(parents=True, exist_ok=True)
    for name, p_lib in sorted(libs.items()):
        shutil.copyfile(os.path.realpath(p_lib), lib_dir / name)
        print(f'  Bundled {name} ({os.path.getsize(lib_dir / name) / 2**20:.1f} MiB)', flush=True)
    shutil.rmtree(llama_dir, ignore_errors=True)

RUN_ENV = dict(
    os.environ,
    CUDA_VISIBLE_DEVICES='0,1',
    LD_LIBRARY_PATH=str(BIN_OUT / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
)
print(f'Build / binary setup finished in {time.time() - t_build:.1f}s!', flush=True)


# ==============================================================================
# 4. Fast 8-Row GPU Smoke Test on Kimi-K3 `seg00` (`L0-4`)
# ==============================================================================
print('\n=== 3. FAST 8-ROW GPU SMOKE CHECK ON KIMI-K3 SEG00 ===', flush=True)
sys.path.insert(0, str(PY_SRC_DIR))
import segio as _segio

train_df = pd.read_csv(TRAIN_CSV, dtype={'id': str})
train_df['text'] = train_df['text'].fillna('').astype(str)

t_smk = time.time()
smk_dir = WORK_ROOT / 'ntl_kimi_smoke'
shutil.rmtree(smk_dir, ignore_errors=True)
smk_dir.mkdir(parents=True, exist_ok=True)
_segio.write_texts(str(smk_dir / 'smk_texts.bin'), train_df['text'].head(8).tolist())
r_tok = subprocess.run(
    [str(BIN_OUT / 'ntl-segrun'), 'tokenize', '--model', KIMI_SEGS[0],
     '--texts', str(smk_dir / 'smk_texts.bin'), '--out', str(smk_dir / 'smk_tok.bin'),
     '--prefix', KIMI_PREFIX, '--max-text-tokens', str(MAX_TEXT_TOKENS)],
    capture_output=True, text=True, env=RUN_ENV,
)
print(r_tok.stderr, flush=True)
assert r_tok.returncode == 0, f'Kimi-K3 tokenize failed: {r_tok.stderr}'

r_seg0 = subprocess.run(
    [str(BIN_OUT / 'ntl-segrun'), 'run', '--model', KIMI_SEGS[0],
     '--tokens', str(smk_dir / 'smk_tok.bin'), '--out', str(smk_dir / 'smk_state0.bin'),
     '--state-dtype', STATE_DTYPE, '--seq-batch', '8', '--split-mid', '--pack'],
    capture_output=True, text=True, env=RUN_ENV,
)
print(r_seg0.stderr[-1500:], flush=True)
assert r_seg0.returncode == 0 and 'state max |x|' in (r_seg0.stdout + r_seg0.stderr), 'Kimi-K3 seg00 smoke failed!'
shutil.rmtree(smk_dir, ignore_errors=True)
print(f'Kimi-K3 seg00 GPU smoke check PASSED in {time.time() - t_smk:.1f}s!', flush=True)


# ==============================================================================
# 5. Score All 2,699 `train.csv` Passages Across All 23 `Kimi-K3` Segments
# ==============================================================================
print('\n=== 4. FULL TRAIN.CSV KIMI-K3 23-SEGMENT LIKELIHOOD EXTRACTION ===', flush=True)
segs_json_path = BUILD_WS / 'kimi_segs.json'
segs_json_path.write_text(json.dumps(KIMI_SEGS), encoding='utf-8')

pipe_cmd = [
    sys.executable, '-u', str(PY_SRC_DIR / 'run_kimi_pipeline.py'),
    '--bin', str(BIN_OUT),
    '--segs-json', KIMI_SEGS_JSON := json.dumps(KIMI_SEGS),
    '--csv', str(TRAIN_CSV),
    '--out', str(FEAT_OUT),
    '--tag', 'kimik3',
    '--work', str(WORK_STATE),
    '--prefix', KIMI_PREFIX,
    '--max-text-tokens', str(MAX_TEXT_TOKENS),
    '--seq-batch', str(SEQ_BATCH),
    '--state-dtype', STATE_DTYPE,
    '--ubatch-div', str(UBATCH_DIV),
    '--prefetch',
]
if PACK:
    pipe_cmd.append('--pack')
if LIMIT > 0:
    pipe_cmd += ['--limit', str(LIMIT)]

rc_pipe = subprocess.run(pipe_cmd, env=RUN_ENV).returncode
assert rc_pipe == 0, f'run_kimi_pipeline.py exited with rc={rc_pipe}'
shutil.rmtree(WORK_STATE, ignore_errors=True)


# ==============================================================================
# 6. Fit & 5-Fold Prompt-Grouped CV-Validate `kimik3_calibrator.json` + Joint 3-Model Head
# ==============================================================================
print('\n=== 5. PROMPT-GROUPED 5-FOLD CV & CALIBRATOR FITTING ===', flush=True)
kimi_feat_df = pd.read_csv(FEAT_OUT / 'kimik3_features.csv', dtype={'id': str}).set_index('id')
sub_train = train_df[train_df['id'].isin(kimi_feat_df.index)].copy().reset_index(drop=True)
kimi_feat_df = kimi_feat_df.loc[sub_train['id'].tolist()]

BASE_24_COLS = [
    'n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90',
    'lp_min', 'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean',
    'top1', 'top5', 'top20', 'rank_ge100', 'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char',
]
DIFF_6_COLS = ['lp_mean', 'lp_q50', 'ent_mean', 'top1', 'logrank_mean', 'fdg']

summary_tbl = kimi_feat_df.assign(model=sub_train['model'].values).groupby('model')[
    ['lp_mean', 'ent_mean', 'top1', 'fdg', 'bpc']
].mean().sort_values('lp_mean', ascending=False)
print('\n--- Mean Kimi-K3 Likelihood Features by True Author (Sorted by lp_mean DESC) ---', flush=True)
print(summary_tbl.round(4).to_string(), flush=True)

CLASSES = sorted(sub_train['model'].unique().tolist())
y_idx = np.array([CLASSES.index(m) for m in sub_train['model'].values], dtype=int)
prompts = sub_train['prompt_id'].astype(str).values
kimi_cls_idx = CLASSES.index('kimi-k3') if 'kimi-k3' in CLASSES else 0


def fit_and_eval_ll_head(X_raw, feat_names, tag_name):
    X = np.nan_to_num(np.asarray(X_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n_splits = min(5, len(np.unique(prompts)))
    gkf = GroupKFold(n_splits=n_splits)
    best_c, best_ba, best_oof_lp = 0.05, -1.0, None
    c_results = {}
    for c_val in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        oof_lp = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
        for tr_i, va_i in gkf.split(X, y_idx, prompts):
            sc = StandardScaler().fit(X[tr_i])
            clf = LogisticRegression(C=c_val, max_iter=1000).fit(sc.transform(X[tr_i]), y_idx[tr_i])
            z = clf.decision_function(sc.transform(X[va_i]))
            oof_lp[va_i] = log_softmax(z, axis=1)
        ba = float(balanced_accuracy_score(y_idx, oof_lp.argmax(1)))
        kimi_auc = float(roc_auc_score((y_idx == kimi_cls_idx).astype(int), oof_lp[:, kimi_cls_idx])) if (y_idx == kimi_cls_idx).any() else 0.0
        kimi_rec = float((oof_lp[y_idx == kimi_cls_idx].argmax(1) == kimi_cls_idx).mean()) if (y_idx == kimi_cls_idx).any() else 0.0
        c_results[str(c_val)] = {'ba_18way': round(ba, 5), 'kimi_roc_auc': round(kimi_auc, 5), 'kimi_recall': round(kimi_rec, 5)}
        print(f'  [{tag_name}] C={c_val:<5} | 18-way OOF BA={ba:.4f} | kimi-k3 ROC-AUC={kimi_auc:.4f} | kimi-k3 Recall={kimi_rec:.4f}', flush=True)
        if ba > best_ba:
            best_c, best_ba, best_oof_lp = c_val, ba, oof_lp

    # Fit full model at `best_c` using exact `ntl-v1-ll-model-1` JSON contract
    sc_full = StandardScaler().fit(X)
    clf_full = LogisticRegression(C=best_c, max_iter=1000).fit(sc_full.transform(X), y_idx)
    np.savez_compressed(
        FEAT_OUT / f'{tag_name}_oof.npz',
        ids=sub_train['id'].values,
        classes=np.asarray(CLASSES),
        oof_logp=best_oof_lp.astype(np.float32),
    )
    model_json = {
        'format': 'ntl-v1-ll-model-1',
        'tag': tag_name,
        'features': feat_names,
        'mean': sc_full.mean_.tolist(),
        'scale': np.where(sc_full.scale_ > 0, sc_full.scale_, 1.0).tolist(),
        'coef': clf_full.coef_.tolist(),
        'intercept': clf_full.intercept_.tolist(),
        'classes': CLASSES,
        'C': best_c,
        'W': 1.0,
        'entropy_ref': 0.5692304418233374,
        'max_text_tokens': MAX_TEXT_TOKENS,
        'prefix': KIMI_PREFIX,
        'tok_per_char': float(kimi_feat_df['tok_per_char'].mean()),
        'train_rows': int(len(X)),
        'cv_results': c_results,
    }
    (FEAT_OUT / f'{tag_name}.json').write_text(json.dumps(model_json, indent=2), encoding='utf-8')
    return model_json, best_oof_lp


# 6a) Standalone Kimi-K3 18-class calibrator (`kimik3_calibrator.json`)
X_kimi_only = kimi_feat_df[BASE_24_COLS].to_numpy(dtype=np.float64)
kimi_feat_names = [f'kimik3:{c}' for c in BASE_24_COLS]
kimi_cal, _ = fit_and_eval_ll_head(X_kimi_only, kimi_feat_names, 'kimik3_calibrator')

# 6b) Joint 3-Model (`GLM-5.3-Flash` + `GLM-5.3` + `Kimi-K3`) Contrastive Calibrator if GLM train features attached
if glm_train_flash and glm_train_53 and len(sub_train) >= 2600:
    fl_df = pd.read_csv(glm_train_flash[0], dtype={'id': str}).set_index('id').loc[sub_train['id'].tolist()]
    g5_df = pd.read_csv(glm_train_53[0], dtype={'id': str}).set_index('id').loc[sub_train['id'].tolist()]

    # Baseline 2-model (Flash + GLM-5.3) for direct apples-to-apples comparison on identical folds
    F_2m = pd.concat([fl_df[BASE_24_COLS].add_prefix('flash:'), g5_df[BASE_24_COLS].add_prefix('glm53:')], axis=1)
    for c in DIFF_6_COLS:
        F_2m[f'd_fg:{c}'] = F_2m[f'flash:{c}'] - F_2m[f'glm53:{c}']
    print('\n--- Baseline 2-Model (Flash + GLM-5.3) vs 3-Model (+ Kimi-K3) Comparison ---', flush=True)
    fit_and_eval_ll_head(F_2m.to_numpy(dtype=np.float64), list(F_2m.columns), 'baseline_2model_glm_only')

    F_3m = pd.concat([
        fl_df[BASE_24_COLS].add_prefix('flash:'),
        g5_df[BASE_24_COLS].add_prefix('glm53:'),
        kimi_feat_df[BASE_24_COLS].add_prefix('kimik3:'),
    ], axis=1)
    for c in DIFF_6_COLS:
        F_3m[f'd_fg:{c}'] = F_3m[f'flash:{c}'] - F_3m[f'glm53:{c}']
        F_3m[f'd_kg:{c}'] = F_3m[f'kimik3:{c}'] - F_3m[f'glm53:{c}']
        F_3m[f'd_kf:{c}'] = F_3m[f'kimik3:{c}'] - F_3m[f'flash:{c}']
    fit_and_eval_ll_head(F_3m.to_numpy(dtype=np.float64), list(F_3m.columns), 'kimik3_glm_joint_calibrator')

sh(f'ls -lh "{BIN_OUT}" "{BIN_OUT}/lib" "{FEAT_OUT}"; du -sh "{OUT_ROOT}"')
print(f'\nALL DONE in {(time.time() - T0) / 60.0:.1f} minutes!', flush=True)
