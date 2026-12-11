#!/usr/bin/env python3
"""Local 2,699-Row Prompt-Grouped 5-Fold OOF & Sparse-Prompt CV Harness (`Name That LLM`).

Replays the full `0.730` pipeline out-of-fold on all 2,699 official `train.csv` passages:
  Stage 1: Honest 5-fold L24 readers (`q14v5`, `q8v5`, `ll8v5`) + optional `--candidate` reader OOF + 40% `Native Q8`
  Stage 2: `PB-115` (`115` paired Flash/GLM-5.3 token features + `0.50 -> 0.60` ramp at `40%` coverage + `54-feat` vote)
  Stage 3: `Apex V2` (`pngy_residual` + `All-GLM-Out` protection + `±2.5` Sibling Odds + Joint 3-Rule Typography Masks)

Reports:
  - Full 2,699-row Prompt-Grouped OOF Balanced Accuracy
  - Sparse `k=2` passages-per-prompt Subsampled Balanced Accuracy (500 draws, mimicking hidden test prompt sparsity)
  - 1,000-iteration Prompt-Clustered Paired Bootstrap 95% CI & `P(gain > 0)` for any `--candidate` reader OOF!

Usage:
  .venv/bin/python name-that-llm/local_oof_cv_harness.py
  .venv/bin/python name-that-llm/local_oof_cv_harness.py --candidate oof_phase2_reader.npz --shares 0.08,0.12,0.16,0.22
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
CACHE = HERE / "oof_cache"
TRAIN_CSV = HERE / "samples" / "train.csv"

MARKERS = (",", ".", ";", ":", "!", "?", "\u2014", "\u2013", "\u2019", "\u201c", "\u201d",
           "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
FUNCS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
         "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
W_RE = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")


def entropy(z: np.ndarray) -> float:
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z: np.ndarray, h_ref: float) -> float:
    lo, hi = 1e-3, 1e3
    for _ in range(80):
        mid = float(np.sqrt(lo * hi))
        if entropy(log_softmax(z * mid, axis=1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def recover_l24_oof(npz_path: Path, train_df: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as a:
        lp = a["lp"].astype(np.float64)
    ll = lp[:, np.arange(len(y)), y]
    grp = train_df.groupby("prompt_id").indices
    worst = {p: int(ll[:, ix].mean(1).argmin()) for p, ix in grp.items()}
    folds = train_df["prompt_id"].map(worst).to_numpy(dtype=np.int64)
    return log_softmax(lp[folds, np.arange(len(y))], axis=1), folds


def pngy_features(texts: list[str]) -> np.ndarray:
    rows = []
    for v in texts:
        cnt = np.array([v.count(m) for m in MARKERS], dtype=np.float64)
        toks = W_RE.findall(v)
        n, ch = max(1, len(toks)), max(1, len(v))
        lens = np.array([len(t) for t in toks] or [0], dtype=np.float64)
        lw = [t.lower() for t in toks]
        sh = [
            np.log1p(len(toks)), np.log1p(len(v)), ch / n, len(set(lw)) / n, lens.mean(), lens.std(),
            sum(c.isupper() for c in v) / ch, sum(c.isdigit() for c in v) / ch,
            sum(ord(c) > 127 for c in v) / ch, sum(c.isspace() for c in v) / ch,
        ]
        rows.append(np.r_[sh, cnt / n, [lw.count(w) / n for w in FUNCS]])
    return np.asarray(rows, dtype=np.float64)


def load_candidate_probs(path: Path, ids: list[str], labels: list[str]) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as z:
            c_ids = z["ids"].astype(str).tolist()
            c_lbls = z["labels"].astype(str).tolist()
            perm = [c_lbls.index(c) for c in labels]
            row_map = {k: i for i, k in enumerate(c_ids)}
            r_idx = [row_map[k] for k in ids]
            if "probs" in z.files:
                pr = z["probs"][r_idx][:, perm].astype(np.float64)
                return pr / pr.sum(1, keepdims=True)
            lg = z["logits"][r_idx][:, perm].astype(np.float64)
            return softmax(lg, axis=1)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"id": str})
    df["id"] = df["id"].astype(str)
    df = df.set_index("id").loc[ids]
    arr = df[labels].to_numpy(np.float64)
    if (arr >= 0).all() and np.allclose(arr.sum(1), 1.0, atol=1e-2):
        return np.clip(arr, 1e-12, 1.0) / np.clip(arr, 1e-12, 1.0).sum(1, keepdims=True)
    return softmax(arr, axis=1)


def sparse_prompt_ba(y: np.ndarray, pred: np.ndarray, prompt_groups: list[np.ndarray], k: int = 2, draws: int = 500, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(draws):
        chosen = [g[rng.choice(len(g), size=min(k, len(g)), replace=False)] for g in prompt_groups]
        idx = np.concatenate(chosen)
        scores.append(balanced_accuracy_score(y[idx], pred[idx]))
    return float(np.mean(scores))


def paired_prompt_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, prompt_groups: list[np.ndarray], boots: int = 1000, seed: int = 0) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n_p = len(prompt_groups)
    diffs = np.empty(boots, dtype=np.float64)
    for b in range(boots):
        pick = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([prompt_groups[i] for i in pick])
        diffs[b] = balanced_accuracy_score(y[idx], pred_b[idx]) - balanced_accuracy_score(y[idx], pred_a[idx])
    obs = float(balanced_accuracy_score(y, pred_b) - balanced_accuracy_score(y, pred_a))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_pos = float((diffs > 0).mean())
    return obs, float(lo), float(hi), p_pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="", help="Optional .npz/.parquet/.csv with OOF logits or probabilities")
    ap.add_argument("--shares", default="0.06,0.10,0.14,0.18,0.24", help="Comma-separated Stage-1 blend shares to test")
    ap.add_argument("--with-gbt", action="store_true", help="Include 3-seed GBT inside PB-115 OOF (slower ~35s; default fast LR ~2s)")
    args = ap.parse_args()

    tr = pd.read_csv(TRAIN_CSV, dtype={"id": str})
    labels = sorted(tr["model"].unique().tolist())
    l2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(l2i).to_numpy(dtype=np.int64)
    ids = tr["id"].tolist()
    texts = tr["text"].fillna("").astype(str).tolist()
    prompt_groups = [np.asarray(ix, dtype=np.int64) for ix in tr.groupby("prompt_id").indices.values()]

    q14, folds = recover_l24_oof(CACHE / "oof_dump_q14v5.npz", tr, y)
    q8l, _ = recover_l24_oof(CACHE / "oof_dump_q8v5.npz", tr, y)
    ll8, _ = recover_l24_oof(CACHE / "oof_dump_ll8v5.npz", tr, y)
    nq8_df = pd.read_csv(CACHE / "base_oof_qwen3_embedding_native.csv", dtype={"id": str}).set_index("id").loc[ids]
    nq8 = log_softmax(nq8_df[labels].to_numpy(np.float64), axis=1)

    # Save exact 5-fold assignment so Phase-2 trainers use the identical prompt-grouped folds!
    fold_json = CACHE / "canonical_5fold_prompts.json"
    if not fold_json.exists():
        p2f = {str(pid): int(folds[ix[0]]) for pid, ix in tr.groupby("prompt_id").indices.items()}
        fold_json.write_text(json.dumps(p2f, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Pre-fit OOF PB-115 + 54-feat + pngy_residual once across the 5 prompt-grouped folds
    pb_dir = CACHE / "pb115"
    spec = json.loads((pb_dir / "spec.json").read_text())
    f_glm = pd.read_csv(pb_dir / "glm53_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    f_fls = pd.read_csv(pb_dir / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids]
    p_61 = pd.read_parquet(pb_dir / "paired_token_features.parquet").loc[ids][spec["features_61"]]
    F54 = pd.concat([f_fls.add_prefix("flash:"), f_glm.add_prefix("glm53:")], axis=1)
    for c in spec["diff_features"]:
        F54[f"d:{c}"] = F54[f"flash:{c}"] - F54[f"glm53:{c}"]
    X54 = F54[spec["features_54"]].to_numpy(np.float64)
    X115 = np.hstack([X54, p_61.to_numpy(np.float64)])

    ll54_oof = np.zeros((len(tr), 18), dtype=np.float64)
    ll115_oof = np.zeros((len(tr), 18), dtype=np.float64)
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        sc54 = StandardScaler().fit(X54[tr_m])
        ll54_oof[va_m] = log_softmax(
            LogisticRegression(C=0.05, max_iter=1000).fit(sc54.transform(X54[tr_m]), y[tr_m]).decision_function(sc54.transform(X54[va_m])),
            axis=1,
        )
        sc115 = StandardScaler().fit(X115[tr_m])
        Xtr_s, Xva_s = sc115.transform(X115[tr_m]), sc115.transform(X115[va_m])
        p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(Xtr_s, y[tr_m]).predict_proba(Xva_s)
        if args.with_gbt:
            from sklearn.ensemble import HistGradientBoostingClassifier
            p_gb = [
                HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=15,
                                               min_samples_leaf=25, l2_regularization=5.0, random_state=sd).fit(Xtr_s, y[tr_m]).predict_proba(Xva_s)
                for sd in (42, 1042, 2042)
            ]
            p_mix = np.clip(0.55 * p_lr + 0.45 * np.mean(p_gb, axis=0), 1e-8, 1.0)
        else:
            p_mix = np.clip(p_lr, 1e-8, 1.0)
        ll115_oof[va_m] = np.log(p_mix)

    g53, gf = l2i["glm-5.3"], l2i["glm-5.3-flash"]
    non_glm = np.ones(18, dtype=bool)
    non_glm[[g53, gf]] = False
    p18 = np.clip(np.exp(ll115_oof), 1e-8, 1.0)
    ll_m3 = np.zeros_like(ll115_oof)
    ll_m3[:, g53] = np.log(p18[:, g53]) - (np.log(np.clip(p18[:, non_glm].sum(1), 1e-8, 1.0)) + np.log(1.0 / 16.0))
    ll_m3[:, gf] = np.log(p18[:, gf]) - (np.log(np.clip(p18[:, non_glm].sum(1), 1e-8, 1.0)) + np.log(1.0 / 16.0))

    Xp = pngy_features(texts)
    ev_oof = np.ones((len(tr), 18), dtype=np.float64)
    fams = [np.array([i for i, l in enumerate(labels) if l.startswith(fn + "-")]) for fn in ("claude", "gpt", "gemini", "glm")]
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        for cols in fams:
            sel_f = tr_m & np.isin(y, cols)
            est = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=166)).fit(Xp[sel_f], y[sel_f])
            pr = est.predict_proba(Xp[va_m])
            for j, cls_i in enumerate(est.classes_):
                ev_oof[va_m, int(cls_i)] = pr[:, j]

    spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    spaced_forb = np.array([l not in spaced_allowed for l in labels])
    no_curly = np.array([l.startswith(("claude-", "glm-")) for l in labels])
    no_gem = np.array([l.startswith("gemini-") for l in labels])
    fam_arr = np.asarray([l.split("-")[0] for l in labels])

    def run_full_stack(p_stage1_pre_q8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp_s1 = np.log(np.clip(p_stage1_pre_q8, 1e-15, 1.0))
        zl = log_softmax(0.60 * lp_s1 + 0.40 * nq8, axis=1)
        tp18, tp3 = match_temperature(zl, 0.5692304418233374), match_temperature(zl, 0.90)
        w18, w3 = 1.5 / tp18, 1.2 / tp3
        glm_mass = np.exp(zl[:, [g53, gf]]).sum(1)
        order = np.argsort(-glm_mass, kind="stable")
        sel = order[: int(0.40 * len(tr))]
        pos = np.empty(len(tr), dtype=int)
        pos[order] = np.arange(len(tr))
        ramp = np.clip((pos[sel] / len(tr) - 0.30) / 0.10, 0.0, 1.0)
        delta = 0.50 * w3 * ll_m3[sel] + 0.50 * w18 * ll115_oof[sel] + 0.10 * ramp[:, None] * (w3 * ll_m3[sel] - w18 * ll115_oof[sel])
        post = zl.copy()
        post[sel] = zl[sel] + delta
        st, en, rf = zl[sel][:, [g53, gf]], post[sel][:, [g53, gf]], ll54_oof[sel][:, [g53, gf]]
        chg = (st.argmax(1) != en.argmax(1)) & (rf.argmax(1) == st.argmax(1))
        if chg.any():
            r_ix = sel[chg]
            mx = 0.5 * (zl[r_ix][:, [g53, gf]] + post[r_ix][:, [g53, gf]])
            post[np.ix_(r_ix, [g53, gf])] = mx + (np.logaddexp.reduce(post[r_ix][:, [g53, gf]], 1) - np.logaddexp.reduce(mx, 1))[:, None]

        ref_lp = zl.copy()
        for cols in fams:
            p = softmax(zl[:, cols], 1)
            q = np.maximum(ev_oof[:, cols], 1e-15)
            q /= q.sum(1, keepdims=True)
            top = np.partition(p, -2, axis=1)[:, -2:]
            gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * 0.10
            ref_lp[:, cols] = logsumexp(zl[:, cols], 1, keepdims=True) + np.log((1 - gate[:, None]) * p + gate[:, None] * q)
        ref_preds = np.asarray(labels)[ref_lp.argmax(1)].copy()
        dlt = post - zl
        adj = ref_lp.copy()
        for pfx in ("claude-", "gpt-", "gemini-"):
            grp = np.flatnonzero([l.startswith(pfx) for l in labels])
            w_in = dlt[:, grp]
            adj[:, grp] += 0.55 * np.clip(w_in - w_in.mean(1, keepdims=True), -2.5, 2.5)
        win, oth = ref_lp.argmax(1), adj.argmax(1)
        top2 = np.sort(ref_lp, 1)
        keep_sib = (fam_arr[win] == fam_arr[oth]) & ((top2[:, -1] - top2[:, -2]) < 0.8)
        ref_preds[keep_sib] = np.asarray(labels)[oth[keep_sib]]

        cur_preds = np.asarray(labels)[post.argmax(1)].copy()
        prot = np.isin(cur_preds, ["glm-5.3", "glm-5.3-flash"]) | (np.isin(zl.argmax(1), [g53, gf]) & ~np.isin(post.argmax(1), [g53, gf]))
        cur_preds[~prot] = ref_preds[~prot]
        P_fin = softmax(ref_lp, 1)
        P_fin[sel] = softmax(post[sel], 1)
        for i, t in enumerate(texts):
            hs, hc, he = (" \u2014 " in t), any(c in t for c in ("\u2019", "\u2018", "\u201c", "\u201d")), ("\u2014" in t)
            if (hs and cur_preds[i] not in spaced_allowed) or (hc and cur_preds[i].startswith(("claude-", "glm-"))) or (he and cur_preds[i].startswith("gemini-")):
                m = P_fin[i].copy()
                if hs:
                    m[spaced_forb] = 0.0
                if hc:
                    m[no_curly] = 0.0
                if he:
                    m[no_gem] = 0.0
                if m.sum() > 0:
                    cur_preds[i] = labels[int(m.argmax())]
        return zl.argmax(1), np.array([l2i[m] for m in cur_preds], dtype=np.int64)

    p_l24 = (3.0 * softmax(q14, 1) + 2.0 * softmax(q8l, 1) + 1.0 * softmax(ll8, 1)) / 6.0
    s1_base, fin_base = run_full_stack(p_l24)
    k2_base = sparse_prompt_ba(y, fin_base, prompt_groups, k=2)
    print(f"=== BASELINE 0.730 OOF STACK (2,699 Official Train Rows, 5 Prompt-Grouped Folds) ===")
    print(f"  Stage-1 (L24 + 40% Native Q8) OOF BA : {balanced_accuracy_score(y, s1_base):.5f}")
    print(f"  Full Stack (+PB-115 + Apex V2) OOF BA: {balanced_accuracy_score(y, fin_base):.5f}")
    print(f"  Sparse k=2/prompt Subsampled BA      : {k2_base:.5f}")

    if args.candidate:
        c_path = Path(args.candidate)
        p_cand = load_candidate_probs(c_path, ids, labels)
        cand_solo = balanced_accuracy_score(y, p_cand.argmax(1))
        print(f"\n=== CANDIDATE EVALUATION: {c_path.name} (Standalone OOF BA = {cand_solo:.5f}) ===")
        best_sh, best_gain = 0.0, -1.0
        for sh_str in args.shares.split(","):
            sh = float(sh_str.strip())
            p_mix = (1.0 - sh) * p_l24 + sh * p_cand
            s1_c, fin_c = run_full_stack(p_mix)
            diff, lo, hi, p_pos = paired_prompt_bootstrap(y, fin_base, fin_c, prompt_groups)
            k2_c = sparse_prompt_ba(y, fin_c, prompt_groups, k=2)
            print(
                f"  share={sh:5.2f} | Stage1={balanced_accuracy_score(y, s1_c):.5f} | Full={balanced_accuracy_score(y, fin_c):.5f} "
                f"({diff:+.5f}, 95% CI [{lo:+.5f}, {hi:+.5f}], P>0={p_pos:.3f}) | k=2={k2_c:.5f}"
            )
            if diff > best_gain:
                best_gain, best_sh = diff, sh
        verdict = "SHIP TO KAGGLE" if best_gain >= 0.0025 else "HOLD (below +0.0025 threshold)"
        print(f"\n  -> Best share={best_sh:.2f} (gain={best_gain:+.5f}) => {verdict}")
    else:
        cm = confusion_matrix(y, fin_base, labels=list(range(18)))
        tot_err = int((y != fin_base).sum())
        print(f"\n=== WORST 8 CLASSES IN 0.730 OOF ({tot_err} total misses) ===")
        order_err = np.argsort([cm[i, i] / max(cm[i].sum(), 1) for i in range(18)])
        for idx_c in order_err[:8]:
            rec = cm[idx_c, idx_c] / max(cm[idx_c].sum(), 1)
            row = cm[idx_c].copy()
            row[idx_c] = 0
            top_m = [(labels[j], int(row[j])) for j in np.argsort(-row)[:3] if row[j] > 0]
            print(f"  {labels[idx_c]:24s} | recall={rec:5.1%} | top confusions: {top_m}")


if __name__ == "__main__":
    main()
