"""Run the full-text 64-layer NF4 Qwen3.8-27B dual-head classifier in an isolated worker process."""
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
