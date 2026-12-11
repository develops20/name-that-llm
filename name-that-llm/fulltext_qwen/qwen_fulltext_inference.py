"""Full-passage inference for the new NF4-trained own classifier.

Use the SAME verified NF4 quantization as training, not the previous mixed-FP8
checkpoint. All 64 layers execute. Only the existing tail8 adapters are loaded.
No fitting, model discovery, cropping, network requests or fixed token budget.
"""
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
