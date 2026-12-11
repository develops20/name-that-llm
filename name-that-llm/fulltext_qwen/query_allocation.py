"""Allocate the large plain-logit classifier to low-margin rows.

The 20% probability mixture is applied only to selected rows. This is an
explicit selective ensemble, not a claim of probability parity with full inference.
"""
import numpy as np

def select_low_margin(probabilities, ids, fraction=.5):
    p = np.asarray(probabilities)
    ids = np.asarray(ids, dtype=str)
    assert p.ndim == 2 and len(ids) == len(p) and len(np.unique(ids)) == len(ids)
    assert p.shape[1] == 18 and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
    assert 0 < fraction <= 1
    top = np.partition(p, -2, axis=1)[:, -2:]
    margin = top.max(1)-top.min(1)
    # Text order changes must not change the chosen set when margins tie.
    ordered = np.lexsort((ids, margin))
    chosen = ordered[:int(np.ceil(len(p)*fraction))]
    return np.sort(chosen)

def blend_selected(prior, ids, labels, component_ids, component_labels, logits, share=.2):
    prior = np.asarray(prior)
    ids = np.asarray(ids, dtype=str)
    component_ids = np.asarray(component_ids, dtype=str)
    assert 0 < share < 1 and len(np.unique(component_ids)) == len(component_ids)
    assert len(set(labels)) == len(labels) == 18
    assert len(set(component_labels)) == len(component_labels) == 18
    assert set(labels) == set(component_labels)
    lookup = {value: i for i, value in enumerate(ids)}
    assert set(component_ids).issubset(lookup)
    ix = np.array([lookup[value] for value in component_ids], dtype=int)
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.shape == (len(ix),18) and np.isfinite(logits).all()
    columns = [list(component_labels).index(label) for label in labels]
    logits = logits[:, columns]
    comp = np.exp(logits-logits.max(1, keepdims=True))
    comp /= comp.sum(1, keepdims=True)
    result = prior.copy()
    result[ix] = (1-share)*prior[ix] + share*comp
    assert np.isfinite(result).all() and (result>=0).all()
    np.testing.assert_allclose(result.sum(1), 1., atol=1e-6)
    return result
