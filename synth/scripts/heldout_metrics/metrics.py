"""Finite-sample implementations of AJE2.pdf equations (2), (10)–(23)."""
import bz2
import lzma
import struct
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier

FLOOR = 1e-8

def summarize(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'count': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {'count': len(x), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'p95': float(np.quantile(x, .95)), 'max': float(x.max())}

def select_tables(p, order, limit, seed):
    import math
    total = math.comb(p, order)
    if total <= limit:
        return list(combinations(range(p), order))
    rng = np.random.default_rng(seed)
    chosen = set()
    while len(chosen) < limit:
        chosen.add(tuple(sorted(rng.choice(p, order, replace=False).tolist())))
    return sorted(chosen)

def table_counts(x, cols, sizes):
    # Mixed radix codes avoid allocating the potentially enormous full grid.
    values = np.zeros(len(x), dtype=np.int64)
    for j in cols:
        values = values * int(sizes[j]) + x[:, j]
    return np.unique(values, return_counts=True)

def table_distance(a, b, cols, sizes):
    ka, ca = table_counts(a, cols, sizes)
    kb, cb = table_counts(b, cols, sizes)
    keys = np.union1d(ka, kb)
    pa = np.zeros(len(keys)); pb = np.zeros(len(keys))
    pa[np.searchsorted(keys, ka)] = ca / len(a)
    pb[np.searchsorted(keys, kb)] = cb / len(b)
    tv = float(np.abs(pa-pb).sum()/2)
    cosine = float(np.clip(1-np.dot(pa, pb)/(np.linalg.norm(pa)*np.linalg.norm(pb)), 0, 1))
    pooled = np.zeros(len(keys), dtype=np.int64)
    pooled[np.searchsorted(keys, ka)] += ca
    pooled[np.searchsorted(keys, kb)] += cb
    return {'tv': tv, 'cosine': cosine, 'observed_union_cells': len(keys),
            'pooled_cells_lt5_fraction': float(np.mean(pooled < 5)),
            'sparse_table': bool(np.any(pooled < 5))}

def nearest(x, training):
    result = np.empty(len(x))
    for start in range(0, len(x), 128):
        # Equality-based Hamming only; numerical category-code geometry is unused.
        result[start:start+128] = cdist(x[start:start+128], training, 'hamming').min(axis=1)
    return {'novelty': summarize(result), 'mean_nearest_similarity': float(1-result.mean()),
            'exact_match_fraction': float(np.mean(result == 0)), 'row_novelty': result}

def framed(x):
    payload = np.ascontiguousarray(x, dtype='<u2').tobytes()
    return struct.pack('<Q', len(payload)) + payload

def ncd(a, b, compressor):
    pa, pb = framed(a), framed(b)
    encode = (lambda x: lzma.compress(x, format=lzma.FORMAT_XZ, preset=6)) if compressor == 'lzma' else (lambda x: bz2.compress(x, compresslevel=9))
    la, lb = len(encode(pa)), len(encode(pb))
    ab = (len(encode(pa+pb))-min(la, lb))/max(la, lb)
    ba = (len(encode(pb+pa))-min(la, lb))/max(la, lb)
    return float((ab+ba)/2), float(ab), float(ba)

def fit_conditional(x, target, predictors, missing_code, depth, seed):
    selected = x[:, target] != missing_code
    if not selected.any():
        return None
    model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10,
        max_features=min(64, len(predictors)), random_state=seed)
    model.fit(x[selected][:, predictors], x[selected, target])
    return model

def probabilities(model, x, predictors, categories, floor=FLOOR):
    if model is None:
        return np.full((len(x), len(categories)), 1/len(categories), dtype=np.float32)
    raw = model.predict_proba(x[:, predictors]).astype(np.float32)
    result = np.full((len(x), len(categories)), floor, dtype=np.float32)
    result[:, np.searchsorted(categories, model.classes_)] = np.maximum(raw, floor)
    result /= result.sum(axis=1, keepdims=True)
    return result

def alignment(prob, observed, categories, missing_code):
    valid = observed != missing_code
    result = np.zeros(len(observed))
    ix = np.searchsorted(categories, observed[valid])
    result[valid] = prob[np.flatnonzero(valid), ix] / prob[valid].max(axis=1)
    return result, valid

def context_hash(x):
    # Two independent 64-bit categorical fingerprints, allowing leave-one-column-out.
    rng = np.random.default_rng(104729)
    contributions = []
    for j in range(x.shape[1]):
        lookup = rng.integers(0, np.iinfo(np.uint64).max, (int(x[:,j].max())+1, 2), dtype=np.uint64)
        contributions.append(lookup[x[:,j]])
    total = np.sum(contributions, axis=0, dtype=np.uint64)
    return total, contributions

def coverage(total, contribution, train_ids, ref_ids):
    without = np.ascontiguousarray(total-contribution)
    keys = without.view('V16').reshape(-1)
    return float(np.isin(keys[ref_ids], keys[train_ids]).mean())
