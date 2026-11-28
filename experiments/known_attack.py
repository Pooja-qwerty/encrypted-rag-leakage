"""Infer topic evidence from co-retrieved IDs and disclosed record labels.

Algorithm source and implementation choices are documented in REFERENCES.md.
No corpus, embedding model, encryption key, or evaluator imports.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans

@dataclass
class AccessGraph:
    ids: list
    weights: sparse.csr_matrix
    normalized: sparse.csr_matrix
    positive: np.ndarray
    frequency: np.ndarray


def validate_view(view):
    if set(view) != {'topics', 'queries'}:
        raise ValueError('Expected ID-only topics/queries view')
    if len(view['topics']) < 2 or len(set(view['topics'])) != len(view['topics']):
        raise ValueError('Expected distinct candidate categories')
    seen = set()
    for row in view['queries']:
        if set(row) != {'query_id', 'record_ids'} or row['query_id'] in seen or not row['record_ids']:
            raise ValueError('Unexpected query fields, duplicate query, or empty retrieval')
        if len(set(row['record_ids'])) != len(row['record_ids']) or any(not isinstance(cid, str) for cid in row['record_ids']):
            raise ValueError('Returned IDs must be distinct strings')
        seen.add(row['query_id'])


def build_graph(view):
    validate_view(view)
    ids = sorted({cid for row in view['queries'] for cid in row['record_ids']})
    positions = {cid: i for i, cid in enumerate(ids)}
    rows, cols = [], []
    for q, row in enumerate(view['queries']):
        for cid in row['record_ids']:
            rows.append(q); cols.append(positions[cid])
    incidence = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                  shape=(len(view['queries']), len(ids)))
    frequency = np.asarray(incidence.sum(axis=0)).ravel().astype(float)
    overlap = (incidence.T @ incidence).tocoo()
    mask = overlap.row != overlap.col
    rr, cc, counts = overlap.row[mask], overlap.col[mask], overlap.data[mask]
    denominator = frequency[rr] + frequency[cc] - counts
    weights = sparse.csr_matrix((counts / denominator, (rr, cc)), shape=(len(ids), len(ids)))
    weights.sort_indices()
    degrees = np.asarray(weights.sum(axis=1)).ravel()
    inverse = np.divide(1., np.sqrt(degrees), out=np.zeros_like(degrees), where=degrees > 1e-12)
    normalized = sparse.diags(inverse) @ weights @ sparse.diags(inverse)
    return AccessGraph(ids, weights, normalized.tocsr(), np.flatnonzero(degrees > 1e-12), frequency)


def spectral_coordinates(graph, dimensions, seed=0, tolerance=1e-6):
    indices = graph.positive
    if len(indices) < 2:
        return None
    matrix = graph.normalized[indices][:, indices]
    p = min(dimensions, len(indices) - 1)
    if len(indices) <= 64:
        values, vectors = np.linalg.eigh(matrix.toarray())
        vectors = vectors[:, np.argsort(values)[::-1][:p]]
    else:
        values, vectors = eigsh(matrix, k=p, which='LA', tol=tolerance,
                               v0=np.random.default_rng(seed).normal(size=len(indices)), maxiter=10000)
        vectors = vectors[:, np.argsort(values)[::-1]]
    return vectors


def row_normalize(matrix):
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)


def spectral_groups(graph, coordinates, classes, dimensions, seed=0, n_init=10):
    if coordinates is None or len(graph.positive) < classes:
        return None
    features = row_normalize(coordinates[:, :min(dimensions, coordinates.shape[1])])
    groups = np.full(len(graph.ids), -1, dtype=int)
    groups[graph.positive] = KMeans(n_clusters=classes, n_init=n_init, random_state=seed).fit_predict(features)
    return groups


def anchor_matrix(graph, known, classes):
    if any(not isinstance(t, (int, np.integer)) or not 0 <= t < classes for t in known.values()):
        raise ValueError('Invalid disclosed labels')
    matrix = np.zeros((len(graph.ids), classes))
    mask = np.zeros(len(graph.ids), dtype=bool)
    for i, cid in enumerate(graph.ids):
        if cid in known:
            matrix[i, int(known[cid])] = 1; mask[i] = True
    return matrix, mask


def propagate(graph, anchors, anchored, alpha=.95, restart=True, random_walk=False,
              tolerance=1e-5, iterations=500):
    if not 0 < alpha < 1 or iterations < 1:
        raise ValueError('Invalid propagation parameters')
    transition = graph.normalized
    if random_walk:
        degree = np.asarray(graph.weights.sum(axis=1)).ravel()
        inverse = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
        transition = sparse.diags(inverse) @ graph.weights
    scores = anchors.copy()
    relative = None
    for iteration in range(iterations):
        updated = transition @ scores
        if restart:
            updated = alpha * updated + (1 - alpha) * anchors
        updated[anchored] = anchors[anchored]
        relative = float(np.linalg.norm(updated - scores) / max(np.linalg.norm(scores), 1e-12))
        scores = updated
        if relative < tolerance:
            break
    return scores, {'iterations': iteration + 1, 'relative_change': relative, 'converged': relative < tolerance}


def class_mass_normalize(scores):
    mass = scores.sum(axis=0, keepdims=True)
    return np.divide(scores, mass, out=np.zeros_like(scores), where=mass > 0)


def group_votes(groups, anchors, anchored, classes, smoothing=1.):
    result = np.zeros_like(anchors)
    if groups is None:
        return result
    for group in np.unique(groups[groups >= 0]):
        members = groups == group
        votes = anchors[members & anchored].sum(axis=0)
        if votes.sum() > 0:
            result[members] = (votes + smoothing) / (votes.sum() + smoothing * classes)
    return result


def predict_scores(scores):
    return np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), -1).astype(int)


def known_scores(graph, known, classes, groups=None, alpha=.95, gamma=.25, smoothing=1.):
    """Preserve pre-argmax evidence for the confidence-aware extension.

    Values follow the existing Known implementation; they are not calibrated
    probabilities. Keep this separate so the paper baseline remains unchanged.
    """
    anchors, anchored = anchor_matrix(graph, known, classes)
    raw, diagnostic = propagate(graph, anchors, anchored, alpha=alpha)
    mass_normalized = class_mass_normalize(raw)
    totals = mass_normalized.sum(axis=1, keepdims=True)
    rows = np.divide(mass_normalized, totals, out=np.zeros_like(mass_normalized), where=totals > 0)
    grouped = group_votes(groups, anchors, anchored, classes, smoothing)
    combined = mass_normalized if groups is None else (1 - gamma) * rows + gamma * grouped
    return {'known': combined, 'propagation': mass_normalized,
            'group': grouped}, diagnostic


def complete_labels(graph, provisional, classes):
    labels = np.asarray(provisional, dtype=int).copy()
    if len(labels) != len(graph.ids) or np.any(labels >= classes) or np.any(labels < -1):
        raise ValueError('Invalid provisional labels')
    # Interpretation of Section VI-C: fallback majority is computed before the
    # shared completion procedure. This ambiguity is recorded in the protocol.
    initial = labels[labels >= 0]
    fallback = int(np.bincount(initial, minlength=classes).argmax()) if len(initial) else 0
    rounds = 0
    while np.any(labels < 0):
        onehot = np.zeros((len(labels), classes))
        valid = np.flatnonzero(labels >= 0); onehot[valid, labels[valid]] = 1
        votes = graph.weights @ onehot
        assign = (labels < 0) & (votes.max(axis=1) > 0)
        if not assign.any():
            break
        labels[assign] = votes[assign].argmax(axis=1)
        rounds += 1
    fallback_count = int(np.sum(labels < 0)); labels[labels < 0] = fallback
    return labels, {'completion_rounds': rounds, 'fallback_count': fallback_count, 'fallback_class': fallback}


def normalize_evidence(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Expected finite nonnegative class evidence')
    totals = values.sum(axis=1, keepdims=True)
    return np.divide(values, totals, out=np.full_like(values, 1 / values.shape[1]), where=totals > 0)


def fit_known(graph, known, classes, groups):
    """Return matched hard/soft record evidence using exactly the same anchors."""
    scores, diagnostics = known_scores(graph, known, classes, groups)
    anchors, anchored = anchor_matrix(graph, known, classes)
    raw = scores['known']
    provisional = predict_scores(raw)
    provisional[anchored] = anchors[anchored].argmax(axis=1)
    hard, completion = complete_labels(graph, provisional, classes)
    soft = normalize_evidence(raw)
    soft[anchored] = anchors[anchored]
    onehot = np.eye(classes)[hard]
    return {'hard': onehot, 'soft': soft}, {**diagnostics, **completion,
        'uniform_no_evidence_records': int(np.sum(raw.sum(axis=1) == 0))}


def query_evidence(view, graph, records):
    positions = {cid: i for i, cid in enumerate(graph.ids)}
    return {row['query_id']: records[[positions[cid] for cid in row['record_ids']]].mean(axis=0)
            for row in view['queries']}


def history_evidence(queries, histories):
    """Histories contain IDs only. Fit is frozen before this function runs."""
    rows = []
    for history in histories:
        if not history or len(history) != len(set(history)) or not set(history) <= queries.keys():
            raise ValueError('Expected distinct known query IDs in each history')
        rows.append(np.mean([queries[qid] for qid in history], axis=0))
    return np.asarray(rows)

