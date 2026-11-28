"""Active topic associations and sequential query allocation using opaque IDs only."""
from collections import Counter
import numpy as np

def validate_probe_view(view):
    if set(view) != {'topics', 'record_ids', 'probes'}:
        raise ValueError('Unexpected probe-view fields')
    topics, records = view['topics'], view['record_ids']
    if len(topics) < 2 or len(set(topics)) != len(topics) or len(set(records)) != len(records):
        raise ValueError('Expected unique topics/record IDs')
    seen = set()
    record_set = set(records)
    for row in view['probes']:
        if set(row) != {'query_id', 'probe_topic', 'chunk_ids'} or row['probe_topic'] not in topics:
            raise ValueError('Invalid probe log fields')
        if row['query_id'] in seen or len(set(row['chunk_ids'])) != len(row['chunk_ids']) or not set(row['chunk_ids']) <= record_set:
            raise ValueError('Invalid probe query/returned IDs')
        seen.add(row['query_id'])


def exposure_corrected_associations(view):
    """Normalize by requests per intent before normalizing record evidence.

    Adaptive allocation changes sampling frequency. Raw counts would otherwise
    confuse the chosen allocation with independent evidence of topic prevalence.
    These remain noisy query-intent associations, not verified content labels.
    """
    validate_probe_view(view)
    topics, ids = view['topics'], view['record_ids']
    positions = {cid: i for i, cid in enumerate(ids)}
    counts = np.zeros((len(ids), len(topics)))
    exposures = np.zeros(len(topics))
    for row in view['probes']:
        topic = topics.index(row['probe_topic']); exposures[topic] += 1
        for cid in row['chunk_ids']:
            counts[positions[cid], topic] += 1
    rates = np.divide(counts, exposures, out=np.zeros_like(counts), where=exposures > 0)
    totals = rates.sum(axis=1, keepdims=True)
    return np.divide(rates, totals, out=np.zeros_like(rates), where=totals > 0)


def choose_next(candidates, observed, strategy='adaptive', seed=0):
    """UCB-style allocation: uncertainty + recent novelty + exploration.

    Weights are fixed in advance (all one); no test-label optimization.
    Within a topic the candidate order is seeded and fixed. Future ID coverage
    or retrieval results are NEVER used to score candidates.
    """
    validate_probe_view(observed)
    if strategy not in ('static', 'adaptive'):
        raise ValueError('Unknown selection strategy')
    if any(set(row) != {'query_id', 'probe_topic'} or row['probe_topic'] not in observed['topics'] for row in candidates):
        raise ValueError('Candidates may contain only own IDs and topic intent')
    if len({row['query_id'] for row in candidates}) != len(candidates):
        raise ValueError('Repeated candidate query IDs')
    candidate_ids = {row['query_id'] for row in candidates}
    if any(row['query_id'] not in candidate_ids for row in observed['probes']):
        raise ValueError('Response has no corresponding issued candidate')
    used = {row['query_id'] for row in observed['probes']}
    remaining = [row for row in candidates if row['query_id'] not in used]
    if not remaining:
        return None
    rng = np.random.default_rng(seed)
    topics = [observed['topics'][i] for i in rng.permutation(len(observed['topics']))]
    ordered = [candidates[i] for i in rng.permutation(len(candidates))]
    queues = {topic: [row for row in ordered if row['probe_topic'] == topic and row['query_id'] not in used] for topic in topics}
    counts = Counter(row['probe_topic'] for row in observed['probes'])
    available = [topic for topic in topics if queues[topic]]
    unseen = [topic for topic in available if counts[topic] == 0]
    if unseen:
        return queues[unseen[0]][0]
    if strategy == 'static':
        topic = min(available, key=lambda t: counts[t])
        return queues[topic][0]
    matrix = exposure_corrected_associations(observed)
    entropy = -np.sum(matrix * np.log(np.maximum(matrix, 1e-12)), axis=1) / np.log(len(topics))
    positions = {cid: i for i, cid in enumerate(observed['record_ids'])}
    priorities = {}
    for topic in available:
        responses = [row for row in observed['probes'] if row['probe_topic'] == topic]
        ids = {cid for row in responses for cid in row['chunk_ids']}
        uncertainty = float(np.mean([entropy[positions[cid]] for cid in ids])) if ids else 1.
        # Novelty of last issued response relative to ALL earlier issued responses.
        last = responses[-1]
        earlier = set()
        for row in observed['probes']:
            if row['query_id'] == last['query_id']:
                break
            earlier.update(row['chunk_ids'])
        new_fraction = len(set(last['chunk_ids']) - earlier) / max(1, len(last['chunk_ids']))
        exploration = np.sqrt(2 * np.log(len(used) + 1) / counts[topic])
        priorities[topic] = uncertainty + new_fraction + exploration
    topic = max(available, key=lambda t: priorities[t])
    return queues[topic][0]


def replay_prefixes(full_view, budgets, strategy='adaptive', seed=0):
    """Evaluator-side deterministic response replay; future results stay here."""
    validate_probe_view(full_view)
    if not budgets or min(budgets) < 0 or max(budgets) > len(full_view['probes']):
        raise ValueError('Invalid request budget')
    candidates = [{'query_id': row['query_id'], 'probe_topic': row['probe_topic']} for row in full_view['probes']]
    responses = {row['query_id']: row for row in full_view['probes']}
    observed = {**full_view, 'probes': []}
    prefixes = {0: {**observed, 'probes': []}} if 0 in budgets else {}
    for step in range(1, max(budgets) + 1):
        selected = choose_next(candidates, observed, strategy, seed)
        observed['probes'].append(responses[selected['query_id']])
        if step in budgets:
            prefixes[step] = {**observed, 'probes': list(observed['probes'])}
    return prefixes

