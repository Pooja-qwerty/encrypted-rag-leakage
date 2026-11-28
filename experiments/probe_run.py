"""Frozen-attack transfer confirmation on fresh documents and natural targets.

All retrievals local. Attacker receives only issued ID results and own intents.
Human-written question evaluation remains outside this automated study.
"""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import shutil
import time

import numpy as np

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .probe_attack import exposure_corrected_associations, replay_prefixes
from .crypto import load_vector_secret_bytes, retrieve
from .probe_data import template_question, validate_bank
from .common import dump, sha, fair_predictions, derive_key

def prepare_world(pool, spec, index_per_topic=100, dimensions=128, probe_library=None):
    rng = np.random.default_rng(spec['seed'])
    source = pool['splits'][spec['split']]
    index = []
    for topic in spec['present']:
        if index_per_topic > len(source['index'][topic]):
            raise ValueError('Index sample exceeds held-out source pool')
        selected = rng.choice(len(source['index'][topic]), index_per_topic, replace=False)
        index.extend(dict(source['index'][topic][i]) for i in selected)
    probes = ([dict(r) for t in pool['topics'] for r in source['probes'][t]]
              if probe_library is None else [dict(r) for r in probe_library])
    targets = [dict(r) for t in pool['topics'] for r in source['targets'][t]]
    index = [index[i] for i in rng.permutation(len(index))]
    targets = [targets[i] for i in rng.permutation(len(targets))]
    for role, rows in [('c', index), ('p', probes), ('q', targets)]:
        for row in rows:
            row['id'] = role + '_' + rng.bytes(12).hex()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', min_df=2,
                                max_df=.95, max_features=12000, sublinear_tf=True)
    x = vectorizer.fit_transform([r['text'] for r in index])
    d = min(dimensions, x.shape[0] - 1, x.shape[1] - 1)
    if d < 2:
        raise ValueError('Insufficient embedding dimensions')
    projection = TruncatedSVD(n_components=d, n_iter=7, random_state=spec['seed'])
    index_vectors = normalize(projection.fit_transform(x))
    q = normalize(projection.transform(vectorizer.transform([r['text'] for r in probes + targets])))
    return index, probes, targets, index_vectors, q, {'dimensions': d, 'vocabulary': len(vectorizer.vocabulary_),
        'zero_query_vectors': int(np.sum(np.linalg.norm(q, axis=1) < 1e-10))}



BUDGETS = (0, 10, 20, 50, 100)
LENGTHS = (1, 4, 8, 16)
FAMILIES = ('excerpt', 'template', 'llm_authored')


def make_user_histories(target_topics, present, length, scenario, repeats=50, seed=401):
    """Pure/dominant-topic inference versus separately labeled current-topic task.

    For switches half the history is from each of two topics and truth is the
    final topic. Distinct target requests within every history, never duplicates.
    """
    if scenario not in ('pure', 'mixed25', 'switch') or length < 1:
        raise ValueError('Invalid history scenario')
    pools = {topic: np.flatnonzero(np.asarray(target_topics) == topic) for topic in present}
    if len(present) < 2 or any(len(pool) < length for pool in pools.values()):
        raise ValueError('Insufficient distinct target questions')
    rng = np.random.default_rng(seed)
    histories, truth = [], []
    for own in present:
        for _ in range(repeats):
            other = int(rng.choice([topic for topic in present if topic != own]))
            a = list(rng.permutation(pools[own])[:length]); b = iter(rng.permutation(pools[other])[:length])
            if scenario == 'pure':
                selected, label = a, own
            elif scenario == 'mixed25':
                selected = [int(next(b)) if (i + 1) % 4 == 0 else int(a[i]) for i in range(length)]
                label = own
            else:
                # Label current topic, not majority. H=1 is one request from it.
                selected = a[:length // 2] + [int(next(b)) for _ in range(length - length // 2)]
                label = other
            histories.append(selected); truth.append(label)
    return np.asarray(histories, dtype=int), np.asarray(truth, dtype=int)


def summarize(rows):
    fields = ('configuration', 'probe_source', 'strategy', 'scenario', 'aggregation', 'history_length', 'active_requests')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        cohorts = defaultdict(list)
        for row in group:
            cohorts[row['cohort']].append(row['accuracy'])
        values = [np.mean(v) for v in cohorts.values()]
        output.append({**dict(zip(fields, key)), 'accuracy_mean': float(np.mean(values)),
            'cohort_mean_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'cohorts': len(values), 'measurements': len(group),
            'cohort_means': {str(c): float(np.mean(v)) for c, v in cohorts.items()}})
    return output


def query_requirements(summary, threshold=.7):
    fields = ('configuration', 'probe_source', 'strategy', 'scenario', 'aggregation', 'history_length')
    groups = defaultdict(list)
    for row in summary:
        groups[tuple(row[field] for field in fields)].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        reached = [row['active_requests'] for row in rows if row['accuracy_mean'] >= threshold]
        output.append({**dict(zip(fields, key)), 'threshold': threshold,
            'first_tested_budget_reaching_threshold': min(reached) if reached else None,
            'maximum_tested_budget': max(row['active_requests'] for row in rows)})
    return output


def fit_and_freeze(view, path, orders):
    """No target logs, questions, truth or embeddings accepted at this boundary."""
    frozen = {}
    for order in orders:
        for strategy in ('static', 'adaptive'):
            prefixes = replay_prefixes(view, BUDGETS, strategy, seed=order)
            matrices = {budget: exposure_corrected_associations(prefix) for budget, prefix in prefixes.items()}
            dump(path / f'{strategy}_{order}_trace.json', {
                str(b): [r['query_id'] for r in p['probes']] for b, p in prefixes.items()})
            np.savez_compressed(path / f'{strategy}_{order}_associations.npz', **{str(b):m for b,m in matrices.items()})
            frozen[(order, strategy)] = matrices
    return frozen


def evaluate(frozen, record_ids, target_view, evaluator, path, repeats):
    positions = {cid: i for i, cid in enumerate(record_ids)}
    topics = evaluator['topics']; present = [topics.index(t) for t in evaluator['present']]
    target_rows = target_view['targets']
    target_topics = [topics.index(evaluator['target_topics'][r['query_id']]) for r in target_rows]
    histories = {}
    for length in LENGTHS:
        for scenario in ('pure', 'mixed25', 'switch'):
            histories[(length, scenario)] = make_user_histories(target_topics, present, length, scenario, repeats)
    dump(path / 'evaluator_histories.json', {f'{length}_{scenario}': {
        'histories': [[target_rows[i]['query_id'] for i in group] for group in indices], 'truth': truth.tolist(),
        'unique_unordered_histories': len({tuple(sorted(group)) for group in indices.tolist()})}
        for (length, scenario), (indices, truth) in histories.items()})
    results, errors = [], []
    for (order, strategy), matrices in frozen.items():
        for budget, matrix in matrices.items():
            query_scores = np.array([matrix[[positions[cid] for cid in r['chunk_ids']]].mean(axis=0) for r in target_rows])
            for (length, scenario), (indices, truth) in histories.items():
                aggregators = ('pooled', 'recent4') if scenario == 'switch' else ('pooled',)
                for aggregation in aggregators:
                    selected = indices[:, -4:] if aggregation == 'recent4' else indices
                    prediction = fair_predictions(query_scores[selected].mean(axis=1))
                    success = prediction[np.arange(len(truth)), truth]
                    metadata = {'order': order, 'strategy': strategy, 'active_requests': budget,
                        'history_length': length, 'scenario': scenario, 'aggregation': aggregation}
                    results.append({**metadata, 'accuracy': float(success.mean())})
                    # Per-topic error diagnostics at predeclared largest budget/history.
                    if budget == max(BUDGETS) and length == max(LENGTHS):
                        for topic in present:
                            mask = truth == topic
                            if not mask.any():
                                continue
                            errors.append({**metadata, 'topic': topics[topic], 'accuracy': float(success[mask].mean()),
                                'mean_prediction': prediction[mask].mean(axis=0).tolist()})
    dump(path / 'topic_errors.json', errors)
    return results


def run(dataset_path, output, key_count=3, orders=(1701, 1702, 1703), repeats=50, root_key=None):
    dataset_path, output = Path(dataset_path), Path(output)
    manifest = json.loads((dataset_path / 'manifest.json').read_text())
    if sha(dataset_path / 'dataset.json') != manifest['dataset_sha256'] or sha(dataset_path / 'question_bank.json') != manifest['question_bank_sha256']:
        raise ValueError('Frozen dataset/question hash mismatch')
    data = json.loads((dataset_path / 'dataset.json').read_text())
    bank = json.loads((dataset_path / 'question_bank.json').read_text()); validate_bank(bank)
    if key_count < 1 or repeats < 1 or not orders or len(set(orders)) != len(orders):
        raise ValueError('Invalid repetition settings')
    topics = data['topics']; output.mkdir(parents=True, exist_ok=False)
    code = tuple(str(p) for p in sorted(Path('experiments').glob('*.py')))
    protocol = {'study': 'Fresh-source and new-topic transfer confirmation', 'dataset_manifest': manifest,
        'question_provenance': bank['provenance'], 'key_count': key_count, 'orders': list(orders),
        'histories_per_topic': repeats, 'lengths': list(LENGTHS), 'budgets': list(BUDGETS),
        'families': list(FAMILIES), 'dimensions': 128, 'top_k': 3, 'threshold': .7,
        'source_hashes': {name:sha(name) for name in code},
        'rules': [
            'Protocol written before retrieving or fitting on new data. No attack coefficients tuned.',
            'Transfer to ten unused categories, not direct same-topic replication. Three source-disjoint cohorts.',
            'Two complementary five-topic worlds per cohort, 500 index records per world.',
            'Old selector and association code frozen by hash. Zero verified record labels for all active arms.',
            'Template and LLM questions share explicit facets; lengths differ by at most two whitespace tokens.',
            'Excerpt lengths exactly match paired LLM questions; meaning/specificity still not fully matched.',
            'Same index-only TF-IDF/LSA, key, corpus, target retrievals, and histories across all source/policy arms.',
            'No policy tuning against target labels. Fit boundary accepts own intents and issued IDs only.',
            'Attacker associations saved before target scoring. User histories do not update attacker knowledge.',
            'Selector sees no future responses; cached deterministic simulator counts selected retrieval requests.',
            'Keys/orders repeat measurements; summarize within cohort then across cohorts, not thousands of independent histories.',
            'All cohorts share a synthetic target bank; source independence does not imply independent query distributions.',
            '16 distinct targets/topic: pure H=16 repeats the same set, tracked explicitly; no history-level confidence intervals.',
            'Mixed25 replaces every fourth request with a different present topic; labels dominant topic.',
            'Switch task labels final topic after a half-history switch; compare pooled versus fixed last-four evidence separately.',
            '70% threshold means first TESTED aggregate budget, not guaranteed minimal or monotonic sample complexity.',
            'No human-written baseline. Shared assistant author can bias both probe and target questions.',
            'SDK fresh randomness prevents identical new retrieval runs. Exact replay uses saved ID tables.',
            'Plaintext controls plus three separately derived keys at Cloaked factor 1.5; keys are never exported.',
            'Known-label inference remains a separately evaluated passive reference; its label budget is not an active probe budget.']}
    dump(output / 'protocol.json', protocol)
    for name in code:
        shutil.copyfile(name, output / Path(name).name)
    root_key = load_vector_secret_bytes() if root_key is None else root_key
    rows, quality = [], []
    rng = np.random.default_rng(2026112802)
    for cohort in data['cohorts']:
        chosen = set(rng.choice(topics, len(topics)//2, replace=False).tolist())
        for half, present in enumerate(([t for t in topics if t in chosen], [t for t in topics if t not in chosen])):
            world = f'c{cohort["cohort"]}_half{half}'; ordinal = cohort['cohort'] * 2 + half
            started = time.monotonic()
            library = []
            for topic in topics:
                section = bank['topics'][topic]
                for i, (question, facet) in enumerate(zip(section['probes'], section['facets'])):
                    library.extend([
                        {**cohort['excerpt_probes'][topic][i], 'probe_source': 'excerpt'},
                        {'topic': topic, 'text': template_question(facet, len(question.split())), 'probe_source': 'template'},
                        {'topic': topic, 'text': question, 'probe_source': 'llm_authored'}])
            pool = {'topics': topics, 'splits': {'test': {'index': cohort['index'],
                'targets': {t:[{'topic':t, 'text':q} for q in bank['topics'][t]['targets']] for t in topics}}}}
            spec = {'seed': 2026112803 + ordinal, 'split': 'test', 'present': present}
            index, probes, targets, x, q, embedding = prepare_world(pool, spec,
                index_per_topic=manifest['index_per_topic'], probe_library=library)
            record_ids = [r['id'] for r in index]
            for config, key_index in [('plaintext', -1)] + [('cloaked_1.5', i) for i in range(key_count)]:
                path = output / 'worlds' / world / f'{config}_key{key_index}'; path.mkdir(parents=True)
                hits = asyncio.run(retrieve(x, q, record_ids, None if key_index < 0 else 1.5,
                    None if key_index < 0 else derive_key(root_key, 700000 + ordinal * key_count + key_index)))
                target_view = {'targets': [{'query_id':r['id'], 'chunk_ids':[record_ids[i] for i in indices]}
                    for r, indices in zip(targets, hits[len(probes):])]}
                evaluator = {'topics': topics, 'present': present, 'target_topics': {r['id']:r['topic'] for r in targets},
                    'record_topics': {r['id']:r['topic'] for r in index}}
                dump(path / 'target_view.json', target_view); dump(path / 'evaluator_only.json', evaluator)
                fitted = {}
                for family in FAMILIES:
                    family_path = path / family; family_path.mkdir()
                    view = {'topics': topics, 'record_ids': record_ids, 'probes': [
                        {'query_id':r['id'], 'probe_topic':r['topic'], 'chunk_ids':[record_ids[i] for i in indices]}
                        for r, indices in zip(probes, hits[:len(probes)]) if r['probe_source'] == family]}
                    dump(family_path / 'probe_view.json', view)
                    fitted[family] = fit_and_freeze(view, family_path, orders)
                # All source/policy/order/budget fits are now frozen for this retrieval table.
                for family, frozen in fitted.items():
                    result = evaluate(frozen, record_ids, target_view, evaluator, path / family, repeats)
                    rows.extend({'cohort':cohort['cohort'], 'world':world, 'key':key_index,
                        'configuration':config, 'probe_source':family, **r} for r in result)
                correct = np.array([[index[i]['topic'] == r['topic'] for i in indices]
                    for r, indices in zip(targets, hits[len(probes):])])
                mask = np.array([r['topic'] in present for r in targets])
                quality.append({'world':world, 'configuration':config, 'key':key_index,
                    'target_topic_precision_present':float(correct[mask].mean()), **embedding})
                print(f'Finished {world}/{config}/key{key_index}', flush=True)
            dump(output / 'runs.json', rows); summary = summarize(rows)
            dump(output / 'summary.json', summary); dump(output / 'query_requirements.json', query_requirements(summary))
            dump(output / 'retrieval_quality.json', quality)
            print(f'World {world} complete in {time.monotonic()-started:.1f}s', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('results/probing/dataset'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keys', type=int, default=3)
    args = parser.parse_args(); run(args.dataset, args.output, args.keys)
