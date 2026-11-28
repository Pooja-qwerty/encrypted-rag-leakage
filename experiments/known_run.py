"""Compare hard and soft known-label inference using fixed ID-only logs."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from .common import dump, sha, fair_predictions
from .known_attack import build_graph, spectral_coordinates, spectral_groups, fit_known, query_evidence

def exact_topk(database, queries, record_ids, k=100, block_size=64):
    if not 1 <= k <= len(database):
        raise ValueError('Invalid retrieval size')
    if not np.isfinite(database).all() or not np.isfinite(queries).all():
        raise ValueError('Nonfinite embeddings')
    for vectors in (database, queries):
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=2e-5):
            raise ValueError('Expected L2-normalized BGE embeddings')
    rank = np.argsort(np.argsort(record_ids))
    output = []
    for start in range(0, len(queries), block_size):
        scores = queries[start:start + block_size] @ database.T
        indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        selected_scores = np.take_along_axis(scores, indices, axis=1)
        boundary = selected_scores.min(axis=1, keepdims=True)
        ambiguous = (scores == boundary).sum(axis=1) > (selected_scores == boundary).sum(axis=1)
        for row in np.flatnonzero(ambiguous):
            better = np.flatnonzero(scores[row] > boundary[row, 0])
            tied = np.flatnonzero(scores[row] == boundary[row, 0])
            tied = tied[np.argsort(rank[tied])]
            indices[row] = np.concatenate([better, tied[:k - len(better)]])
        selected_scores = np.take_along_axis(scores, indices, axis=1)
        ordering = np.lexsort((rank[indices], -selected_scores), axis=1)
        output.extend(np.take_along_axis(indices, ordering, axis=1).tolist())
    return output


def nested_labels(known, fraction, maximum_fraction, seed):
    if not 0 <= fraction <= maximum_fraction or maximum_fraction <= 0:
        raise ValueError('Fraction exceeds supplied label budget')
    order = np.random.default_rng(seed + 83001).permutation(sorted(known))
    count = int(round(len(known) * fraction / maximum_fraction))
    return {str(cid): known[str(cid)] for cid in order[:count]}


def score_records(scores, truth):
    selected = scores[np.arange(len(truth)), truth]
    predicted = fair_predictions(scores)
    return {'accuracy': float(predicted[np.arange(len(truth)), truth].mean()),
            'brier': float(np.mean(np.sum((scores - np.eye(scores.shape[1])[truth]) ** 2, axis=1))),
            'nll': float(-np.log(np.maximum(selected, 1e-12)).mean())}


def evaluate_frozen(path, evaluator, original_known, lengths, repeats, seed):
    """Evaluator constructs synthetic pure-topic histories after predictions freeze."""
    frozen = np.load(path / 'evidence.npz', allow_pickle=False)
    meta = json.loads((path / 'predictions.json').read_text())
    ids, qids = meta['record_ids'], meta['query_ids']
    keep = np.array([cid not in original_known for cid in ids])
    truth = np.array([evaluator['record_topics'][cid] for cid in ids])[keep]
    query_truth = np.array([evaluator['query_topics'][qid] for qid in qids])
    classes = frozen['soft_records'].shape[1]
    rng = np.random.default_rng(seed + 93001)
    histories, history_truth = {}, {}
    for length in lengths:
        groups, labels = [], []
        for topic in range(classes):
            pool = np.flatnonzero(query_truth == topic)
            if length > len(pool):
                raise ValueError('History exceeds available distinct topic queries')
            for _ in range(repeats):
                groups.append(rng.choice(pool, length, replace=False).tolist()); labels.append(topic)
        histories[length], history_truth[length] = groups, np.array(labels)
    dump(path / 'evaluation_histories.json', {
        str(h): {'histories': [[qids[i] for i in group] for group in groups],
                 'topics': history_truth[h].tolist()} for h, groups in histories.items()})
    rows = []
    for method in ('hard', 'soft'):
        record_metrics = score_records(frozen[method + '_records'][keep], truth)
        queries = frozen[method + '_queries']
        for length, groups in histories.items():
            values = np.array([queries[group].mean(axis=0) for group in groups])
            labels = history_truth[length]
            metrics = score_records(values, labels)
            rows.append({'method': method, 'history_length': length,
                         'history_accuracy': metrics['accuracy'],
                         'history_brier': metrics['brier'], 'history_nll': metrics['nll'],
                         **{'record_' + key: value for key, value in record_metrics.items()},
                         'query_accuracy': score_records(queries, query_truth)['accuracy'],
                         'scored_records': int(keep.sum()), 'histories': len(groups)})
    return rows


def run(logs, prepared, output, seeds=(0, 1, 2), fractions=(0., .001, .005, .01),
        lengths=(1, 2, 4, 8, 16, 32), repeats=100):
    logs, prepared, output = Path(logs), Path(prepared), Path(output)
    if not seeds or not fractions or not lengths or repeats < 1 or min(lengths) < 1:
        raise ValueError('Invalid study sizes')
    source_protocol = json.loads((logs / 'protocol.json').read_text())
    maximum_fraction = source_protocol['known_fraction']
    if min(fractions) < 0 or max(fractions) > maximum_fraction:
        raise ValueError('Use only subsets of the previously disclosed labels')
    output.mkdir(parents=True, exist_ok=False)
    protocol = {'study': 'Known-label inference: hard versus soft evidence', 'seeds': list(seeds),
        'fractions': list(fractions), 'history_lengths': list(lengths), 'histories_per_topic': repeats,
        'source_logs': str(logs.resolve()), 'prepared': str(prepared.resolve()),
        'source_protocol_sha256': sha(logs / 'protocol.json'),
        'known_dimensions': source_protocol['known_spectral_dimensions'],
        'eigensolver_dimensions': source_protocol['spectral_dimensions'],
        'rules': [
            'Frozen protocol; no fitting or hyperparameter search against evaluator labels.',
            'Each label budget is a nested uniform subset of the original disclosed 1%, including unobserved IDs.',
            'Same graph, grouping, anchors, and fusion for hard and soft; only retain scores instead of argmax.',
            'Soft rows normalized to sum one; no-evidence rows uniform; anchors one-hot. No calibration claim.',
            'Hard comparator retains original paper completion/fallback. Fair random ties for both methods.',
            'All record metrics exclude the entire original 1% at every smaller budget for a fixed evaluation set.',
            'All 2000 query logs build the graph: transductive, not an unseen-query/generalization evaluation.',
            'Histories synthetic pure-topic groups; queries distinct within a history but reused across histories.',
            'H=1 histories class-balanced subsamples; query accuracy uses all observed queries.',
            'Across-seed SD is descriptive; overlapping histories are not independent trials.',
            'NLL uses 1e-12 clipping; Brier/NLL are diagnostics of uncalibrated normalized evidence.'],
        'source_hashes': {name: sha(name) for name in ('experiments/known_attack.py', 'experiments/known_run.py', 'experiments/common.py')}}
    dump(output / 'protocol.json', protocol)
    for name in protocol['source_hashes']:
        shutil.copyfile(name, output / Path(name).name)
    all_rows = []
    for seed in seeds:
        source = logs / f'seed_{seed:03d}'
        view = json.loads((source / 'access_view.json').read_text())
        known = json.loads((source / 'known_auxiliary.json').read_text())['known_labels']
        seed_path = output / f'seed_{seed:03d}'; seed_path.mkdir()
        dump(seed_path / 'inputs.json', {'access_view_sha256': sha(source / 'access_view.json'),
            'known_auxiliary_sha256': sha(source / 'known_auxiliary.json')})
        graph = build_graph(view)
        coordinates = spectral_coordinates(graph, protocol['eigensolver_dimensions'], seed)
        groups = spectral_groups(graph, coordinates, len(view['topics']), protocol['known_dimensions'], seed)
        qids = [q['query_id'] for q in view['queries']]
        # Fit/save EVERY fraction before opening any evaluator labels for this seed.
        for fraction in fractions:
            path = seed_path / f'labels_{fraction:g}'; path.mkdir()
            auxiliary = nested_labels(known, fraction, maximum_fraction, seed)
            records, diagnostic = fit_known(graph, auxiliary, len(view['topics']), groups)
            arrays = {}
            for method, evidence in records.items():
                queries = query_evidence(view, graph, evidence)
                arrays[method + '_records'] = evidence
                arrays[method + '_queries'] = np.array([queries[qid] for qid in qids])
            np.savez_compressed(path / 'evidence.npz', **arrays)
            dump(path / 'predictions.json', {'record_ids': graph.ids, 'query_ids': qids,
                'known_labels': auxiliary, 'diagnostics': diagnostic})
            print(f'Seed {seed}, labels {fraction:g}: frozen evidence ({len(auxiliary)} labels)', flush=True)
        truth_path = prepared / f'seed_{seed:03d}' / 'evaluator_only.json'
        dump(seed_path / 'evaluator_provenance.json', {'sha256': sha(truth_path)})
        evaluator = json.loads(truth_path.read_text())
        for fraction in fractions:
            rows = evaluate_frozen(seed_path / f'labels_{fraction:g}', evaluator, known, lengths, repeats, seed)
            all_rows.extend({'seed': seed, 'known_fraction': fraction, **row} for row in rows)
        dump(output / 'runs.json', all_rows)
        summary = []
        metrics = ('history_accuracy', 'history_brier', 'history_nll', 'query_accuracy', 'record_accuracy', 'record_brier', 'record_nll')
        for fraction in fractions:
            for method in ('hard', 'soft'):
                for length in lengths:
                    matching = [r for r in all_rows if r['known_fraction'] == fraction and r['method'] == method and r['history_length'] == length]
                    summary.append({'known_fraction': fraction, 'method': method, 'history_length': length,
                        'seeds_completed': len(matching), **{metric + suffix: float(function([r[metric] for r in matching]))
                            for metric in metrics for suffix, function in [('_mean', np.mean), ('_std', np.std)]}})
        dump(output / 'summary.json', summary)
        print(f'Seed {seed} scored; results saved', flush=True)
    return summary



def prepare_logs(prepared, output, seeds, k=100):
    prepared, output = Path(prepared), Path(output)
    manifest = json.loads((prepared / 'manifest.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    dump(output / 'protocol.json', {'known_fraction': manifest['known_fraction'],
        'known_spectral_dimensions': 4, 'spectral_dimensions': 16,
        'prepared_manifest_sha256': sha(prepared / 'manifest.json'), 'top_k': k})
    for metadata in manifest['runs']:
        seed = metadata['seed']
        if seed not in seeds:
            continue
        source = prepared / metadata['path']
        if sha(source/'vectors.npz') != metadata['vectors_sha256'] or sha(source/'selection.json') != metadata['selection_sha256']:
            raise ValueError('Prepared workload hash mismatch')
        selected = json.loads((source/'selection.json').read_text())
        vectors = np.load(source/'vectors.npz', allow_pickle=False)
        hits = exact_topk(vectors['database'], vectors['queries'], selected['record_ids'], k)
        path = output / metadata['path']; path.mkdir()
        dump(path/'access_view.json', {'topics':manifest['topics'], 'queries':[
            {'query_id':qid,'record_ids':[selected['record_ids'][i] for i in row]}
            for qid,row in zip(selected['query_ids'],hits)]})
        dump(path/'known_auxiliary.json', {'known_labels':selected['known_labels']})
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('results/known/prepared'))
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--fractions', type=float, nargs='+', default=[0,.001,.005,.01])
    parser.add_argument('--lengths', type=int, nargs='+', default=[1,2,4,8,16,32])
    args = parser.parse_args()
    logs = args.logs or prepare_logs(args.prepared, args.output.with_name(args.output.name+'_logs'), args.seeds)
    run(logs, args.prepared, args.output, args.seeds, args.fractions, args.lengths)
