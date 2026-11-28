"""Prepare source-disjoint AG News vectors using cached pinned assets."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np


def source_hash(text):
    return hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def zipf_counts(size, classes=4):
    p = 1 / np.arange(1, classes + 1, dtype=float)
    p /= p.sum()
    counts = np.floor(size * p).astype(int)
    for i in np.argsort(-(size * p - counts))[:size - counts.sum()]:
        counts[i] += 1
    return counts


def load_records(assets):
    from datasets import load_from_disk
    dataset = load_from_disk(assets['dataset_path'])
    rows, pools, seen = [], {'train': {}, 'test': {}}, set()
    labels = dataset['train'].features['label'].names
    for split in ('train', 'test'):
        for i, record in enumerate(dataset[split]):
            h = source_hash(record['text'])
            if h in seen:
                continue
            seen.add(h)
            position = len(rows)
            rows.append({'source': f'{split}:{i}', 'hash': h, 'label': int(record['label']), 'text': record['text']})
            pools[split].setdefault(int(record['label']), []).append(position)
    return rows, pools, labels


def sample_run(rows, pools, size, query_count, auxiliary_count, seed):
    rng = np.random.default_rng(seed)
    counts = zipf_counts(size)
    database, auxiliary_reserve = [], {}
    for c, count in enumerate(counts):
        candidates = rng.permutation(pools['train'][c])
        # Fixed disjoint source pool: large enough for the independent Zipf draw.
        reserve = min(1000, len(candidates) // 5)
        auxiliary_reserve[c] = candidates[:reserve]
        available = candidates[reserve:]
        if count > len(available):
            raise ValueError(f'Class {c} has {len(available)} usable database sources, needs {count}')
        database.extend(available[:count])
    database = np.asarray(database, dtype=int)[rng.permutation(size)]
    query_pool = np.asarray([i for group in pools['test'].values() for i in group], dtype=int)
    if query_count > len(query_pool):
        raise ValueError('Too many queries for the held-out official test split')
    queries = rng.choice(query_pool, query_count, replace=False)
    auxiliary_counts = rng.multinomial(auxiliary_count, counts / size)
    auxiliary = []
    for c, count in enumerate(auxiliary_counts):
        if count > len(auxiliary_reserve[c]):
            raise ValueError('Auxiliary sample exceeds disjoint source reserve')
        auxiliary.extend(rng.choice(auxiliary_reserve[c], count, replace=False))
    known_positions = rng.choice(size, max(1, int(size * .01)), replace=False)
    ids = ['c_' + rng.bytes(12).hex() for _ in database]
    qids = ['q_' + rng.bytes(12).hex() for _ in queries]
    known = {ids[i]: int(rows[database[i]]['label']) for i in known_positions}
    return {'seed': seed, 'database_indices': database.tolist(), 'query_indices': queries.tolist(),
            'auxiliary_indices': [int(i) for i in auxiliary], 'record_ids': ids, 'query_ids': qids,
            'known_labels': known, 'estimated_proportions': (auxiliary_counts / auxiliary_count).tolist(),
            'database_counts': counts.tolist()}


def encode_required(rows, required, assets, root, batch_size=32, device='auto', max_length=512):
    import torch
    from filelock import FileLock
    from sentence_transformers import SentenceTransformer
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dataset_hash = hashlib.sha256(''.join(r['hash'] for r in rows).encode()).hexdigest()
    config = {'model_revision': assets['model_revision'], 'dataset_hash': dataset_hash,
              'max_length': max_length, 'prompt': '', 'normalized': True, 'precision': 'float32'}
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    cache = root / 'embeddings' / tag; cache.mkdir(parents=True, exist_ok=True)
    matrix_path, flags_path = cache / 'vectors.npy', cache / 'encoded.npy'
    with FileLock(str(cache / 'encode.lock')):
        if not matrix_path.exists():
            matrix = np.lib.format.open_memmap(matrix_path, mode='w+', dtype='float32', shape=(len(rows), 768))
            matrix.flush()
            np.save(flags_path, np.zeros(len(rows), dtype=bool))
        matrix = np.load(matrix_path, mmap_mode='r+')
        flags = np.load(flags_path)
        todo = [i for i in required if not flags[i]]
        if todo:
            print(f'Encoding {len(todo)} uncached documents with BGE on {device}; cache is resumable', flush=True)
            model = SentenceTransformer(assets['model_path'], device=device, local_files_only=True)
            model.max_seq_length = max_length
            start = time.monotonic()
            for offset in range(0, len(todo), batch_size):
                selected = todo[offset:offset + batch_size]
                vectors = model.encode([rows[i]['text'] for i in selected], batch_size=batch_size,
                    convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False, prompt='')
                if vectors.shape != (len(selected), 768) or not np.isfinite(vectors).all():
                    raise ValueError('Unexpected BGE embeddings')
                matrix[selected] = vectors
                matrix.flush()
                flags[selected] = True
                # Atomic flags update: never mark an unflushed vector complete.
                temporary = cache / 'encoded.tmp.npy'; np.save(temporary, flags); temporary.replace(flags_path)
                if offset == 0 or (offset // batch_size) % 20 == 0 or offset + batch_size >= len(todo):
                    print(f'Encoded {min(offset + batch_size, len(todo))}/{len(todo)} in {time.monotonic()-start:.1f}s', flush=True)
            del model
        (cache / 'config.json').write_text(json.dumps({**config, 'last_device': device}, indent=2) + '\n')
    return np.load(matrix_path, mmap_mode='r'), {**config, 'device': device, 'batch_size': batch_size}


def prepare(output, assets_root='data/model_cache', records=52010, queries=2000, seeds=tuple(range(10)),
            auxiliary=1000, batch_size=32, device='auto', max_length=512):
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['HF_DATASETS_OFFLINE'] = '1'
    root, output = Path(assets_root).resolve(), Path(output)
    assets = json.loads((root / 'assets.json').read_text())
    if output.exists():
        raise FileExistsError('Use an unused prepared-workload directory; embedding cache can still resume')
    if records < 100 or queries < 1 or auxiliary < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid preparation sizes/seeds')
    rows, pools, topics = load_records(assets)
    selections = [sample_run(rows, pools, records, queries, auxiliary, seed) for seed in seeds]
    required = sorted({i for run in selections for i in run['database_indices'] + run['query_indices']})
    vectors, encoding = encode_required(rows, required, assets, root, batch_size, device, max_length)
    output.mkdir(parents=True)
    manifest = {'method_reference': 'https://arxiv.org/abs/2611.27174v1', 'dataset': 'AG News', 'records': records,
        'queries': queries, 'seeds': list(seeds), 'auxiliary_labels': auxiliary, 'known_fraction': .01,
        'zipf_exponent': 1., 'topics': topics, 'assets': assets, 'encoding': encoding,
        'versions': {n: version(n) for n in ('torch', 'sentence-transformers', 'datasets', 'numpy')},
        'assumptions': ['The paper does not supply exact split fractions, source row IDs, random seeds, query prompts, '
                        'or truncation settings. We use official train sources for database/auxiliary and official test for queries.',
                        'Normalized-whitespace/casefold exact-text duplicates removed globally, preserving first occurrence.',
                        'Reserve up to 1000 train sources per class before database sampling; independent auxiliary labels '
                        'are sampled without replacement from this reserve according to Zipf database proportions.',
                        'Zipf ranks follow official class index order. BGE uses no instruction prompt and max length 512 '
                        'unless explicitly changed. These choices are assumptions, not claimed author settings.'], 'runs': []}
    for selected in selections:
        path = output / f'seed_{selected["seed"]:03d}'; path.mkdir()
        database, query = selected['database_indices'], selected['query_indices']
        for a, b in [(database, query), (database, selected['auxiliary_indices']), (query, selected['auxiliary_indices'])]:
            if {rows[i]['hash'] for i in a} & {rows[i]['hash'] for i in b}:
                raise AssertionError('Source overlap')
        np.savez_compressed(path / 'vectors.npz', database=vectors[database], queries=vectors[query])
        truth = {'record_topics': {cid: rows[i]['label'] for cid, i in zip(selected['record_ids'], database)},
                 'query_topics': {qid: rows[i]['label'] for qid, i in zip(selected['query_ids'], query)},
                 'database_sources': [rows[i]['source'] for i in database],
                 'query_sources': [rows[i]['source'] for i in query],
                 'auxiliary_sources': [rows[i]['source'] for i in selected['auxiliary_indices']]}
        (path / 'evaluator_only.json').write_text(json.dumps(truth, indent=2) + '\n')
        (path / 'selection.json').write_text(json.dumps(selected, indent=2) + '\n')
        manifest['runs'].append({'seed': selected['seed'], 'path': path.name,
            'vectors_sha256': hashlib.sha256((path / 'vectors.npz').read_bytes()).hexdigest(),
            'selection_sha256': hashlib.sha256((path / 'selection.json').read_bytes()).hexdigest()})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copyfile(__file__, output / 'prepare_snapshot.py')
    print(f'Prepared {len(seeds)} AG News workload(s): {records} database / {queries} queries, 768 dimensions', flush=True)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path); p.add_argument('--assets', default='data/model_cache')
    p.add_argument('--records', type=int, default=52010); p.add_argument('--queries', type=int, default=2000)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--auxiliary', type=int, default=1000); p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='auto'); p.add_argument('--max-length', type=int, default=512)
    a = p.parse_args()
    prepare(a.output, a.assets, a.records, a.queries, a.seeds, a.auxiliary, a.batch_size, a.device, a.max_length)
