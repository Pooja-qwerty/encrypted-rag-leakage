"""Fresh, offline 20 Newsgroups cohorts with a frozen public question bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.datasets import fetch_20newsgroups

from .common import canonical, clean_body, digest, probe_from_body, shingles
from .common import dump, sha


def prior_sources(paths):
    sources, chunks, prior_topics = set(), set(), set()
    def visit(value):
        if isinstance(value, dict):
            if 'source_hash' in value:
                sources.add(value['source_hash'])
                if 'text' in value:
                    chunks.add(digest(canonical(value['text'])))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    for path in paths:
        value = json.loads(Path(path).read_text())
        sources.update(value.get('source_hashes', []))
        chunks.update(value.get('chunk_hashes', []))
        prior_topics.update(value.get('topics', [])); visit(value)
    return sources, chunks, prior_topics


def template_question(facet, length):
    forms = [f'What should I know about {facet}?',
        f'Could you explain {facet} and the main practical issues involved?',
        f'What are common issues involving {facet}, and how do people handle them?',
        f'How can someone understand {facet} and compare the options people commonly discuss?']
    return min(forms, key=lambda value: abs(len(value.split()) - length))


def validate_bank(bank):
    all_questions = []
    for topic, rows in bank['topics'].items():
        if set(rows) != {'facets', 'probes', 'targets'} or len(rows['probes']) != 10 or len(rows['facets']) != 10 or len(rows['targets']) < 16:
            raise ValueError(f'Invalid bank for {topic}')
        all_questions.extend(rows['probes'] + rows['targets'])
        for facet, question in zip(rows['facets'], rows['probes']):
            if abs(len(template_question(facet, len(question.split())).split()) - len(question.split())) > 2:
                raise ValueError(f'Template length mismatch for {topic}')
    fingerprints = [canonical(question) for question in all_questions]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError('Question texts overlap across probe/target roles')
    probe_parts = set().union(*(shingles(q, 8) for row in bank['topics'].values() for q in row['probes']))
    if any(probe_parts & shingles(q, 8) for row in bank['topics'].values() for q in row['targets']):
        raise ValueError('Probe and target questions share an eight-word phrase')


def build(output, bank_path='data/confirmation_questions_v1.json', cache='data/public_cache',
          cohorts=3, index_per_topic=100, seed=2026112801, prior_paths=None):
    output, bank_path = Path(output), Path(bank_path)
    if output.exists() or cohorts < 1 or index_per_topic < 1:
        raise ValueError('Use a fresh output directory and positive sample sizes')
    bank = json.loads(bank_path.read_text()); validate_bank(bank)
    paths = ([Path('data/source_exclusions.json')] if prior_paths is None else [Path(path) for path in prior_paths])
    if not paths:
        raise ValueError('Prior artifact inventory required to establish freshness')
    used, prior_chunks, prior_topics = prior_sources(paths)
    topics = list(bank['topics'])
    if set(topics) & prior_topics:
        raise ValueError('Confirmation categories must be previously unused')
    raw = fetch_20newsgroups(data_home=cache, subset='all', remove=('headers', 'footers', 'quotes'), download_if_missing=False)
    candidates, seen, chunks, rejects = {t: [] for t in topics}, set(used), set(prior_chunks), Counter()
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(raw.data)):
        topic = raw.target_names[raw.target[i]]
        if topic not in candidates:
            continue
        body = clean_body(raw.data[i]); source_hash = digest(canonical(body))
        excerpt = probe_from_body(body); text = ' '.join(body.split()[:200]); chunk_hash = digest(canonical(text))
        if source_hash in seen or chunk_hash in chunks or len(body.split()) < 40 or excerpt is None:
            rejects['duplicate_or_ineligible'] += 1; continue
        seen.add(source_hash); chunks.add(chunk_hash)
        candidates[topic].append({'source_hash': source_hash, 'topic': topic, 'text': text, 'excerpt': excerpt})
    fresh = [{'cohort': i, 'index': {}, 'excerpt_probes': {}} for i in range(cohorts)]
    occupied = set()
    for topic in topics:
        count = cohorts * index_per_topic
        if len(candidates[topic]) < count + cohorts * 10:
            raise ValueError(f'Insufficient unseen documents for {topic}')
        for cohort in range(cohorts):
            rows = candidates[topic][cohort*index_per_topic:(cohort+1)*index_per_topic]
            fresh[cohort]['index'][topic] = [{k:r[k] for k in ('source_hash', 'topic', 'text')} for r in rows]
            for row in rows:
                occupied.update(shingles(row['text']))
    query_hashes = set()
    for topic in topics:
        cursor = iter(candidates[topic][cohorts*index_per_topic:])
        for cohort in fresh:
            selected = []
            for row in cursor:
                length = len(bank['topics'][topic]['probes'][len(selected)].split())
                text = ' '.join(row['excerpt'].split()[:length])
                if len(text.split()) != length or shingles(text) & occupied or digest(canonical(text)) in query_hashes:
                    rejects['excerpt_overlap_or_length'] += 1; continue
                selected.append({'source_hash': row['source_hash'], 'topic': topic, 'text': text})
                occupied.update(shingles(text)); query_hashes.add(digest(canonical(text)))
                if len(selected) == 10:
                    break
            if len(selected) != 10:
                raise ValueError(f'Insufficient length-matched held-out excerpts for {topic}')
            cohort['excerpt_probes'][topic] = selected
    selected_hashes = [row['source_hash'] for cohort in fresh for role in ('index', 'excerpt_probes')
                       for rows in cohort[role].values() for row in rows]
    if len(selected_hashes) != len(set(selected_hashes)) or set(selected_hashes) & used:
        raise AssertionError('Fresh source role/cohort overlap')
    output.mkdir(parents=True)
    dump(output / 'dataset.json', {'topics': topics, 'cohorts': fresh})
    shutil.copyfile(bank_path, output / 'question_bank.json'); shutil.copyfile(__file__, output / 'builder_snapshot.py')
    dump(output / 'manifest.json', {'seed': seed, 'cohorts': cohorts, 'index_per_topic': index_per_topic,
        'sources': len(selected_hashes), 'excluded_prior_sources': len(used), 'rejections': dict(rejects),
        'dataset_sha256': sha(output / 'dataset.json'), 'question_bank_sha256': sha(bank_path),
        'builder_sha256': sha(__file__), 'prior_artifacts': {str(p):sha(p) for p in paths},
        'limits': 'Previously unused topic set: transfer plus fresh-source test, not same-topic replication. '
                  'Source hashes disjoint from inventoried old artifacts and across new cohorts/roles. '
                  'Exact duplicate bodies/chunks and 12-word index/probe overlap filtered; semantic/thread overlap may remain. '
                  'Three cohort banks shared by paired complementary worlds; keys/orders are repeated measurements. '
                  'Question banks share an assistant author; no human-written or independently authored control.'})
    print(f'Built {len(fresh)} disjoint cohorts from {len(selected_hashes)} previously unused sources', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/probing/dataset'))
    parser.add_argument('--download', action='store_true', help='Explicitly download the public corpus cache')
    args = parser.parse_args()
    if args.download:
        raw = fetch_20newsgroups(data_home='data/public_cache', subset='all',
            remove=('headers', 'footers', 'quotes'), download_if_missing=True)
        print(f'Cached {len(raw.data)} public posts')
    else:
        build(args.output)
