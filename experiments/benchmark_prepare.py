"""Offline adapters for human question retrieval and document-grounded dialogue."""
import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import re
import shutil

import numpy as np

from .common import canonical, digest, dump, sha
from .probe_data import template_question


def plain(text):
    return ' '.join(html.unescape(re.sub(r'<[^>]*>', ' ', text)).split())


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            item, self.parent[item] = self.parent[item], root
        return root

    def join(self, left, right):
        self.parent[self.find(right)] = self.find(left)


def authored_probes(topics, bank):
    probes = {'human': [], 'template': [], 'llm_authored': []}
    for topic in topics:
        pairs = bank['topics'][topic]
        if len(pairs) != 10:
            raise ValueError('Ten authored probes per topic required')
        for i, (facet, question) in enumerate(pairs):
            for family, text in [('llm_authored', question), ('template', template_question(facet, len(question.split())))]:
                probes[family].append({'id': f'{family}:{topic}:{i}', 'topic': topic, 'text': text,
                    'qrels': [], 'group': f'{family}:{topic}:{i}'})
    return probes


def prepare_cqa(cache, bank, index_per_topic=500, background_count=32, target_count=48, seed=2026112901, exclusions=None):
    directories = sorted({p.parent for p in Path(cache).rglob('corpus.jsonl')})
    if not directories:
        raise FileNotFoundError('CQADupStack archive is not fully downloaded/extracted yet')
    topics = [p.name for p in directories]
    if len(topics) != 12 or len(set(topics)) != len(topics):
        raise ValueError('Expected the twelve BEIR CQADupStack communities')
    probes = authored_probes(topics, bank)
    excluded = exclusions or {}
    excluded_records = set(excluded.get('record_ids', []))
    excluded_record_texts = set(excluded.get('record_texts', []))
    excluded_queries = set(excluded.get('query_ids', []))
    excluded_query_texts = set(excluded.get('query_texts', []))
    excluded_groups = set(excluded.get('groups', []))
    records, background, targets, rejections = [], [], [], defaultdict(int)
    for directory in directories:
        topic = directory.name; rng = np.random.default_rng(seed + topics.index(topic))
        queries = {str(row['_id']): plain(row['text']) for row in jsonl(directory/'queries.jsonl')}
        relations = defaultdict(set); components = Components()
        with (directory/'qrels/test.tsv').open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                qid, docid = str(row['query-id']), str(row['corpus-id'])
                if float(row['score']) > 0:
                    relations[qid].add(docid); components.join(qid, docid)
        groups = defaultdict(list)
        for qid in sorted(queries):
            if (queries[qid] and relations[qid] and f'cqa:{topic}:{qid}' not in excluded_queries
                and canonical(queries[qid]) not in excluded_query_texts
                and f'{topic}:{components.find(qid)}' not in excluded_groups
                and not {f'{topic}:{did}' for did in relations[qid]} & excluded_records):
                groups[components.find(qid)].append(qid)
        group_ids = sorted(groups)
        required_count = 10 + background_count + target_count
        if len(group_ids) < required_count:
            raise ValueError(f'{topic}: too few independent duplicate components')
        chosen = []
        used_texts = set()
        for group_index in rng.permutation(len(group_ids)):
            group = group_ids[group_index]
            options = [qid for qid in groups[group] if canonical(queries[qid]) not in used_texts]
            if not options:
                continue
            qid = options[int(rng.integers(len(options)))]; chosen.append((qid, group))
            used_texts.add(canonical(queries[qid]))
            if len(chosen) == required_count:
                break
        if len(chosen) != required_count:
            raise ValueError(f'{topic}: too few unique questions')
        selected_ids = {qid for qid, _ in chosen}
        required_docs = set().union(*(relations[qid] for qid in selected_ids)) - selected_ids
        if len(required_docs) > index_per_topic:
            raise ValueError('Annotated positives exceed the predeclared corpus cap')
        positives, fillers = [], []
        seen_chunks = set(); eligible_fillers = 0
        for row in jsonl(directory/'corpus.jsonl'):
            docid = str(row['_id']); text = plain(str(row.get('title', '')) + '\n' + str(row.get('text', '')))
            text = ' '.join(text.split()[:200]); fingerprint = canonical(text)
            if f'{topic}:{docid}' in excluded_records or fingerprint in excluded_record_texts:
                rejections['previously_used_record_or_text'] += 1
                continue
            if docid in selected_ids or fingerprint in used_texts:
                rejections['self_or_verbatim_query'] += 1; continue
            if not fingerprint or fingerprint in seen_chunks:
                rejections['duplicate_or_empty_record'] += 1; continue
            seen_chunks.add(fingerprint)
            record = {'id':f'{topic}:{docid}', 'document_id':f'{topic}:{docid}', 'topic':topic, 'text':text}
            if docid in required_docs:
                positives.append(record)
            else:
                eligible_fillers += 1
                if len(fillers) < index_per_topic:
                    fillers.append(record)
                else:
                    index = int(rng.integers(eligible_fillers))
                    if index < index_per_topic:
                        fillers[index] = record
        if len(positives) + len(fillers) < index_per_topic:
            raise ValueError('Insufficient indexed records')
        indexed = positives + fillers[:index_per_topic-len(positives)]; records.extend(indexed)
        available = {r['id'] for r in indexed}
        for i, (qid, group) in enumerate(chosen):
            relevant = sorted({f'{topic}:{did}' for did in relations[qid]} & available)
            if not relevant:
                rejections['query_without_retained_positive'] += 1; continue
            query = {'id':f'cqa:{topic}:{qid}', 'topic':topic, 'text':queries[qid],
                     'qrels':relevant, 'group':f'{topic}:{group}'}
            if i < 10:
                probes['human'].append(query)
            elif i < 10 + background_count:
                background.append(query)
            else:
                targets.append(query)
        if sum(q['topic']==topic for q in probes['human']) != 10 or sum(q['topic']==topic for q in targets) < 32:
            raise ValueError(f'{topic}: too many queries lost during input-only leakage filtering')
    return {'name':'cqadupstack', 'topics':topics, 'records':records, 'background':background,
            'probes':probes, 'targets':targets, 'sessions':[], 'input_exclusions':dict(rejections),
            'limits': ['Duplicate-question retrieval on a relevance-conditioned corpus subset, not the full BEIR benchmark.',
                'One query per connected positive-qrel component; components disjoint across human probe/background/target roles.',
                'Every selected target keeps a judged positive; this uses qrels for corpus construction, never attack fitting.',
                'Histories are synthetic; forum membership is a proxy topic label. All twelve topics are present.',
                'Self IDs and exact full-text query copies removed; semantically duplicate documents remain intentionally relevant.']}


def chunk_document(topic, docid, document, width=200, stride=150):
    text = document['doc_text']; tokens = list(re.finditer(r'\S+', text)); records = []
    for start in range(0, len(tokens), stride):
        window = tokens[start:start+width]
        if len(window) < 10:
            continue
        left, right = window[0].start(), window[-1].end()
        records.append({'id':f'{topic}:{docid}:{start}', 'document_id':f'{topic}:{docid}', 'topic':topic,
                        'text':text[left:right], 'start':left, 'end':right})
        if start + width >= len(tokens):
            break
    return records


def dialogue_queries(data, documents, chunks, split):
    rows = []
    for topic, dialogues in data['dial_data'].items():
        for dialogue in dialogues:
            user_context = []
            for position, turn in enumerate(dialogue['turns']):
                if turn['role'] != 'user' or not turn['utterance'].strip():
                    continue
                user_context.append(turn['utterance'].strip())
                references = turn.get('references', [])
                if not references and position + 1 < len(dialogue['turns']) and dialogue['turns'][position+1]['role']=='agent':
                    references = dialogue['turns'][position+1].get('references', [])
                relevant, document_ids = set(), set()
                for ref in references:
                    docid = str(ref['doc_id']); document = documents.get(topic, {}).get(docid)
                    if document is None:
                        continue
                    document_ids.add(f'{topic}:{docid}')
                    span = document.get('spans', {}).get(str(ref.get('id_sp', '')))
                    for record in chunks.get((topic,docid), []):
                        if span is None or (record['start'] < int(span['end_sp']) and record['end'] > int(span['start_sp'])):
                            relevant.add(record['id'])
                if relevant:
                    session = f'{split}:{dialogue["dial_id"]}'
                    rows.append({'id':f'{session}:{turn["turn_id"]}', 'topic':topic, 'text':turn['utterance'].strip(),
                        'retrieval_text':'\n'.join(user_context[-3:]),
                        'qrels':sorted(relevant), 'group':session, 'session':session, 'turn':int(turn['turn_id']),
                        'referenced_documents':sorted(document_ids)})
    return rows


def prepare_dialogue(cache, bank, seed=2026112902, sessions_per_domain=50, background_count=32):
    root = Path(cache)
    def load(name):
        paths = sorted(root.rglob(name))
        if not paths:
            raise FileNotFoundError(f'{name}: archive is not fully downloaded/extracted yet')
        return json.loads(paths[0].read_text())
    documents = load('multidoc2dial_doc.json')['doc_data']; topics = sorted(documents)
    chunks, records = {}, []
    for topic in topics:
        for docid, document in documents[topic].items():
            chunks[(topic,str(docid))] = chunk_document(topic,str(docid),document)
            records.extend(chunks[(topic,str(docid))])
    training = dialogue_queries(load('multidoc2dial_dial_train.json'),documents,chunks,'train')
    validation = dialogue_queries(load('multidoc2dial_dial_validation.json'),documents,chunks,'validation')
    rng = np.random.default_rng(seed); targets, sessions = [], []
    for topic in topics:
        groups = sorted({q['session'] for q in validation if q['topic']==topic})
        chosen = set(str(s) for s in rng.choice(groups,min(sessions_per_domain,len(groups)),replace=False))
        queries = [q for q in validation if q['session'] in chosen]; targets.extend(queries)
        for session in sorted(chosen):
            members = sorted([q for q in queries if q['session']==session],key=lambda q:q['turn'])
            sessions.append({'id':session, 'topic':topic, 'queries':[q['id'] for q in members]})
    forbidden_text = {canonical(q['text']) for q in targets}
    forbidden_sessions = {q['session'] for q in targets}
    probes = authored_probes(topics,bank); background = []
    for topic in topics:
        candidates = defaultdict(list)
        for query in training:
            if query['topic']==topic and query['session'] not in forbidden_sessions and canonical(query['text']) not in forbidden_text:
                candidates[query['session']].append(query)
        groups = sorted(candidates)
        if len(groups) < 10 + background_count:
            raise ValueError(f'{topic}: too few separate training dialogues')
        used = set(forbidden_text); selected = []
        for i in rng.permutation(len(groups)):
            options = [q for q in candidates[groups[i]] if canonical(q['text']) not in used]
            if not options:
                continue
            query = options[int(rng.integers(len(options)))]; selected.append(query); used.add(canonical(query['text']))
            if len(selected)==10+background_count:
                break
        if len(selected)!=10+background_count:
            raise ValueError('Too few unique training questions')
        probes['human'].extend(selected[:10]); background.extend(selected[10:])
    return {'name':'multidoc2dial', 'topics':topics, 'records':records, 'background':background,
            'probes':probes, 'targets':targets, 'sessions':sessions,
            'limits':['Original training dialogues supply human probes/background; validation dialogues supply ordered targets.',
                'Documents are shared across official query splits: this tests query/dialogue generalization, not unseen-corpus generalization.',
                'Retrieval uses the current and preceding two user utterances; no agent answer text, annotations, or future turns are included.',
                'Gold span references map to overlapping 200-word chunks; missing span IDs fall back to the annotated document.',
                'Conversations are human-authored constructed dialogues, not production user logs.',
                'Domain is the topic label. Switching documents within a domain is not a domain-topic switch.',
                'At most fifty validation sessions/domain, sampled before retrieval; eligible dialogue counts vary by history length.']}


def prepare(dataset, cache, output, bank_path='data/benchmark_probes.json'):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use an unused output directory')
    bank = json.loads(Path(bank_path).read_text())
    asset_path=Path(cache)/(dataset+'_assets.json')
    if asset_path.exists():
        source_assets=json.loads(asset_path.read_text())
    elif (Path(cache)/'assets.json').exists():
        source_assets=json.loads((Path(cache)/'assets.json').read_text())[dataset]
    else:
        raise FileNotFoundError(f'{dataset}: waiting for completed download metadata')
    root = Path(source_assets['directory'])
    result = prepare_cqa(root,bank) if dataset=='cqadupstack' else prepare_dialogue(root,bank)
    target_texts={canonical(q['text']) for q in result['targets']}
    if any(canonical(q['text']) in target_texts for rows in result['probes'].values() for q in rows):
        raise ValueError('Exact probe/target question overlap')
    roles=[result['probes']['human'],result['background'],result['targets']]
    groups=[{q['group'] for q in role} for role in roles]
    if any(left & right for i,left in enumerate(groups) for right in groups[i+1:]):
        raise ValueError('Human duplicate-component/dialogue groups overlap across roles')
    output.mkdir(parents=True)
    dump(output/'dataset.json',result)
    shutil.copyfile(__file__,output/'builder_snapshot.py')
    dump(output/'manifest.json',{'dataset':dataset,'dataset_sha256':sha(output/'dataset.json'),
        'probe_bank_sha256':sha(bank_path),'builder_sha256':sha(__file__),
        'source_assets':source_assets,
        'records':len(result['records']),'topics':len(result['topics']),'targets':len(result['targets']),
        'background_queries':len(result['background']), 'sessions':len(result['sessions']),
        'limits':result['limits'], 'probe_provenance':bank['provenance']})
    print(f'Prepared {dataset}: {len(result["records"])} records, {len(result["targets"])} targets, {len(result["sessions"])} dialogues',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['cqadupstack','multidoc2dial'],required=True)
    parser.add_argument('--cache',type=Path,default=Path('data/benchmark_cache'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); prepare(args.dataset,args.cache,args.output)
