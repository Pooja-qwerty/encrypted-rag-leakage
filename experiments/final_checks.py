"""Matched topic rivals and a disjoint frozen-attack confirmation study."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .benchmark_prepare import prepare_cqa
from .benchmark_run import histories, run as benchmark_run, score
from .common import canonical, dump, sha, fair_predictions

PAIRS = [
    {'anchor':'wordpress','related':['wordpress','webmasters','programmers','unix'],
     'separated':['wordpress','english','gaming','physics']},
    {'anchor':'physics','related':['physics','stats','mathematica','gis'],
     'separated':['physics','android','english','gaming']},
    {'anchor':'android','related':['android','unix','programmers','webmasters'],
     'separated':['android','english','gaming','mathematica']},
]
ROOT = Path('results/final_checks')
BASE = Path('results/benchmarks/cqadupstack')


def query_rows(data):
    return data['background']+[q for rows in data['probes'].values() for q in rows]+data['targets']


def cached_embeddings(data, baseline=BASE):
    encoding=json.loads((baseline/'run/encoding.json').read_text())
    configs=Path('data/model_cache/embeddings').glob('*/config.json')
    matches=[p for p in configs if json.loads(p.read_text()).get('dataset_hash')==encoding['dataset_hash']]
    if len(matches)!=1:
        raise ValueError('Expected one exact cached baseline embedding matrix')
    vectors=np.load(matches[0].parent/'vectors.npy',mmap_mode='r',allow_pickle=False)
    queries=query_rows(data)
    if len(vectors)!=len(data['records'])+len(queries):
        raise ValueError('Cached vector row count mismatch')
    return vectors,{r['id']:i for i,r in enumerate(data['records'])}


def save_data(data, path, extra=None):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    dump(path/'dataset.json',data)
    dump(path/'manifest.json',{'dataset':'cqadupstack','dataset_sha256':sha(path/'dataset.json'),
        'topics':len(data['topics']),'records':len(data['records']),'targets':len(data['targets']),
        'sessions':0,'limits':data['limits'],'probe_bank_sha256':sha('data/benchmark_probes.json'),**(extra or {})})


def prepare(root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    baseline=json.loads((BASE/'data/dataset.json').read_text())
    baseline_manifest=json.loads((BASE/'data/manifest.json').read_text())
    if sha(BASE/'data/dataset.json')!=baseline_manifest['dataset_sha256']:
        raise ValueError('Baseline dataset hash mismatch')
    bank=json.loads(Path('data/benchmark_probes.json').read_text())
    if sha('data/benchmark_probes.json')!=baseline_manifest['probe_bank_sha256']:
        raise ValueError('Probe bank changed since the original benchmark')
    protocol={'study':'Final mechanism, padding and frozen-confirmation checks','pairs':PAIRS,
        'base_dataset_sha256':sha(BASE/'data/dataset.json'),'frozen_probe_bank_sha256':sha('data/benchmark_probes.json'),
        'primary_attack':'fixed title/facet templates with exposure-corrected ID associations',
        'primary_history':4,'keys':3,'orders':[1701,1702,1703],
        'comparison':{'topics_per_group':4,'records_per_topic':500,'targets_per_topic':48,
            'primary_probes':40,'primary_metric':'shared-anchor accuracy; group macro accuracy secondary'},
        'fresh':{'seed':2026120101,'records_per_topic':500,'targets_per_topic':48,'primary_probes':120,
            'exclude':'all original indexed IDs/texts and human query IDs/texts/components'},
        'padding':{'extra_fetches':[0,3,9,27],'replicates':'one nested padding draw per each of three SDK keys',
            'known_arm':'MultiDoc2Dial soft, 1% labels, 3 label draws, refit graph on padded logs',
            'active_arm':'CQADupStack fixed templates, 120 probes, refit associations on padded probes',
            'observers':['fetch_only','search_server'],'full_download':'analytical constant-view control'},
        'limits':['Groups declared from public community meanings, not selected by new attack outcomes.',
            'Related/separated interventions change rival corpus content; they do not isolate every aspect of query difficulty.',
            'Each anchor and its own documents/questions are identical within its pair; embeddings, group sizes and budgets match.',
            'Reuse of communities across pairs means pairs/keys/orders are not independent population samples.',
            'Fresh primary uses the previously competitive simple template attack; all companion families retained, no selecting the new winner.',
            'Fresh data use one new source-disjoint sample from the same public communities, not a new user population.',
            'Padding is a fetch-trace simulation over genuine SDK search traces. It does not hide true search results from the search server.',
            'Record-fetch count is the cost proxy; network latency, encrypted document bandwidth and a deployed fetch system are not measured.'],
        'source_hashes':{str(p):sha(p) for p in sorted(Path('experiments').glob('*.py'))}}
    dump(root/'protocol.json',protocol)
    vectors,record_index=cached_embeddings(baseline)
    queries=query_rows(baseline);query_index={q['id']:len(baseline['records'])+i for i,q in enumerate(queries)}
    centroids={}
    for topic in baseline['topics']:
        selected=[record_index[r['id']] for r in baseline['records'] if r['topic']==topic]
        center=np.asarray(vectors[selected]).mean(axis=0);centroids[topic]=center/np.linalg.norm(center)
    geometry=[]
    for pair in PAIRS:
        for condition in ('related','separated'):
            topics=sorted(pair[condition]);allowed=set(topics)
            data={**baseline,'topics':topics,
                'records':[r for r in baseline['records'] if r['topic'] in allowed],
                'background':[q for q in baseline['background'] if q['topic'] in allowed],
                'targets':[q for q in baseline['targets'] if q['topic'] in allowed],
                'probes':{family:[q for q in rows if q['topic'] in allowed] for family,rows in baseline['probes'].items()}}
            data['limits']=baseline['limits']+['Matched four-topic rival-corpus comparison; shared anchor documents and questions unchanged.']
            path=root/'related'/pair['anchor']/condition/'data'
            save_data(data,path,{'comparison':{'anchor':pair['anchor'],'condition':condition}})
            np.savez_compressed(path/'vectors.npz',database=vectors[[record_index[r['id']] for r in data['records']]],
                queries=vectors[[query_index[q['id']] for q in query_rows(data)]])
            manifest=json.loads((path/'manifest.json').read_text())
            manifest['precomputed_vectors']={'embedding':'bge','sha256':sha(path/'vectors.npz'),
                'source_encoding_sha256':sha(BASE/'run/encoding.json'),'description':'Independent BGE embeddings sliced unchanged from baseline cache'}
            dump(path/'manifest.json',manifest)
            geometry.append({'anchor':pair['anchor'],'condition':condition,
                'mean_anchor_rival_centroid_cosine':float(np.mean([centroids[pair['anchor']]@centroids[t] for t in topics if t!=pair['anchor']]))})
    dump(root/'related/geometry.json',geometry)
    old_queries=baseline['background']+baseline['probes']['human']+baseline['targets']
    exclusions={'record_ids':[r['id'] for r in baseline['records']],
        'record_texts':[canonical(r['text']) for r in baseline['records']],
        'query_ids':[q['id'] for q in old_queries],
        'query_texts':[canonical(q['text']) for q in old_queries+[q for rows in baseline['probes'].values() for q in rows]],
        'groups':list({q['group'] for q in old_queries})}
    assets=json.loads(Path('data/benchmark_cache/cqadupstack_assets.json').read_text())
    fresh=prepare_cqa(assets['directory'],bank,seed=protocol['fresh']['seed'],exclusions=exclusions)
    assert not {r['id'] for r in fresh['records']} & set(exclusions['record_ids'])
    assert not {canonical(r['text']) for r in fresh['records']} & set(exclusions['record_texts'])
    fresh_queries=fresh['background']+fresh['probes']['human']+fresh['targets']
    assert not {q['group'] for q in fresh_queries}&set(exclusions['groups'])
    assert not {q['id'] for q in fresh_queries}&set(exclusions['query_ids'])
    assert all(sum(q['topic']==t for q in fresh['targets'])==48 for t in fresh['topics'])
    fresh['limits']+=['Exact record IDs/texts and original human query IDs/texts/components are excluded from the old benchmark.',
        'Frozen primary: fixed template probes, four-query pure histories, 120 selected probes. No fresh-test tuning.']
    save_data(fresh,root/'fresh/data',{'source_assets':assets,'freshness':{'old_records_excluded':6000,
        'old_query_groups_excluded':len(exclusions['groups']),'source_id_overlap':0,'exact_record_text_overlap':0}})
    print('Prepared six matched topic groups and a source-disjoint fresh benchmark',flush=True)


def anchor_diagnostics(data_path, run_path):
    data=json.loads((data_path/'dataset.json').read_text());manifest=json.loads((data_path/'manifest.json').read_text())
    anchor=manifest['comparison']['anchor'];grouped,truth=histories(data,(4,))[('synthetic_pure',4)]
    mask=truth==data['topics'].index(anchor);selected=[g for g,m in zip(grouped,mask) if m];truth=truth[mask]
    rows=[]
    for directory in sorted(run_path.glob('*_key*')):
        view=json.loads((directory/'template/probe_view.json').read_text())
        positions={cid:i for i,cid in enumerate(view['record_ids'])}
        target=json.loads((directory/'target_view.json').read_text())['targets']
        for order in (1701,1702,1703):
            matrix=np.load(directory/'template'/f'static_{order}.npz')['40']
            scores=np.array([matrix[[positions[c] for c in q['chunk_ids']]].mean(axis=0) for q in target])
            predicted=fair_predictions(np.array([scores[g].mean(axis=0) for g in selected]))
            rows.append({'anchor':anchor,'condition':manifest['comparison']['condition'],
                'configuration':'plaintext' if directory.name.startswith('plaintext') else 'cloaked_1.5',
                'key':directory.name,'order':order,**score(scores,selected,truth),
                'prediction_distribution':dict(zip(data['topics'],predicted.mean(axis=0).tolist()))})
    dump(run_path/'anchor_diagnostics.json',rows)


def run_related(root=ROOT):
    root=Path(root)
    for pair in PAIRS:
        for condition in ('related','separated'):
            path=root/'related'/pair['anchor']/condition
            benchmark_run(path/'data',path/'run')
            anchor_diagnostics(path/'data',path/'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','related','fresh'])
    parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    if args.action=='prepare':prepare(args.root)
    elif args.action=='related':run_related(args.root)
    else:benchmark_run(args.root/'fresh/data',args.root/'fresh/run')
