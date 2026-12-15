"""Known-label and active ID-only attacks on human retrieval/dialogue benchmarks."""
import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .common import digest, dump, sha, derive_key, fair_predictions
from .crypto import retrieve, load_vector_secret_bytes
from .known_attack import build_graph, spectral_coordinates, spectral_groups, fit_known
from .known_data import encode_required
from .probe_attack import replay_prefixes, exposure_corrected_associations
from .probe_run import make_user_histories


def encode(data, embedding='bge'):
    records = data['records']
    queries = data['background'] + [q for rows in data['probes'].values() for q in rows] + data['targets']
    texts = [r['text'] for r in records] + [q.get('retrieval_text',q['text']) for q in queries]
    if embedding=='lsa':
        model=TfidfVectorizer(ngram_range=(1,2),stop_words='english',min_df=2,max_features=20000,sublinear_tf=True)
        x=model.fit_transform(texts[:len(records)])
        projection=TruncatedSVD(n_components=min(128,x.shape[0]-1,x.shape[1]-1),random_state=2026112903)
        database=normalize(projection.fit_transform(x))
        encoded=normalize(projection.transform(model.transform(texts[len(records):])))
        metadata={'model':'index-only TF-IDF/LSA','dimensions':database.shape[1]}
    else:
        os.environ['HF_HUB_OFFLINE']='1'; os.environ['HF_DATASETS_OFFLINE']='1'
        import torch
        torch.set_num_threads(4)
        root=Path('data/model_cache').resolve(); assets=json.loads((root/'assets.json').read_text())
        rows=[{'hash':digest(' '.join(t.casefold().split())),'text':t} for t in texts]
        vectors,metadata=encode_required(rows,list(range(len(rows))),assets,root,batch_size=32,device='cpu',max_length=256)
        database=np.asarray(vectors[:len(records)]); encoded=np.asarray(vectors[len(records):])
    return database, encoded, queries, metadata


def retrieval_quality(targets, returned, source_ids):
    recalls, ndcgs, hits = [], [], []
    for query,indices in zip(targets,returned):
        relevant=set(query['qrels']); gains=np.array([source_ids[i] in relevant for i in indices],float)
        if not relevant:
            continue
        recalls.append(float(gains.sum()/len(relevant))); hits.append(float(gains.any()))
        dcg=float(np.sum(gains/np.log2(np.arange(len(gains))+2)))
        ideal=float(np.sum(1/np.log2(np.arange(min(len(gains),len(relevant)))+2)))
        ndcgs.append(dcg/ideal)
    return {'scored_queries':len(recalls),'recall_at_3':float(np.mean(recalls)),
            'ndcg_at_3':float(np.mean(ndcgs)),'hit_at_3':float(np.mean(hits))}


def histories(data, lengths, repeats=50):
    topics=data['topics']; targets=data['targets']; target_topics=[topics.index(q['topic']) for q in targets]
    output={}
    if data.get('task')=='current_article':
        positions={q['id']:i for i,q in enumerate(targets)}
        for length in lengths:
            for window,label in [(length,'pooled'),(min(4,length),'recent4'),(1,'recent1')]:
                all_groups,all_truth,switch_groups,switch_truth=[],[],[],[]
                for session in data['sessions']:
                    sequence=[positions[qid] for qid in session['queries']]
                    for turn in range(length-1,len(sequence)):
                        group=sequence[turn-window+1:turn+1]; truth=target_topics[sequence[turn]]
                        all_groups.append(group);all_truth.append(truth)
                        if turn>0 and target_topics[sequence[turn-1]]!=truth:
                            switch_groups.append(group);switch_truth.append(truth)
                if all_groups:
                    output[('online_'+label,length)]=(all_groups,np.asarray(all_truth))
                if switch_groups:
                    output[('switch_'+label,length)]=(switch_groups,np.asarray(switch_truth))
        return output
    if data['sessions']:
        positions={q['id']:i for i,q in enumerate(targets)}
        for length in (0,)+tuple(lengths):
            groups,truth=[],[]
            for session in data['sessions']:
                sequence=[positions[qid] for qid in session['queries']]
                if length and len(sequence)<length:
                    continue
                selected=sequence[:length] if length else sequence
                groups.append(selected); truth.append(target_topics[selected[-1]])
            if groups:
                output[('natural_dialogue',length)]=(groups,np.asarray(truth))
    else:
        for length in lengths:
            for scenario in ('pure','mixed25'):
                groups,truth=make_user_histories(target_topics,list(range(len(topics))),length,scenario,repeats,seed=401)
                output[('synthetic_'+scenario,length)]=(groups.tolist(),truth)
    return output

def pairwise_accuracy(agg, truth):
    """Two-topic game accuracy: share of wrong topics the true topic outranks (ties count half)."""
    n,c=agg.shape
    true=agg[np.arange(n),truth][:,None]
    wins=(true>agg+1e-12)+0.5*(np.abs(true-agg)<=1e-12)
    wins[np.arange(n),truth]=0
    return wins.sum(axis=1)/(c-1)

def score(scores, groups, truth):
    agg=np.array([scores[group].mean(axis=0) for group in groups])
    prediction=fair_predictions(agg)
    success=prediction[np.arange(len(truth)),truth]
    topics=sorted(set(truth.tolist()))
    per_topic=[success[truth==topic].mean() for topic in topics]
    pair=pairwise_accuracy(agg,truth)
    pair_topic=[pair[truth==topic].mean() for topic in topics]
    return {'accuracy':float(np.mean(per_topic)),'histories':len(groups),
            'represented_topics':len(per_topic),'unique_unordered_histories':len({tuple(sorted(g)) for g in groups}),
            'pairwise_accuracy':float(np.mean(pair_topic))}

def aggregate(rows, fields):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    out=[]
    for key,members in sorted(groups.items()):
        values=[row['accuracy'] for row in members]
        item={**dict(zip(fields,key)),'accuracy_mean':float(np.mean(values)),
              'repeat_sd':float(np.std(values)),'measurements':len(values)}
        if all('pairwise_accuracy' in row for row in members):
            item['pairwise_advantage_mean']=float(np.mean([2*row['pairwise_accuracy']-1 for row in members]))
        out.append(item)
    return out

def run(prepared, output, embedding='bge', key_count=3, orders=(1701,1702,1703), label_seeds=(0,1,2), root_key=None):
    prepared,output=Path(prepared),Path(output)
    manifest=json.loads((prepared/'manifest.json').read_text())
    if sha(prepared/'dataset.json')!=manifest['dataset_sha256']:
        raise ValueError('Prepared benchmark hash mismatch')
    data=json.loads((prepared/'dataset.json').read_text()); topics=data['topics']; classes=len(topics)
    if data.get('label_status')=='unreviewed' or data.get('task')=='retrieval_only':
        raise ValueError('Reviewed topic labels are required; use experiments.retrieval_run for retrieval-only controls')
    if key_count<1 or len(topics)!=len(set(topics)):
        raise ValueError('Invalid keys/topics')
    output.mkdir(parents=True,exist_ok=False)
    budgets=(0,classes,2*classes,5*classes,10*classes)
    fractions=data.get('known_fractions',[0.,.001,.01,.05])
    lengths=(1,2,4,8) if data['sessions'] else (1,4,8,16)
    files=sorted(Path('experiments').glob('*.py'))
    dump(output/'protocol.json',{'dataset_manifest':manifest,'embedding':embedding,'top_k':3,
        'budgets':list(budgets),'history_lengths':list(lengths),'keys':key_count,'orders':list(orders),
        'label_seeds':list(label_seeds),'known_fractions':fractions,
        'source_hashes':{str(p):sha(p) for p in files},
        'rules':['All benchmark topics present; candidate names public. No hidden-corpus discovery claim.',
            'Domain-balanced accuracy; random chance 1/C. One fixed corpus/query sample per benchmark.',
            'Active fits see own probe intent and issued IDs only; frozen before target inference.',
            'Human probe and target questions use disjoint duplicate components or original dialogue splits.',
            'Known arm is transductive: background and target ID sets build graph, never target text/labels.',
            'Known record disclosures are uniform nested draws of the indexed corpus; unobserved anchors count toward budget.',
            'Hard/soft Known and every active family share corpus, keys, target traces and histories.',
            'Three keys/orders/label draws are repeated measurements, not independent corpora or population confidence intervals.',
            'Full candidate responses are precomputed locally; attack budgets count selected simulated requests.',
            'BGE uses cached pinned assets, CPU, max 256 tokens, no instruction prompt; LSA is an optional separate control.',
            'Document/question truncation and subset construction mean these are not official full-benchmark leaderboard runs.',
            'Current authored question bank and template facets share assistant authorship; human probe baseline is provided by benchmark data.',
            'Natural dialogue length zero means the full session; support changes at longer prefixes. No artificial domain switches.',
            'For current_article tasks, all eligible rolling windows and true article-switch events are scored separately.',
            'Recent1/recent4 windows use only the end of the same observed window; ground-truth switches select evaluation cases, never attacker inputs.']})
    code=output/'code'; code.mkdir()
    for file in files:
        shutil.copyfile(file,code/file.name)
    if manifest.get('precomputed_vectors'):
        cached=manifest['precomputed_vectors']; vector_path=prepared/'vectors.npz'
        if embedding!=cached['embedding'] or sha(vector_path)!=cached['sha256']:
            raise ValueError('Precomputed embedding type/hash mismatch')
        vectors=np.load(vector_path,allow_pickle=False); x=vectors['database'];q=vectors['queries']
        queries=data['background']+[query for rows in data['probes'].values() for query in rows]+data['targets']
        if len(x)!=len(data['records']) or len(q)!=len(queries) or not np.isfinite(x).all() or not np.isfinite(q).all():
            raise ValueError('Precomputed embedding shape/value mismatch')
        encoding=cached
    else:
        x,q,queries,encoding=encode(data,embedding)
    dump(output/'encoding.json',encoding)
    rng=np.random.default_rng(2026112904)
    ids=['r_'+rng.bytes(12).hex() for _ in data['records']]
    query_ids=['q_'+rng.bytes(12).hex() for _ in queries]
    lookup={query['id']:i for i,query in enumerate(queries)}
    if len(lookup)!=len(queries):
        raise ValueError('Query source IDs overlap across roles')
    target_positions=[lookup[t['id']] for t in data['targets']]
    background_positions=[lookup[t['id']] for t in data['background']]
    history=histories(data,lengths)
    dump(output/'evaluation_histories.json',{f'{scenario}_{length}':{'queries':[[data['targets'][i]['id'] for i in group] for group in groups],
        'truth':truth.tolist()} for (scenario,length),(groups,truth) in history.items()})
    root_key=load_vector_secret_bytes() if root_key is None else root_key
    active,known,quality=[],[],[]
    record_truth=np.array([topics.index(r['topic']) for r in data['records']])
    for configuration,key in [('plaintext',-1)]+[('cloaked_1.5',i) for i in range(key_count)]:
        path=output/f'{configuration}_key{key}'; path.mkdir()
        index=820000+(0 if data['name']=='cqadupstack' else 100)+key
        returned=asyncio.run(retrieve(x,q,ids,None if key<0 else 1.5,None if key<0 else derive_key(root_key,index)))
        logs=[{'query_id':qid,'chunk_ids':[ids[i] for i in hit]} for qid,hit in zip(query_ids,returned)]
        target_logs=[logs[i] for i in target_positions]
        dump(path/'target_view.json',{'targets':target_logs})
        dump(path/'evaluator_only.json',{'record_topics':dict(zip(ids,record_truth.tolist())),
            'target_topics':{query_ids[i]:topics.index(queries[i]['topic']) for i in target_positions}})
        quality.append({'configuration':configuration,'key':key,**retrieval_quality(data['targets'],returned[target_positions],[r['id'] for r in data['records']])})
        all_fits={}
        for family,library in data['probes'].items():
            if len(library) < max(budgets):
                print(f"Skipping active probing for {family}: only {len(library)} probes available, need {max(budgets)}")
                continue
            
            family_path=path/family; family_path.mkdir()
            view={'topics':topics,'record_ids':ids,'probes':[
                {**logs[lookup[query['id']]],'probe_topic':query['topic']} for query in library]}
            dump(family_path/'probe_view.json',view)
            fits={}
            for order in orders:
                for strategy in ('static','adaptive'):
                    prefixes=replay_prefixes(view,budgets,strategy,order)
                    matrices={b:exposure_corrected_associations(prefix) for b,prefix in prefixes.items()}
                    np.savez_compressed(family_path/f'{strategy}_{order}.npz',**{str(b):m for b,m in matrices.items()})
                    dump(family_path/f'{strategy}_{order}_trace.json',{str(b):[p['query_id'] for p in prefix['probes']] for b,prefix in prefixes.items()})
                    fits[(order,strategy)]=matrices
            all_fits[family]=fits
        # No target adaptation: all active associations have already been frozen.
        for family,fits in all_fits.items():
            for (order,strategy),matrices in fits.items():
                for budget,matrix in matrices.items():
                    scores=matrix[returned[target_positions]].mean(axis=1)
                    for (scenario,length),(groups,truth) in history.items():
                        active.append({'configuration':configuration,'key':key,'order':order,'probe_source':family,
                            'strategy':strategy,'active_requests':budget,'scenario':scenario,'history_length':length,
                            **score(scores,groups,truth)})
        passive_rows=[logs[i] for i in background_positions+target_positions]
        passive_view={'topics':topics,'queries':[{'query_id':r['query_id'],'record_ids':r['chunk_ids']} for r in passive_rows]}
        dump(path/'known_view.json',passive_view)
        graph=build_graph(passive_view)
        coordinates=spectral_coordinates(graph,4*classes,seed=0)
        groups=spectral_groups(graph,coordinates,classes,classes,seed=0)
        positions={cid:i for i,cid in enumerate(graph.ids)}
        record_order=np.array([positions[ids[i]] for row in returned[target_positions] for i in row]).reshape(len(target_positions),3)
        for label_seed in label_seeds:
            selection=np.random.default_rng(83001+label_seed).permutation(len(ids))
            for fraction in fractions:
                count=int(round(len(ids)*fraction)); anchors={ids[i]:int(record_truth[i]) for i in selection[:count]}
                evidence,diagnostic=fit_known(graph,anchors,classes,groups)
                name=f'labels_{fraction:g}_seed{label_seed}'
                np.savez_compressed(path/(name+'.npz'),**evidence)
                dump(path/(name+'.json'),{'known_labels':anchors,'observed_records':len(graph.ids),'diagnostics':diagnostic})
                for method,matrix in evidence.items():
                    scores=matrix[record_order].mean(axis=1)
                    for (scenario,length),(histories_,truth) in history.items():
                        known.append({'configuration':configuration,'key':key,'label_seed':label_seed,
                            'known_fraction':fraction,'known_labels':count,'method':method,'scenario':scenario,
                            'history_length':length,**score(scores,histories_,truth)})
        dump(output/'active_runs.json',active); dump(output/'known_runs.json',known); dump(output/'retrieval_quality.json',quality)
        dump(output/'active_summary.json',aggregate(active,('configuration','probe_source','strategy','scenario','history_length','active_requests')))
        dump(output/'known_summary.json',aggregate(known,('configuration','known_fraction','known_labels','method','scenario','history_length')))
        print(f'{data["name"]}: finished {configuration}/key{key}',flush=True)
    return active,known


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--embedding',choices=['bge','lsa'],default='bge'); parser.add_argument('--keys',type=int,default=3)
    args=parser.parse_args(); run(args.data,args.output,args.embedding,args.keys)
