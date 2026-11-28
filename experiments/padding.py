"""Client cover-fetch simulation with separate fetch/search observer views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .benchmark_run import histories, score
from .common import dump, sha
from .known_attack import AccessGraph, build_graph, spectral_coordinates, spectral_groups, fit_known
from .probe_attack import exposure_corrected_associations, validate_probe_view


def pad_rows(rows, inventory, extra, seed):
    if extra<0 or len(set(inventory))!=len(inventory):
        raise ValueError('Invalid padding count or ID inventory')
    positions={cid:i for i,cid in enumerate(inventory)}; output=[]
    for row in rows:
        if set(row)!={'query_id','chunk_ids'} or len(set(row['chunk_ids']))!=len(row['chunk_ids']):
            raise ValueError('Padding accepts only distinct ID-only retrieval rows')
        if not set(row['chunk_ids'])<=positions.keys() or len(row['chunk_ids'])+extra>len(inventory):
            raise ValueError('Unknown IDs or padding exceeds inventory')
        chosen=[]
        if extra:
            value=int.from_bytes(hashlib.sha256(f'cover:v1:{seed}:{row["query_id"]}'.encode()).digest()[:8],'big')
            rng=np.random.default_rng(value)
            available=np.ones(len(inventory),dtype=bool)
            available[[positions[cid] for cid in row['chunk_ids']]]=False
            # Fixed random ordering makes the cover sets nested as extra grows.
            selected=rng.permutation(np.flatnonzero(available))[:extra]
            chosen=[inventory[i] for i in selected]
        output.append({'query_id':row['query_id'],'chunk_ids':sorted(row['chunk_ids']+chosen)})
    return output


def noise_corrected_associations(view, extra, real_k=3):
    """Known uniform-cover policy: debias P(ID returned | own intent).

    r = q + (1-q)*p, p = extra/(N-k). Clip finite-sample estimates at zero.
    This is a predeclared stronger attacker control, not label-tuned calibration.
    """
    validate_probe_view(view)
    ids=view['record_ids'];topics=view['topics'];positions={cid:i for i,cid in enumerate(ids)}
    counts=np.zeros((len(ids),len(topics)));exposures=np.zeros(len(topics))
    for row in view['probes']:
        topic=topics.index(row['probe_topic']);exposures[topic]+=1
        for cid in row['chunk_ids']:
            counts[positions[cid],topic]+=1
    rates=np.divide(counts,exposures,out=np.zeros_like(counts),where=exposures>0)
    probability=extra/(len(ids)-real_k)
    if not 0<=probability<1:
        raise ValueError('Full download is a constant-view analytic control')
    corrected=np.maximum(0,(rates-probability)/(1-probability))
    corrected[:,exposures==0]=0
    total=corrected.sum(axis=1,keepdims=True)
    return np.divide(corrected,total,out=np.zeros_like(corrected),where=total>0)


def pad_probes(view, extra, seed):
    validate_probe_view(view)
    rows=[{'query_id':q['query_id'],'chunk_ids':q['chunk_ids']} for q in view['probes']]
    padded=pad_rows(rows,view['record_ids'],extra,seed)
    return {**view,'probes':[{**row,'probe_topic':original['probe_topic']} for row,original in zip(padded,view['probes'])]}


def denoise_graph(graph, query_count, inventory_size, extra, real_k=3):
    """Invert the uniform-cover first/second-moment equations using IDs only.

    r_i = q_i + (1-q_i)*p; r_ij = q_ij*(1-2p+p2)
          + (q_i+q_j)*(p-p2) + p2.
    p=d/(N-k), p2=d*(d-1)/((N-k)*(N-k-1)).
    Finite-sample estimates are clipped to valid marginal/joint ranges.
    """
    if extra==0:
        return graph
    available=inventory_size-real_k
    if query_count<1 or available<2 or not 0<extra<available:
        raise ValueError('Invalid graph noise parameters')
    p=extra/available;p2=extra*(extra-1)/(available*(available-1))
    marginals=np.clip((graph.frequency/query_count-p)/(1-p),0,1)
    coo=graph.weights.tocoo()
    overlap=coo.data*(graph.frequency[coo.row]+graph.frequency[coo.col])/(1+coo.data)
    joint=(overlap/query_count-(marginals[coo.row]+marginals[coo.col])*(p-p2)-p2)/(1-2*p+p2)
    joint=np.clip(joint,0,np.minimum(marginals[coo.row],marginals[coo.col]))
    union=marginals[coo.row]+marginals[coo.col]-joint
    values=np.divide(joint,union,out=np.zeros_like(joint),where=union>1e-12)
    weights=sparse.csr_matrix((values,(coo.row,coo.col)),shape=graph.weights.shape)
    weights.eliminate_zeros();weights.sort_indices()
    degrees=np.asarray(weights.sum(axis=1)).ravel()
    inverse=np.divide(1.,np.sqrt(degrees),out=np.zeros_like(degrees),where=degrees>1e-12)
    normalized=(sparse.diags(inverse)@weights@sparse.diags(inverse)).tocsr()
    return AccessGraph(graph.ids,weights,normalized,np.flatnonzero(degrees>1e-12),marginals*query_count)


def stronger_controls(root='results/final_checks/padding'):
    """Exploratory threat-model audit added after initial padding results.

    No defender parameter or attack coefficient is tuned against test labels.
    Original runs remain untouched. These controls use a stronger capability or
    an analytic noise inversion, and are reported separately.
    """
    root=Path(root)
    dump(root/'stronger_controls_protocol.json',{'timing':'Added after initial padding runs to audit stronger attackers',
        'active':'Attacker can see true search-result IDs for its own probes; target remains padded/fetch-only.',
        'known':'Attacker knows N,k,d and debiases graph first/second moments before the same propagation/fusion.',
        'tuning':'None; fixed analytical correction and original hyperparameters/anchors.',
        'source_hash':sha(__file__)})
    rows=[]
    for name in ('cqadupstack','multidoc2dial'):
        source=Path('results/benchmarks')/name;data=json.loads((source/'data/dataset.json').read_text())
        groups=histories(data,(1,4,8,16) if name=='cqadupstack' else (1,2,4,8));classes=len(data['topics'])
        for key in (0,1,2):
            original=source/'run'/f'cloaked_1.5_key{key}';destination=root/name/f'key{key}'
            inventory=json.loads((original/'template/probe_view.json').read_text())['record_ids']
            positions={cid:i for i,cid in enumerate(inventory)}
            for extra in (0,3,9,27):
                target=json.loads((destination/f'target_extra{extra}.json').read_text())['targets']
                if name=='cqadupstack':
                    matrix=np.load(original/'template/static_1701.npz')['120']
                    scores=np.array([matrix[[positions[c] for c in q['chunk_ids']]].mean(axis=0) for q in target])
                    cases=[(-1,scores)]
                else:
                    view=json.loads((destination/f'known_extra{extra}.json').read_text())
                    graph=denoise_graph(build_graph(view),len(view['queries']),len(inventory),extra)
                    coordinates=spectral_coordinates(graph,4*classes,seed=0)
                    clusters=spectral_groups(graph,coordinates,classes,classes,seed=0)
                    gp={cid:i for i,cid in enumerate(graph.ids)};cases=[]
                    for label_seed in (0,1,2):
                        anchors=json.loads((original/f'labels_0.01_seed{label_seed}.json').read_text())['known_labels']
                        evidence,_=fit_known(graph,anchors,classes,clusters)
                        np.savez_compressed(destination/f'denoised_extra{extra}_labels{label_seed}.npz',soft=evidence['soft'])
                        scores=np.array([evidence['soft'][[gp[c] for c in q['chunk_ids']]].mean(axis=0) for q in target])
                        cases.append((label_seed,scores))
                for label_seed,scores in cases:
                    for (scenario,length),(members,truth) in groups.items():
                        rows.append({'dataset':name,'method':'clean_probes' if name=='cqadupstack' else 'denoised_graph',
                            'key':key,'label_seed':label_seed,'observer':'fetch_only','extra_fetches':extra,
                            'fetches':3+extra,'cost_multiplier':(3+extra)/3,'scenario':scenario,'history_length':length,
                            **score(scores,members,truth)})
                dump(root/'stronger_controls.json',rows)
                print(f'Stronger padding control: {name} key {key}, extra {extra}',flush=True)
    return rows


def run(root='results/final_checks/padding'):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    dump(root/'protocol.json',{'extra_fetches':[0,3,9,27], 'keys':[0,1,2],
        'sampling':'Nested uniform without-replacement cover IDs, excluding real results; fresh per query.',
        'observers':{'fetch_only':'Unordered real+cover IDs, no true-result markers or original ranks.',
            'search_server':'Original true top-3 search IDs remain visible; cover fetches do not change this view.'},
        'cost':'Exact simulated record fetch count relative to three; not measured network latency/ciphertext bytes.',
        'attack_knowledge':'Aware refit on padded probes/logs; active arm additionally tests analytic uniform-noise correction.',
        'repetitions':'One padding draw per SDK key, three paired realizations; three known-label draws per realization.',
        'full_download':'Analytic constant-view control, not a fitted dense graph or deployed implementation.',
        'source_hashes':{str(p):sha(p) for p in Path('experiments').glob('*.py')}})
    rows=[]
    for name,attack in [('cqadupstack','active_template'),('multidoc2dial','known_soft')]:
        source=Path('results/benchmarks')/name
        data=json.loads((source/'data/dataset.json').read_text());classes=len(data['topics'])
        groups=histories(data,(1,4,8,16) if name=='cqadupstack' else (1,2,4,8))
        for key in (0,1,2):
            original=source/'run'/f'cloaked_1.5_key{key}'
            view=json.loads((original/'template/probe_view.json').read_text())
            inventory=view['record_ids'];positions={cid:i for i,cid in enumerate(inventory)}
            target=json.loads((original/'target_view.json').read_text())['targets']
            destination=root/name/f'key{key}';destination.mkdir(parents=True)
            baseline_scores={}
            for extra in (0,3,9,27):
                padded_target=pad_rows(target,inventory,extra,91001+key)
                dump(destination/f'target_extra{extra}.json',{'targets':padded_target})
                if attack=='active_template':
                    padded_view=pad_probes(view,extra,91001+key)
                    dump(destination/f'probes_extra{extra}.json',padded_view)
                    matrices={'refit':exposure_corrected_associations(padded_view),
                        'noise_corrected':noise_corrected_associations(padded_view,extra)}
                    if extra==0:
                        expected=np.load(original/'template/static_1701.npz')['120']
                        np.testing.assert_allclose(matrices['refit'],expected,rtol=1e-12,atol=1e-12)
                    np.savez_compressed(destination/f'associations_extra{extra}.npz',**matrices)
                    for method,matrix in matrices.items():
                        scores=np.array([matrix[[positions[c] for c in q['chunk_ids']]].mean(axis=0) for q in padded_target])
                        if extra==0:
                            baseline_scores[method]=scores
                        for (scenario,length),(members,truth) in groups.items():
                            rows.append({'dataset':name,'attack':attack,'method':method,'key':key,'label_seed':-1,
                                'observer':'fetch_only','extra_fetches':extra,'fetches':3+extra,'cost_multiplier':(3+extra)/3,
                                'scenario':scenario,'history_length':length,**score(scores,members,truth)})
                else:
                    raw=json.loads((original/'known_view.json').read_text())
                    queries=[{'query_id':q['query_id'],'chunk_ids':q['record_ids']} for q in raw['queries']]
                    padded=pad_rows(queries,inventory,extra,91001+key)
                    known_view={'topics':data['topics'],'queries':[{'query_id':q['query_id'],'record_ids':q['chunk_ids']} for q in padded]}
                    dump(destination/f'known_extra{extra}.json',known_view)
                    graph=build_graph(known_view);coordinates=spectral_coordinates(graph,4*classes,seed=0)
                    clusters=spectral_groups(graph,coordinates,classes,classes,seed=0)
                    graph_positions={cid:i for i,cid in enumerate(graph.ids)}
                    for label_seed in (0,1,2):
                        auxiliary=json.loads((original/f'labels_0.01_seed{label_seed}.json').read_text())
                        evidence,diagnostic=fit_known(graph,auxiliary['known_labels'],classes,clusters)
                        if extra==0:
                            expected=np.load(original/f'labels_0.01_seed{label_seed}.npz')['soft']
                            np.testing.assert_allclose(evidence['soft'],expected,rtol=1e-8,atol=1e-8)
                        np.savez_compressed(destination/f'known_extra{extra}_labels{label_seed}.npz',soft=evidence['soft'])
                        scores=np.array([evidence['soft'][[graph_positions[c] for c in q['chunk_ids']]].mean(axis=0) for q in padded_target])
                        if extra==0:
                            baseline_scores[str(label_seed)]=scores
                        for (scenario,length),(members,truth) in groups.items():
                            rows.append({'dataset':name,'attack':attack,'method':'refit','key':key,'label_seed':label_seed,
                                'observer':'fetch_only','extra_fetches':extra,'fetches':3+extra,'cost_multiplier':(3+extra)/3,
                                'scenario':scenario,'history_length':length,**score(scores,members,truth)})
                dump(root/'runs.json',rows)
                print(f'Padding: {name} key {key}, {extra} extra fetches completed',flush=True)
            # Search observer's original ID input is unchanged for every cover budget.
            for extra in (0,3,9,27):
                for method,scores in baseline_scores.items():
                    for (scenario,length),(members,truth) in groups.items():
                        rows.append({'dataset':name,'attack':attack,'method':method if attack=='active_template' else 'refit',
                            'key':key,'label_seed':-1 if attack=='active_template' else int(method),
                            'observer':'search_server','extra_fetches':extra,'fetches':3+extra,'cost_multiplier':(3+extra)/3,
                            'scenario':scenario,'history_length':length,**score(scores,members,truth)})
            for (scenario,length),(members,truth) in groups.items():
                if len(set(truth.tolist()))!=classes:
                    raise ValueError('Analytic full-download macro control assumes all classes represented')
                rows.append({'dataset':name,'attack':attack,'method':'analytic_constant_view','key':key,'label_seed':-1,
                    'observer':'fetch_only','extra_fetches':'all','fetches':len(inventory),'cost_multiplier':len(inventory)/3,
                    'scenario':scenario,'history_length':length,'accuracy':1/classes,'histories':len(members),
                    'represented_topics':classes,'unique_unordered_histories':len({tuple(sorted(g)) for g in members})})
            dump(root/'runs.json',rows)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/final_checks/padding'))
    parser.add_argument('--stronger-controls',action='store_true')
    args=parser.parse_args()
    if args.stronger_controls:stronger_controls(args.output)
    else:run(args.output)
