"""Summarize the matched-rival, cover-fetch, and frozen confirmation runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import dump, canonical
from .final_checks import PAIRS


def read(path):
    return json.loads(Path(path).read_text())


def mean(rows, **filters):
    values=[r['accuracy'] for r in rows if all(r.get(k)==v for k,v in filters.items())]
    if not values:
        raise ValueError(f'Empty report selection: {filters}')
    return float(np.mean(values))*100


def report(root):
    root=Path(root);base=Path('results/benchmarks/cqadupstack')
    related=[]
    for pair in PAIRS:
        for condition in ('related','separated'):
            path=root/'related'/pair['anchor']/condition/'run'
            related.append({'anchor':pair['anchor'],'condition':condition,
                'anchor_recall':mean(read(path/'anchor_diagnostics.json'),configuration='cloaked_1.5'),
                'group_macro':mean(read(path/'active_runs.json'),configuration='cloaked_1.5',
                    probe_source='template',strategy='static',active_requests=40,
                    scenario='synthetic_pure',history_length=4)})
    padding=read(root/'padding/runs.json');strong=read(root/'padding/stronger_controls.json')
    if len(strong)!=276:
        raise ValueError('Stronger attacker audit is incomplete')
    defense=[]
    for extra in (0,3,9,27):
        row={'extra_fetches':extra,'cost_multiplier':(3+extra)/3}
        for name,scenario,methods in [('cqadupstack','synthetic_pure',('refit','noise_corrected','clean_probes')),
                                      ('multidoc2dial','natural_dialogue',('refit','denoised_graph'))]:
            for method in methods:
                row[f'{name}_{method}']=mean(padding+strong,dataset=name,scenario=scenario,
                    method=method,observer='fetch_only',extra_fetches=extra,history_length=4)
            row[f'{name}_search_server']=mean(padding,dataset=name,scenario=scenario,
                method='refit',observer='search_server',extra_fetches=extra,history_length=4)
        defense.append(row)
    confirmation=[]
    for label,path in [('original',base),('fresh',root/'fresh')]:
        active=read(path/'run/active_runs.json');known=read(path/'run/known_runs.json')
        for family in ('human','template','llm_authored'):
            confirmation.append({'sample':label,'attack':family,'accuracy':mean(active,
                configuration='cloaked_1.5',probe_source=family,strategy='static',active_requests=120,
                scenario='synthetic_pure',history_length=4)})
        for fraction in (.01,.05):
            confirmation.append({'sample':label,'attack':f'known_soft_{fraction}',
                'accuracy':mean(known,configuration='cloaked_1.5',method='soft',known_fraction=fraction,
                    scenario='synthetic_pure',history_length=4)})
    old=read(base/'data/dataset.json');fresh=read(root/'fresh/data/dataset.json')
    def human(data):
        return data['background']+data['probes']['human']+data['targets']
    def source_id(q):
        return q['id'].removeprefix('cqa:')
    audit={'record_id_overlap':len({r['id'] for r in old['records']}&{r['id'] for r in fresh['records']}),
           'record_text_overlap':len({canonical(r['text']) for r in old['records']}&{canonical(r['text']) for r in fresh['records']}),
           'human_component_overlap':len({q['group'] for q in human(old)}&{q['group'] for q in human(fresh)}),
           'cross_role_source_id_overlap':len(({r['id'] for r in old['records']}|{source_id(q) for q in human(old)})&
                                            ({r['id'] for r in fresh['records']}|{source_id(q) for q in human(fresh)}))}
    assert all(v==0 for v in audit.values()),audit
    dump(root/'summary.json',{'related':related,'padding':defense,'confirmation':confirmation,'freshness':audit})
    for name,rows in [('related',related),('padding',defense),('confirmation',confirmation)]:
        with (root/f'{name}.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Final checks','',
        'All percentages below are topic-inference accuracy from four linked searches, averaged over three SDK keys. '+
        'The protocol was saved before these retrieval outcomes. Stronger padding controls were added after the initial padding results and are exploratory.',
        '', '## Related versus separated rivals','',
        'Same anchor documents and questions within each pair; four classes, 2,000 documents, 40 fixed template probes. '+
        'Anchor recall is conditional on that topic, not balanced whole-task accuracy. Group macro accuracy is reported beside it.', '',
        '| Anchor | Related recall | Separated recall | Related group macro | Separated group macro |',
        '|---|---:|---:|---:|---:|']
    for pair in PAIRS:
        a,b=[next(r for r in related if r['anchor']==pair['anchor'] and r['condition']==c) for c in ('related','separated')]
        lines.append(f"| {pair['anchor']} | {a['anchor_recall']:.2f}% | {b['anchor_recall']:.2f}% | {a['group_macro']:.2f}% | {b['group_macro']:.2f}% |")
    lines+=['','Related rivals hurt two anchors; Physics reverses the effect. Topic overlap is not a universal explanation. '+
            'Related rival centroids are closer for all three anchors, but rival content also changes. Groups reuse communities; keys/orders are not population replicates.',
            '', '## Random cover fetches','',
            'Real top-3 IDs are retained; extra IDs are sampled uniformly without replacement and exposed as an unordered set. '+
            'Refit attacks see padded training and target traces. Clean-probe attackers additionally see true IDs from their own probes. '+
            'Noise corrections use the known padding policy without fitting to target labels.', '',
            '| Fetch cost | CQADupStack refit | Noise correction | Clean own probes | MultiDoc2Dial refit | Graph correction |',
            '|---|---:|---:|---:|---:|---:|']
    for r in defense:
        lines.append(f"| {r['cost_multiplier']:g}× | "+' | '.join(f"{r[k]:.2f}%" for k in
            ('cqadupstack_refit','cqadupstack_noise_corrected','cqadupstack_clean_probes','multidoc2dial_refit','multidoc2dial_denoised_graph'))+' |')
    lines+=['','Chance: CQADupStack 8.33%, MultiDoc2Dial 25%. The CQADupStack arm uses 120 template probes; '+
            'MultiDoc2Dial uses 28 disclosed labels with three label draws. They are different attack tasks.', '',
            'Cover fetching does not change the search-server view: its accuracy stays at 59.33% and 76.17%, respectively. '+
            'A colluding observer retaining true search IDs likewise remains exposed. This defense only addresses the stated fetch-only observer.', '',
            'Full download gives an analytic constant-ID-view control at chance, costing 2,000× and 923.7× fetches. '+
            'It was not deployed or fitted as a dense graph. Fetch counts are simulated logical costs, not measured latency or ciphertext bytes. '+
            'The client retains its original three results, so retrieval relevance is unchanged by construction. '+
            'There is one nested padding realization per key. No formal privacy guarantee or population confidence interval is claimed.',
            '', '## Frozen attack on fresh source data','',
            'Fresh CQADupStack: 6,000 documents and 576 human target questions, the same twelve candidate communities. '+
            'Record IDs/texts, human query IDs and positive-qrel components are excluded across samples. '+
            'The fixed template attack was declared primary before fresh retrieval; authored probes and known-label arms are companions.', '',
            '| Attack | Original | Fresh |','|---|---:|---:|']
    for attack in ('template','human','llm_authored','known_soft_0.01','known_soft_0.05'):
        a,b=[next(r['accuracy'] for r in confirmation if r['sample']==s and r['attack']==attack) for s in ('original','fresh')]
        lines.append(f'| {attack} | {a:.2f}% | {b:.2f}% |')
    retrieval=read(root/'fresh/run/retrieval_quality.json')
    hit=np.mean([r['hit_at_3'] for r in retrieval if r['configuration']=='cloaked_1.5'])*100
    lines+=['',f'Fresh encrypted retrieval Hit@3: {hit:.2f}%. All four disjointness audits are zero. '+
            'Frozen probes deliberately remain shared. This is a new sample from the same communities with synthetic same-topic histories, not a new population or unrestricted topic discovery.',
            '', 'Raw traces, source snapshots, protocols, confusion distributions and CSV/JSON summaries are retained under this directory.']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print((root/'REPORT.md').read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=Path('results/final_checks'))
    report(parser.parse_args().root)
