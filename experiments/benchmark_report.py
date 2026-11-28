"""Compact retrieval quality, attack tables and tested query-budget crossings."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .common import dump


def run(path):
    path=Path(path)
    active=json.loads((path/'active_summary.json').read_text())
    known=json.loads((path/'known_summary.json').read_text())
    quality=json.loads((path/'retrieval_quality.json').read_text())
    protocol=json.loads((path/'protocol.json').read_text())
    dataset=protocol['dataset_manifest']['dataset']
    families=sorted({row['probe_source'] for row in active})
    for name,rows in [('active_summary.csv',active),('known_summary.csv',known),('retrieval_quality.csv',quality)]:
        with (path/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    grouped=defaultdict(list)
    fields=('configuration','probe_source','strategy','scenario','history_length')
    for row in active:
        grouped[tuple(row[field] for field in fields)].append(row)
    crossings=[]
    for key,rows in sorted(grouped.items()):
        reached=[r['active_requests'] for r in rows if r['accuracy_mean']>=.7]
        crossings.append({**dict(zip(fields,key)),'threshold':.7,
            'first_tested_budget':min(reached) if reached else None,'maximum_tested_budget':max(r['active_requests'] for r in rows)})
    dump(path/'query_requirements.json',crossings)
    coverage=[]
    for configuration in sorted(path.glob('*_key*')):
        target_file=configuration/'target_view.json'
        if not target_file.exists():
            continue
        target_rows=json.loads(target_file.read_text())['targets']
        for family in families:
            view=json.loads((configuration/family/'probe_view.json').read_text())
            seen={cid for query in view['probes'] for cid in query['chunk_ids']}
            shares=[len(set(query['chunk_ids'])&seen)/len(query['chunk_ids']) for query in target_rows]
            coverage.append({'configuration':configuration.name,'probe_source':family,
                'selected_probes':len(view['probes']),
                'target_requests_with_any_probed_id':float(np.mean(np.asarray(shares)>0)),
                'mean_target_id_share_seen_in_probes':float(np.mean(shares))})
    dump(path/'coverage_diagnostic.json',coverage)
    lines=[f'# {dataset}: human-question benchmark','',
        f'Encoder: {protocol["embedding"]}. Candidate topics: {protocol["dataset_manifest"]["topics"]}. '
        f'Indexed chunks: {protocol["dataset_manifest"]["records"]}.',
        '', 'One fixed corpus/query sample; variation across keys/orders/label draws is descriptive.',
        'No population confidence intervals. These are subset experiments, not official leaderboard scores.',
        '', '## Retrieval quality', '', '| Configuration | Recall@3 | nDCG@3 | Hit@3 |', '|---|---:|---:|---:|']
    for configuration in sorted({r['configuration'] for r in quality}):
        rows=[r for r in quality if r['configuration']==configuration]
        values=[100*np.mean([r[m] for r in rows]) for m in ('recall_at_3','ndcg_at_3','hit_at_3')]
        lines.append(f'| {configuration} | {values[0]:.1f}% | {values[1]:.1f}% | {values[2]:.1f}% |')
    if dataset=='multidoc2dial':
        runs=json.loads((path/'active_runs.json').read_text())
        lines.extend(['','## Natural dialogue support','','Longer prefixes use only dialogues with enough user turns.',
            'Changes across H therefore combine evidence accumulation with a change in the eligible dialogue sample.',
            '', '| Prefix length | Eligible dialogues | Represented domains |','|---|---:|---:|'])
        for length in (0,1,2,4,8):
            matches=[r for r in runs if r['configuration']=='cloaked_1.5' and r['key']==0 and r['probe_source']=='human'
                and r['strategy']=='static' and r['order']==protocol['orders'][0] and r['active_requests']==0 and r['history_length']==length]
            if matches:
                row=matches[0]; label='Full session' if length==0 else str(length)
                lines.append(f'| {label} | {row["histories"]} | {row["represented_topics"]} |')
    scenario='online_pooled' if dataset=='topiocqa' else ('natural_dialogue' if dataset=='multidoc2dial' else 'synthetic_pure')
    budget=protocol['budgets'][-2]
    lines.extend(['','## Active probing','',
        f'Cloaked factor 1.5, fixed order, {budget} selected probes. Accuracy is balanced over represented topics.',
        '', '| Probe source | H=1 | H=4 | H=8 |','|---|---:|---:|---:|'])
    for family in families:
        cells=[]
        for length in (1,4,8):
            matches=[r for r in active if r['configuration']=='cloaked_1.5' and r['strategy']=='static'
                and r['scenario']==scenario and r['probe_source']==family and r['active_requests']==budget and r['history_length']==length]
            cells.append(f'{100*matches[0]["accuracy_mean"]:.1f}%' if matches else 'Not available')
        lines.append('| '+family+' | '+' | '.join(cells)+' |')
    lines.extend(['','## Known labels','',f'Cloaked factor 1.5, {scenario}, H=4. This arm uses target ID logs transductively.',
        '', '| Disclosed labels | Hard | Soft |','|---|---:|---:|'])
    for fraction in protocol.get('known_fractions',[0.,.001,.01,.05]):
        cells=[]; count=0
        for method in ('hard','soft'):
            rows=[r for r in known if r['configuration']=='cloaked_1.5' and r['known_fraction']==fraction
                and r['method']==method and r['scenario']==scenario and r['history_length']==4]
            if rows:
                count=rows[0]['known_labels']; cells.append(f'{100*rows[0]["accuracy_mean"]:.1f}%')
            else:
                cells.append('Not available')
        lines.append(f'| {count} ({100*fraction:g}%) | '+' | '.join(cells)+' |')
    if dataset=='topiocqa':
        maximum=protocol['budgets'][-1]
        lines.extend(['','## Current article and genuine topic switches','',
            f'At H=4 and {maximum} title-template probes, compare aggregations on matched windows. Ground-truth switches are used only for evaluation.',
            '', '| Evidence window | All eligible windows | Windows ending at an article switch |', '|---|---:|---:|'])
        for aggregation in ('pooled','recent4','recent1'):
            values=[]
            for task in ('online','switch'):
                match=[r for r in active if r['configuration']=='cloaked_1.5' and r['probe_source']=='template'
                    and r['strategy']=='static' and r['history_length']==4 and r['active_requests']==maximum and r['scenario']==task+'_'+aggregation]
                values.append(f'{100*match[0]["accuracy_mean"]:.1f}%' if match else 'Not available')
            lines.append('| '+aggregation+' | '+' | '.join(values)+' |')
        lines.extend(['', 'This pilot has only eight conversations. At H=4 there are 74 rolling windows and 21 switch-ending windows; they overlap and are not independent trials.',
            'The hard zero-label fallback always predicts one fixed class; its finite-sample score can exceed uniform guessing without learning any label mapping.'])
    lines.extend(['','## Limits','']+['- '+item for item in protocol['dataset_manifest']['limits']]+[
        ('- Human probes are benchmark questions from separate roles; the template facets and varied-question bank share assistant authorship.' if 'human' in families else '- This pilot evaluates title templates only; no human-probe or varied-question baseline is invented.'),
        ('- Probe lengths and lexical specificity differ across sources; a source comparison alone does not isolate an LLM-generation effect.' if len(families)>1 else '- Candidate article names are public auxiliary information; this is not discovery of arbitrary unknown topics.'),
        '- Active fits are frozen before target inference. Known-label inference is explicitly transductive.',
        ('- Article-tracking windows use only past/current queries; support changes with H. Compare pooling and recency within the same H.' if dataset=='topiocqa' else '- Natural dialogue support changes with H. Consult run-level history counts; full sessions use history_length=0.'),
        '- Conversational retrieval uses at most three past/current user utterances, never future turns or agent answers.'])
    (path/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(10,4))
    for family in families:
        rows=sorted([r for r in active if r['configuration']=='cloaked_1.5' and r['strategy']=='static'
            and r['scenario']==scenario and r['history_length']==4 and r['probe_source']==family],key=lambda r:r['active_requests'])
        axes[0].plot([r['active_requests'] for r in rows],[100*r['accuracy_mean'] for r in rows],marker='o',label=family)
    axes[0].axhline(100/protocol['dataset_manifest']['topics'],color='gray',linestyle=':',linewidth=1)
    axes[0].set(title='Active probing: four linked requests',xlabel='Selected probe requests',ylabel='Balanced topic accuracy (%)',ylim=(0,100))
    for method in ('hard','soft'):
        rows=sorted([r for r in known if r['configuration']=='cloaked_1.5' and r['scenario']==scenario
            and r['history_length']==4 and r['method']==method],key=lambda r:r['known_labels'])
        axes[1].plot([r['known_labels'] for r in rows],[100*r['accuracy_mean'] for r in rows],marker='o',label=method)
    axes[1].set(title='Known labels: four linked requests',xlabel='Disclosed indexed-record labels',ylabel='Balanced topic accuracy (%)',ylim=(0,100))
    for axis in axes:
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    figure.suptitle(f'{dataset} / {protocol["embedding"].upper()} / Cloaked 1.5: descriptive means across repeated keys',fontsize=10)
    figure.tight_layout(); figure.savefig(path/'comparison.png',dpi=160); plt.close(figure)
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('results',type=Path)
    args=parser.parse_args(); print(run(args.results))
