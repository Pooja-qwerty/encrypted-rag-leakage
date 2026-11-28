"""Tables and plots from the frozen fresh-source transfer confirmation."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(path):
    path = Path(path)
    summary = json.loads((path / 'summary.json').read_text())
    requirements = json.loads((path / 'query_requirements.json').read_text())
    for name, rows in [('summary.csv', summary), ('query_requirements.csv', requirements)]:
        with (path / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    colors = {'excerpt':'#377eb8', 'template':'#4daf4a', 'llm_authored':'#e66101'}
    for axis, scenario, aggregation, title in zip(axes,
            ['pure', 'mixed25', 'switch'], ['pooled', 'pooled', 'recent4'],
            ['Pure topic / pooled history', '25% other-topic queries / pooled', 'Topic switch / last four queries']):
        for family in colors:
            for strategy, style in [('static','-'), ('adaptive','--')]:
                rows = sorted([row for row in summary if row['configuration']=='cloaked_1.5'
                    and row['probe_source']==family and row['strategy']==strategy and row['scenario']==scenario
                    and row['aggregation']==aggregation and row['history_length']==16], key=lambda r:r['active_requests'])
                axis.plot([r['active_requests'] for r in rows], [100*r['accuracy_mean'] for r in rows],
                    color=colors[family], linestyle=style, marker='o', markersize=3, label=family+' / '+strategy)
        axis.axhline(70, color='gray', linestyle=':', linewidth=.7)
        axis.set(title=title, xlabel='Simulated selected probe requests', ylim=(0,100)); axis.grid(alpha=.2)
    axes[0].set_ylabel('Topic accuracy (%)'); axes[-1].legend(fontsize=7, loc='lower right')
    fig.suptitle('Frozen attacks on fresh sources and new topics: 16-query histories, Cloaked 1.5', fontsize=11)
    fig.tight_layout(); fig.savefig(path/'comparison.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='?', default=Path('results/probing/run'))
    args = parser.parse_args(); run(args.results)
