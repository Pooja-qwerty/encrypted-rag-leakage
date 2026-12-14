"""One entry point for dataset downloads, preparation, runs and reports."""
import argparse
from pathlib import Path

PRIMARY = ('cqadupstack', 'multidoc2dial', 'msmarco')
ADDITIONAL = ('topiocqa', 'fiqa', 'qrecc')
DATASETS = PRIMARY + ADDITIONAL
BENCHMARKS = Path('results/benchmarks')


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    download = commands.add_parser('download', help='Download selected datasets; default: both main benchmarks')
    download.add_argument('datasets', nargs='*', choices=DATASETS)
    download.add_argument('--include-qrecc-corpus', action='store_true',
                          help='Explicitly opt into the original 27.5 GB passage archive')
    commands.add_parser('download-model', help='Download pinned BGE weights without AG News')
    prepare = commands.add_parser('prepare', help='Prepare a fixed subset from downloaded files')
    prepare.add_argument('dataset', choices=DATASETS)
    prepare.add_argument('--output', type=Path, help='Default: results/benchmarks/DATASET/data (QReCC: annotations)')
    run = commands.add_parser('run', help='Run known-label and active attacks, or FiQA retrieval controls')
    run.add_argument('dataset', choices=PRIMARY + ('topiocqa', 'fiqa'))
    run.add_argument('--data', type=Path, help='Default: results/benchmarks/DATASET/data')
    run.add_argument('--output', type=Path, help='Default: results/benchmarks/DATASET/run')
    run.add_argument('--keys', type=int, default=3)
    run.add_argument('--embedding', choices=('bge', 'lsa'), default='bge')
    report = commands.add_parser('report', help='Generate a main benchmark or TopiOCQA report')
    plots = commands.add_parser('plots', help='Generate known-label attack plots from an existing run')
    plots.add_argument('run', type=Path, help='Run directory (e.g. results/benchmarks/cqadupstack/run)')
    plots.add_argument('--out', type=Path, default=None, help='Output directory (default: RUN/plots)')
    report.add_argument('run', type=Path, help='Run directory; FiQA writes its report during run')
    checks = commands.add_parser('checks', help='Matched rivals, fresh data and cover-fetch checks')
    checks.add_argument('action', choices=('prepare', 'related', 'fresh', 'padding', 'stronger', 'report'))
    checks.add_argument('--root', type=Path, default=Path('results/final_checks'))
    return cli


def main(argv=None):
    cli = parser(); args = cli.parse_args(argv)
    if args.command == 'download':
        datasets = args.datasets or list(PRIMARY)
        if 'msmarco' in datasets:
            from .msmarco_data import download as download_msmarco
            download_msmarco(root='data/benchmark_cache')
            datasets = [d for d in datasets if d != 'msmarco']
        if args.include_qrecc_corpus and 'qrecc' not in datasets:
            cli.error('--include-qrecc-corpus requires qrecc in the dataset list')
        primary = [name for name in datasets if name in PRIMARY]
        additional = [name for name in datasets if name in ADDITIONAL]
        if primary:
            from .benchmark_data import download
            download(datasets=primary, mirror=True)
        if additional:
            from .additional_data import download
            download(datasets=additional, include_qrecc_corpus=args.include_qrecc_corpus)
    elif args.command == 'download-model':
        from .assets import fetch
        fetch(model_only=True)
    elif args.command == 'prepare':
        output = args.output or BENCHMARKS / args.dataset / ('annotations' if args.dataset == 'qrecc' else 'data')
        if args.dataset == 'msmarco':
            from .msmarco_prepare import prepare as prepare_msmarco
            prepare_msmarco(cache='data/benchmark_cache', output=output)
        elif args.dataset in PRIMARY:
            from .benchmark_prepare import prepare
            prepare(args.dataset, Path('data/benchmark_cache'), output)
        else:
            from .additional_prepare import prepare
            prepare(args.dataset, Path('data/benchmark_cache'), output)
    elif args.command == 'run':
        if args.keys < 1:
            cli.error('--keys must be positive')
        data = args.data or BENCHMARKS / args.dataset / 'data'
        output = args.output or BENCHMARKS / args.dataset / 'run'
        if args.dataset == 'fiqa':
            from .retrieval_run import run
        else:
            from .benchmark_run import run
        run(data, output, embedding=args.embedding, key_count=args.keys)
    elif args.command == 'report':
        from .benchmark_report import run
        run(args.run)
    elif args.command == 'plots':
        from .known_plots import run
        run(args.run, args.out)
    elif args.command == 'checks':
        if args.action == 'prepare':
            from .final_checks import prepare
            prepare(args.root)
        elif args.action == 'related':
            from .final_checks import run_related
            run_related(args.root)
        elif args.action == 'fresh':
            from .benchmark_run import run
            run(args.root / 'fresh/data', args.root / 'fresh/run')
        elif args.action == 'padding':
            from .padding import run
            run(args.root / 'padding')
        elif args.action == 'stronger':
            from .padding import stronger_controls
            stronger_controls(args.root / 'padding')
        else:
            from .final_report import report
            report(args.root)


if __name__ == '__main__':
    main()
