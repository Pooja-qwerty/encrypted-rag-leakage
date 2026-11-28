"""Explicit downloads and offline preparation for retrieval/dialogue benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from .common import dump, sha

SOURCES = {
    'cqadupstack': ('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/cqadupstack.zip',
                   '4e41456d7df8ee7760a7f866133bda78'),
    'multidoc2dial': ('https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip', None),
}


def download_cqa_mirror(root):
    """Convert the BEIR team's official Parquet mirror to the same local layout."""
    from huggingface_hub import HfApi, snapshot_download
    import pyarrow.parquet as parquet
    root = Path(root); destination = root/'cqadupstack_hf'
    api = HfApi(); revisions = {}
    for repo in ('BeIR/cqadupstack','BeIR/cqadupstack-qrels'):
        revision = api.dataset_info(repo).sha; revisions[repo] = revision
        source = Path(snapshot_download(repo, repo_type='dataset', revision=revision))
        if repo.endswith('-qrels'):
            for file in source.rglob('test.tsv'):
                target = destination/file.parent.name/'qrels/test.tsv'; target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(file,target)
        else:
            # Group shards so rerunning cannot append duplicate records.
            groups = {}
            for file in source.rglob('*.parquet'):
                parts=file.relative_to(source).parts
                if len(parts)>=3 and parts[1] in ('corpus','queries'):
                    groups.setdefault((parts[0],parts[1]),[]).append(file)
            for (forum,split),files in groups.items():
                target=destination/forum/(split+'.jsonl'); target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w') as stream:
                    for file in sorted(files):
                        for batch in parquet.ParquetFile(file).iter_batches():
                            for row in batch.to_pylist():
                                stream.write(json.dumps(row)+'\n')
    metadata={'repositories':revisions,'directory':str(destination.resolve()),'source':'Official BEIR Hugging Face mirror'}
    dump(root/'cqadupstack_assets.json',metadata)
    print('CQADupStack mirror ready at',destination,flush=True)
    return metadata


def download(root='data/benchmark_cache', datasets=None, mirror=False):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in (list(SOURCES) if datasets is None else datasets):
        completed=root/(name+'_assets.json')
        if completed.exists():
            metadata=json.loads(completed.read_text())
            if Path(metadata['directory']).is_dir():
                manifest[name]=metadata
                print(f'{name} already available at {metadata["directory"]}',flush=True)
                continue
        if name=='cqadupstack' and mirror:
            manifest[name]=download_cqa_mirror(root)
            continue
        url, expected_md5 = SOURCES[name]
        archive = root / (name + '.zip')
        if not archive.exists():
            partial = archive.with_suffix('.zip.part')
            print(f'Downloading {name} from {url}', flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            partial.rename(archive)
        if expected_md5:
            md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            if md5 != expected_md5:
                raise ValueError(f'{archive} does not match the published archive checksum')
        destination = root / name
        if not destination.exists():
            destination.mkdir()
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    target = (destination / member.filename).resolve()
                    if not target.is_relative_to(destination.resolve()) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError('Unsafe archive member')
                zipped.extractall(destination)
        manifest[name] = {'url': url, 'archive_sha256': sha(archive), 'directory': str(destination.resolve())}
        dump(root / (name + '_assets.json'), manifest[name])
        print(f'{name} ready at {destination}', flush=True)
    dump(root / 'assets.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/benchmark_cache'))
    parser.add_argument('--datasets', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument('--mirror', action='store_true',help='Use the official BEIR Hugging Face mirror for CQADupStack')
    args = parser.parse_args(); download(args.cache, args.datasets,args.mirror)
