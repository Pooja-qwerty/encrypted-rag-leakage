"""Explicit, resumable downloads for the next three benchmark datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

from .common import dump


def stream_hash(path, algorithm='sha256'):
    value=hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def fetch_file(url, target):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        return target
    partial=target.with_name(target.name+'.part'); offset=partial.stat().st_size if partial.exists() else 0
    request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
    with urllib.request.urlopen(request,timeout=120) as response:
        resume=offset>0 and response.status==206
        if not resume:
            offset=0
        expected=response.headers.get('Content-Length'); received=0
        with partial.open('ab' if resume else 'wb') as stream:
            while True:
                block=response.read(1024*1024)
                if not block:
                    break
                stream.write(block); received+=len(block)
                if received%(64*1024*1024)<1024*1024:
                    print(f'{target.name}: {(offset+received)/1024**2:.0f} MiB downloaded',flush=True)
        if expected is not None and received!=int(expected):
            raise IOError('Download incomplete; rerun to resume the partial file')
    partial.rename(target)
    return target


def snapshot(repo, patterns):
    from huggingface_hub import HfApi, snapshot_download
    revision=HfApi().dataset_info(repo).sha
    path=Path(snapshot_download(repo,repo_type='dataset',revision=revision,allow_patterns=patterns))
    return path,revision


def parquet_jsonl(source, target):
    import pyarrow.parquet as parquet
    with Path(target).open('w') as stream:
        for file in sorted(source):
            for batch in parquet.ParquetFile(file).iter_batches():
                for row in batch.to_pylist():
                    stream.write(json.dumps(row)+'\n')


def download(root='data/benchmark_cache', datasets=('topiocqa','qrecc','fiqa'), include_qrecc_corpus=False):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    for name in datasets:
        metadata_path=root/(name+'_assets.json')
        metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else None
        if metadata is not None and Path(metadata['directory']).exists():
            if name!='qrecc' or not include_qrecc_corpus or metadata.get('corpus_archive'):
                print(name,'already downloaded',flush=True); continue
        destination=root/name; destination.mkdir(exist_ok=True)
        repositories={}
        if name=='topiocqa':
            source,revision=snapshot('McGill-NLP/TopiOCQA',['data/*.jsonl','README.md'])
            repositories['McGill-NLP/TopiOCQA']=revision
            for file in (source/'data').glob('*.jsonl'):
                shutil.copyfile(file,destination/file.name)
            if not (destination/'topiocqa_train.jsonl').exists() or not (destination/'topiocqa_valid.jsonl').exists():
                raise ValueError('Official TopiOCQA question files not found')
            metadata={'scope':'Question annotations and supplied gold Wikipedia passages; not the 25M-passage corpus'}
        elif name=='fiqa':
            source,revision=snapshot('BeIR/fiqa',['**/*.parquet','README.md'])
            repositories['BeIR/fiqa']=revision
            for split in ('corpus','queries'):
                files=[p for p in source.rglob('*.parquet') if split in p.relative_to(source).parts]
                if not files:
                    raise ValueError(f'FiQA {split} Parquet files not found')
                parquet_jsonl(files,destination/(split+'.jsonl'))
            source,revision=snapshot('BeIR/fiqa-qrels',['**/*.tsv','*.tsv','README.md'])
            repositories['BeIR/fiqa-qrels']=revision
            qrels=destination/'qrels'; qrels.mkdir(exist_ok=True)
            for file in source.rglob('*.tsv'):
                shutil.copyfile(file,qrels/file.name)
            if not (qrels/'test.tsv').exists():
                raise ValueError('FiQA test relevance annotations not found')
            metadata={'scope':'Original BEIR corpus, questions and qrels; no gold financial-subtopic taxonomy'}
        else:
            source,revision=snapshot('slupart/qrecc',['qrecc_train.json','qrecc_test.json','README.md'])
            repositories['slupart/qrecc']=revision
            for name_ in ('qrecc_train.json','qrecc_test.json'):
                shutil.copyfile(source/name_,destination/name_)
            metadata={'scope':'Research mirror of original question/rewriting annotations; no answer snippets substituted for corpus passages',
                'corpus_ready':False}
            if include_qrecc_corpus:
                print('Downloading the original 27.5 GB QReCC passage archive; it will not be extracted automatically',flush=True)
                archive=fetch_file('https://zenodo.org/records/5760304/files/passages.zip',destination/'passages.zip')
                if stream_hash(archive,'md5')!='16c48fb9c4b9603b8ccc8ba3bd7d69c1':
                    raise ValueError('QReCC original passage archive checksum mismatch')
                metadata.update({'corpus_ready':True,'corpus_archive':str(archive.resolve()),'corpus_sha256':stream_hash(archive)})
        metadata.update({'repositories':repositories,'directory':str(destination.resolve()),
            'files':{str(p.relative_to(destination)):stream_hash(p) for p in destination.rglob('*') if p.is_file() and p.suffix!='.zip' and not p.name.endswith('.part')}})
        dump(metadata_path,metadata)
        print(name,'ready at',destination,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true',required=True)
    parser.add_argument('--datasets',nargs='+',choices=['topiocqa','qrecc','fiqa'],default=['topiocqa','qrecc','fiqa'])
    parser.add_argument('--cache',type=Path,default=Path('data/benchmark_cache'))
    parser.add_argument('--include-qrecc-corpus',action='store_true')
    args=parser.parse_args(); download(args.cache,args.datasets,args.include_qrecc_corpus)
