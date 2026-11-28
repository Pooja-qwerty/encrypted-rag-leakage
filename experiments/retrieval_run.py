"""Retrieval controls for datasets without reviewed topic labels."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil

import numpy as np

from .benchmark_run import encode, retrieval_quality
from .common import dump, sha, derive_key
from .crypto import retrieve, load_vector_secret_bytes


def run(prepared, output, embedding='bge', key_count=3, root_key=None):
    prepared,output=Path(prepared),Path(output)
    manifest=json.loads((prepared/'manifest.json').read_text())
    if sha(prepared/'dataset.json')!=manifest['dataset_sha256']:
        raise ValueError('Dataset hash mismatch')
    data=json.loads((prepared/'dataset.json').read_text())
    if key_count<1:
        raise ValueError('Positive key count required')
    output.mkdir(parents=True,exist_ok=False)
    files=sorted(Path('experiments').glob('*.py')); code=output/'code';code.mkdir()
    dump(output/'protocol.json',{'task':'retrieval_only','dataset_manifest':manifest,'embedding':embedding,
        'key_count':key_count,'top_k':3,'source_hashes':{str(p):sha(p) for p in files},
        'rules':['No topic-inference accuracy is computed without reviewed labels.',
            'Same corpus and questions in plaintext and three separately derived Cloaked factor-1.5 keys.',
            'All judged test positives plus fixed random distractors; not an official full-corpus score.',
            'BGE uses cached pinned weights, CPU, 256 tokens, no instruction prefix.',
            'No classifier or retriever tuning against these test outcomes.']})
    for file in files:
        shutil.copyfile(file,code/file.name)
    x,q,queries,metadata=encode(data,embedding);dump(output/'encoding.json',metadata)
    rng=np.random.default_rng(2026113003);ids=['r_'+rng.bytes(12).hex() for _ in data['records']]
    root_key=load_vector_secret_bytes() if root_key is None else root_key
    rows=[]
    for configuration,key in [('plaintext',-1)]+[('cloaked_1.5',i) for i in range(key_count)]:
        returned=asyncio.run(retrieve(x,q,ids,None if key<0 else 1.5,None if key<0 else derive_key(root_key,840000+key)))
        dump(output/f'{configuration}_key{key}_view.json',{'targets':[
            {'query_id':f'q{i}','chunk_ids':[ids[j] for j in hit]} for i,hit in enumerate(returned)]})
        rows.append({'configuration':configuration,'key':key,**retrieval_quality(data['targets'],returned,[r['id'] for r in data['records']])})
        dump(output/'retrieval_quality.json',rows)
        print(f'{data["name"]}: retrieval control finished {configuration}/key{key}',flush=True)
    lines=['# FiQA retrieval controls','','Topic-inference accuracy is not reported: financial subtopic labels are unreviewed.',
        '',f'Encoder: {embedding}. Indexed documents: {len(data["records"])}. Test questions: {len(data["targets"])}.',
        '', '| Configuration | Recall@3 | nDCG@3 | Hit@3 |','|---|---:|---:|---:|']
    for config in ['plaintext','cloaked_1.5']:
        selected=[r for r in rows if r['configuration']==config]
        values=[100*np.mean([r[m] for r in selected]) for m in ['recall_at_3','ndcg_at_3','hit_at_3']]
        lines.append(f'| {config} | {values[0]:.1f}% | {values[1]:.1f}% | {values[2]:.1f}% |')
    lines+=['','## Limits','']+['- '+item for item in manifest['limits']]+[
        '- Keyword suggestions in the label-review CSV are not gold labels and are never used for these measurements.',
        '- Topic-inference experiments require reviewed query and indexed-document labels; query labels alone are insufficient.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--embedding',choices=['bge','lsa'],default='bge');parser.add_argument('--keys',type=int,default=3)
    args=parser.parse_args();run(args.data,args.output,args.embedding,args.keys)
