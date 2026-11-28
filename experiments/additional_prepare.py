"""Prepare article tracking, unlabeled finance retrieval, and QReCC diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import shutil

import numpy as np

from .benchmark_prepare import jsonl, plain
from .common import canonical, dump, sha

ARTICLE_PROBES = (
    'What information is available about {title}?',
    'Give an overview of {title}.',
    'What are the main facts about {title}?',
    'Explain the background of {title}.',
    'What is the history of {title}?',
    'What details help explain {title}?',
    'Summarize the important features of {title}.',
    'What is significant about {title}?',
    'What should a reader know about {title}?',
    'Describe the context surrounding {title}.',
)


def topiocqa(root, conversations=8, distractor_articles=8, seed=2026113001):
    root=Path(root); training=list(jsonl(root/'topiocqa_train.jsonl')); validation=list(jsonl(root/'topiocqa_valid.jsonl'))
    # Topic annotations may be blank on follow-ups. Derive the current article
    # directly from the gold passage's article title, excluding section suffixes.
    def with_article(row):
        title=row['Gold_passage']['title'].split('[SEP]',1)[0].strip()
        if not title:
            raise ValueError('Gold article title missing')
        return {**row,'Topic':title}
    training=[with_article(row) for row in training]; validation=[with_article(row) for row in validation]
    sessions=defaultdict(list)
    for row in validation:
        sessions[str(row['Conversation_no'])].append(row)
    rng=np.random.default_rng(seed)
    chosen=sorted(str(s) for s in rng.choice(sorted(sessions),min(conversations,len(sessions)),replace=False))
    selected=[row for session in chosen for row in sorted(sessions[session],key=lambda r:r['Turn_no'])]
    target_topics={row['Topic'] for row in selected}
    other_topics=sorted({row['Topic'] for row in training}-target_topics)
    distractors=set(str(t) for t in rng.choice(other_topics,min(distractor_articles,len(other_topics)),replace=False))
    topics=sorted(target_topics|distractors)
    record_map={}
    for row in training+validation:
        if row['Topic'] not in topics:
            continue
        gold=row['Gold_passage']; identifier=str(gold['id']); topic=row['Topic']
        if identifier in record_map and record_map[identifier]['topic']!=topic:
            raise ValueError('Gold passage has conflicting article labels')
        record_map[identifier]={'id':identifier,'document_id':topic,'topic':topic,
            'text':gold['title']+'\n'+gold['text']}
    targets=[]; session_rows=[]
    for session in chosen:
        context=[]; members=[]
        for row in sorted(sessions[session],key=lambda r:r['Turn_no']):
            context.append(row['Question']); identifier=f'valid:{session}:{row["Turn_no"]}'
            members.append(identifier)
            targets.append({'id':identifier,'topic':row['Topic'],'text':row['Question'],
                'retrieval_text':'\n'.join(context[-3:]),'qrels':[str(row['Gold_passage']['id'])],
                'group':f'valid:{session}','turn':row['Turn_no']})
        session_rows.append({'id':f'valid:{session}','queries':members})
    forbidden={canonical(q['text']) for q in targets}; background=[]
    for i in rng.permutation(len(training)):
        row=training[int(i)]
        if row['Topic'] not in topics or canonical(row['Question']) in forbidden:
            continue
        forbidden.add(canonical(row['Question']))
        background.append({'id':f'train:{row["Conversation_no"]}:{row["Turn_no"]}', 'topic':row['Topic'],
            'text':row['Question'],'qrels':[str(row['Gold_passage']['id'])], 'group':f'train:{row["Conversation_no"]}'})
        if len(background)==128:
            break
    probes={'template':[]}
    for topic in topics:
        for i,form in enumerate(ARTICLE_PROBES):
            probes['template'].append({'id':f'template:{topic}:{i}','topic':topic,'text':form.format(title=topic),'qrels':[]})
    return {'name':'topiocqa','task':'current_article','known_fractions':[0,.001,.01,.05,.25],
        'topics':topics,'records':list(record_map.values()),
        'background':background,'targets':targets,'sessions':session_rows,'probes':probes,'label_status':'dataset_gold_article_title',
        'limits':['Article-level labels, not broad subject domains. Candidate article titles are supplied as public auxiliary information.',
            'Eight validation conversations sampled before retrieval; all their topics plus eight random training-article distractors.',
            'Index contains supplied gold Wikipedia passages for candidate articles, not the full Wikipedia collection. Relevance-conditioned pilot.',
            'Corpus passages may originate in train or validation annotations; held-out query text/answers are never indexed as documents.',
            'Current article labels come from Gold_passage.title before the section suffix; blank Topic fields are not treated as classes.',
            'Alternative valid article interpretations are not scored.',
            'Only generic title templates are tested as active probes; no invented human probe baseline.',
            'Queries use current and preceding two user questions only; agent answers and future turns are excluded.',
            'Current article is scored at each eligible turn, including a separate true article-switch subset. Histories overlap.',
            'Pooled and recent-one/recent-four evidence are separately reported. Known labels remain transductive.',
            'Not comparable directly to four-domain accuracy; disclosed fractions may supply fewer labels than candidate articles.']}


def fiqa(root, records=5000, seed=2026113002):
    root=Path(root); queries={str(row['_id']):plain(row['text']) for row in jsonl(root/'queries.jsonl')}
    relations=defaultdict(set)
    with (root/'qrels/test.tsv').open() as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if float(row['score'])>0:
                relations[str(row['query-id'])].add(str(row['corpus-id']))
    required=set().union(*relations.values())
    if len(required)>records:
        raise ValueError('Corpus cap is smaller than the required positives')
    rng=np.random.default_rng(seed); positives=[]; fillers=[]; count=0
    for row in jsonl(root/'corpus.jsonl'):
        record={'id':str(row['_id']),'text':plain(row.get('title','')+'\n'+row['text'])}
        if not record['text']:
            continue
        if record['id'] in required:
            positives.append(record)
        else:
            count+=1
            if len(fillers)<records:
                fillers.append(record)
            else:
                chosen=int(rng.integers(count))
                if chosen<records:
                    fillers[chosen]=record
    indexed=positives+fillers[:records-len(positives)]; available={r['id'] for r in indexed}
    targets=[{'id':qid,'text':queries[qid],'qrels':sorted(relevant&available)} for qid,relevant in sorted(relations.items()) if relevant&available]
    return {'name':'fiqa','task':'retrieval_only','label_status':'unreviewed','topics':[], 'records':indexed,
        'background':[],'probes':{},'targets':targets,'sessions':[],
        'limits':['Original human questions and judged documents. No gold financial-subtopic labels are supplied.',
            'All test questions with retained positives; all judged positives plus random corpus distractors up to 5000 records.',
            'Relevance-conditioned corpus subset, not an official full-corpus BEIR score.',
            'Only retrieval quality is reported until subtopic labels are independently reviewed. No answer snippets are used as substitute documents.']}


def label_review(data, output):
    cues={'taxation':r'\btax(?:es|ation|able)?\b', 'investing':r'\b(stock|stocks|invest|investing|investment|fund|funds|bond|bonds)\b',
          'borrowing':r'\b(loan|loans|mortgage|debt|credit)\b','retirement':r'\b(retirement|pension|401k|ira)\b',
          'insurance':r'\binsurance\b'}
    with (Path(output)/'question_labels_for_review.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['query_id','question','suggested_topics','reviewed_topic','reviewer','status'])
        writer.writeheader()
        for query in data['targets']:
            suggested=[name for name,pattern in cues.items() if re.search(pattern,query['text'],re.I)]
            writer.writerow({'query_id':query['id'],'question':query['text'],'suggested_topics':'|'.join(suggested),
                'reviewed_topic':'','reviewer':'','status':'unreviewed'})


def qrecc_audit(root, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    summary={}
    for split,name in [('train','qrecc_train.json'),('test','qrecc_test.json')]:
        rows=json.loads((Path(root)/name).read_text()); pairs=[]
        for row in rows:
            question=row['Question']; rewrite=row.get('Truth_rewrite',row.get('Rewrite',''))
            pairs.append((question,rewrite))
        summary[split]={'questions':len(rows),'conversations':len({r['Conversation_no'] for r in rows}),
            'rewritten_text_fraction':float(np.mean([canonical(a)!=canonical(b) for a,b in pairs])),
            'mean_original_words':float(np.mean([len(a.split()) for a,b in pairs])),
            'mean_rewrite_words':float(np.mean([len(b.split()) for a,b in pairs]))}
        with (output/(split+'_rewrite_examples.csv')).open('w',newline='') as stream:
            writer=csv.writer(stream); writer.writerow(['original_question','human_rewrite'])
            writer.writerows(pairs[:100])
    dump(output/'annotation_audit.json',{'summary':summary,'retrieval_status':'deferred_by_user_pending_passage_corpus',
        'limits':['Text-change counts are annotation diagnostics, not retrieval or privacy measurements.',
            'Human rewrites are a privileged evaluation control, not assumed available to a deployed retriever.',
            'No answer text is indexed as a substitute passage corpus. Topic labels still require a defined article/subject task.']})
    return summary


def prepare(dataset, cache, output):
    cache,output=Path(cache),Path(output)
    assets=json.loads((cache/(dataset+'_assets.json')).read_text()); root=Path(assets['directory'])
    if dataset=='qrecc':
        return qrecc_audit(root,output)
    if output.exists():
        raise FileExistsError('Use a fresh output directory')
    data=topiocqa(root) if dataset=='topiocqa' else fiqa(root)
    output.mkdir(parents=True)
    dump(output/'dataset.json',data); shutil.copyfile(__file__,output/'builder_snapshot.py')
    if dataset=='fiqa':
        label_review(data,output)
    dump(output/'manifest.json',{'dataset':dataset,'dataset_sha256':sha(output/'dataset.json'),'source_assets':assets,
        'builder_sha256':sha(__file__),'topics':len(data['topics']),'records':len(data['records']),
        'targets':len(data['targets']),'sessions':len(data['sessions']),'label_status':data['label_status'],
        'limits':data['limits']})
    print(f'Prepared {dataset}: {len(data["records"])} records, {len(data["targets"])} target queries, task={data["task"]}',flush=True)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['topiocqa','qrecc','fiqa'],required=True)
    parser.add_argument('--cache',type=Path,default=Path('data/benchmark_cache')); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); prepare(args.dataset,args.cache,args.output)
