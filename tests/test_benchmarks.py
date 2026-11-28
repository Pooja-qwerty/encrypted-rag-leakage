import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.benchmark_prepare import Components, chunk_document, dialogue_queries, prepare_dialogue
from experiments.benchmark_run import histories, retrieval_quality, run, score
from experiments.common import dump, sha


class BenchmarkTests(unittest.TestCase):
    def test_complete_local_runner_freezes_attacks_and_scores_both_crypto_configurations(self):
        records=[]; background=[]; targets=[]
        probes={family:[] for family in ['human','template','llm_authored']}
        for topic,words in [('A','amber orange red warm'),('B','blue green cyan cool')]:
            records.extend({'id':f'{topic}{i}','topic':topic,'text':words+' document information example'} for i in range(4))
            for role,count,destination in [('background',2,background),('target',16,targets)]:
                destination.extend({'id':f'{role}{topic}{i}','topic':topic,'text':words+' question',
                    'qrels':[f'{topic}0']} for i in range(count))
            for family in probes:
                probes[family].extend({'id':f'{family}{topic}{i}','topic':topic,'text':words+' question'} for i in range(10))
        data={'name':'cqadupstack','topics':['A','B'],'records':records,'background':background,
              'targets':targets,'probes':probes,'sessions':[]}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); prepared=root/'data'; prepared.mkdir()
            dump(prepared/'dataset.json',data)
            dump(prepared/'manifest.json',{'dataset':'cqadupstack','dataset_sha256':sha(prepared/'dataset.json'),
                'topics':2,'records':len(records),'limits':['Synthetic unit-test fixture only']})
            active,known=run(prepared,root/'run',embedding='lsa',key_count=1,orders=(1,),label_seeds=(0,),root_key=bytes([7])*32)
            self.assertEqual({r['configuration'] for r in active},{'plaintext','cloaked_1.5'})
            self.assertEqual({r['method'] for r in known},{'hard','soft'})
            self.assertTrue((root/'run/plaintext_key-1/human/static_1_trace.json').exists())
            self.assertTrue((root/'run/active_summary.json').exists())

    def test_duplicate_components_keep_transitively_related_queries_together(self):
        groups=Components(); groups.join('query1','doc'); groups.join('query2','doc'); groups.join('query3','query2')
        self.assertEqual(groups.find('query1'),groups.find('query3'))
        self.assertNotEqual(groups.find('query1'),groups.find('unrelated'))

    def test_reference_spans_map_to_overlapping_chunks_and_context_has_no_future_or_agent_text(self):
        text=' '.join(f'word{i}' for i in range(400))
        document={'doc_text':text,'spans':{'a':{'start_sp':0,'end_sp':10}}}
        chunks=chunk_document('dmv','document',document)
        turns=[{'turn_id':1,'role':'user','utterance':'First user question','references':[]},
               {'turn_id':2,'role':'agent','utterance':'SECRET AGENT ANSWER','references':[{'doc_id':'document','id_sp':'a'}]},
               {'turn_id':3,'role':'user','utterance':'A later user question','references':[{'doc_id':'document','id_sp':'a'}]}]
        data={'dial_data':{'dmv':[{'dial_id':'dialogue','turns':turns}]}}
        queries=dialogue_queries(data,{'dmv':{'document':document}},{('dmv','document'):chunks},'validation')
        self.assertEqual(queries[0]['qrels'],[chunks[0]['id']])
        self.assertNotIn('later',queries[0]['retrieval_text'])
        self.assertNotIn('SECRET',queries[1]['retrieval_text'])
        self.assertIn('First user question',queries[1]['retrieval_text'])

    def test_natural_histories_preserve_order_and_do_not_fabricate_long_sessions(self):
        data={'topics':['A','B'],'targets':[{'id':'a','topic':'A'},{'id':'b','topic':'A'},{'id':'c','topic':'B'}],
              'sessions':[{'queries':['b','a']},{'queries':['c']}]}
        result=histories(data,(1,2,4))
        self.assertEqual(result[('natural_dialogue',2)][0],[[1,0]])
        self.assertNotIn(('natural_dialogue',4),result)
        self.assertEqual(len(result[('natural_dialogue',0)][0]),2)

    def test_retrieval_metrics_use_judged_documents_not_topic_overlap(self):
        quality=retrieval_quality([{'qrels':['relevant']}],np.array([[1,0,2]]),['unrelated','relevant','also_unrelated'])
        self.assertEqual(quality['recall_at_3'],1)
        self.assertEqual(quality['ndcg_at_3'],1)
        result=score(np.zeros((2,4)),[[0],[1]],np.array([0,1]))
        self.assertAlmostEqual(result['accuracy'],.25)

    def test_dialogue_adapter_uses_original_split_and_separate_training_sessions(self):
        bank=json.loads(Path('data/benchmark_probes.json').read_text())
        documents={}; training={}; validation={}
        for topic in ['dmv','ssa','studentaid','va']:
            text=' '.join(['service information application eligibility documents benefits request support']*20)
            documents[topic]={'doc':{'doc_text':text,'spans':{'1':{'start_sp':0,'end_sp':30}}}}
            def dialogue(number,split):
                word=chr(97+number//26)+chr(97+number%26)
                return {'dial_id':f'{topic}_{split}_{number}','turns':[{
                    'turn_id':1,'role':'user','utterance':f'{split} question {topic} unique{word}',
                    'references':[{'doc_id':'doc','id_sp':'1'}]}]}
            training[topic]=[dialogue(i,'training') for i in range(45)]
            validation[topic]=[dialogue(i,'validation') for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,payload in [('multidoc2dial_doc.json',{'doc_data':documents}),
                ('multidoc2dial_dial_train.json',{'dial_data':training}),
                ('multidoc2dial_dial_validation.json',{'dial_data':validation})]:
                (root/name).write_text(json.dumps(payload))
            prepared=prepare_dialogue(root,bank)
        probe_groups={q['group'] for q in prepared['probes']['human']}
        background_groups={q['group'] for q in prepared['background']}
        target_groups={q['group'] for q in prepared['targets']}
        self.assertFalse(probe_groups & background_groups or probe_groups & target_groups or background_groups & target_groups)
        self.assertEqual(len(prepared['probes']['human']),40)
        self.assertEqual(len(prepared['sessions']),12)


if __name__=='__main__':
    unittest.main()
