import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.additional_data import fetch_file, stream_hash
from experiments.additional_prepare import qrecc_audit, topiocqa
from experiments.benchmark_run import histories, run as attack_run
from experiments.common import dump, sha
from experiments.retrieval_run import run as retrieval_run


class AdditionalBenchmarkTests(unittest.TestCase):
    def test_resumed_download_appends_only_after_partial_content_response(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'file'; target.with_name('file.part').write_bytes(b'abc')
            response=io.BytesIO(b'def');response.status=206;response.headers={'Content-Length':'3'}
            with patch('urllib.request.urlopen',return_value=response) as mocked:
                fetch_file('https://example.invalid/file',target)
            self.assertEqual(mocked.call_args.args[0].get_header('Range'),'bytes=3-')
            self.assertEqual(target.read_bytes(),b'abcdef')
            self.assertEqual(stream_hash(target),hashlib.sha256(b'abcdef').hexdigest())

    def test_article_loader_uses_gold_title_when_followup_topic_is_blank(self):
        def row(conversation,turn,title,question,topic=''):
            return {'Conversation_no':conversation,'Turn_no':turn,'Topic':topic,'Question':question,
                'Answer':'SECRET ANSWER','Gold_passage':{'id':title,'title':title+' [SEP] History','text':'Original Wikipedia source text'}}
        training=[row(10,1,'Alpha','Training question alpha'),row(11,1,'Beta','Training question beta'),row(12,1,'Gamma','Training question gamma')]
        validation=[row(1,1,'Alpha','First user question'),row(1,2,'Alpha','A followup question'),row(1,3,'Beta','A new subject question')]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,rows in [('topiocqa_train.jsonl',training),('topiocqa_valid.jsonl',validation)]:
                (root/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            data=topiocqa(root,conversations=1,distractor_articles=1)
        self.assertEqual([q['topic'] for q in data['targets']],['Alpha','Alpha','Beta'])
        self.assertNotIn('',data['topics'])
        self.assertTrue(all('SECRET' not in r['text'] for r in data['records']))
        self.assertNotIn('new subject',data['targets'][0]['retrieval_text'])

    def test_article_switch_evaluation_uses_current_label_and_causal_recent_windows(self):
        labels=['A','A','B','B','C','C']
        data={'task':'current_article','topics':['A','B','C'],
            'targets':[{'id':str(i),'topic':topic} for i,topic in enumerate(labels)],
            'sessions':[{'queries':[str(i) for i in range(6)]}]}
        result=histories(data,(1,4))
        groups,truth=result[('switch_pooled',4)]
        self.assertEqual(groups,[[1,2,3,4]])
        self.assertEqual(truth.tolist(),[2])
        self.assertEqual(result[('switch_recent1',4)][0],[[4]])

    def test_unreviewed_finance_labels_cannot_enter_attack_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); data=root/'data';data.mkdir()
            dump(data/'dataset.json',{'topics':[],'task':'retrieval_only','label_status':'unreviewed'})
            dump(data/'manifest.json',{'dataset_sha256':sha(data/'dataset.json')})
            with self.assertRaisesRegex(ValueError,'Reviewed topic labels'):
                attack_run(data,root/'run')
            self.assertFalse((root/'run').exists())

    def test_qrecc_annotation_audit_does_not_claim_retrieval_or_privacy_results(self):
        row={'Question':'When was it founded?','Truth_rewrite':'When was the organization founded?',
             'Conversation_no':1,'Truth_answer':'Do not index this answer'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ['qrecc_train.json','qrecc_test.json']:
                dump(root/name,[row])
            result=qrecc_audit(root,root/'audit')
            audit=json.loads((root/'audit/annotation_audit.json').read_text())
        self.assertEqual(result['test']['rewritten_text_fraction'],1)
        self.assertEqual(audit['retrieval_status'],'deferred_by_user_pending_passage_corpus')
        self.assertNotIn('accuracy',audit)

    def test_unlabeled_retrieval_controls_use_sdk_without_reporting_topic_accuracy(self):
        data={'name':'fiqa','records':[{'id':str(i),'text':words} for i,words in enumerate([
            'amber orange red document example','amber orange warm document example',
            'blue green cyan document example','blue green cool document example'])],
            'background':[],'probes':{},'targets':[{'id':'q','text':'amber orange question','qrels':['0']}],
            'label_status':'unreviewed','task':'retrieval_only'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prepared=root/'data';prepared.mkdir()
            dump(prepared/'dataset.json',data)
            dump(prepared/'manifest.json',{'dataset_sha256':sha(prepared/'dataset.json'),'limits':['Unit-test fixture']})
            rows=retrieval_run(prepared,root/'run','lsa',key_count=1,root_key=bytes([8])*32)
        self.assertEqual({r['configuration'] for r in rows},{'plaintext','cloaked_1.5'})
        self.assertTrue(all('accuracy' not in r for r in rows))


if __name__=='__main__':
    unittest.main()
