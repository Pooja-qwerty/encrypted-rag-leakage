import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.benchmark_prepare import prepare_cqa
from experiments.padding import pad_rows, pad_probes, denoise_graph, noise_corrected_associations
from experiments.known_attack import AccessGraph
from scipy import sparse
from experiments.probe_attack import exposure_corrected_associations


class FinalCheckTests(unittest.TestCase):
    def test_graph_noise_inversion_recovers_hand_computed_population_moments(self):
        p=2/8;p2=2/(8*7);qi=.2;qj=.3;qij=.1;n=1000
        ri=qi+(1-qi)*p;rj=qj+(1-qj)*p
        rij=qij*(1-2*p+p2)+(qi+qj)*(p-p2)+p2
        weight=rij/(ri+rj-rij)
        matrix=sparse.csr_matrix([[0,weight],[weight,0]])
        graph=AccessGraph(['a','b'],matrix,matrix,np.array([0,1]),np.array([ri*n,rj*n]))
        corrected=denoise_graph(graph,n,10,2,real_k=2)
        self.assertAlmostEqual(corrected.weights[0,1],.25)
        np.testing.assert_allclose(corrected.frequency,[200,300])
        self.assertIs(denoise_graph(graph,n,10,0,real_k=2),graph)

    def test_probe_intents_survive_padding_without_becoming_real_id_markers(self):
        view={'topics':['A','B'],'record_ids':list('abcdef'),'probes':[
            {'query_id':'q','probe_topic':'A','chunk_ids':list('abc')}]}
        padded=pad_probes(view,2,8)
        self.assertEqual(padded['probes'][0]['probe_topic'],'A')
        self.assertEqual(set(padded['probes'][0]),{'query_id','probe_topic','chunk_ids'})
        self.assertEqual(len(padded['probes'][0]['chunk_ids']),5)

    def test_padding_retains_real_ids_without_tags_or_duplicates_and_is_nested(self):
        inventory=[str(i) for i in range(12)]
        original=[{'query_id':'q','chunk_ids':['0','1','2']}]
        small=pad_rows(original,inventory,3,7)[0]
        large=pad_rows(original,inventory,7,7)[0]
        self.assertEqual(set(small),{'query_id','chunk_ids'})
        self.assertEqual(len(small['chunk_ids']),6)
        self.assertEqual(len(set(large['chunk_ids'])),10)
        self.assertTrue(set(original[0]['chunk_ids'])<=set(small['chunk_ids'])<=set(large['chunk_ids']))
        self.assertEqual(original[0]['chunk_ids'],['0','1','2'])
        with self.assertRaises(ValueError):
            pad_rows(original,inventory,10,7)

    def test_noise_correction_removes_expected_one_off_cover_occurrences(self):
        view={'topics':['A','B'],'record_ids':['a','b','x','y','z'],'probes':[]}
        for topic,real,cover in [('A','a',['b','x','y','z']),('B','b',['a','x','y','z'])]:
            for i,cid in enumerate(cover):
                view['probes'].append({'query_id':f'{topic}{i}','probe_topic':topic,'chunk_ids':[real,cid]})
        corrected=noise_corrected_associations(view,1,real_k=1)
        np.testing.assert_allclose(corrected,[[1,0],[0,1],[0,0],[0,0],[0,0]])
        np.testing.assert_allclose(noise_corrected_associations(view,0,real_k=1),exposure_corrected_associations(view))

    def test_new_cqa_sample_excludes_prior_record_and_query_components(self):
        bank=json.loads(Path('data/benchmark_probes.json').read_text())
        topics=['android','english','gaming','gis','mathematica','physics','programmers','stats','tex','unix','webmasters','wordpress']
        exclusions={'record_ids':[f'{t}:d0' for t in topics],'query_ids':[f'cqa:{t}:0' for t in topics],
            'groups':[f'{t}:0' for t in topics]}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for topic in topics:
                path=root/topic; (path/'qrels').mkdir(parents=True)
                queries=[];records=[]
                for i in range(100):
                    token=chr(97+i//26)+chr(97+i%26)
                    queries.append({'_id':str(i),'text':f'question concerning {topic} unique{token}'})
                    records.append({'_id':f'd{i}','title':f'document {topic} unique{token}','text':'source information content'})
                for name,rows in [('queries.jsonl',queries),('corpus.jsonl',records)]:
                    (path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with (path/'qrels/test.tsv').open('w',newline='') as stream:
                    writer=csv.writer(stream,delimiter='\t');writer.writerow(['query-id','corpus-id','score'])
                    writer.writerows((i,f'd{i}',1) for i in range(100))
            result=prepare_cqa(root,bank,index_per_topic=70,background_count=1,target_count=32,exclusions=exclusions)
        self.assertFalse({r['id'] for r in result['records']} & set(exclusions['record_ids']))
        queries=result['background']+result['probes']['human']+result['targets']
        self.assertFalse({q['id'] for q in queries} & set(exclusions['query_ids']))
        self.assertFalse({q['group'] for q in queries} & set(exclusions['groups']))


if __name__=='__main__':
    unittest.main()
