import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.probe_data import prior_sources, template_question, validate_bank
from experiments.probe_run import evaluate, fit_and_freeze, make_user_histories, query_requirements, summarize


class ConfirmationTests(unittest.TestCase):
    def test_small_switch_samples_skip_unrepresented_topic_diagnostics(self):
        topics = [str(i) for i in range(5)]
        target_view = {'targets': [{'query_id': f'q{i}', 'chunk_ids':['a']} for i in range(5)]}
        evaluator = {'topics':topics, 'present':topics,
                     'target_topics': {f'q{i}':str(i) for i in range(5)}}
        frozen = {(1,'static'):{0:np.zeros((1,5))}}
        with tempfile.TemporaryDirectory() as directory:
            with patch('experiments.probe_run.LENGTHS',(1,)), patch('experiments.probe_run.BUDGETS',(0,)):
                rows = evaluate(frozen, ['a'], target_view, evaluator, Path(directory), 1)
            self.assertTrue(all(np.isfinite(row['accuracy']) for row in rows))
            self.assertTrue((Path(directory)/'topic_errors.json').is_file())

    def test_question_roles_unique_and_template_lengths_matched(self):
        bank = json.loads(Path('data/confirmation_questions_v1.json').read_text())
        validate_bank(bank)
        for section in bank['topics'].values():
            for facet, question in zip(section['facets'], section['probes']):
                self.assertLessEqual(abs(len(template_question(facet, len(question.split())).split()) - len(question.split())), 2)
        section = next(iter(bank['topics'].values()))
        section['targets'][0] = section['probes'][0]
        with self.assertRaises(ValueError):
            validate_bank(bank)

    def test_history_labels_distinguish_dominant_from_current_topic(self):
        topics = np.repeat(np.arange(3), 16)
        for scenario in ('pure', 'mixed25', 'switch'):
            histories, truth = make_user_histories(topics, [0,1,2], 16, scenario, repeats=3)
            for group, label in zip(histories, truth):
                self.assertEqual(len(group), len(set(group)))
                observed = topics[group]
                if scenario == 'pure':
                    self.assertTrue(np.all(observed == label))
                elif scenario == 'mixed25':
                    self.assertEqual(np.sum(observed == label), 12)
                else:
                    self.assertTrue(np.all(observed[-8:] == label))
                    self.assertTrue(np.all(observed[:8] != label))
        with self.assertRaises(ValueError):
            make_user_histories(topics, [0,1,2], 17, 'pure')

    def test_repetitions_do_not_count_as_independent_cohorts_and_missing_threshold_explicit(self):
        base = dict(configuration='encrypted', probe_source='template', strategy='static', scenario='pure',
                    aggregation='pooled', history_length=4, active_requests=10)
        rows = [{**base, 'cohort':0, 'accuracy':1.} for _ in range(10)] + [{**base, 'cohort':1, 'accuracy':0.}]
        result = summarize(rows)[0]
        self.assertEqual(result['cohorts'], 2)
        self.assertEqual(result['measurements'], 11)
        self.assertEqual(result['accuracy_mean'], .5)
        self.assertIsNone(query_requirements([result])[0]['first_tested_budget_reaching_threshold'])

    def test_freeze_boundary_exposes_no_target_feedback_and_saves_every_budget(self):
        view = {'topics':['A','B'], 'record_ids':['a','b'], 'probes':[
            {'query_id':f'p{i}', 'probe_topic':'A' if i%2 else 'B', 'chunk_ids':['a' if i%2 else 'b']}
            for i in range(100)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch('experiments.probe_run.BUDGETS', (0,2,4)):
                result = fit_and_freeze(view, path, [1])
            self.assertEqual(set(result[(1,'static')]), {0,2,4})
            self.assertTrue((path/'adaptive_1_associations.npz').exists())
            self.assertFalse(list(path.glob('*target*')))

    def test_prior_inventory_covers_nested_roles_and_topics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'pool.json'
            path.write_text(json.dumps({'topics':['old'], 'splits':{'train':{'index':{
                'old':[{'source_hash':'h', 'text':'a prior document'}]}}}}))
            sources, chunks, topics = prior_sources([path])
            self.assertEqual(sources, {'h'}); self.assertEqual(topics, {'old'}); self.assertEqual(len(chunks), 1)


if __name__ == '__main__':
    unittest.main()
