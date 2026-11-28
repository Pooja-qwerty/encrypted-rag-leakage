import unittest
from unittest.mock import patch
import numpy as np

from experiments.probe_attack import choose_next, exposure_corrected_associations, replay_prefixes


class AdaptiveProbeTests(unittest.TestCase):
    def setUp(self):
        self.view = {'topics': ['A', 'B'], 'record_ids': ['a', 'b', 'shared'], 'probes': [
            {'query_id': f'{t}{i}', 'probe_topic': t, 'chunk_ids': [cid, 'shared']}
            for i in range(4) for t, cid in [('A', 'a'), ('B', 'b')]]}

    def test_selector_rejects_future_results_and_truth(self):
        observed = {**self.view, 'probes': []}
        with self.assertRaises(ValueError):
            choose_next(self.view['probes'], observed)
        candidates = [{'query_id': r['query_id'], 'probe_topic': r['probe_topic']} for r in self.view['probes']]
        with self.assertRaises(ValueError):
            choose_next(candidates, {**observed, 'present_topics': ['A']})

    def test_each_choice_sees_exactly_issued_prefix_not_future_response_table(self):
        seen = []
        original = choose_next
        def spy(candidates, observed, strategy, seed):
            self.assertTrue(all(set(r) == {'query_id', 'probe_topic'} for r in candidates))
            seen.append([r['query_id'] for r in observed['probes']])
            return original(candidates, observed, strategy, seed)
        with patch('experiments.probe_attack.choose_next', side_effect=spy):
            prefixes = replay_prefixes(self.view, [0, 2, 4], 'adaptive')
        self.assertEqual([len(v) for v in seen], [0, 1, 2, 3])
        self.assertEqual(len({r['probe_topic'] for r in prefixes[2]['probes']}), 2)
        self.assertEqual(prefixes[4]['probes'][:2], prefixes[2]['probes'])
        self.assertEqual(len({r['query_id'] for r in prefixes[4]['probes']}), 4)

    def test_exposure_correction_removes_allocation_frequency_for_shared_record(self):
        view = {**self.view, 'probes': [self.view['probes'][i] for i in [0, 2, 4, 1]]}
        matrix = exposure_corrected_associations(view)
        np.testing.assert_allclose(matrix, [[1, 0], [0, 1], [.5, .5]])
        empty = exposure_corrected_associations({**self.view, 'probes': []})
        np.testing.assert_allclose(empty, 0)

    def test_static_allocation_balanced_and_complete_budget_recovers_same_library(self):
        static = replay_prefixes(self.view, [4, 8], 'static', seed=1)
        adaptive = replay_prefixes(self.view, [4, 8], 'adaptive', seed=1)
        self.assertEqual(sum(r['probe_topic'] == 'A' for r in static[4]['probes']), 2)
        np.testing.assert_allclose(exposure_corrected_associations(static[8]),
                                   exposure_corrected_associations(adaptive[8]))
        with self.assertRaises(ValueError):
            replay_prefixes(self.view, [9])

    def test_probe_library_override_keeps_corpus_and_target_vectors_fixed(self):
        from experiments.probe_run import prepare_world
        roles = {}
        for role in ('index', 'probes', 'targets'):
            roles[role] = {topic: [
                {'topic': topic, 'text': 'common document ' + word + ' ' + word + ' example ' + str(i),
                 'source_hash': f'{role}-{topic}-{i}'} for i in range(4)]
                for topic, word in [('A', 'baseball'), ('B', 'medicine')]}
        pool = {'topics': ['A', 'B'], 'splits': {'test': roles}}
        spec = {'seed': 5, 'split': 'test', 'present': ['A', 'B']}
        original = prepare_world(pool, spec, index_per_topic=3, dimensions=2)
        questions = [{'topic': topic, 'text': 'novel question vocabulary', 'source_hash': f'{topic}-{i}'}
                     for topic in ['A', 'B'] for i in range(4)]
        changed = prepare_world(pool, spec, index_per_topic=3, dimensions=2, probe_library=questions)
        self.assertEqual(original[0], changed[0])
        self.assertEqual(original[2], changed[2])
        np.testing.assert_allclose(original[3], changed[3])
        np.testing.assert_allclose(original[4][8:], changed[4][8:])
        self.assertEqual(original[5]['vocabulary'], changed[5]['vocabulary'])


if __name__ == '__main__':
    unittest.main()
