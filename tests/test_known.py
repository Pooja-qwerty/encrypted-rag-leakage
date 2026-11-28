import unittest
import numpy as np

from experiments.known_attack import build_graph, complete_labels, known_scores, anchor_matrix, predict_scores
from experiments.known_attack import (fit_known, normalize_evidence, query_evidence,
                             history_evidence)
from experiments.common import fair_predictions
from experiments.known_run import nested_labels


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.view = {'topics': ['A', 'B'], 'queries': [
            {'query_id': 'q0', 'record_ids': ['a', 'b']},
            {'query_id': 'q1', 'record_ids': ['b', 'c']},
            {'query_id': 'q2', 'record_ids': ['d']}]}
        self.graph = build_graph(self.view)

    def test_hard_baseline_identical_and_soft_anchors_preserved(self):
        known = {'a': 0, 'c': 1}
        groups = np.array([0, 0, 1, -1])
        old, _ = known_scores(self.graph, known, 2, groups)
        provisional = predict_scores(old['known'])
        anchors, anchored = anchor_matrix(self.graph, known, 2)
        provisional[anchored] = anchors[anchored].argmax(axis=1)
        expected, _ = complete_labels(self.graph, provisional, 2)
        records, _ = fit_known(self.graph, known, 2, groups)
        np.testing.assert_array_equal(records['hard'].argmax(axis=1), expected)
        np.testing.assert_array_equal(records['soft'][[0, 2]], [[1, 0], [0, 1]])
        np.testing.assert_allclose(records['soft'].sum(axis=1), 1)
        np.testing.assert_allclose(records['soft'][3], [.5, .5])

    def test_zero_labels_cannot_assign_a_semantic_topic_with_soft_evidence(self):
        records, _ = fit_known(self.graph, {}, 2, None)
        np.testing.assert_allclose(records['soft'], .5)
        queries = query_evidence(self.view, self.graph, records['soft'])
        scores = history_evidence(queries, [['q0', 'q1'], ['q2']])
        np.testing.assert_allclose(fair_predictions(scores), .5)
        with self.assertRaises(ValueError):
            history_evidence(queries, [['q0', 'q0']])

    def test_keeping_evidence_changes_history_decisions_without_new_information(self):
        values = np.array([[.51, .49], [.51, .49], [.01, .99]])
        self.assertEqual(np.bincount(values.argmax(axis=1)).argmax(), 0)
        self.assertEqual(values.mean(axis=0).argmax(), 1)
        np.testing.assert_allclose(fair_predictions(np.array([[1, 1], [0, 1]])), [[.5, .5], [0, 1]])
        with self.assertRaises(ValueError):
            normalize_evidence(np.array([[1, -1]]))

    def test_disclosures_nested_and_never_exceed_original_pairs(self):
        known = {str(i): i % 2 for i in range(100)}
        small = nested_labels(known, .001, .01, 0)
        large = nested_labels(known, .005, .01, 0)
        self.assertEqual(len(small), 10)
        self.assertTrue(small.items() <= large.items() <= known.items())
        self.assertEqual(nested_labels(known, .01, .01, 0), known)
        with self.assertRaises(ValueError):
            nested_labels(known, .02, .01, 0)


if __name__ == '__main__':
    unittest.main()
