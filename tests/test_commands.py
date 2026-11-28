"""Check the public workflow without network access or full dataset runs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from experiments.__main__ import main
from experiments.assets import fetch


class CommandTests(unittest.TestCase):
    def test_download_defaults_to_main_datasets_and_never_opts_into_large_archive(self):
        with patch('experiments.benchmark_data.download') as primary, patch('experiments.additional_data.download') as extra:
            main(['download'])
            primary.assert_called_once_with(datasets=['cqadupstack', 'multidoc2dial'], mirror=True)
            extra.assert_not_called()
            primary.reset_mock()
            main(['download', 'cqadupstack', 'fiqa', 'qrecc'])
            primary.assert_called_once_with(datasets=['cqadupstack'], mirror=True)
            extra.assert_called_once_with(datasets=['fiqa', 'qrecc'], include_qrecc_corpus=False)

    def test_large_download_needs_explicit_qrecc_selection(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(['download', 'fiqa', '--include-qrecc-corpus'])
        self.assertEqual(error.exception.code, 2)
        with patch('experiments.additional_data.download') as download:
            main(['download', 'qrecc', '--include-qrecc-corpus'])
            download.assert_called_once_with(datasets=['qrecc'], include_qrecc_corpus=True)

    def test_preparation_routes_annotations_separately_from_attack_data(self):
        with patch('experiments.benchmark_prepare.prepare') as primary, patch('experiments.additional_prepare.prepare') as extra:
            main(['prepare', 'cqadupstack'])
            primary.assert_called_once_with('cqadupstack', Path('data/benchmark_cache'), Path('results/benchmarks/cqadupstack/data'))
            main(['prepare', 'qrecc'])
            extra.assert_called_once_with('qrecc', Path('data/benchmark_cache'), Path('results/benchmarks/qrecc/annotations'))

    def test_fiqa_stays_retrieval_only_and_run_options_reach_attack_runner(self):
        with patch('experiments.retrieval_run.run') as retrieval, patch('experiments.benchmark_run.run') as attack:
            main(['run', 'fiqa'])
            retrieval.assert_called_once_with(Path('results/benchmarks/fiqa/data'), Path('results/benchmarks/fiqa/run'),
                                              embedding='bge', key_count=3)
            attack.assert_not_called()
            main(['run', 'topiocqa', '--data', '/tmp/input', '--output', '/tmp/output', '--keys', '1', '--embedding', 'lsa'])
            attack.assert_called_once_with(Path('/tmp/input'), Path('/tmp/output'), embedding='lsa', key_count=1)

    def test_reports_and_check_root_dispatch_to_real_entry_points(self):
        with patch('experiments.benchmark_report.run') as report:
            main(['report', '/tmp/run'])
            report.assert_called_once_with(Path('/tmp/run'))
        with patch('experiments.padding.stronger_controls') as stronger:
            main(['checks', 'stronger', '--root', '/tmp/checks'])
            stronger.assert_called_once_with(Path('/tmp/checks/padding'))

    def test_model_only_download_never_requests_ag_news_and_preserves_existing_metadata(self):
        api = Mock()
        api.model_info.return_value.sha = 'pinned-model'
        api.list_repo_files.return_value = ['model.safetensors']
        hub = SimpleNamespace(HfApi=Mock(return_value=api), snapshot_download=Mock(return_value='/cached/model'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'assets.json').write_text(json.dumps({'dataset_revision': 'old-pinned-data', 'dataset_path': '/cached/ag_news'}))
            with patch.dict('sys.modules', {'huggingface_hub': hub}), patch('experiments.assets.version', return_value='test'), redirect_stdout(io.StringIO()):
                result = fetch(root, model_only=True)
            api.dataset_info.assert_not_called()
            self.assertEqual(result['dataset_revision'], 'old-pinned-data')
            self.assertEqual(result['model_revision'], 'pinned-model')
            self.assertEqual(result, json.loads((root/'assets.json').read_text()))


if __name__ == '__main__':
    unittest.main()
