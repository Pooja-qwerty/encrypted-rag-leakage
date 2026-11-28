"""Explicitly download the pinned encoder, optionally with AG News."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path


def fetch(output='data/model_cache', model_revision='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
          dataset_revision='eb185aade064a813bc0b7f42de02595523103ca4', model_only=False):
    from huggingface_hub import HfApi, snapshot_download
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    model_id, dataset_id = 'BAAI/bge-base-en-v1.5', 'fancyzhx/ag_news'
    model_revision = api.model_info(model_id, revision=model_revision).sha
    files = api.list_repo_files(model_id, revision=model_revision)
    weights = 'model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
    model_path = snapshot_download(model_id, revision=model_revision, cache_dir=output / 'hub',
                                   allow_patterns=['*.json', '*.txt', 'tokenizer.model', weights])
    old = json.loads((output / 'assets.json').read_text()) if (output / 'assets.json').exists() else {}
    manifest = {**old, 'model_id': model_id, 'model_revision': model_revision, 'model_path': str(model_path),
                'versions': {n: version(n) for n in ('torch', 'sentence-transformers', 'datasets', 'huggingface-hub')}}
    if model_only:
        (output / 'assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print('Encoder ready at', output, flush=True)
        return manifest
    from datasets import load_dataset
    dataset_revision = api.dataset_info(dataset_id, revision=dataset_revision).sha
    dataset_path = output / 'ag_news'
    if not dataset_path.exists():
        dataset = load_dataset(dataset_id, revision=dataset_revision, cache_dir=str(output / 'datasets'))
        dataset.save_to_disk(str(dataset_path))
        cached_dataset_revision = dataset_revision
    else:
        cached_dataset_revision = old.get('dataset_revision', 'unknown-existing-cache')
        if cached_dataset_revision != dataset_revision:
            raise ValueError('Existing dataset cache has a different/unknown revision. Use a fresh --output directory.')
    manifest.update({'dataset_id': dataset_id, 'dataset_revision': cached_dataset_revision,
                     'dataset_path': str(dataset_path)})
    (output / 'assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Assets ready at', output, flush=True)
    print('Model revision:', model_revision)
    print('Next: .venv/bin/python -m experiments.known_data results/known/prepared --records 5000 --seeds 0 --assets ' + str(output))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='data/model_cache')
    p.add_argument('--model-revision', default='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a')
    p.add_argument('--dataset-revision', default='eb185aade064a813bc0b7f42de02595523103ca4')
    p.add_argument('--model-only', action='store_true', help='Download BGE without AG News')
    a = p.parse_args()
    fetch(a.output, a.model_revision, a.dataset_revision, a.model_only)
