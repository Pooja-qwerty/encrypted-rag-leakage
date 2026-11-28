# Earlier controlled studies

These reproduce the earlier AG News known-label study and 20 Newsgroups active-probing study. The main human-question benchmarks are described in the root README. Run from the repository root after installing `requirements-encoder.txt`.

## AG News

Explicitly download the pinned encoder and AG News, prepare workloads, then evaluate:

```sh
python -m experiments.assets
python -m experiments.known_data results/known/prepared
python -m experiments.known_run --prepared results/known/prepared --logs results/known/logs --output results/known/run
```

The default preparation uses ten workload seeds, 52,010 indexed records and 2,000 searches. Add `--seeds 0` to preparation and evaluation for one workload. This controlled study uses exact retrieval, a transductive graph and synthetic topic histories. It is not directly comparable to the encrypted BGE human-question results.

## 20 Newsgroups

```sh
python -m experiments.probe_data --download
python -m experiments.probe_data --output results/probing/dataset
python -m experiments.probe_run --dataset results/probing/dataset --output results/probing/run
python -m experiments.report results/probing/run
```

This study uses TF-IDF/LSA, synthetic histories and assistant-authored target/probe questions. It includes plaintext and local SDK retrieval, fixed/adaptive selection and three keys/orders. It does not isolate an LLM-generation effect.

Use fresh output directories when repeating a study. Prepared data, caches and results remain local and are excluded from Git. Download commands need network access; preparation and experiments use cached files. See the modules' `--help` output for smaller-run options. Results and limitations are recorded in `RESULTS.md` at the repository root.
