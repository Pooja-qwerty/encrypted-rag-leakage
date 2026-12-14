# Topic inference from encrypted retrieval logs

Can an observer infer a user's topic from the document IDs returned by encrypted retrieval?

We test two attacks: **known-label inference**, which starts with a small set of labeled document IDs, and **active probing**, which learns ID associations by issuing topic-specific questions without verified record labels. Both combine evidence across linked searches. Candidate topic names are public; this is not unrestricted discovery of an unknown topic taxonomy.

The experiments use BGE embeddings and the **IronCore Alloy SDK / Cloaked AI** for local vector encryption, with plaintext controls and three encrypted keys at approximation factor 1.5. Retrieval runs locally over encrypted vectors; no hosted service or answer-generation model is required. The attacker receives ID-only traces, its own probe intents and any explicitly disclosed labels. Target query text, private documents, embeddings and keys remain outside its view.

Read [RESULTS.md](RESULTS.md) for findings and limits, and [REFERENCES.md](REFERENCES.md) for sources and attribution. For a full command walkthrough from setup to plots, including MS MARCO, see [QUICKSTART.md](QUICKSTART.md).

## Setup

Run from the repository root with Python 3.10+:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-encoder.txt
```

For repeatable key families, copy `.env.example` to `.env` if you do not already have one. Generate a key with the command below and paste it into `CLOAK_VECTOR_SECRET`:

```sh
python -c "import secrets; print(secrets.token_hex(32))"
```

Keep `.env` private. With no configured secret, the experiment generates an ephemeral key. Datasets, model weights and generated runs are excluded from Git.

## Download

Download the pinned BGE encoder and the two main datasets:

```sh
python -m experiments download-model
python -m experiments download cqadupstack multidoc2dial
```

Completed dataset downloads are reused. CQADupStack uses the official BEIR Hugging Face mirror. Source revisions and checksums are saved in `data/benchmark_cache/`; encoder metadata is in `data/model_cache/assets.json`. Preparation and runs use local files and do not download assets automatically.

## Main experiments

| Dataset | Task | Prepared subset |
|---|---|---|
| CQADupStack | Infer one of twelve community topics | 6,000 posts, 576 human target questions; synthetic linked histories |
| MultiDoc2Dial | Infer one of four service domains | 2,771 chunks, 200 human-authored constructed dialogues; original turn order |

For each dataset, prepare the subset, run both attacks, then generate the report:

```sh
python -m experiments prepare cqadupstack
python -m experiments run cqadupstack
python -m experiments report results/benchmarks/cqadupstack/run

python -m experiments prepare multidoc2dial
python -m experiments run multidoc2dial
python -m experiments report results/benchmarks/multidoc2dial/run
```

The run compares hard and soft known-label evidence, human/template/varied authored probes, fixed and adaptive selection, and linked-history lengths. It saves retrieval quality alongside attack accuracy. Candidate probe responses are precomputed locally; the counted query budget includes only selected probes, and adaptive selection cannot inspect future responses.

Each dataset writes `results/benchmarks/DATASET/data/` and `run/`. Run outputs include `REPORT.md`, tables, plots, ID-only views, evaluation files, protocols and source snapshots. Evaluator-only labels are separate from attacker views.

Existing output directories are preserved. For another run, use an unused path:

```sh
python -m experiments run cqadupstack --output results/benchmarks/cqadupstack/repeat
```

Use `--keys 1` for a smaller run, or `--embedding lsa` for a separate TF-IDF/LSA control. These change the experiment and do not reproduce the reported three-key BGE results. Embedding caches can resume; attack runs are not automatically resumed.

## Related topics, fresh data and padding

After both main runs are complete at their default paths:

```sh
python -m experiments checks prepare
python -m experiments checks related
python -m experiments checks fresh
python -m experiments checks padding
python -m experiments checks stronger
python -m experiments checks report
```

These checks compare related versus separated rival communities with shared anchor documents/questions, confirm the frozen attack on source-disjoint CQADupStack data, and simulate random cover fetches. The stronger controls test clean IDs from the attacker's own probes and analytical noise correction. They were added after initial padding results and are exploratory.

Read `results/final_checks/REPORT.md`. Padding only changes a **fetch-only observer's** view; it does not hide true result IDs from the search server. Fetch counts are simulated costs, not measured latency or bandwidth. For a repeat, pass the same unused `--root results/final_checks_repeat` to all six commands. These checks require the full three-key main runs, original embedding caches and unchanged probe bank at the default paths.

## Additional datasets

```sh
python -m experiments download topiocqa fiqa qrecc

python -m experiments prepare topiocqa
python -m experiments run topiocqa
python -m experiments report results/benchmarks/topiocqa/run

python -m experiments prepare fiqa
python -m experiments run fiqa

python -m experiments prepare qrecc
```

- **TopiOCQA:** small article-tracking pilot over supplied gold Wikipedia passages, with public candidate article titles. Compares pooled and latest-query evidence, including true article switches. It is not a full-Wikipedia benchmark.
- **FiQA:** retrieval controls only; writes its report during the run. Financial-subtopic labels are not reviewed, so topic-inference accuracy is not reported.
- **QReCC:** question/rewriting annotations and audit only. The original passage corpus and retrieval experiments are deferred. The commands above do not download its 27.5 GB corpus. An explicit later download is `python -m experiments download qrecc --include-qrecc-corpus`; it verifies the archive without extracting it or starting experiments.

## Code layout

| Location | Purpose |
|---|---|
| `experiments/__main__.py` | Common download, prepare, run, report and checks commands |
| `benchmark_data.py`, `additional_data.py`, `assets.py` | Explicit dataset and model downloads |
| `benchmark_prepare.py`, `additional_prepare.py` | Fixed subsets, query splits and relevance annotations |
| `benchmark_run.py`, `benchmark_report.py` | Shared attack evaluation and reporting |
| `known_attack.py`, `probe_attack.py` | Graph-based label inference and query-based ID associations |
| `crypto.py`, `common.py` | Local SDK encryption and shared helpers |
| `final_checks.py`, `padding.py`, `final_report.py` | Matched-topic, fresh-data and defense checks |
| `retrieval_run.py` | Retrieval-only control for FiQA |
| `data/benchmark_probes.json` | Frozen template and assistant-authored probe bank |
| `tests/` | Attack, data-split, runner and original-file checks |

Python filenames in the table are under `experiments/`. Earlier AG News and 20 Newsgroups controlled studies remain available; see [their commands](docs/controlled_studies.md). Their settings and percentages differ from the main human-question benchmarks.

## Tests and command help

```sh
python -m unittest discover -s tests
python -m experiments --help
```
