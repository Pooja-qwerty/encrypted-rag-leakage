# Results

Percentages measure how often the attacker correctly guesses a simulated user's topic. They do not measure document recovery or discovery of every database topic.

## Final checks — November 28, 2026

Three checks are complete using genuine local Cloaked vector-search traces and four linked searches:

- **Fresh-data confirmation:** the frozen fixed-template attack reaches **59.74%**, compared with **59.33%** originally. The fresh sample contains 6,000 new indexed posts and 576 new human target questions across the same twelve communities. Record IDs/texts, human query source IDs and positive-qrel components are disjoint across samples, including source IDs crossing index/query roles. Encrypted retrieval Hit@3 is 78.36%. Histories remain synthetic; this confirms one new sample within the same candidate taxonomy.
- **Related-topic control:** changing only the rival communities lowers shared-anchor recall for WordPress (68.50% → 56.17%) and Android (81.17% → 71.67%), but raises it for Physics (72.50% → 82.00%). Each group has four communities and uses 40 fixed-template probes. Topic overlap is not a universal explanation for accuracy differences. These are conditional anchor recalls; whole-group macro accuracies are reported separately in the local report.
- **Cover-fetch simulation:** adding 27 random IDs to each true top-3 retrieval costs **10× logical record fetches**. CQADupStack active accuracy falls from 59.33% to 13.64% when both probes and target fetch logs are padded. A stronger attacker seeing clean IDs from its own probes still reaches **33.69%**. MultiDoc2Dial known-label accuracy falls from 76.17% to 26.94%, or **27.17%** with analytical graph noise correction (chance 25%). These different attack tasks are not directly comparable.

Padding only helps the stated **fetch-only observer**. The search server still sees the true top-3 results and retains the original inference accuracy. Fetch counts are simulated costs; network latency and encrypted document bandwidth are not measured. The client keeps the original three results, so retrieval relevance is unchanged by construction. Full download is an analytical constant-view control, not a deployed defense. There is no formal privacy guarantee.

The study protocol preceded the new retrieval outcomes. Stronger clean-probe and graph-correction controls were added after the initial padding results and are explicitly exploratory. Three keys/padding draws and repeated orders are not independent populations. All companion attacks are retained: on fresh data, human probes reach 42.47%, varied authored probes 58.37%, and soft known-label inference reaches 36.72% at 1% labels and 65.39% at 5%.

Full tables, observer definitions and limits: `results/final_checks/REPORT.md`. Machine-readable summaries: `summary.json`, `related.csv`, `padding.csv`, and `confirmation.csv` in that directory. All 33 tests pass; Jehan's original files match `origin/main`.

## Additional datasets — first runs

**TopiOCQA article-tracking pilot:** eight original conversations, 98 questions, 152 supplied gold Wikipedia passages, and 34 public candidate article titles. This is a relevance-conditioned small corpus, not full Wikipedia or a broad-domain test.

With four-question rolling windows and the complete 340 title-template probe library:

| Active evidence | All eligible windows | Windows ending at a true article switch |
|---|---:|---:|
| Pool four retrievals | 40.9% | 15.8% |
| Use the latest retrieval only | 36.7% | 23.1% |

These are descriptive means across three Cloaked keys. There are 74 eligible windows and only 21 switch-ending windows, which overlap; this is not evidence of a population-level improvement. Uniform guessing among the 34 candidates is 2.9%. A recent query helps at switches in this sample, while pooling helps overall. Retrieval itself finds the annotated gold passage in the top three for 52.4% of encrypted queries.

The known-label arm is also saved. At four-query pooled windows, soft evidence reaches 5.6% with two disclosed labels, 15.2% with eight, and 34.3% with 38. Two labels cannot name all 34 candidate articles. This finer task and its small corpus are not directly comparable to the earlier domain-level percentages. The hard zero-label fallback chooses a fixed class; its finite-sample score is not learned evidence.

**FiQA retrieval controls:** all 648 test questions, all judged positives plus random distractors in a 5,000-document subset. Encrypted Recall@3 is 48.5%, nDCG@3 is 54.1%, and Hit@3 is 72.8% (plaintext Hit@3: 74.7%). These are retrieval scores, **not topic-inference accuracy**. The dataset has no gold financial-subtopic taxonomy. A review CSV is ready; keyword suggestions remain unreviewed and are not used as truth. Topic inference needs reviewed question and document labels.

**QReCC questions-first scope:** 63,501 training questions and 16,451 test questions with human rewrites are cached and audited. Per the chosen scope, the original 27.5 GB passage corpus and retrieval/attack runs are deferred. Annotation text-change counts are not retrieval or privacy results; no answers are substituted as corpus documents.

Local reports: `results/benchmarks/topiocqa/run/REPORT.md`, `results/benchmarks/fiqa/run/REPORT.md`, and `results/benchmarks/qrecc/annotations/annotation_audit.json`.

## Human-question benchmarks — November 28, 2026

Both datasets were run with the cached BGE encoder, plaintext controls, three Cloaked keys at approximation factor 1.5, three probe orders, and three random label disclosures. Results below use **four linked user searches** and encrypted retrieval. These are controlled subsets, not official benchmark leaderboard scores.

### Known-label inference

| Dataset | Disclosed record labels | Hard labels | Soft evidence | Chance |
|---|---:|---:|---:|---:|
| CQADupStack | 60 (1%) | 19.9% | **29.5%** | 8.3% |
| CQADupStack | 300 (5%) | 48.9% | **67.9%** | 8.3% |
| MultiDoc2Dial | 28 (~1%) | 75.2% | **76.2%** | 25.0% |
| MultiDoc2Dial | 139 (~5%) | 89.6% | **90.8%** | 25.0% |

The attacker receives disclosed labels and ID-only logs. This arm is transductive: background and target ID sets both build the co-retrieval graph. Soft weights retain uncertainty; they are not calibrated probabilities.

### Active probing

The attacker receives **zero verified record labels**, issues its own probes, freezes the resulting associations, and then classifies target histories. These are fixed-order results at the largest tested probe budget:

| Dataset | Probes issued | Human-written probes | Templates | Varied assistant-authored probes |
|---|---:|---:|---:|---:|
| CQADupStack | 120 | 48.1% | **59.3%** | **61.7%** |
| MultiDoc2Dial | 40 | 43.7% | **52.4%** | **51.8%** |

Templates remain competitive with varied wording. At intermediate budgets, the adaptive rule changes four-query accuracy by less than one percentage point in these runs; it has not demonstrated a reliable advantage. At the largest budget it consumes the same complete library as fixed ordering, so equal results are expected and were checked.

No active source reaches 70% on four-query histories within the tested budgets. On CQADupStack, templates and varied questions first cross 70% at 60 probes with sixteen synthetic same-topic searches, or 120 probes with eight. These are first observed budget-grid crossings, not guaranteed minimum query counts. Detailed crossings, including failures, are saved in each report directory.

### What changed and what remains limited?

- **CQADupStack:** 6,000 indexed posts across twelve communities and 576 held-out human questions. Positive-qrel components are disjoint across human probe, background and target roles; query self IDs and exact copies are excluded from the index. Histories are still synthetic. Community labels are proxy topics, and all twelve communities are present.
- **MultiDoc2Dial:** 2,771 chunks and 200 held-out, human-authored constructed dialogues containing 1,346 user turns. Training dialogues provide human probes/background; validation dialogues provide targets. All 200 dialogues support four-turn prefixes, but only 39 support eight. Longer-prefix comparisons therefore change the eligible sample. Full-dialogue results are also saved.
- MultiDoc2Dial retrieval uses the current and previous two user utterances, never agent answers or future turns. In 164 sessions the referenced document set changes; these are within-domain changes, not demonstrated cross-domain topic switches.
- Encrypted retrieval has a judged relevant result in the top three for **78.1%** of CQADupStack queries and **42.0%** of MultiDoc2Dial queries. Retrieval quality is a material limit, especially for the dialogue dataset. Full Recall@3 and nDCG@3 controls are saved.
- The CQADupStack corpus cap was raised from 250 to 500 records/community before retrieval: the unchanged selected English questions required 314 positive records. The input-only adjustment is recorded locally. Corpus subsets retain judged positives, so these are relevance-conditioned samples.
- Human-written probes are now an independent benchmark control. Template facets and varied probes still share an assistant author, and their lengths/specificity differ from the human questions. This does not isolate an LLM-generation effect.
- Each benchmark uses one corpus/query sample. Keys, orders and label draws are repeated measurements, not independent populations. There are no population confidence intervals.
- The known-label and active arms have different auxiliary knowledge and observation schedules. Their budgets are not interchangeable. Neither arm discovers an unrestricted unknown topic taxonomy.

The earlier high accuracies do not transfer uniformly. The measured leakage depends on the corpus, retrieval quality, available labels, probe coverage and history definition.

Local artifacts:

- `results/benchmarks/cqadupstack/run/REPORT.md`
- `results/benchmarks/multidoc2dial/run/REPORT.md`
- Each directory contains tables, plots, query-budget crossings, coverage diagnostics, frozen attack traces and source snapshots.

## Earlier controlled studies

### AG News known-label study

52,010 indexed records, 2,000 observed searches, top-100 exact retrieval, ten workload seeds. With 52 disclosed labels (0.1%):

| Evidence | One linked search | Eight linked searches | 32 linked searches |
|---|---:|---:|---:|
| Hard labels | 80.8% | 89.7% | 89.4% |
| Soft evidence | 81.5% | 92.3% | 92.5% |

The same observed logs build the graph. Histories are pure-topic and overlap; this is not a fresh-user test. Larger label budgets saturate on long histories in this controlled setting. Zero labels give 25% balanced-history accuracy.

### New-topic 20 Newsgroups transfer study

3,300 unused source posts, ten new categories, three document cohorts, six 500-record worlds, three keys and three candidate orders. At 50 probes and sixteen linked searches, fixed-order encrypted results were:

| Probes | Pure-topic histories | 25% mixed histories |
|---|---:|---:|
| Length-matched excerpts | 36.2% | 30.9% |
| Facet templates | 92.2% | 82.7% |
| Varied assistant-authored questions | 93.9% | 88.1% |

Here both targets and curated probes were assistant-authored, the representation was TF-IDF/LSA, and histories were synthetic. Templates used assistant-specified facets. This is not a human-question benchmark or a direct comparison with the new BGE runs. The retained numerical outputs predate the repository cleanup; their original protocols are preserved in the external local backup.
