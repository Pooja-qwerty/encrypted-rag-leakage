# Quickstart: from zero to all plots

These commands go from a fresh clone to all 18 plots for CQADupStack, MultiDoc2Dial and MS MARCO. Run them from the repository root on `main`. See [README.md](README.md) for background.

You need Python 3.10+, network access for the downloads, and about 5 GB of disk space.

## Commands

```sh
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-encoder.txt

# 2. Encryption key (optional; without it each run uses a temporary key)
cp .env.example .env                       # Windows: Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"   # paste into CLOAK_VECTOR_SECRET in .env

# 3. Download the encoder and data
python -m experiments download-model
python -m experiments download cqadupstack multidoc2dial msmarco

# 4. Prepare and run
python -m experiments prepare cqadupstack
python -m experiments prepare multidoc2dial
python -m experiments prepare msmarco
python -m experiments run cqadupstack
python -m experiments run multidoc2dial
python -m experiments run msmarco

# 5. Reports (not for MS MARCO)
python -m experiments report results/benchmarks/cqadupstack/run
python -m experiments report results/benchmarks/multidoc2dial/run

# 6. All plots
python -m experiments.all_plots
```

Plots are written to `results/benchmarks/plots_all/`. There are 3 comparison plots across datasets, plus a folder for each dataset with 5 plots: accuracy vs labels, accuracy vs history, encryption overhead, hard vs soft, and a heatmap.

## Notes

- **MS MARCO:** the run prints `Skipping active probing ...`. This is expected, because the dataset has too few probes, so it only produces known-label results. For the same reason, `report` fails on MS MARCO, so skip that step for it.
- **Plotting one run:** `python -m experiments plots <run-dir>` writes 5 plots to `<run-dir>/plots/`. It only works for CQADupStack and MultiDoc2Dial; for MS MARCO it produces empty plots.
- **Default paths:** `all_plots` reads only the default `results/benchmarks/<dataset>/run/` folders.
- **Re-runs:** `run` will not overwrite an existing output folder. Delete the folder or pass `--output`.
- **Faster runs:** `--keys 1` speeds up a run but changes the results.
- **Download caching:** downloads are cached in `data/` and reused on later runs.
- **Missing packages:** if you get `ModuleNotFoundError: requests` or `tqdm`, run `pip install requests tqdm`.
- **Optional checks:** see [README.md](README.md#related-topics-fresh-data-and-padding) for the follow-on checks and the additional datasets.
- **Tests:** `python -m unittest discover -s tests`
