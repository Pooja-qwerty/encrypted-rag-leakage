"""Plot known-label attack results from an existing run directory."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(run_dir):
    run_dir = Path(run_dir)
    known = json.loads((run_dir / "known_summary.json").read_text())
    protocol = json.loads((run_dir / "protocol.json").read_text())
    dataset = protocol["dataset_manifest"]["dataset"]
    n_classes = protocol["dataset_manifest"]["topics"]  # already an int
    topics = list(range(n_classes))  # placeholder list if needed
    return known, protocol, dataset, topics, n_classes


def _select(known, **filters):
    return [row for row in known if all(row.get(k) == v for k, v in filters.items())]


def plot_accuracy_vs_labels(known, n_classes, dataset, out):
    """Headline: accuracy vs label fraction, at H=4, cloaked, both methods."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fractions = sorted({r["known_fraction"] for r in known})
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, history_length=4,
                       scenario="synthetic_pure" if dataset == "cqadupstack" else "natural_dialogue")
        accs = []
        for frac in fractions:
            matching = [r for r in rows if r["known_fraction"] == frac]
            accs.append(np.mean([r["accuracy_mean"] for r in matching]) * 100 if matching else np.nan)
        ax.plot([f * 100 for f in fractions], accs, marker=marker, color=color, label=method, linewidth=2)
    ax.axhline(100 / n_classes, color="gray", linestyle=":", linewidth=1, label=f"chance ({100/n_classes:.1f}%)")
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)",
           title=f"{dataset}: known-label attack, H=4, encrypted (Cloaked 1.5)",
           ylim=(0, 100))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_accuracy_vs_history(known, n_classes, dataset, out):
    """Accuracy vs history length at 1% labels."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, known_fraction=0.01,
                       scenario="synthetic_pure" if dataset == "cqadupstack" else "natural_dialogue")
        lengths = sorted({r["history_length"] for r in rows})
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["history_length"] == h]) * 100 for h in lengths]
        ax.plot(lengths, accs, marker=marker, color=color, label=method, linewidth=2)
    ax.axhline(100 / n_classes, color="gray", linestyle=":", linewidth=1, label=f"chance ({100/n_classes:.1f}%)")
    ax.set(xlabel="Linked queries per history (H)", ylabel="Topic accuracy (%)",
           title=f"{dataset}: 1% labels, encrypted (Cloaked 1.5)",
           ylim=(0, 100))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_encryption_overhead(known, n_classes, dataset, out):
    """Plaintext vs cloaked accuracy at 1% labels, H=4."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    scenarios = ["synthetic_pure"] if dataset == "cqadupstack" else ["natural_dialogue"]
    configs = ["plaintext", "cloaked_1.5"]
    x = np.arange(len(configs))
    width = 0.35
    for i, method in enumerate(["hard", "soft"]):
        accs = []
        for config in configs:
            rows = _select(known, configuration=config, method=method, known_fraction=0.01,
                           history_length=4, scenario=scenarios[0])
            accs.append(np.mean([r["accuracy_mean"] for r in rows]) * 100 if rows else 0)
        ax.bar(x + (i - 0.5) * width, accs, width, label=method,
               color=["#377eb8", "#e66101"][i])
    ax.axhline(100 / n_classes, color="gray", linestyle=":", linewidth=1, label=f"chance ({100/n_classes:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Plaintext", "Cloaked 1.5"])
    ax.set(ylabel="Topic accuracy (%)",
           title=f"{dataset}: 1% labels, H=4 — encryption overhead")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_hard_vs_soft(known, n_classes, dataset, out):
    """Hard vs soft accuracy across label fractions."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fractions = sorted({r["known_fraction"] for r in known})
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, history_length=4,
                       scenario="synthetic_pure" if dataset == "cqadupstack" else "natural_dialogue")
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["known_fraction"] == f]) * 100
                if any(r["known_fraction"] == f for r in rows) else np.nan for f in fractions]
        ax.plot([f * 100 for f in fractions], accs, marker=marker, color=color, label=method, linewidth=2)
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)",
           title=f"{dataset}: hard vs soft evidence (H=4, encrypted)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_per_topic_heatmap(run_dir, dataset, n_classes, out):
    """Per-topic accuracy at 1% labels — reads known_runs.json (has per-history truth)."""
    runs_path = Path(run_dir) / "known_runs.json"
    if not runs_path.exists():
        print(f"SKIP per-topic heatmap: {runs_path} not found")
        return
    runs = json.loads(runs_path.read_text())
    topics = json.loads((Path(run_dir) / "protocol.json").read_text())["dataset_manifest"]["topics"]
    # Aggregate per scenario only (no per-topic info in summary), so we use a coarser view:
    # show accuracy per (scenario, H) as a 2D heatmap.
    rows = [r for r in runs if r["configuration"] == "cloaked_1.5" and r["method"] == "soft"
            and abs(r["known_fraction"] - 0.01) < 1e-9]
    scenarios = sorted({r["scenario"] for r in rows})
    lengths = sorted({r["history_length"] for r in rows})
    matrix = np.zeros((len(scenarios), len(lengths)))
    for i, sc in enumerate(scenarios):
        for j, h in enumerate(lengths):
            vals = [r["accuracy"] for r in rows if r["scenario"] == sc and r["history_length"] == h]
            matrix[i, j] = np.mean(vals) * 100 if vals else np.nan
    fig, ax = plt.subplots(figsize=(8, 3 + 0.5 * len(scenarios)))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(lengths)))
    ax.set_xticklabels([f"H={h}" for h in lengths])
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_yticklabels(scenarios)
    ax.set(xlabel="History length", title=f"{dataset}: soft accuracy at 1% labels")
    for i in range(len(scenarios)):
        for j in range(len(lengths)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                        color="white" if matrix[i, j] > 50 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def run(run_dir, out_dir=None):
    run_dir = Path(run_dir)
    known, protocol, dataset, topics, n_classes = _load(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "plots"
    out_dir.mkdir(exist_ok=True)
    plot_accuracy_vs_labels(known, n_classes, dataset, out_dir / "accuracy_vs_labels.png")
    plot_accuracy_vs_history(known, n_classes, dataset, out_dir / "accuracy_vs_history.png")
    plot_encryption_overhead(known, n_classes, dataset, out_dir / "encryption_overhead.png")
    plot_hard_vs_soft(known, n_classes, dataset, out_dir / "hard_vs_soft.png")
    plot_per_topic_heatmap(run_dir, dataset, n_classes, out_dir / "per_topic_heatmap.png")
    print(f"Wrote 5 plots to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run directory (e.g. results/benchmarks/cqadupstack/run)")
    p.add_argument("--out", type=Path, help="Output directory (default: RUN/plots)")
    args = p.parse_args()
    run(args.run, args.out)