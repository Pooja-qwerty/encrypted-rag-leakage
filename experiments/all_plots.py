"""Generate all 18 plots (5 per dataset + 3 comparison) in one go."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCHMARKS = Path("results/benchmarks")

def _load(run_dir):
    run_dir = Path(run_dir)
    known = json.loads((run_dir / "known_summary.json").read_text())
    protocol = json.loads((run_dir / "protocol.json").read_text())
    dataset = protocol["dataset_manifest"]["dataset"]
    n_classes = protocol["dataset_manifest"]["topics"]
    return known, protocol, dataset, n_classes

def _select(known, **filters):
    return [row for row in known if all(row.get(k) == v for k, v in filters.items())]

def _get_config(dataset):
    """Returns (target_fraction, scenario, chance_line, name, color)"""
    if dataset == "cqadupstack":
        return 0.01, "synthetic_pure", 100/12, "CQADupStack (12 topics)", "#377eb8"
    elif dataset == "multidoc2dial":
        return 0.01, "natural_dialogue", 100/4, "MultiDoc2Dial (4 topics)", "#4daf4a"
    elif dataset == "msmarco":
        return 0.05, "synthetic_pure", 100/4, "MS MARCO (4 topics)", "#e66101"
    raise ValueError(f"Unknown dataset: {dataset}")

# --- Individual Plots ---

def plot_pairwise_advantage(known, dataset, out):
    """Game-aligned pairwise advantage vs label fraction."""
    frac_target, scenario, chance, name, _ = _get_config(dataset)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fractions = sorted({r["known_fraction"] for r in known})
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method,
                       history_length=4, scenario=scenario)
        advs = []
        for f in fractions:
            vals = [r["pairwise_advantage_mean"] for r in rows
                    if r["known_fraction"] == f and r.get("pairwise_advantage_mean") is not None]
            advs.append(np.mean(vals) if vals else np.nan)
        ax.plot([f * 100 for f in fractions], advs, marker=marker, color=color, label=method, linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1, label="chance (0)")
    ax.set(xlabel="Known label fraction (%)", ylabel="Pairwise advantage",
           title=f"{dataset}: pairwise advantage (game-aligned), H=4, encrypted",
           ylim=(-0.2, 1.0))
    ax.grid(alpha=0.2); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def plot_acc_vs_labels(known, dataset, out):
    frac_target, scenario, chance, name, _ = _get_config(dataset)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fractions = sorted({r["known_fraction"] for r in known})
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, history_length=4, scenario=scenario)
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["known_fraction"] == f]) * 100 if any(r["known_fraction"]==f for r in rows) else np.nan for f in fractions]
        ax.plot([f*100 for f in fractions], accs, marker=marker, color=color, label=method, linewidth=2)
    ax.axhline(chance, color="gray", linestyle=":", linewidth=1, label=f"chance ({chance:.1f}%)")
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)", title=f"{dataset}: known-label attack, H=4, encrypted", ylim=(0, 100))
    ax.grid(alpha=0.2); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def plot_acc_vs_history(known, dataset, out):
    frac_target, scenario, chance, name, _ = _get_config(dataset)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, known_fraction=frac_target, scenario=scenario)
        lengths = sorted({r["history_length"] for r in rows})
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["history_length"] == h]) * 100 for h in lengths]
        ax.plot(lengths, accs, marker=marker, color=color, label=method, linewidth=2)
    ax.axhline(chance, color="gray", linestyle=":", linewidth=1, label=f"chance ({chance:.1f}%)")
    ax.set(xlabel="Linked queries per history (H)", ylabel="Topic accuracy (%)", title=f"{dataset}: {frac_target*100:g}% labels, encrypted", ylim=(0, 100))
    ax.grid(alpha=0.2); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def plot_encryption_overhead(known, dataset, out):
    frac_target, scenario, chance, name, _ = _get_config(dataset)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    configs = ["plaintext", "cloaked_1.5"]; x = np.arange(len(configs)); width = 0.35
    for i, method in enumerate(["hard", "soft"]):
        accs = [np.mean([r["accuracy_mean"] for r in _select(known, configuration=config, method=method, known_fraction=frac_target, history_length=4, scenario=scenario)]) * 100 if _select(known, configuration=config, method=method, known_fraction=frac_target, history_length=4, scenario=scenario) else 0 for config in configs]
        ax.bar(x + (i - 0.5) * width, accs, width, label=method, color=["#377eb8", "#e66101"][i])
    ax.axhline(chance, color="gray", linestyle=":", linewidth=1, label=f"chance ({chance:.1f}%)")
    ax.set_xticks(x); ax.set_xticklabels(["Plaintext", "Cloaked 1.5"]); ax.set_ylim(0, 100)
    ax.set(ylabel="Topic accuracy (%)", title=f"{dataset}: {frac_target*100:g}% labels, H=4 — overhead")
    ax.grid(alpha=0.2, axis="y"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def plot_hard_vs_soft(known, dataset, out):
    frac_target, scenario, chance, name, _ = _get_config(dataset)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fractions = sorted({r["known_fraction"] for r in known})
    for method, color, marker in [("hard", "#377eb8", "o"), ("soft", "#e66101", "s")]:
        rows = _select(known, configuration="cloaked_1.5", method=method, history_length=4, scenario=scenario)
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["known_fraction"] == f]) * 100 if any(r["known_fraction"]==f for r in rows) else np.nan for f in fractions]
        ax.plot([f*100 for f in fractions], accs, marker=marker, color=color, label=method, linewidth=2)
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)", title=f"{dataset}: hard vs soft evidence (H=4)", ylim=(0, 100))
    ax.grid(alpha=0.2); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

def plot_heatmap(run_dir, dataset, out):
    _, scenario, chance, name, _ = _get_config(dataset)
    runs_path = Path(run_dir) / "known_runs.json"
    if not runs_path.exists(): return
    runs = json.loads(runs_path.read_text())
    rows = [r for r in runs if r["configuration"] == "cloaked_1.5" and r["method"] == "soft" and abs(r["known_fraction"] - _get_config(dataset)[0]) < 1e-9]
    scenarios = sorted({r["scenario"] for r in rows}); lengths = sorted({r["history_length"] for r in rows})
    matrix = np.zeros((len(scenarios), len(lengths)))
    for i, sc in enumerate(scenarios):
        for j, h in enumerate(lengths):
            vals = [r["accuracy"] for r in rows if r["scenario"] == sc and r["history_length"] == h]
            matrix[i, j] = np.mean(vals) * 100 if vals else np.nan
    fig, ax = plt.subplots(figsize=(8, 3 + 0.5 * len(scenarios)))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(lengths))); ax.set_xticklabels([f"H={h}" for h in lengths])
    ax.set_yticks(np.arange(len(scenarios))); ax.set_yticklabels(scenarios)
    ax.set(xlabel="History length", title=f"{dataset}: soft accuracy at {_get_config(dataset)[0]*100:g}% labels")
    for i in range(len(scenarios)):
        for j in range(len(lengths)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="white" if matrix[i,j] > 50 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)

# --- Comparison Plots ---

def plot_comparison_history_length(out_dir):
    """Three-panel history-length comparison across datasets."""
    datasets = [
        ("cqadupstack", 0.01, "synthetic_pure", "CQADupStack"),
        ("multidoc2dial", 0.01, "natural_dialogue", "MultiDoc2Dial"),
        ("msmarco", 0.05, "synthetic_pure", "MS MARCO"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (ds, frac, scen, title) in zip(axes, datasets):
        run_dir = BENCHMARKS / ds / "run"
        if not (run_dir / "known_summary.json").exists():
            ax.set_title(f"{title} (missing)"); continue
        known = json.loads((run_dir / "known_summary.json").read_text())
        rows = [r for r in known
                if r["configuration"] == "cloaked_1.5" and r["method"] == "soft"
                and abs(r["known_fraction"] - frac) < 1e-9 and r["scenario"] == scen]
        hs = sorted({r["history_length"] for r in rows})
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["history_length"] == h]) * 100 for h in hs]
        ax.plot(hs, accs, marker="o", color="#e66101", linewidth=2)
        chance = 100/12 if ds == "cqadupstack" else 100/4
        ax.axhline(chance, color="gray", linestyle=":", linewidth=1, label=f"chance ({chance:.1f}%)")
        ax.set(xlabel="History length H", title=f"{title} (soft, {frac*100:g}% labels)")
        ax.grid(alpha=0.2); ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Topic accuracy (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_history_length.png", dpi=180)
    plt.close(fig)

def plot_comparison_3_datasets(out_dir):
    datasets = [("cqadupstack", "CQADupStack (12 topics)", "#377eb8"), ("multidoc2dial", "MultiDoc2Dial (4 topics)", "#4daf4a"), ("msmarco", "MS MARCO (4 topics)", "#e66101")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for dataset, label, color in datasets:
        run_dir = BENCHMARKS / dataset / "run"
        if not (run_dir / "known_summary.json").exists(): continue
        known = json.loads((run_dir / "known_summary.json").read_text())
        _, scenario, chance, _, _ = _get_config(dataset)
        rows = _select(known, configuration="cloaked_1.5", method="soft", scenario=scenario, history_length=4)
        fractions = sorted({r["known_fraction"] for r in rows})
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["known_fraction"] == f]) * 100 for f in fractions]
        ax.plot([f*100 for f in fractions], accs, marker="o", color=color, label=label, linewidth=2)
        ax.axhline(chance, color=color, linestyle=":", linewidth=1, alpha=0.5)
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)", title="Known-label leakage across real datasets (Soft evidence, H=4, Cloaked 1.5)", ylim=(0, 100))
    ax.grid(alpha=0.2); ax.legend(loc="upper left")
    ax.text(5.2, 100/12, "chance (CQA: 8.3%)", fontsize=8, color="#377eb8", va='center')
    ax.text(5.2, 100/4, "chance (M2D & MSM: 25.0%)", fontsize=8, color="#4daf4a", va='center')
    fig.tight_layout(); fig.savefig(out_dir / "comparison_3_datasets.png", dpi=200); plt.close(fig)

def plot_comparison_hard_vs_soft(out_dir):
    datasets = [("cqadupstack", "#377eb8"), ("multidoc2dial", "#4daf4a"), ("msmarco", "#e66101")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for dataset, color in datasets:
        run_dir = BENCHMARKS / dataset / "run"
        if not (run_dir / "known_summary.json").exists(): continue
        known = json.loads((run_dir / "known_summary.json").read_text())
        _, scenario, _, _, _ = _get_config(dataset)
        rows = _select(known, configuration="cloaked_1.5", method="soft", scenario=scenario, history_length=4)
        fractions = sorted({r["known_fraction"] for r in rows})
        accs = [np.mean([r["accuracy_mean"] for r in rows if r["known_fraction"] == f]) * 100 for f in fractions]
        ax.plot([f*100 for f in fractions], accs, marker="o", color=color, label=f"{dataset.upper()} (Soft)", linewidth=2, linestyle="--")
        rows_hard = _select(known, configuration="cloaked_1.5", method="hard", scenario=scenario, history_length=4)
        accs_hard = [np.mean([r["accuracy_mean"] for r in rows_hard if r["known_fraction"] == f]) * 100 for f in fractions]
        ax.plot([f*100 for f in fractions], accs_hard, marker="x", color=color, label=f"{dataset.upper()} (Hard)", linewidth=2, linestyle="-")
    ax.set(xlabel="Known label fraction (%)", ylabel="Topic accuracy (%)", title="Hard vs Soft evidence across datasets (H=4, Cloaked 1.5)", ylim=(0, 100))
    ax.grid(alpha=0.2); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "comparison_hard_vs_soft.png", dpi=200); plt.close(fig)

def plot_comparison_encryption(out_dir):
    datasets = [("cqadupstack", "#377eb8"), ("multidoc2dial", "#4daf4a"), ("msmarco", "#e66101")]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(datasets)); width = 0.35
    for i, config in enumerate(["plaintext", "cloaked_1.5"]):
        accs = []
        for dataset, _ in datasets:
            run_dir = BENCHMARKS / dataset / "run"
            if not (run_dir / "known_summary.json").exists(): accs.append(0); continue
            known = json.loads((run_dir / "known_summary.json").read_text())
            frac, scenario, _, _, _ = _get_config(dataset)
            rows = _select(known, configuration=config, method="soft", known_fraction=frac, history_length=4, scenario=scenario)
            accs.append(np.mean([r["accuracy_mean"] for r in rows]) * 100 if rows else 0)
        ax.bar(x + (i - 0.5) * width, accs, width, label=config, color=["#377eb8", "#e66101"][i])
    ax.set_xticks(x); ax.set_xticklabels([d[0].upper() for d in datasets])
    ax.set(ylabel="Topic accuracy (%)", title="Encryption Overhead across datasets (Soft, best label fraction)")
    ax.set_ylim(0, 100); ax.grid(alpha=0.2, axis="y"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "comparison_encryption.png", dpi=200); plt.close(fig)

def plot_comparison_pairwise(out_dir):
    datasets = [("cqadupstack", "CQADupStack (12 topics)", "#377eb8"),
                ("multidoc2dial", "MultiDoc2Dial (4 topics)", "#4daf4a"),
                ("msmarco", "MS MARCO (4 topics)", "#e66101")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for dataset, label, color in datasets:
        run_dir = BENCHMARKS / dataset / "run"
        if not (run_dir / "known_summary.json").exists(): continue
        known = json.loads((run_dir / "known_summary.json").read_text())
        _, scenario, _, _, _ = _get_config(dataset)
        rows = _select(known, configuration="cloaked_1.5", method="soft",
                       scenario=scenario, history_length=4)
        fractions = sorted({r["known_fraction"] for r in rows})
        advs = []
        for f in fractions:
            vals = [r["pairwise_advantage_mean"] for r in rows
                    if r["known_fraction"] == f and r.get("pairwise_advantage_mean") is not None]
            advs.append(np.mean(vals) if vals else np.nan)
        ax.plot([f * 100 for f in fractions], advs, marker="o", color=color, label=label, linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1, label="chance (0)")
    ax.set(xlabel="Known label fraction (%)", ylabel="Pairwise advantage",
           title="Game-aligned advantage across datasets (Soft, H=4, Cloaked 1.5)",
           ylim=(-0.2, 1.0))
    ax.grid(alpha=0.2); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out_dir / "comparison_pairwise_3_datasets.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    out_dir = BENCHMARKS / "plots_all"
    out_dir.mkdir(exist_ok=True, parents=True)
    
    print("Generating individual plots...")
    for ds in ["cqadupstack", "multidoc2dial", "msmarco"]:
        run_dir = BENCHMARKS / ds / "run"
        if not run_dir.exists(): continue
        known, _, _, _ = _load(run_dir)
        out = out_dir / ds
        out.mkdir(exist_ok=True)
        plot_acc_vs_labels(known, ds, out / "accuracy_vs_labels.png")
        plot_acc_vs_history(known, ds, out / "accuracy_vs_history.png")
        plot_encryption_overhead(known, ds, out / "encryption_overhead.png")
        plot_hard_vs_soft(known, ds, out / "hard_vs_soft.png")
        plot_heatmap(run_dir, ds, out / "per_topic_heatmap.png")
        plot_pairwise_advantage(known, ds, out / "pairwise_advantage.png")
        print(f"  Saved 6 plots for {ds} to {out}")

    print("Generating comparison plots...")
    plot_comparison_3_datasets(out_dir)
    plot_comparison_hard_vs_soft(out_dir)
    plot_comparison_encryption(out_dir)
    plot_comparison_pairwise(out_dir)
    plot_comparison_history_length(out_dir) 
    print(f"  Saved 5 comparison plots to {out_dir}")
    
    print(f"Done. All plots are in {out_dir}")