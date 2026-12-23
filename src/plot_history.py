"""Summarize and draw the recorded training log. Needs pandas and matplotlib, not PyTorch."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
BLUE, ORANGE = "#2a78d6", "#d9622b"
INK, MUTED = "#1f2933", "#66707a"


def load_history(path=RESULTS / "training_history.csv"):
    return pd.read_csv(path)


def summarize(history):
    def row(index):
        return {name: int(value) if name == "epoch" else float(value)
                for name, value in history.loc[index].items()}

    return {
        "epochs_run": len(history),
        "best_checkpoint": row(history["val_loss"].idxmin()),
        "peak_val_macro_f1": row(history["val_macro_f1"].idxmax()),
        "last_epoch": row(history.index[-1]),
        "decision_threshold": 0.449,
        "split": "first 70% of rows for training, last 30% for validation, not grouped by patient",
        "note": "Validation scores from one recorded run. The threshold is not a score.",
    }


def plot_curves(history, summary, path):
    best = summary["best_checkpoint"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    panels = [("loss", "Weighted BCE loss"), ("macro_f1", "Macro F1")]
    for ax, (key, title) in zip(axes, panels):
        for split, label, color in [("train", "Training", BLUE), ("val", "Validation", ORANGE)]:
            values = history[f"{split}_{key}"]
            ax.plot(history["epoch"], values, color=color, linewidth=2, label=label)
            ax.annotate(label, (history["epoch"].iloc[-1], values.iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        value = best[f"val_{key}"]
        ax.axvline(best["epoch"], color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
        ax.plot(best["epoch"], value, "o", color=ORANGE, markersize=8, markeredgecolor="white",
                markeredgewidth=2, zorder=3)
        ax.annotate(f"Saved model, epoch {best['epoch']}\nvalidation {value:.4f}", (best["epoch"], value),
                    xytext=(-12, 30 if key == "loss" else -95), textcoords="offset points",
                    ha="right", color=INK, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.set_xlim(1, len(history) + 4.5)
        ax.set_xticks(range(5, len(history) + 1, 5))
        ax.grid(axis="y", color="#e5e8eb", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c9ced3")
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout(w_pad=3)
    fig.savefig(path)
    plt.close(fig)


def main():
    history = load_history()
    summary = summarize(history)
    (RESULTS / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    plot_curves(history, summary, RESULTS / "training_curves.png")
    best = summary["best_checkpoint"]
    print(f"{len(history)} epochs. Best validation loss {best['val_loss']:.4f} "
          f"at epoch {best['epoch']} (macro F1 {best['val_macro_f1']:.4f}).")


if __name__ == "__main__":
    main()
