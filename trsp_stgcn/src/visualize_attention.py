"""
visualize_attention.py  --  Joint Attention Weight Heatmaps for Paper

Loads saved attention weights from train_attention.py and produces:
  1. Bar chart: per-class mean attention weights across 25 joints (paper figure)
  2. Skeleton overlay: highlights top-5 attended joints per class

Output:
    experiments/figures/fig_attention_block1.png
    experiments/figures/fig_attention_block2.png
    experiments/figures/fig_attention_combined.png

Usage:
    python src/visualize_attention.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.utils import JOINT_NAMES, CLASS_NAMES, EDGES

WORKSPACE = os.environ.get("TRSP_WORKSPACE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATTN_DIR  = os.path.join(WORKSPACE, "experiments", "attention_weights")
FIG_DIR   = os.path.join(WORKSPACE, "experiments", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clinically expected key joints per compensation class
CLINICAL_JOINTS = {
    0: [],                          # Correct: no specific joint
    1: [4, 5, 8, 9, 20],           # ShoulderElev: ShoulderL, ElbowL, ShoulderR, ElbowR, SpineShoulder
    2: [0, 1, 12, 16, 20],         # TrunkRotation: SpineBase, SpineMid, HipL, HipR, SpineShoulder
    3: [0, 1, 12, 16],             # TrunkLean: SpineBase, SpineMid, HipL, HipR
}

CLASS_COLORS = {
    0: "#2ecc71",   # green  -- Correct
    1: "#e74c3c",   # red    -- ShoulderElev
    2: "#3498db",   # blue   -- TrunkRotation
    3: "#f39c12",   # orange -- TrunkLean
}

SHORT_JOINT_NAMES = [
    "SpBase", "SpMid", "Neck", "Head",
    "ShL", "ElbL", "WrL", "HndL",
    "ShR", "ElbR", "WrR", "HndR",
    "HipL", "KnL", "AnkL", "FtL",
    "HipR", "KnR", "AnkR", "FtR",
    "SpSh", "TipL", "ThL", "TipR", "ThR",
]


def load_attention():
    a1 = np.load(os.path.join(ATTN_DIR, "mean_attn_block1.npy"),
                 allow_pickle=True).item()
    a2 = np.load(os.path.join(ATTN_DIR, "mean_attn_block2.npy"),
                 allow_pickle=True).item()
    return a1, a2


def plot_attention_bars(attn_dict, block_name, filename):
    """
    4-panel bar chart: one per compensation class.
    Highlights clinically expected joints in darker shade.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.suptitle(
        f"Spatial Attention Weights — {block_name}\n"
        f"ST-GCN + Spatial Attention (V5) | 19-Fold LOSO Mean",
        fontsize=14, fontweight="bold", y=1.01
    )

    for cls, ax in zip(range(4), axes.flatten()):
        weights = attn_dict.get(cls, np.zeros(25))

        if not weights.any():
            ax.text(0.5, 0.5, "No samples\nin this class",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=12, color="gray")
            ax.set_title(f"Class {cls}: {CLASS_NAMES[cls]}", fontsize=11)
            continue

        # Normalize for display
        weights = weights / (weights.sum() + 1e-8)

        colors = []
        for j in range(25):
            if j in CLINICAL_JOINTS.get(cls, []):
                colors.append(CLASS_COLORS[cls])        # highlighted
            else:
                # Lighten non-clinical joints
                c = matplotlib.colors.to_rgba(CLASS_COLORS[cls])
                colors.append((c[0], c[1], c[2], 0.30))

        bars = ax.bar(range(25), weights, color=colors, edgecolor="white",
                      linewidth=0.5)

        # Mark top-3 joints
        top3 = np.argsort(weights)[-3:][::-1]
        for rank, jidx in enumerate(top3):
            ax.text(jidx, weights[jidx] + 0.001,
                    f"#{rank+1}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold", color="black")

        ax.set_xticks(range(25))
        ax.set_xticklabels(SHORT_JOINT_NAMES, rotation=65,
                           fontsize=7, ha="right")
        ax.set_ylabel("Attention Weight (normalised)", fontsize=9)
        ax.set_title(f"Class {cls}: {CLASS_NAMES[cls]}", fontsize=11,
                     fontweight="bold", color=CLASS_COLORS[cls])
        ax.set_ylim(0, max(weights) * 1.25)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Legend
        solid = mpatches.Patch(color=CLASS_COLORS[cls],
                               label="Clinically expected joint")
        light = mpatches.Patch(
            color=matplotlib.colors.to_rgba(CLASS_COLORS[cls])[:3] + (0.30,),
            label="Other joint")
        ax.legend(handles=[solid, light], fontsize=7, loc="upper right")

    plt.tight_layout()
    out = os.path.join(FIG_DIR, filename)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_combined_heatmap(a1, a2, filename):
    """
    Combined heatmap: rows = classes, columns = joints.
    Two panels: Block 1 (shallow) and Block 2 (deep).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 5))
    fig.suptitle(
        "Joint Attention Heatmap — ST-GCN with Spatial Attention (V5)\n"
        "Mean attention weight per class × joint (19-Fold LOSO)",
        fontsize=13, fontweight="bold"
    )

    for ax, attn_dict, title in [(ax1, a1, "After Block 1 (64-ch)"),
                                  (ax2, a2, "After Block 2 (128-ch)")]:
        matrix = np.zeros((4, 25))
        for cls in range(4):
            w = attn_dict.get(cls, np.zeros(25))
            if w.any():
                matrix[cls] = w / (w.sum() + 1e-8)

        im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=matrix.max())
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04,
                     label="Normalised attention")

        ax.set_xticks(range(25))
        ax.set_xticklabels(SHORT_JOINT_NAMES, rotation=65,
                           fontsize=7, ha="right")
        ax.set_yticks(range(4))
        ax.set_yticklabels([CLASS_NAMES[c] for c in range(4)], fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Annotate cell values
        for i in range(4):
            for j in range(25):
                ax.text(j, i, f"{matrix[i,j]:.2f}",
                        ha="center", va="center",
                        fontsize=5, color="black" if matrix[i,j] < 0.06 else "white")

    plt.tight_layout()
    out = os.path.join(FIG_DIR, filename)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def print_top_joints(attn_dict, block_name):
    """Print top-5 joints per class to console."""
    print(f"\n  {block_name} -- Top-5 attended joints per class:")
    print(f"  {'Class':<16} {'Top joints (by attention weight)'}")
    print(f"  {'-'*16}-+-{'-'*50}")
    for cls in range(4):
        w = attn_dict.get(cls, np.zeros(25))
        if not w.any():
            print(f"  {CLASS_NAMES[cls]:<16} | (no data)")
            continue
        top5 = np.argsort(w)[-5:][::-1]
        joint_str = ", ".join(
            [f"{JOINT_NAMES[j]} ({w[j]:.3f})" for j in top5])
        print(f"  {CLASS_NAMES[cls]:<16} | {joint_str}")


if __name__ == "__main__":
    print("="*55)
    print("  Generating Joint Attention Visualizations")
    print("="*55)

    a1, a2 = load_attention()

    # Bar charts
    print("\n  Plotting bar charts...")
    plot_attention_bars(a1, "After Block 1 (64-ch, shallow features)",
                        "fig_attention_block1.png")
    plot_attention_bars(a2, "After Block 2 (128-ch, deep features)",
                        "fig_attention_block2.png")

    # Combined heatmap
    print("\n  Plotting combined heatmap...")
    plot_combined_heatmap(a1, a2, "fig_attention_combined.png")

    # Console summary
    print_top_joints(a1, "Block 1")
    print_top_joints(a2, "Block 2")

    print(f"\n  All figures saved to: {FIG_DIR}")
    print("="*55)
