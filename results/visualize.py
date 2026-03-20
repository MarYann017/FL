"""
results/visualize.py
--------------------
Generates all assignment charts from metrics.json and saved models.

Run from project root:
    python results/visualize.py

Produces PNG files inside results/:
    01_metrics_comparison.png
    02_confusion_matrices.png
    03_roc_curves.png
    04_fedavg_weights.png
    05_accuracy_progression.png
"""

import sys, os, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from shared.model_utils import load_model

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES     = os.path.dirname(__file__)
ENV1    = os.path.join(ROOT, "environment_1")
SM1     = os.path.join(ROOT, "environment_2", "stock_market_1")
SM2     = os.path.join(ROOT, "environment_2", "stock_market_2")

with open(os.path.join(RES, "metrics.json")) as f:
    M = json.load(f)

# ── Colour palette ────────────────────────────────────────────────────────────
BLUE   = "#1F4E79"
TEAL   = "#2E75B6"
CYAN   = "#00B0F0"
ORANGE = "#C55A11"
GREEN  = "#375623"
LGREY  = "#F2F2F2"
DGREY  = "#404040"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "axes.titlesize":    13,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        140,
})


# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — Grouped bar: all metrics for all models
# ─────────────────────────────────────────────────────────────────────────────
def chart1_metrics_comparison():
    models = [
        "Main Model\n(S&P 500)",
        "SM-1 v2\n(DJI)",
        "SM-2 v2\n(NASDAQ)",
        "v2 → SM-1\n(DJI)",
        "v2 → SM-2\n(NASDAQ)",
    ]
    keys   = ["main_model", "sm1_v2", "sm2_v2", "main_model_v2_sm1", "main_model_v2_sm2"]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    colors  = [BLUE, TEAL, CYAN, ORANGE, GREEN]

    x      = np.arange(len(models))
    width  = 0.15
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("white")

    for i, (met, lab, col) in enumerate(zip(metrics, labels, colors)):
        vals = [M[k][met] for k in keys]
        bars = ax.bar(x + i * width, vals, width, label=lab, color=col,
                      alpha=0.88, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=DGREY)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Federated Learning — Model Performance Comparison", fontsize=14,
                 fontweight="bold", color=BLUE, pad=12)
    ax.legend(loc="lower right", ncol=5, framealpha=0.9)
    ax.axhline(0.9, color="silver", linestyle="--", linewidth=0.8, zorder=0)
    ax.set_facecolor(LGREY)

    plt.tight_layout()
    out = os.path.join(RES, "01_metrics_comparison.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — 2×3 Confusion matrices
# ─────────────────────────────────────────────────────────────────────────────
def chart2_confusion_matrices():

    def load_data(split_path):
        return joblib.load(split_path)

    panels = [
        ("Main Model (S&P 500)",
         load_model(os.path.join(ENV1, "models", "main_model.pkl")),
         os.path.join(ENV1, "set1_test.pkl")),
        ("SM-1 v2  (DJI)",
         load_model(os.path.join(SM1, "models", "stock_market_1_v2.pkl")),
         os.path.join(SM1, "sm1_test.pkl")),
        ("SM-2 v2  (NASDAQ)",
         load_model(os.path.join(SM2, "models", "stock_market_2_v2.pkl")),
         os.path.join(SM2, "sm2_test.pkl")),
        ("v2 → SM-1 (DJI)",
         load_model(os.path.join(ENV1, "models", "main_model_v2.pkl")),
         os.path.join(SM1, "sm1_test.pkl")),
        ("v2 → SM-2 (NASDAQ)",
         load_model(os.path.join(ENV1, "models", "main_model_v2.pkl")),
         os.path.join(SM2, "sm2_test.pkl")),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.patch.set_facecolor("white")
    axes_flat = axes.flatten()

    for idx, (title, model, data_path) in enumerate(panels):
        ax = axes_flat[idx]
        X_te, y_te = load_data(data_path)
        y_pred = model.predict(X_te)
        cm     = confusion_matrix(y_te, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        sns.heatmap(cm_pct, annot=False, fmt=".1f", ax=ax,
                    cmap="Blues", linewidths=0.5, linecolor="white",
                    cbar=False, vmin=0, vmax=100)

        for r in range(2):
            for c in range(2):
                ax.text(c + 0.5, r + 0.38,
                        f"{cm[r, c]}", ha="center", fontsize=15,
                        fontweight="bold", color="white" if cm_pct[r, c] > 50 else DGREY)
                ax.text(c + 0.5, r + 0.65,
                        f"({cm_pct[r, c]:.1f}%)", ha="center", fontsize=9,
                        color="white" if cm_pct[r, c] > 50 else "#777777")

        acc = M[list(M.keys())[idx]]["accuracy"]
        ax.set_title(f"{title}\nAccuracy: {acc}", fontsize=10,
                     fontweight="bold", color=BLUE, pad=6)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)
        ax.set_xticklabels(["Down (0)", "Up (1)"], fontsize=8)
        ax.set_yticklabels(["Down (0)", "Up (1)"], fontsize=8, rotation=0)

    axes_flat[5].axis("off")   # 6th panel unused — legend instead
    ax6 = axes_flat[5]
    ax6.text(0.5, 0.7, "Legend", ha="center", fontsize=12,
             fontweight="bold", color=BLUE, transform=ax6.transAxes)
    ax6.text(0.5, 0.55, "Each cell shows:\n• Raw count (bold)\n• Row % of true class",
             ha="center", va="center", fontsize=9, color=DGREY,
             transform=ax6.transAxes, linespacing=1.7)

    fig.suptitle("Confusion Matrices — All Models", fontsize=14,
                 fontweight="bold", color=BLUE, y=1.01)
    plt.tight_layout()
    out = os.path.join(RES, "02_confusion_matrices.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — ROC curves
# ─────────────────────────────────────────────────────────────────────────────
def chart3_roc_curves():
    panels = [
        ("Main Model (S&P 500)",     BLUE,
         load_model(os.path.join(ENV1, "models", "main_model.pkl")),
         os.path.join(ENV1, "set1_test.pkl")),
        ("SM-1 v2 (DJI)",            TEAL,
         load_model(os.path.join(SM1, "models", "stock_market_1_v2.pkl")),
         os.path.join(SM1, "sm1_test.pkl")),
        ("SM-2 v2 (NASDAQ)",         CYAN,
         load_model(os.path.join(SM2, "models", "stock_market_2_v2.pkl")),
         os.path.join(SM2, "sm2_test.pkl")),
        ("Main Model v2 → SM-1",     ORANGE,
         load_model(os.path.join(ENV1, "models", "main_model_v2.pkl")),
         os.path.join(SM1, "sm1_test.pkl")),
        ("Main Model v2 → SM-2",     GREEN,
         load_model(os.path.join(ENV1, "models", "main_model_v2.pkl")),
         os.path.join(SM2, "sm2_test.pkl")),
    ]

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LGREY)

    for title, color, model, data_path in panels:
        X_te, y_te = joblib.load(data_path)
        y_prob     = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2.2,
                label=f"{title}  (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random classifier")
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=14,
                 fontweight="bold", color=BLUE, pad=12)
    ax.legend(loc="lower right", framealpha=0.95)
    ax.grid(True, alpha=0.3, color="white")

    plt.tight_layout()
    out = os.path.join(RES, "03_roc_curves.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 4 — FedAvg node weight pie
# ─────────────────────────────────────────────────────────────────────────────
def chart4_fedavg_weights():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    # ── Left: pie chart ──────────────────────────────────────────────────────
    sizes  = [1000, 600, 600]
    labels = ["Main\n(S&P 500)\n1,000 samples",
              "SM-1\n(DJI)\n600 samples",
              "SM-2\n(NASDAQ)\n600 samples"]
    colors = [BLUE, TEAL, CYAN]
    explode = (0.05, 0.05, 0.05)

    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, colors=colors, explode=explode,
        autopct="%1.1f%%", startangle=140, pctdistance=0.75,
        textprops={"fontsize": 10}
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color("white")
        at.set_fontsize(11)

    ax1.set_title("FedAvg Node Weight Distribution\n(proportional to training samples)",
                  fontsize=12, fontweight="bold", color=BLUE, pad=10)

    # ── Right: formula annotation ─────────────────────────────────────────────
    ax2.set_facecolor(LGREY)
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.axis("off")

    ax2.text(5, 9.3, "Federated Averaging Formula", ha="center",
             fontsize=13, fontweight="bold", color=BLUE)

    formula_lines = [
        (5, 8.0, r"$w_{global} = \sum_{k=1}^{K} \frac{n_k}{n_{total}} \cdot w_k$",  14),
        (5, 6.5, "where:",                                                              10),
        (5, 5.8, r"$K = 3$  nodes",                                                    10),
        (5, 5.1, r"$n_{total} = 1000 + 600 + 600 = 2200$",                             10),
        (5, 4.2, "Node contributions:",                                                 10),
        (2.5, 3.4, r"Main  :  $\frac{1000}{2200} = 45.5\%$",                           10),
        (2.5, 2.7, r"SM-1  :  $\frac{600}{2200}  = 27.3\%$",                           10),
        (2.5, 2.0, r"SM-2  :  $\frac{600}{2200}  = 27.3\%$",                           10),
    ]
    for x, y, txt, fs in formula_lines:
        ax2.text(x, y, txt, ha="center" if x == 5 else "left",
                 fontsize=fs, color=DGREY)

    # Colour-coded node boxes
    for i, (lbl, col, yy) in enumerate([("Main  (S&P 500)", BLUE, 3.4),
                                          ("SM-1  (DJI)",     TEAL, 2.7),
                                          ("SM-2  (NASDAQ)",  CYAN, 2.0)]):
        ax2.add_patch(mpatches.FancyBboxPatch(
            (0.2, yy - 0.28), 1.9, 0.52, boxstyle="round,pad=0.05",
            facecolor=col, alpha=0.18, edgecolor=col, linewidth=1.2
        ))

    ax2.set_title("Aggregation Method", fontsize=12,
                  fontweight="bold", color=BLUE, pad=10)

    plt.tight_layout()
    out = os.path.join(RES, "04_fedavg_weights.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 5 — Accuracy progression timeline
# ─────────────────────────────────────────────────────────────────────────────
def chart5_accuracy_progression():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Accuracy Progression Through FL Rounds",
                 fontsize=14, fontweight="bold", color=BLUE, y=1.01)

    # ── SM-1 (DJI) panel ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(LGREY)

    stages_sm1  = ["Main Model\n(baseline)", "Main Model\n@ SM-1 (50)", "SM-1 v2\n(retrained)", "v2 Global\n@ SM-1"]
    acc_sm1     = [M["main_model"]["accuracy"], 0.60,
                   M["sm1_v2"]["accuracy"],     M["main_model_v2_sm1"]["accuracy"]]
    roc_sm1     = [M["main_model"]["roc_auc"],  None,
                   M["sm1_v2"]["roc_auc"],       M["main_model_v2_sm1"]["roc_auc"]]
    colors_sm1  = [BLUE, ORANGE, TEAL, GREEN]

    bars = ax.bar(stages_sm1, acc_sm1, color=colors_sm1, alpha=0.85,
                  edgecolor="white", linewidth=0.8, width=0.55)
    for bar, v in zip(bars, acc_sm1):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold", color=DGREY)

    # ROC-AUC as line overlay (skip None)
    roc_x  = [i for i, v in enumerate(roc_sm1) if v is not None]
    roc_y  = [v for v in roc_sm1 if v is not None]
    ax2 = ax.twinx()
    ax2.plot(roc_x, roc_y, "o--", color="#C00000", lw=1.8, markersize=6,
             label="ROC-AUC")
    ax2.set_ylim(0.5, 1.05)
    ax2.set_ylabel("ROC-AUC", color="#C00000", fontsize=9)
    ax2.tick_params(axis="y", colors="#C00000", labelsize=8)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8)

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Stock Market 1  (DJI)", fontsize=12, color=BLUE, fontweight="bold")
    ax.axhline(0.90, color="silver", linestyle=":", linewidth=1)

    # Scenario label
    ax.annotate("⚠ Scenario A\n(accuracy drop)", xy=(1, 0.60),
                xytext=(1.6, 0.72), fontsize=8, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))

    # ── SM-2 (NASDAQ) panel ───────────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(LGREY)

    stages_sm2  = ["Main Model\n(baseline)", "Main Model\n@ SM-2 (75)", "SM-2 v2\n(retrained)", "v2 Global\n@ SM-2"]
    acc_sm2     = [M["main_model"]["accuracy"], 0.9067,
                   M["sm2_v2"]["accuracy"],     M["main_model_v2_sm2"]["accuracy"]]
    roc_sm2     = [M["main_model"]["roc_auc"],  None,
                   M["sm2_v2"]["roc_auc"],       M["main_model_v2_sm2"]["roc_auc"]]

    bars = ax.bar(stages_sm2, acc_sm2, color=colors_sm1, alpha=0.85,
                  edgecolor="white", linewidth=0.8, width=0.55)
    for bar, v in zip(bars, acc_sm2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold", color=DGREY)

    roc_x2 = [i for i, v in enumerate(roc_sm2) if v is not None]
    roc_y2 = [v for v in roc_sm2 if v is not None]
    ax3 = ax.twinx()
    ax3.plot(roc_x2, roc_y2, "o--", color="#C00000", lw=1.8, markersize=6,
             label="ROC-AUC")
    ax3.set_ylim(0.5, 1.05)
    ax3.set_ylabel("ROC-AUC", color="#C00000", fontsize=9)
    ax3.tick_params(axis="y", colors="#C00000", labelsize=8)
    ax3.spines["right"].set_visible(True)
    ax3.spines["top"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=8)

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Stock Market 2  (NASDAQ)", fontsize=12, color=BLUE, fontweight="bold")
    ax.axhline(0.90, color="silver", linestyle=":", linewidth=1)

    ax.annotate("⚠ Scenario C\n(accuracy drop)", xy=(1, 0.9067),
                xytext=(1.55, 0.82), fontsize=8, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))

    plt.tight_layout()
    out = os.path.join(RES, "05_accuracy_progression.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 6 — Data split & class distribution
# ─────────────────────────────────────────────────────────────────────────────
def chart6_data_splits():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Dataset Composition", fontsize=14, fontweight="bold",
                 color=BLUE, y=1.01)

    # ── Left: stacked bar train/test per dataset ──────────────────────────────
    ax = axes[0]
    ax.set_facecolor(LGREY)
    datasets = ["S&P 500\n(Set-1)", "DJI\n(Set-2)", "NASDAQ\n(Set-3)"]
    trains   = [1000, 600, 600]
    tests    = [334,  200, 200]

    x = np.arange(len(datasets))
    b1 = ax.bar(x, trains, 0.5, label="Training", color=BLUE, alpha=0.85)
    b2 = ax.bar(x, tests,  0.5, bottom=trains, label="Testing", color=CYAN, alpha=0.85)

    for bar, v in zip(b1, trains):
        ax.text(bar.get_x() + bar.get_width()/2, v/2, str(v),
                ha="center", va="center", fontsize=11, fontweight="bold", color="white")
    for bar, base, v in zip(b2, trains, tests):
        ax.text(bar.get_x() + bar.get_width()/2, base + v/2, str(v),
                ha="center", va="center", fontsize=11, fontweight="bold", color=DGREY)

    ax.set_xticks(x); ax.set_xticklabels(datasets)
    ax.set_ylabel("Samples")
    ax.set_title("Train / Test Split per Dataset", fontsize=11, color=BLUE)
    ax.legend()

    # ── Right: class distribution bars ────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(LGREY)

    labels_  = ["S&P Train", "S&P Test", "DJI Train", "DJI Test", "NASDAQ Train", "NASDAQ Test"]
    down_    = [450, 150, 274, 92, 260, 87]
    up_      = [550, 184, 326, 108, 340, 113]
    x2       = np.arange(len(labels_))

    b3 = ax.bar(x2, down_, 0.55, label="Down (0)", color=ORANGE, alpha=0.80)
    b4 = ax.bar(x2, up_,   0.55, bottom=down_, label="Up (1)", color=GREEN, alpha=0.80)

    for bar, v in zip(b3, down_):
        ax.text(bar.get_x() + bar.get_width()/2, v/2, str(v),
                ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    for bar, base, v in zip(b4, down_, up_):
        ax.text(bar.get_x() + bar.get_width()/2, base + v/2, str(v),
                ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")

    ax.set_xticks(x2); ax.set_xticklabels(labels_, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Samples")
    ax.set_title("Class Distribution (Down vs Up)", fontsize=11, color=BLUE)
    ax.legend()

    plt.tight_layout()
    out = os.path.join(RES, "06_data_splits.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  ✅  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Run all
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  Generating result charts ...\n")
    chart1_metrics_comparison()
    chart2_confusion_matrices()
    chart3_roc_curves()
    chart4_fedavg_weights()
    chart5_accuracy_progression()
    chart6_data_splits()
    print(f"\n  All charts saved to: {RES}\n")
