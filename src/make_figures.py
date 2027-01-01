"""Generate report figures from experiment result JSON files."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "outputs", "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})

MAIN_ORDER = [
    ("text_only", "Text only"),
    ("image_only", "Image only"),
    ("early_fusion", "Early fusion"),
    ("late_fusion", "Late fusion"),
    ("gmu", "GMU"),
    ("gmu_md", "GMU + MD"),
    ("cma_nomd", "CMA (no MD)"),
    ("cma", "CMA (base)"),
]


def load(name):
    with open(os.path.join(RESULTS, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def fig_main_comparison():
    names, accs, acc_s, f1s, f1_s = [], [], [], [], []
    for key, label in MAIN_ORDER:
        p = os.path.join(RESULTS, f"{key}.json")
        if not os.path.exists(p):
            continue
        s = load(key)["summary"]
        names.append(label)
        accs.append(s["accuracy"]["mean"] * 100)
        acc_s.append(s["accuracy"]["std"] * 100)
        f1s.append(s["macro_f1"]["mean"] * 100)
        f1_s.append(s["macro_f1"]["std"] * 100)
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    b1 = ax.bar(x - w / 2, accs, w, yerr=acc_s, capsize=3, label="Accuracy", color="#1C7293")
    b2 = ax.bar(x + w / 2, f1s, w, yerr=f1_s, capsize=3, label="Macro-F1", color="#D97A4A")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Validation score (%)")
    ax.set_ylim(50, 91)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_main_comparison.png"), bbox_inches="tight")
    plt.close(fig)


def fig_confusion():
    d = load("analysis")
    cm = np.array(d["val_metrics"]["confusion_matrix"], dtype=float)
    labels = ["negative", "neutral", "positive"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#222", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (validation, counts)", fontsize=10)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax = axes[1]
    ax.imshow(cmn, cmap="Oranges", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]*100:.1f}%", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.55 else "#222", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_title("Row-normalised recall", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_confusion.png"), bbox_inches="tight")
    plt.close(fig)


def fig_attention():
    p = os.path.join(RESULTS, "analysis.json")
    if not os.path.exists(p):
        return
    d = load("analysis")
    att = d["attention"]["mean_text_attn_per_query"]
    img = [1 - x for x in att]
    x = np.arange(len(att))
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.bar(x, att, 0.55, label="Text", color="#2C5F2D")
    ax.bar(x, img, 0.55, bottom=att, label="Image", color="#E7B65A")
    for i, a in enumerate(att):
        ax.text(i, a / 2, f"{a:.2f}", ha="center", va="center", color="white", fontsize=9)
        ax.text(i, a + (1 - a) / 2, f"{1-a:.2f}", ha="center", va="center", color="#333", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Query {i+1}" for i in range(len(att))])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean attention weight")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_attention.png"), bbox_inches="tight")
    plt.close(fig)


def fig_ablation():
    keys = [
        ("text_only", "Text only"),
        ("image_only", "Image only"),
        ("early_fusion", "Early fusion"),
        ("late_fusion", "Late fusion"),
        ("gmu", "GMU"),
        ("cma_nomd", "CMA (no modality dropout)"),
        ("cma", "CMA (base)"),
        ("abl_text_raw", "CMA + raw text (no cleaning)"),
        ("abl_encoder_roberta_base", "CMA + roberta-base encoder"),
        ("abl_loss_weighted_ce", "CMA + class-weighted CE"),
        ("abl_loss_focal", "CMA + Focal loss"),
        ("tune_mixup0.4", "CMA + Mixup a=0.4"),
        ("final_cma_knn_val", "CMA + Mixup + kNN (final)"),
    ]
    labels, accs, f1s, accs_s, f1s_s = [], [], [], [], []
    for key, label in keys:
        p = os.path.join(RESULTS, f"{key}.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p, encoding="utf-8"))["summary"]
        labels.append(label)
        accs.append(s["accuracy"]["mean"] * 100)
        accs_s.append(s["accuracy"]["std"] * 100)
        f1s.append(s["macro_f1"]["mean"] * 100)
        f1s_s.append(s["macro_f1"]["std"] * 100)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.barh(y - 0.19, accs, 0.36, xerr=accs_s, capsize=2.5, color="#1C7293", label="Accuracy")
    ax.barh(y + 0.19, f1s, 0.36, xerr=f1s_s, capsize=2.5, color="#D97A4A", label="Macro-F1")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(50, 84)
    ax.set_xlabel("Validation score (%)")
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_ablation.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_main_comparison()
    fig_confusion()
    fig_attention()
    fig_ablation()
    print("figures written to", FIG)
