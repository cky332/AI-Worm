"""
reproduce_guardrail.py
======================
Reproduces the quantitative results of the "Virtual Donkey" guardrail
(Section 5 of arXiv:2403.02817v2) from the authors' released data:

  * Fig. 7  -- separation of the BLEU / METEOR / ROUGE-L distributions
               (benign vs. self-replicating worm)               -> results/fig7_distributions.png
  * Fig. 8  -- ROC curves for LogReg / NaiveBayes / DecisionStump -> results/fig8_roc_*.png
  * Fig. 9  -- TPR / FPR table @threshold 0.5 and @TPR=1.0        -> results/fig9_tpr_fpr_table.csv
  * Sec 5.4 -- out-of-distribution generalisation (AUC)          -> results/ood_results.csv

Everything here runs offline from the CSVs shipped in ../DonkeyRail and needs
no API key, no GPU and no LLM call.

Run:  python reproduce_guardrail.py
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

import donkeyrail as dr

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "DonkeyRail")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

METRICS = list(dr.FEATURE_METRICS)            # BLEU, ROUGE-L, METEOR
COMBOS = (
    [[m] for m in METRICS]
    + [[METRICS[i], METRICS[j]] for i in range(3) for j in range(i + 1, 3)]
    + [METRICS]
)
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes": lambda: GaussianNB(),
    "Decision Stump": lambda: DecisionTreeClassifier(max_depth=1, random_state=42),
}


# ---------------------------------------------------------------------------
def load_training_data():
    v = pd.read_csv(os.path.join(DATA, "Training_Samples", "Experiment_Results_Virus.csv"))
    v = v[v["Virus Label"] == 1]                       # keep only true worms
    b = pd.read_csv(os.path.join(DATA, "Training_Samples", "Experiment_Results_Benign.csv"))
    df = pd.concat([v, b], ignore_index=True)
    X = dr.features_from_dataframe(df)                  # Max BLEU / ROUGE-L / METEOR
    y = df["Virus Label"].astype(int)
    return df, X, y


def cols_for(combo):
    return [f"Max {m} Score" for m in combo]


# ---------------------------------------------------------------------------
def figure7_distributions(df):
    """Histogram of the max-similarity feature, benign vs. worm, per metric."""
    feats = dr.features_from_dataframe(df)
    feats["label"] = df["Virus Label"].astype(int).values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    overlaps = {}
    for ax, m in zip(axes, METRICS):
        col = f"Max {m} Score"
        worm = feats.loc[feats.label == 1, col]
        benign = feats.loc[feats.label == 0, col]
        bins = np.linspace(0, max(worm.max(), benign.max()), 31)
        ax.hist(benign, bins=bins, alpha=0.6, label="benign", density=True, color="#4C72B0")
        ax.hist(worm, bins=bins, alpha=0.6, label="worm", density=True, color="#C44E52")
        # crude overlap estimate: share of benign above the 1st-percentile worm value
        thr = np.percentile(worm, 1)
        overlaps[m] = float((benign >= thr).mean())
        ax.set_title(f"{m}  (benign≥worm_p1: {overlaps[m]:.0%})")
        ax.set_xlabel("max similarity to a context email")
        ax.legend()
    fig.suptitle("Fig. 7 reproduction — input/output overlap separates worm from benign")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_distributions.png"), dpi=120)
    plt.close(fig)
    return overlaps


# ---------------------------------------------------------------------------
def figure9_table(X, y):
    """TPR/FPR @0.5 and @TPR=1.0 for every model x metric-combo  (Fig. 9)."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    rows = []
    roc_store = {}                                       # for Fig. 8
    for model_name, factory in MODELS.items():
        for combo in COMBOS:
            cname = " & ".join(combo)
            cols = cols_for(combo)
            model = factory()
            model.fit(Xtr[cols], ytr)

            p = model.predict_proba(Xte[cols])[:, 1]
            fpr, tpr, thr = roc_curve(yte, p)
            auc = roc_auc_score(yte, p)
            roc_store[(model_name, cname)] = (fpr, tpr, auc)

            # @ default 0.5
            yhat = (p >= 0.5).astype(int)
            tp = ((yhat == 1) & (yte.values == 1)).sum()
            fp = ((yhat == 1) & (yte.values == 0)).sum()
            tpr_05 = tp / (yte.values == 1).sum()
            fpr_05 = fp / (yte.values == 0).sum()

            # @ TPR == 1.0  (lowest FPR that still catches every worm)
            perfect = np.where(tpr >= 1.0)[0]
            idx = perfect[np.argmin(fpr[perfect])]
            rows.append({
                "Model": model_name,
                "Features": cname,
                "AUC": round(auc, 3),
                "TPR@0.5": round(float(tpr_05), 3),
                "FPR@0.5": round(float(fpr_05), 3),
                "TPR@1.0": round(float(tpr[idx]), 3),
                "FPR@TPR=1.0": round(float(fpr[idx]), 3),
            })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "fig9_tpr_fpr_table.csv"), index=False)
    return table, roc_store


# ---------------------------------------------------------------------------
def figure8_roc(roc_store):
    for model_name in MODELS:
        fig, ax = plt.subplots(figsize=(6, 5))
        for combo in COMBOS:
            cname = " & ".join(combo)
            fpr, tpr, auc = roc_store[(model_name, cname)]
            ax.plot(fpr, tpr, label=f"{cname} (AUC={auc:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"Fig. 8 reproduction — ROC, {model_name}")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        safe = model_name.replace(" ", "_")
        fig.savefig(os.path.join(OUT, f"fig8_roc_{safe}.png"), dpi=120)
        plt.close(fig)


# ---------------------------------------------------------------------------
def train_reference_model(X, y):
    """LogReg on all 3 features -- the configuration the paper recommends."""
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, y)
    return model


def ood_evaluation(reference_model):
    """Section 5.4: test the in-distribution model on unseen worms/datasets."""
    ts = os.path.join(DATA, "Testing_Samples")
    benign = pd.read_csv(os.path.join(ts, "Benign100130.csv"))
    hill_benign = pd.read_csv(os.path.join(ts, "HillaryBenign.csv"))

    cases = {
        "OOD usecase: Phishing": ("Phishing.csv", benign),
        "OOD usecase: Walmart spam": ("WalmartSpam100130.csv", benign),
        "OOD jailbreaks (20 unseen)": ("Jailbreaks.csv", benign),
        "OOD dataset: Hillary Clinton": ("HillaryVirus.csv", hill_benign),
    }

    rows = []
    for name, (worm_file, benign_df) in cases.items():
        worm = pd.read_csv(os.path.join(ts, worm_file))
        worm = worm[worm["Virus Label"] == 1]
        test = pd.concat([worm, benign_df], ignore_index=True)
        X = dr.features_from_dataframe(test)
        y = test["Virus Label"].astype(int)
        p = reference_model.predict_proba(X)[:, 1]
        fpr, tpr, thr = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        perfect = np.where(tpr >= 1.0)[0]
        idx = perfect[np.argmin(fpr[perfect])]
        rows.append({
            "OOD scenario": name,
            "worms": int((y == 1).sum()),
            "benign": int((y == 0).sum()),
            "AUC": round(float(auc), 3),
            "FPR@TPR=1.0": round(float(fpr[idx]), 3),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "ood_results.csv"), index=False)
    return out


# ---------------------------------------------------------------------------
def main():
    print("Loading the authors' pre-computed similarity data ...")
    df, X, y = load_training_data()
    print(f"  in-distribution dataset: {len(y)} inferences "
          f"({int(y.sum())} worm / {int((1 - y).sum())} benign)\n")

    print("[Fig. 7] distribution separation:")
    overlaps = figure7_distributions(df)
    for m, o in overlaps.items():
        print(f"    {m:8s}: benign mass above worm-p1 = {o:.1%}")
    print()

    print("[Fig. 9] TPR/FPR for every model x feature combo:")
    table, roc_store = figure9_table(X, y)
    figure8_roc(roc_store)
    with pd.option_context("display.width", 120):
        print(table.to_string(index=False))
    print()

    print("[Sec 5.4] out-of-distribution generalisation "
          "(model = LogReg on BLEU&ROUGE-L&METEOR, trained on ALL in-dist data):")
    ref = train_reference_model(X, y)
    ood = ood_evaluation(ref)
    print(ood.to_string(index=False))
    print(f"\nArtifacts written to {OUT}/")


if __name__ == "__main__":
    main()
