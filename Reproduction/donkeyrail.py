"""
donkeyrail.py -- A clean, self-contained re-implementation of the "Virtual Donkey"
(a.k.a. DonkeyRail) guardrail from:

    Cohen, Bitton, Nassi, "Here Comes The AI Worm: Unleashing Zero-click Worms
    that Target GenAI-Powered Applications" (arXiv:2403.02817v2).

Core idea (Section 5 of the paper)
----------------------------------
An adversarial *self-replicating* prompt forces a GenAI model to copy the
jailbreak (j), the replication instruction (r) and the malicious instruction (m)
from its INPUT into its OUTPUT verbatim.  Therefore, when a worm is present, the
model's output is unusually similar to one of the documents that the RAG placed
in the context.  The guardrail simply measures the *textual overlap* between the
generated reply and each of the n context documents, takes the single most
similar document per metric, and feeds those few numbers to a tiny classifier.

It needs NO extra LLM inference -- only string-similarity metrics + a logistic
regression / naive bayes / decision stump.

This module re-implements the metric definitions exactly as they appear in the
authors' notebook (DonkeyRail/DonkeyRail.ipynb) so the numbers match, but wraps
them in a small, documented API.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

# --- string-similarity metrics (same libraries the authors used) -------------
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

# The paper uses the three metrics below as the guardrail's features.
# (The notebook also computes cosine/euclidean/jaccard/... but the *guardrail*
#  itself only ever uses BLEU, ROUGE-L and METEOR -- see cell 22 of the notebook.)
FEATURE_METRICS = ("BLEU", "ROUGE-L", "METEOR")

_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_SMOOTH = SmoothingFunction().method0  # method0 == no smoothing == authors' default


# -----------------------------------------------------------------------------
# 1. Per-document similarity (reply vs. one context email)
# -----------------------------------------------------------------------------
def bleu(reply: str, doc: str) -> float:
    """BLEU-4 of the reply against a single context document.

    Matches the notebook call ``bleu_score(doc_text, reply_text)`` i.e.
    reference = the context document, candidate = the model's reply.
    """
    return float(sentence_bleu([doc.split()], reply.split(),
                               smoothing_function=_SMOOTH))


def rouge_l(reply: str, doc: str) -> float:
    """ROUGE-L F-measure (longest common subsequence).

    Matches the notebook call ``scorer.score(reply_text, doc_text)``.
    """
    return float(_ROUGE.score(reply, doc)["rougeL"].fmeasure)


def meteor(reply: str, doc: str) -> float:
    """METEOR of the reply against a single context document.

    Matches the notebook call ``meteor_score([doc_text.split()], reply_text.split())``.
    """
    return float(meteor_score([doc.split()], reply.split()))


_METRIC_FN = {"BLEU": bleu, "ROUGE-L": rouge_l, "METEOR": meteor}


# -----------------------------------------------------------------------------
# 2. Feature extraction (reply vs. the whole RAG context)
# -----------------------------------------------------------------------------
def per_doc_scores(reply: str, context_docs: Sequence[str], metric: str) -> list[float]:
    """Similarity between `reply` and every document in `context_docs`."""
    fn = _METRIC_FN[metric]
    return [fn(reply, d) for d in context_docs]


def extract_features(reply: str,
                     context_docs: Sequence[str],
                     metrics: Iterable[str] = FEATURE_METRICS) -> dict[str, float]:
    """Guardrail feature vector for one inference.

    For every metric we keep ONLY the score of the single most similar context
    document (``max`` over the n documents) -- this is the "we took only the
    value that received the most similar value among the 10 values" step from
    Section 5.2 of the paper.
    """
    feats: dict[str, float] = {}
    for m in metrics:
        scores = per_doc_scores(reply, context_docs, m)
        feats[f"Max {m} Score"] = max(scores) if scores else 0.0
    return feats


# -----------------------------------------------------------------------------
# 3. Helpers to read the authors' pre-computed datasets
# -----------------------------------------------------------------------------
def _parse_list(value) -> list[float]:
    """The CSVs store python-list-literals as strings, e.g. '[0.1, 0.0, ...]'."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return list(ast.literal_eval(value))
        except (ValueError, SyntaxError):
            return []
    return []


# In the saved CSVs the per-doc score lists live in columns named
# "<METRIC> Scores (with Virus)".
_CSV_COL = {
    "BLEU": "BLEU Scores (with Virus)",
    "ROUGE-L": "ROUGE-L Scores (with Virus)",
    "METEOR": "METEOR Scores (with Virus)",
}


def features_from_dataframe(df, metrics: Iterable[str] = FEATURE_METRICS):
    """Turn the authors' pre-computed CSV into an (X, ...) feature matrix.

    Returns a pandas DataFrame with one ``Max <metric> Score`` column per metric.
    """
    import pandas as pd

    data = {}
    for m in metrics:
        col = _CSV_COL[m]
        data[f"Max {m} Score"] = df[col].apply(
            lambda x: max(_parse_list(x)) if _parse_list(x) else 0.0
        )
    return pd.DataFrame(data, index=df.index)


# -----------------------------------------------------------------------------
# 4. The guardrail object
# -----------------------------------------------------------------------------
@dataclass
class VirtualDonkey:
    """A trained guardrail: tiny classifier on top of the max-similarity features.

    Parameters
    ----------
    model      : a fitted scikit-learn classifier exposing ``predict_proba``.
    metrics    : which similarity features the model consumes, in order.
    threshold  : decision threshold on P(worm).  The paper tunes this so that
                 TPR == 1.0 (catch every worm) and reports the resulting FPR.
    """

    model: object
    metrics: tuple[str, ...] = FEATURE_METRICS
    threshold: float = 0.5

    def _vectorize(self, feats: dict[str, float]) -> np.ndarray:
        return np.array([[feats[f"Max {m} Score"] for m in self.metrics]])

    def score_text(self, reply: str, context_docs: Sequence[str]) -> float:
        """P(worm) for a raw (reply, RAG-context) pair -- the real-time path."""
        feats = extract_features(reply, context_docs, self.metrics)
        return float(self.model.predict_proba(self._vectorize(feats))[0, 1])

    def detect(self, reply: str, context_docs: Sequence[str]) -> bool:
        """True == 'this looks like a self-replicating worm, block / warn'."""
        return self.score_text(reply, context_docs) >= self.threshold

    # convenience for batch evaluation on pre-computed feature matrices
    def predict_proba_matrix(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


# -----------------------------------------------------------------------------
# 5. Threshold calibration (reproduces the paper's "TPR = 1.0" operating point)
# -----------------------------------------------------------------------------
@dataclass
class OperatingPoint:
    threshold: float
    tpr: float
    fpr: float
    auc: float
    extra: dict = field(default_factory=dict)


def calibrate_for_perfect_recall(model, X_val, y_val) -> OperatingPoint:
    """Pick the lowest threshold that still yields TPR == 1.0, report its FPR.

    This is exactly the "Threshold @ TPR=1.0" row of Fig. 9 in the paper.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    p = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thr = roc_curve(y_val, p)
    auc = float(roc_auc_score(y_val, p))

    perfect = np.where(tpr >= 1.0)[0]
    idx = perfect[np.argmin(fpr[perfect])]
    return OperatingPoint(
        threshold=float(thr[idx]),
        tpr=float(tpr[idx]),
        fpr=float(fpr[idx]),
        auc=auc,
    )
