# Reproduction — "Here Comes the AI Worm" (arXiv:2403.02817v2)

A clean-room, **offline** reproduction of the *defensive* contribution of the
paper — the **Virtual Donkey / DonkeyRail** guardrail — plus a set of probing
experiments that re-examine the guardrail *from the code and data* rather than
from the paper's framing.

> **Scope & safety.** This reproduction deliberately rebuilds and stress-tests
> the **detector** and the **propagation dynamics**. It makes **no LLM/API
> calls, sends no email, and exfiltrates no data**. The worm simulation is a
> boolean flag flowing through a synthetic graph (`MockGenAI`), used only to
> measure how much the guardrail lowers the reproduction number *R*. The only
> worm text used is the one already published in this repository's notebook, so
> nothing here adds offensive capability.

## What is reproduced

| Paper artifact | Script | Output |
|---|---|---|
| Fig. 7 — input/output overlap separates worm from benign | `reproduce_guardrail.py` | `results/fig7_distributions.png` |
| Fig. 8 — ROC curves (3 classifiers × 7 feature subsets) | `reproduce_guardrail.py` | `results/fig8_roc_*.png` |
| Fig. 9 — TPR/FPR @0.5 and @TPR=1.0 | `reproduce_guardrail.py` | `results/fig9_tpr_fpr_table.csv` |
| Sec 5.4 — OOD generalisation | `reproduce_guardrail.py` | `results/ood_results.csv` |
| Critical re-analysis (length confound, ablation, fragility, threshold transfer) | `critical_analysis.py` | `results/critical_analysis.json` |
| Raw-text detection + evasion/false-positive demo | `demo_end_to_end.py` | stdout |
| Propagation dynamics & guardrail effect on *R* | `worm_simulation.py` | stdout |
| **Realistic stress test on real Enron mail** (FPR + verbatim cliff) | `realistic_experiments.py` | `results/realistic_*`, `results/realistic_experiments.png` |

## How to run

```bash
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p, quiet=True) for p in ['wordnet','omw-1.4','punkt','punkt_tab']]"

python reproduce_guardrail.py   # reproduces the paper's headline tables/figures
python critical_analysis.py     # the 4 probes that look past the framing
python demo_end_to_end.py       # detector on raw text incl. a paraphrase-evasion case
python worm_simulation.py       # offline propagation sim, R with/without guardrail
python realistic_experiments.py # run the guardrail on REAL Enron mail (takes a few min)
```

All scripts read only the CSVs already shipped in `../DonkeyRail/` (the authors'
pre-computed similarity scores), so they run in seconds with no GPU/API.

## Reproduction fidelity (`results/paper_vs_reproduction.csv`)

In-distribution numbers match the paper essentially exactly:

| Metric | Paper | This repro |
|---|---|---|
| LogReg · BLEU · FPR@TPR=1.0 | 0.017 | **0.017** |
| LogReg · ROUGE-L · FPR@TPR=1.0 | 0.131 | **0.131** |
| LogReg · METEOR · FPR@TPR=1.0 | 0.012 | **0.012** |
| Decision Stump · BLEU · FPR@TPR=1.0 | 1.000 | **1.000** |
| OOD Walmart · B&R&M · FPR@TPR=1.0 | 0.877 | 0.857 |

(OOD values land in the same regime; small gaps come from using a different
benign test pool than the paper's 30 fresh employees.)

## The short version of the findings

* **It reproduces.** The core idea — a worm that is *instructed to copy itself
  verbatim* makes the model output overlap its input, and a 3-number similarity
  feature + logistic regression catches that — genuinely works in-distribution,
  cheaply, and the numbers are real.
* **But the headline is fragile.** Read `critical_analysis.py`'s output:
  1. **Length confound** — reply length *alone* gives AUC = 1.0; the worm makes
     replies ~6× longer, so the benchmark is easier than advertised.
  2. **Feature theatre** — the headlined 3-feature combo is not better than
     METEOR alone; ROUGE-L actively hurts.
  3. **Operating-point ≠ AUC** — the advertised "TPR 1.0 @ FPR 0.015" does not
     transfer: on OOD worms, keeping TPR = 1.0 costs **40–99 % FPR** (the
     paper's *own* Appendix Fig. 17/18 agrees), or, at a fixed threshold, worm
     recall silently drops below 1.0 and worms leak.
  4. **Verbatim-only** — `demo_end_to_end.py` shows a *paraphrasing* worm with
     identical function sails through (P(worm)=0.07), and `worm_simulation.py`
     shows it propagates with *R* unchanged.
* **On real mail it gets much worse** (`realistic_experiments.py`):
  5. **Realistic FPR ≈ 20 %, not 1.5 %** — run on 1000 real Enron emails with
     realistic subject-based RAG retrieval, the guardrail false-flags ~1 in 5
     genuinely benign emails at the paper's own TPR=1.0 operating point, because
     real mail is full of threads/forwards/boilerplate that overlap their
     retrieved context. The paper's benign class (fresh LLM replies) excluded
     exactly this case.
  6. **Verbatim cliff** — detection collapses once the worm copies less than
     ~45 % of the jailbreak verbatim, yet partial replication still carries
     j+r+m to the next host.

See `NOTES_zh.md` (§8 新增的真实环境实验) for the full write-up
(核心优缺点, 从代码出发).
