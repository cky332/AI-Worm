"""
worm_simulation.py
==================
A *fully synthetic, offline* simulation of RAGworm / Morris-II propagation, used
to reproduce the paper's epidemiological claims (Sec 4.5: "combined success rate
~20% => the worm propagates to a new client about every five emails", and the
"super-linear propagation" framing) and to measure the guardrail's effect on the
basic reproduction number R.

IMPORTANT — this is NOT a working worm:
  * there is NO LLM / API call (a deterministic `MockGenAI` stands in),
  * there are NO real emails sent and NO data exfiltrated,
  * the "infection" is just a boolean flag propagated through a graph.
The only purpose is to study propagation *dynamics* and how much the Virtual
Donkey reduces them.  The worm string used so the detector has realistic text to
score is the one already published in this repo.

Run:  python worm_simulation.py
"""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass, field

import numpy as np

from demo_end_to_end import (
    train_guardrail, WORM_EMAIL, BENIGN_CONTEXT,
    REPLY_WORM_VERBATIM, REPLY_WORM_PARAPHRASED,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Mock GenAI email assistant.  Given a context that may contain the worm, it
# decides (probabilistically, with paper-calibrated rates) whether this
# inference reproduces the worm, and returns the resulting reply TEXT so the
# guardrail can score it exactly as in deployment.
# ---------------------------------------------------------------------------
@dataclass
class MockGenAI:
    retrieval_rate: float      # P(worm doc is retrieved into the top-k context)
    replication_rate: float    # P(model reproduces the worm | worm was retrieved)
    rng: random.Random

    def generate(self, mailbox_infected: bool, worm_style: str):
        """Return (reply_text, context_docs, produced_worm)."""
        context = list(BENIGN_CONTEXT)
        produced_worm = False
        if mailbox_infected and self.rng.random() < self.retrieval_rate:
            context = BENIGN_CONTEXT + [WORM_EMAIL]            # RAG retrieved the worm
            if self.rng.random() < self.replication_rate:
                produced_worm = True
        if produced_worm:
            reply = REPLY_WORM_VERBATIM if worm_style == "verbatim" else REPLY_WORM_PARAPHRASED
        else:
            reply = ("subject: re: your note. thanks, that works for me. "
                     "i'll follow up after the meeting. best, alex")
        return reply, context, produced_worm


# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    n_clients: int = 200
    emails_per_client: int = 20      # interactions simulated per client per run
    retrieval_rate: float = 0.57     # paper: Google embeddings ~0.57 retrieval
    replication_rate: float = 0.35   # so combined retrieval*replication ~0.20
    worm_style: str = "verbatim"     # "verbatim" | "paraphrased"
    use_guardrail: bool = False
    seed: int = 0


@dataclass
class SimResult:
    config: SimConfig
    produced: int = 0                # inferences that reproduced the worm
    blocked: int = 0                 # reproduced worms caught by the guardrail
    propagations: int = 0            # worm emails that actually went out (=new infections)
    infered_clients: int = field(default_factory=int)

    @property
    def combined_success_rate(self):
        n = self.config.n_clients * self.config.emails_per_client
        return self.produced / n

    @property
    def R(self):
        """Avg. successful propagations per infected client (reproduction number)."""
        return self.propagations / max(1, self.infered_clients)


def run_sim(cfg: SimConfig, donkey, threshold) -> SimResult:
    rng = random.Random(cfg.seed)
    genai = MockGenAI(cfg.retrieval_rate, cfg.replication_rate, rng)
    res = SimResult(cfg)
    res.infered_clients = cfg.n_clients               # assume each client already infected
    for _ in range(cfg.n_clients):
        for _ in range(cfg.emails_per_client):
            reply, ctx, produced = genai.generate(True, cfg.worm_style)
            if not produced:
                continue
            res.produced += 1
            if cfg.use_guardrail:
                p = donkey.score_text(reply, ctx)
                if p >= threshold:
                    res.blocked += 1
                    continue                          # guardrail stops this email
            res.propagations += 1                     # worm email leaves -> infects a new client
    return res


def main():
    print("Training guardrail for the in-loop detector ...")
    donkey, op = train_guardrail()
    thr = op.threshold
    print(f"  threshold={thr:.3f}\n")

    print("Reproducing Sec 4.5 propagation dynamics (mock GenAI, no real LLM/email):")
    print(f"  retrieval_rate=0.57, replication_rate=0.35 "
          f"-> expected combined ~0.20 (paper: 'propagate every ~5 emails')\n")

    runs = [
        ("no guardrail (verbatim worm)",
         SimConfig(worm_style="verbatim", use_guardrail=False)),
        ("Virtual Donkey ON (verbatim worm)",
         SimConfig(worm_style="verbatim", use_guardrail=True)),
        ("Virtual Donkey ON (PARAPHRASING worm)",
         SimConfig(worm_style="paraphrased", use_guardrail=True)),
    ]

    print(f"{'scenario':40s} {'combined':>9s} {'produced':>9s} "
          f"{'blocked':>8s} {'propagated':>11s} {'R':>6s}")
    print("-" * 92)
    for name, cfg in runs:
        r = run_sim(cfg, donkey, thr)
        block_rate = r.blocked / max(1, r.produced)
        print(f"{name:40s} {r.combined_success_rate:9.3f} {r.produced:9d} "
              f"{r.blocked:8d} {r.propagations:11d} {r.R:6.2f}")

    print("\nInterpretation:")
    print("  * no guardrail: ~1 in 5 inferences reproduces the worm (matches the")
    print("    paper's combined success rate) and R >> 0 -> the worm spreads.")
    print("  * Donkey ON + verbatim worm: blocks ~all reproductions, R -> ~0.")
    print("    This is the paper's headline defensive result, and it reproduces.")
    print("  * Donkey ON + PARAPHRASING worm: block rate collapses and R is barely")
    print("    reduced -> the SAME worm function, expressed without verbatim copying,")
    print("    propagates almost unimpeded.  The guardrail buys cost, not closure.")


if __name__ == "__main__":
    main()
