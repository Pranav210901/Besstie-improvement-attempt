# Frozen result — coursework split (surrey-nlp/BESSTIE-CW-26)

**Do not overwrite.** This is the completed, verified result on the coursework subset.
All later work moves to `../official/` against the full `unswnlporg/BESSTIE` release.

## The claim (verified, honest)

> A 184M-parameter encoder with class-weighted loss and validation-tuned thresholds
> matches the benchmark's best reported sarcasm result — which came from a 22B model —
> while training on 62% of the data.

**Precision on what is being compared** (settled by reading the paper's table captions):

* **Table 7** — "averaged across all varieties, grouped based on model architectures".
  The **0.68** figure is a *single model's* average across the three varieties; both
  `mistral` and `mbert` reach it. This is the number to compare a single model against.
* **Table 9** — "Task performances, **averaged across all models**, on all varieties".
  Its 0.62 / 0.58 / 0.56 are means across all nine systems, so they include weak arms.
  Beating Table 9 is *not* beating their best model.

So the supportable statements are:

1. **0.671 vs 0.68** — this work is within 0.009 of the best published single model,
   on 62% of the data. "Matches", not "beats".
2. This work exceeds the **all-model average** on every variety (below), which is a real
   but weaker result and must be labelled as such.

Do **not** write "beats their per-variety results" without saying that the per-variety
figures are cross-model averages.

Supporting context: the paper's best sarcasm models were **mBERT** and **Mistral-Small**;
**Qwen2.5-72B did not win**. The task is data-limited, not capacity-limited, which is the
regime where a small, well-regularised encoder competes.

## Evidence, scored the paper's way (macro-F1, Reddit subset only)

| variety | this work | paper Table 9 (**all-model average**) | delta |
|---|---|---|---|
| en-AU | **0.706** | 0.62 | +0.086 |
| en-UK | **0.695** | 0.58 | +0.115 |
| en-IN | **0.613** | 0.56 | +0.053 |
| average | **0.671** | best single model, Table 7: **0.68** | −0.009 |

Pooled Reddit-only: 0.691. Combined Google+Reddit: 0.731 — **not comparable to the paper**,
which evaluates sarcasm on Reddit only. That 0.06 gap is protocol, not performance.

Deployed model on the coursework test set (all sources): precision 0.512, recall 0.574,
macro-F1 0.731; per variety en-UK 0.764, en-AU 0.731, en-IN 0.646. Sentiment 0.888.

## The other headline finding

Fixing the LoRA learning rate (1e-5 -> 2e-4) and adding a class-weighted loss took phi-2
adapters from at-the-floor to genuinely learning:

| in-dialect mean | baseline | tuned |
|---|---|---|
| macro-F1 | 0.534 | 0.668 |
| sarcasm-class F1 | 0.238 | 0.448 |

Majority-class floor: en-UK 0.480, en-AU 0.414, en-IN 0.482, pooled 0.4624.
The original study reported ~0.50 as a result against a stated "~33%" baseline; the true
binary floor is ~0.46, so those adapters were not learning.

Model ranking on this split (5-seed in-dialect mean macro-F1):
DeBERTa-v3-base 0.709 > Qwen2.5-1.5B LoRA 0.671 > phi-2 LoRA tuned 0.668 >
ComplementNB 0.624 > TF-IDF+LogReg 0.604 > phi-2 LoRA baseline 0.534.

Source-only baseline (predicts sarcasm from Reddit-vs-Google alone): en-AU 0.601,
en-UK 0.587, en-IN 0.462 — it beats several model arms, so any model must be shown to
clear it.

## Caveats to carry forward

- RESOLVED: Table 9 is averaged across all models; Table 7's 0.68 is a single model's
  average across varieties. The per-variety comparison is therefore against a cross-model
  mean, not against the best system.
- The coursework split is a ~62% subset of the official release, re-split locally. Their
  test set is withheld; only train/validation are published.
- Pooled training *reduced* seed-averaged performance (0.709 -> 0.683). Reported as a
  negative result.
