# Official BESSTIE work — beating the published benchmark

Frozen prior result: `../coursework-split/RESULT.md`. Do not modify that folder.
Shared library code stays in `../src/besstie`; results from this work go in `official/results/`.

## Data (already downloaded, `official/data/`)

`unswnlporg/BESSTIE` — train + validation per variety. **The paper's test set is withheld**,
so evaluate on their validation split and label it as such. Never claim test-set parity.

| variety | train | sarcastic | validation | sarcastic |
|---|---|---|---|---|
| en-AU | 2709 | 805 | 371 | 109 |
| en-UK | 2822 | 219 | 386 | 30 |
| en-IN | 3332 | 236 | 454 | 36 |

Combined: `besstie_all.csv` (n=10074) with `_variety` and `_split` columns added.
2.4x more sarcastic training examples than the coursework subset (1260 vs 524).

## Traps — both already cost time once

1. **`source` is lowercase here** (`reddit`, `google`) but capitalised in the coursework
   dataset (`Reddit`, `Google`). Filtering with the wrong case silently returns 0 rows.
2. **Sarcasm is evaluated on REDDIT ONLY.** The paper's Table 7 is "reddit only".
   Scoring on Google+Reddit combined inflates macro-F1 by ~0.06 (0.671 -> 0.731) purely
   through easy negatives. Sentiment is reported separately for google and reddit.
   Reddit subset: n=5061, 26.6% sarcastic.
3. Column names here are lowercase `sentiment` / `sarcasm` (coursework used `Sentiment` /
   `Sarcasm`).

## Target

Metric: **macro-averaged F-score**, quoted from the paper: *"We report our task
performances on three macro-averaged F-Score, i.e., unweighted average, disregarding the
imbalance in label distribution."* This matches what `besstie.metrics` already computes.

| | paper | this work (coursework split) |
|---|---|---|
| sarcasm, best model average | **0.68** | 0.671 |
| sarcasm en-AU | 0.62 | 0.706 |
| sarcasm en-UK | 0.58 | 0.695 |
| sarcasm en-IN | 0.56 | 0.613 |
| sentiment google (best) | 0.91 | — |
| sentiment reddit (best) | 0.84 | — |

Their best sarcasm models were **mBERT** and **Mistral-Small**; Qwen2.5-72B did not win.
Data-limited, not capacity-limited.

**Open question to settle first:** whether Table 9's per-variety numbers come from the
same model as the 0.68 average. Confirm before publishing any per-variety comparison.

## Work, in order

1. `official/data.py` — loader for these CSVs; normalise column names and source case;
   expose a `reddit_only` filter. Unit-test the case handling.
2. Re-run the DeBERTa sarcasm experiment on official train, evaluating **reddit-only**
   validation, 5 seeds, class-weighted loss, validation-tuned thresholds. This is the
   apples-to-apples number.
3. **Per-variety thresholds** (currently one global threshold across varieties whose base
   rates differ 30% vs 8%). Cheapest remaining win.
4. Sentiment arm reported separately for google and reddit, to compare against 0.91/0.84.
5. SARC intermediate-task pretraining (Reddit sarcasm, ~1M examples, domain-matched to the
   half of BESSTIE that carries the sarcasm signal), then fine-tune. Highest-leverage
   remaining lever; keeps the model at 738MB.
6. deberta-v3-large (int8-quantise to ~450MB if it is to be deployed), 5-seed soup,
   focal loss.

## Standards (unchanged)

Majority-class baseline beside every score; 5 seeds minimum; bootstrap CIs; McNemar for
any "A beats B"; thresholds tuned on validation only; never tune on test. Report negative
results — pooled training reducing performance is already one.
