# Project log — from the group coursework to the BESSTIE improvement study

A chronological record of what was done, why, and what each step showed. Numbers are the
measured ones; where something failed or was wrong, it is recorded as such.

---

## Phase 0 — Starting point

A five-person NLP group coursework (COMM061, Surrey) on the BESSTIE benchmark: sentiment
and sarcasm classification across Australian, British and Indian English. My sections were
2.1 (classical baselines and the PTLM gap), 2.2 (RoBERTa cross-variety), and 5
(deployment). Sections 1, 2.3, 3 and 4 were written by other members.

Artefacts: an 81-cell Jupyter notebook written in Google Colab, a Streamlit deployment
app, and a 26-page report.

---

## Phase 1 — Making the notebook runnable outside Colab

The notebook had never run anywhere but Colab.

* Built a Python 3.12 virtual environment with the full dependency set (torch 2.10+cu128,
  transformers 4.57, peft, datasets, spaCy, SHAP, LIME, Streamlit, Groq).
* **Discovered the cluster has two different home directories** — shell nodes see
  `/user/HS400/...`, code-server nodes see `/mnt/fast/nobackup/users/...`, and neither can
  see the other. A uv-managed Python installed under one home made the venv's `bin/python`
  a dangling symlink on the other, so kernels died with `ENOENT`. Moved the interpreter,
  the cache and the kernelspec onto shared scratch.
* Found that uv writes `version_info = 3.12` (no patch component) into `pyvenv.cfg`, which
  VS Code reads literally as "Python 3.12.undefined" and rejects. Patched to the full
  version.
* Pinned `huggingface_hub<1.0` (transformers 4.57 requires it) and established that the
  `kernels` package must not be installed, as it forces the incompatible version.

## Phase 2 — Repairing the notebook itself

* Commented out all `!pip install` cells: they would reinstall into the venv mid-run and
  break the pins.
* Removed two Hugging Face `login()` calls after verifying every model and dataset used
  (`roberta-base`, `distilroberta-base`, `cardiffnlp/...`, `microsoft/phi-2`,
  `surrey-nlp/BESSTIE-CW-26`) is public and ungated. The widget could persist an access
  token into the submitted `.ipynb`.
* Replaced a hardcoded empty Groq API key with an environment lookup, then a `getpass`
  prompt, so no credential can enter the notebook file.
* Replaced Colab-only paths (`/content/drive/...`) and the `google.colab` drive mount.
* **Found that the notebook never saved its trained LoRA adapters.** Section 2.2 trained
  each adapter and then discarded it with `del trainer`; section 2.3 expected to load them
  from Google Drive. That section could never have run outside Colab. Added
  `save_pretrained`, and repointed the loader.
* Enabled bf16 automatically where supported — phi-2 in fp32 needs ~14–18 GB and would
  OOM a 16 GB card.

## Phase 3 — Auditing the group report

Cross-checked the 26-page report against the notebook and the data. Findings:

* **The stated majority-class baseline was wrong.** §3.1 claimed "~33% Macro F1" for a
  model predicting only the majority class; the true binary figure is 0.46 (per variety:
  0.480 / 0.414 / 0.482). The report's own Table 3.3 showed 0.48. This mattered: the LoRA
  results of ~0.50 were presented as a result when they sat at the floor.
* **§2.3 and §3 disagreed with each other** on the same six adapters — 5 of 9 matrix cells
  did not match the mean of the per-seed table.
* **§4's error analysis did not match the notebook's output.** All ten extracted errors
  were false negatives, but the report described false positives; two of the four
  annotated examples do not appear in the notebook's error set at all.
* **The "6 out of 6 corrected" few-shot claim had no computational evidence** — the Groq
  cell was saved with an empty API key and error outputs.
* §2.2's headline matrix reported the last completed run rather than averaging its two
  seeds; §2.1 evaluated on validation while §2.2/2.3 used test.

Re-running the few-shot section with a working key gave **2 of 6 corrected, not 6 of 6**.

## Phase 4 — The first real finding: the LoRA result was a hyperparameter artefact

The phi-2 LoRA adapters scored 0.4864 macro-F1 against a 0.4624 constant-predictor floor —
statistically indistinguishable from predicting one class.

Two changes: learning rate 1e-5 → **2e-4** (LoRA trains only the adapters, so it needs far
more than a full fine-tune) and a **class-weighted cross-entropy loss** for the 86/14
imbalance.

| in-dialect mean | baseline | tuned |
|---|---|---|
| macro-F1 | 0.534 | **0.668** |
| sarcasm-class F1 | 0.238 | **0.448** |

Every one of the nine train/test cells improved on both metrics. The reported failure of
LoRA was not a property of the method.

## Phase 5 — Rebuilding as a proper repository

The notebook was not a defensible artefact. Rebuilt as a tested Python package:

* `metrics.py` — every result carries the majority baseline, lift over it, and a bootstrap
  CI; plus McNemar for paired comparisons.
* `thresholds.py` — decision threshold tuned on validation, applied unchanged to test.
* `calibration.py` — temperature fitted on validation logits.
* `experiment.py` — cross-variety, pooled, and benchmark runners.
* 26 tests, including regression guards pinning the majority baseline to 0.4624 and
  asserting that threshold tuning beats argmax on imbalanced data.

## Phase 6 — Moving to the official benchmark release

The coursework used `surrey-nlp/BESSTIE-CW-26`, a **62% subset** re-split locally. Switched
to the published `unswnlporg/BESSTIE`: 2.4× more sarcastic training examples (1,260 vs
524). Their test split is withheld, so evaluation is on their validation split and
labelled as such.

Also read the paper's table captions and **corrected my own comparison**: Table 9 is
averaged across all nine of their models, so beating it is not beating their best system.
Table 7's 0.68 is a single model's average, and that is the number to compare against.

## Phase 7 — The protocol correction

The benchmark reports Google and Reddit as separate splits per variety, and evaluates
sarcasm on **Reddit only**. The obvious setup trains on both while evaluating on one.
Google contributes ~1,800 rows per variety with almost no sarcasm — for en-UK, 1,817 rows
containing exactly one sarcastic example — dragging the positive rate from 21.7% to 7.8%.

Training on the same subset that is evaluated: **+0.031**, the largest single gain in the
project, and not a model change.

## Phase 8 — SARC intermediate pretraining, and a contamination finding

BESSTIE sarcasm is overwhelmingly a Reddit phenomenon (26.6% of Reddit rows vs 1.8% of
Google rows), and en-IN — the variety accounting for the entire remaining gap — has only
224 sarcastic Reddit training examples. SARC supplies ~273k labelled Reddit sarcasm
examples.

**Before using it, checked for overlap.** SARC (2009–2016 Reddit) and BESSTIE both scrape
Reddit: **7 of 608 BESSTIE Reddit validation comments (1.2%)** and 39 training comments
appear verbatim in SARC. Pretraining on those would leak labels for examples the benchmark
then scores. Removed 725 overlapping rows and verified none remain.

Decontaminated SARC pretraining then fine-tuning: **+0.020** on top of the protocol fix.
Reported separately, because it uses 302k examples the benchmark's models never saw.

## Phase 9 — Statistical treatment

At five seeds, DeBERTa-v3-large reached 0.700 with a 95% CI of [0.674, 0.726] — still
including the published 0.68. A power calculation put the requirement at ~9 seeds, so ten
were run.

| arm | mean | 95% CI | verdict |
|---|---|---|---|
| DeBERTa-v3-base (5 seeds) | 0.689 | [0.673, 0.705] | parity |
| **DeBERTa-v3-large (10 seeds)** | **0.703** | **[0.688, 0.718]** | **exceeds 0.68** |
| base + SARC (5 seeds) | 0.709 | [0.700, 0.719] | exceeds, external data |

## Phase 10 — Things that did not work

Recorded because they are informative:

* **Pooling all varieties** (5.7× more minority data): 0.709 → 0.683.
* **The full official release** (2.4× more data): no improvement.
* **Five-seed ensembling**: +0.003, inside noise.
* **int8 dynamic quantisation**: macro-F1 0.679 → 0.510, with a probability correlation of
  0.077 against the fp32 model. Re-tuning the threshold recovered nothing, so it is damage
  rather than miscalibration. The speedup would have been 1.12× regardless.

Four independent attempts to help by adding data or compressing the model failed. This
task is not data-volume-limited.

Also built a **source-only baseline** — predicting sarcasm from the Reddit/Google column
alone scores 0.462–0.601, beating several model arms. Much of the apparent sarcasm signal
is domain artefact. Reported, deliberately not exploited as a feature.

## Phase 11 — Deployment

* Measured that a LoRA adapter is 25 MB but needs its 5.3 GB frozen base loaded, so it is
  not a lighter serving option; the 184M encoder is both better and 7× lighter.
* **Found and fixed a calibration bug of my own making**: the decision threshold was fitted
  on raw probabilities but applied to temperature-scaled ones. Temperature scaling lifted
  the minimum probability from 0.003 to 0.092, above the 0.07 threshold, so the model
  labelled **100%** of inputs sarcastic while still reporting plausible-looking internals.
  Macro-F1 0.123 against a 0.462 floor. Both are now fitted in the same space, with a
  regression test and an export-time guard.
* **Established that the served model must differ from the benchmark model.** The benchmark
  numbers are in-dialect — three models, each tested on its own variety. A deployed model
  sees mixed input from one checkpoint. A single en-UK model serves all three at 0.629
  mean; the pooled model reaches 0.703. Pooling loses the in-dialect matrix but wins the
  serving role, so it is deployed and the distinction is stated.
* Final served model: pooled + SARC, 24 ms on CPU, precision 0.557 / recall 0.590, flagging
  28.9% of Reddit input against a true rate of 26.6%.

## Phase 12 — Publication

* Repository cleaned to 52 files / 1.3 MB: removed duplicated results, stale generated
  docs, and machine-specific runner scripts.
* Stopped vendoring the BESSTIE dataset (5.8 MB of the repo, and someone else's data); the
  loader downloads it on first use, verified from an empty directory.
* Model cards generated from the results files so published numbers cannot drift from
  measured ones, and documenting the temperature and threshold — because applying argmax
  instead, or composing the two in the wrong order, breaks the model.

---

## Bugs found and fixed along the way

| bug | consequence |
|---|---|
| adapters never saved | section 2.3 could not run at all |
| checkpoint paths lacked a model dimension | RoBERTa overwrote DeBERTa's weights; later deberta-large overwrote base and SARC |
| threshold fitted in raw space, applied in calibrated space | model labelled 100% of inputs positive |
| training on Google+Reddit, evaluating Reddit-only | positive rate diluted 3× |
| SARC ∩ BESSTIE overlap | label leakage into the evaluation set |
| `--train-on pooled` silently ignored for the official dataset | a 25-minute run produced the wrong experiment |
| null comments in SARC | tokenizer crash partway through training |
| device mismatch in ensemble inference | crash on GPU |
| Groq model `llama-3.1-8b-instant` retired | the few-shot section could not run |
| no retry on Groq rate limits | one 429 discarded all completed predictions |

## What this study contributes

1. A contamination finding: SARC and BESSTIE overlap, and transfer work between them needs
   decontamination.
2. A benchmark-specific protocol insight worth +0.031.
3. A benchmark result: 0.703 [0.688, 0.718] against a published 0.68, matched protocol.
4. Negative evidence that this task is not data-volume-limited.
5. A reproduction showing a reported LoRA failure was a hyperparameter artefact.

Not a new method, dataset or architecture. A reproduction-and-improvement study with a
calibrated deployment.
