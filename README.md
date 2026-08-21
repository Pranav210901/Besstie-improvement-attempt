# Dialect-robust sarcasm and sentiment classification on BESSTIE

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://besstie-dialect-robustness.streamlit.app)

Sarcasm and sentiment classification across three varieties of English: Australian
(en-AU), British (en-UK) and Indian (en-IN). Evaluated on the
[BESSTIE benchmark](https://aclanthology.org/2025.findings-acl.1049/) (Srirag et al.,
Findings of ACL 2025).

**A 435M-parameter encoder exceeds the benchmark's best published sarcasm result:**
0.703 (95% CI [0.688, 0.718]) against 0.68. The comparison follows the benchmark's own
protocol and uses no data its models did not have.

That published 0.68 was tied by Mistral-Small (22B) and mBERT (~178M), and their 72B model
did not win either, so this task rewards the right training setup rather than scale.

Getting there required correcting an evaluation protocol, decontaminating a transfer
corpus, and discarding two ideas that made things worse.

---

## Results

Macro-F1 on sarcasm detection, Reddit subset, official validation split, in-dialect
(train and test on the same variety). Seed count is given per row; the 95% CI is on the
mean across seeds.

| system | params | en-AU | en-UK | en-IN | mean | 95% CI |
|---|---|---|---|---|---|---|
| always predict "not sarcastic" | – | 0.366 | 0.439 | 0.460 | 0.422 | – |
| CountVectorizer + ComplementNB | – | 0.643 | 0.563 | 0.529 | 0.578 | – |
| **BESSTIE best published model** (mistral / mbert) | 22B / 178M | – | – | – | **0.68** | – |
| DeBERTa-v3-base (5 seeds) | 184M | 0.751 | 0.687 | 0.629 | 0.689 | [0.673, 0.705] |
| **DeBERTa-v3-large (10 seeds)** | 435M | **0.757** | **0.712** | **0.640** | **0.703** | **[0.688, 0.718]** |
| DeBERTa-v3-base + SARC pretraining † | 184M | 0.762 | 0.715 | 0.651 | 0.709 | [0.700, 0.719] |

† uses 302k external labelled examples the benchmark's models did not see. That makes it
a different experimental condition, so it is reported separately (see *Comparability*).

**Reading these honestly.** DeBERTa-v3-large's confidence interval lies entirely above
0.68, so it exceeds the published result under a matched protocol. DeBERTa-v3-base at 0.689
does not: its interval still includes 0.68, and it should be read as parity. The SARC row
is higher still but is not a matched comparison (see *Comparability*).

Ten seeds were used for the large model because five were not enough to separate it from
0.68. At n=5, the interval was [0.674, 0.726]. Evaluation is on the official *validation*
split because the benchmark's test split is withheld, and the per-variety evaluation sets
are small (241 / 138 / 229), which is why the intervals remain wide.

## What actually moved the number

Decomposing the gain from the first working configuration (0.658) to the best:

| change | effect | comparable? |
|---|---|---|
| train on the same subset that is evaluated | **+0.031** | yes |
| SARC intermediate-task pretraining | **+0.020** | no — external data |
| 5-seed ensemble | +0.003 | yes, but not worth 5x serving cost |
| pooling all varieties into one training set ‡ | **−0.026** | yes |

‡ measured on the coursework subset rather than the official release.

The largest single gain was not a model change. The benchmark reports Google and Reddit as
separate splits per variety, but an obvious-looking setup trains on both while evaluating
on Reddit alone. Google contributes roughly 1,800 rows per variety with almost no sarcasm.
For en-UK, that means 1,817 rows containing exactly **one** sarcastic example. The extra
data drags the positive rate from 21.7% down to 7.8% and pushes the model toward the
majority class.

## Things that did not work

Reported because they are informative, and because a results table containing only
successes is not a results table.

* **Pooling every variety into one training set made results worse** (0.709 → 0.683,
  measured on the coursework subset), even though it supplies 5.7x more minority-class
  data. In-dialect specialisation beat volume.
* **Switching to the full official release** (2.4x more sarcastic training examples than
  the coursework subset used first) did not improve results either. Two independent
  attempts to help by adding in-benchmark data both failed.
* **Seed ensembling gained +0.003**, inside noise, and would have required loading five
  models to serve.
* **int8 dynamic quantisation destroyed the model.** Macro-F1 fell 0.679 → 0.510, and the
  probability correlation with the fp32 model was **0.077**: essentially uncorrelated.
  Re-tuning the decision threshold on the quantised outputs recovered almost nothing
  (0.510), so this is real damage rather than miscalibration; DeBERTa-v3's disentangled
  attention does not survive dynamic quantisation. The speedup would have been 1.12x in
  any case.

## A contamination warning for anyone using SARC here

SARC (2009–2016 Reddit) and BESSTIE both scrape Reddit, and they overlap:
**7 of 608 BESSTIE Reddit validation comments (1.2%)** and 39 training comments appear
verbatim in SARC. Pretraining on SARC without filtering leaks labels for examples the
benchmark then scores you on.

`scripts/pretrain_sarc.py` removes every overlapping row (725 of them) and asserts that
none remain. Any reported SARC result here is decontaminated.

## Method

* **Metric**: macro-averaged F-score, matching the paper — *"unweighted average,
  disregarding the imbalance in label distribution"*.
* **Protocol**: sarcasm is evaluated on the **Reddit subset only**, as in the paper.
  Scoring Google and Reddit combined inflates macro-F1 by about 0.06 through easy
  negatives, and is not comparable.
* **Class imbalance**: class-weighted cross-entropy, plus a decision threshold tuned to
  maximise macro-F1. `argmax` at 0.5 is close to the worst available operating point when
  positives are 14% of the data.
* **Threshold selection**: on a 15% stratified slice held out of *train*, never on the
  split being reported.
* **Every table reports the always-majority baseline** alongside the score. Its absence is
  how a model that never predicts the minority class can look like a result.
* **5 seeds minimum**, mean ± std, bootstrap CIs, McNemar for paired comparisons.

## Comparability

The benchmark fine-tunes nine models on BESSTIE alone. The DeBERTa rows follow that
condition exactly — same splits, same metric, same subset, no external data.

The SARC row adds 302k labelled Reddit examples as an intermediate task. That technique is
legitimate, but the experimental condition is different. The result therefore gets its
own row instead of being folded into the matched comparison.

## Deployment

A Streamlit app serves the **encoder**, not the LLM. Measured on CPU:

| model | params | size | latency |
|---|---|---|---|
| DeBERTa-v3-base | 184M | 738 MB | 25 ms |
| phi-2 + LoRA adapter | 2.65B | 10.6 GB | does not fit a free CPU tier |

A LoRA adapter is 25 MB, but it is inert without its frozen base model, so it saves
training and storage cost, not serving cost. The small encoder also **outperformed** every
LLM arm tested here, which makes the choice a straightforward one.

Predictions apply temperature scaling and the tuned decision threshold. Both must live in
the same probability space: a threshold fitted on raw probabilities and applied to
calibrated ones flagged **100%** of inputs as sarcastic while reporting a plausible-looking
model. There is a regression test for this.

### The served model is not the benchmark model

The results above are **in-dialect**: three separate models, each trained and tested on one
variety. A deployed model does not get that luxury. It sees mixed input from one checkpoint.
Those are different tasks, and the numbers differ:

| | en-AU | en-UK | en-IN | pooled |
|---|---|---|---|---|
| per-variety models, in-dialect (benchmark) | 0.762 | 0.715 | 0.651 | – |
| single en-UK model serving everything | 0.607 | 0.706 | 0.575 | 0.629 |
| **pooled model serving everything (deployed)** | **0.699** | **0.701** | **0.657** | **0.703** |

So the deployed model is trained on all three varieties pooled. Pooling *loses* on the
in-dialect matrix, which is why it is not the headline configuration. But it is the right
choice for serving, and the only configuration tested in that role.
Precision 0.557, recall 0.590, flagging 28.9% of Reddit input against a true rate of 26.6%.

Measured latency: **22 ms** warm inference, **1.2 s** to load the model once per session
(`@st.cache_resource`). The only meaningful wait is the first visitor's model download
while the container warms.

**[Try it live](https://besstie-dialect-robustness-i2jvuedl3fkuxhpsjkmdlh.streamlit.app/)** — or run it locally:

The app runs **both** classifiers on every input, because a sentence has a sentiment *and*
a sarcasm status; they are not alternatives. It optionally adds a 7-way emotion breakdown
from `j-hartmann/emotion-english-distilroberta-base` — a third-party model, not trained
here and not part of the benchmark.

```bash
streamlit run app/streamlit_app.py
```

Deployed on Streamlit Community Cloud from `app/streamlit_app.py`, loading weights from
the Hub. `requirements.txt` is CPU-only and minimal for that reason; use
`requirements-dev.txt` to install the full experiment stack.

(`space/` holds an equivalent Hugging Face Space setup. It is unused: Docker Spaces now
require a PRO subscription, while static Spaces cannot run Python.)

## Reproduce

```bash
pip install -r requirements-dev.txt       # full experiment stack
pytest                                    # 26 tests

# the BESSTIE dataset is downloaded on first use, not vendored here

# headline benchmark, matched protocol
python scripts/run_experiment.py deberta --task Sarcasm --dataset official --subset reddit

# intermediate-task pretraining, then fine-tune
python scripts/pretrain_sarc.py
python scripts/run_experiment.py deberta --task Sarcasm --dataset official \
    --subset reddit --base-model artifacts/sarc_pretrained
```

Results are written to `official/results/*.json`, each carrying per-class metrics, the
majority baseline, bootstrap CIs and the threshold used. Tables in this README come from
those files.

## What each part of the codebase does

The code carries only short comments; the reasoning lives here.

### `src/besstie/`

| module | what it is for |
|---|---|
| `metrics.py` | `evaluate()` returns macro-F1, per-class precision/recall/F1, **the always-majority baseline**, lift over it, and a bootstrap CI. Also `mcnemar()` for paired model comparison. Every result in this repository goes through it, so no score is ever reported without its baseline attached. |
| `thresholds.py` | Tunes the decision threshold on validation and applies it unchanged to test. `argmax` at 0.5 is close to the worst available operating point when positives are ~14% of the data — it is what produces a model that never predicts the minority class. |
| `calibration.py` | Fits one temperature on validation logits. The deployed model was overconfident (T=2.5 on the first export), so raw softmax values were not usable as confidence. |
| `data.py` | Loads the coursework split, filters by variety, and computes descriptive statistics from **train only**. |
| `official.py` | Loads the published `unswnlporg/BESSTIE` release, downloading it on first use. Normalises the three things that differ from the coursework copy: lowercase `source` values, lowercase label columns, and the absence of a test split. Also provides the `reddit_only` filter the benchmark's sarcasm protocol requires. |
| `encoders.py` | Fine-tunes DeBERTa-v3 (base and large) and RoBERTa with a class-weighted loss, returning probabilities so thresholds can be tuned. Checkpoint paths are keyed by model so architectures cannot overwrite each other. |
| `llm_lora.py` | LoRA adapters on phi-2 and Qwen2.5-1.5B, in baseline and tuned configurations. |
| `classical.py` | TF-IDF + logistic regression and CountVectorizer + ComplementNB. Two baselines, not a zoo. |
| `experiment.py` | Three runners: `run_cross_variety` (the 3x3 matrix), `run_pooled` (one model over all varieties), and `run_benchmark` (the published protocol — reddit-only, official validation, threshold tuned on a slice held out of train). |
| `ensemble.py` | Averages per-seed probabilities, and builds a weight-averaged "soup" as a single deployable model. |

### `scripts/`

| script | what it does |
|---|---|
| `run_experiment.py` | The main entry point. Selects architecture, dataset (coursework or official), subset (reddit/google/all), training mode (per-variety or pooled), seeds, and an optional starting checkpoint. |
| `pretrain_sarc.py` | Intermediate-task pretraining on SARC Reddit sarcasm, **with decontamination against BESSTIE**. |
| `export_for_deployment.py` | Picks the checkpoint to serve, fits temperature, re-tunes the threshold in calibrated probability space, and writes a deployable folder with `calibration.json`. |
| `publish_to_hub.py` | Uploads the exports with model cards generated from the results files, so published numbers cannot drift from measured ones. |
| `eval_adapters.py` / `eval_ensemble.py` | Evaluate saved LoRA adapters and seed ensembles without retraining. |
| `source_baseline.py` | The source-only baseline: predicts sarcasm from the Reddit/Google column alone. |
| `generate_tables.py` | Renders results JSON into markdown tables. |

### `tests/`

26 tests. The ones that matter are regression guards for bugs that actually occurred:
a majority-baseline calculation pinned to 0.4624 on an 86/14 split; a check that threshold
tuning beats argmax on imbalanced data; a check that the `reddit_only` filter is non-empty
(a case-sensitivity bug once made it silently return zero rows and report a clean score);
and tokenizer parity against the canonical checkpoint.

## Experimental record

Everything that was run, in order, and what it showed.

1. **Classical baselines** — TF-IDF+LogReg, ComplementNB. ComplementNB is the stronger of
   the two on sarcasm because it is built for imbalanced text features.
2. **Encoder fine-tuning** — RoBERTa and DeBERTa-v3. DeBERTa-v3 wins throughout.
3. **LoRA on phi-2** — the original configuration scored at the majority-class floor.
   Raising the learning rate from 1e-5 to 2e-4 (LoRA trains only the adapters, so it needs
   far more than a full fine-tune) and adding a class-weighted loss moved in-dialect
   macro-F1 from 0.534 to 0.668 and sarcasm-class F1 from 0.238 to 0.448.
4. **LoRA on Qwen2.5-1.5B** — confirmed the fix generalises across base models, and that a
   newer 1.5B model beats phi-2's 2.7B.
5. **Moving to the official release** — 2.4x more sarcastic training examples. No gain.
6. **Pooling all varieties** — 5.7x more minority data. Worse on the in-dialect matrix.
7. **Subset-matched training** — the largest single gain, +0.031, and not a model change.
8. **SARC intermediate pretraining** — +0.020 on top, using external data.
9. **Seed ensembling** — +0.003. Abandoned.
10. **DeBERTa-v3-large, 10 seeds** — the headline: 0.703, CI [0.688, 0.718].
11. **int8 quantisation** — destroyed the model. Abandoned.

## Repository

```
src/besstie/      library code
scripts/          runnable entry points
official/         results against the published BESSTIE release
coursework-split/ frozen earlier results on a 62% subset, kept for provenance
app/              Streamlit demo
tests/            26 tests
```

The BESSTIE dataset belongs to its authors, so it is not vendored here. It downloads on
first use.

## Limitations

* Evaluated on the official **validation** split; the benchmark's test split is withheld,
  so this is not test-set parity with the published table.
* Evaluation sets are small (138–241 per variety), so confidence intervals are wide and
  seed variance is large relative to the margins. Ten seeds were needed to separate the
  large model from the published 0.68.
* **en-IN is the weakest variety throughout** (0.651 at best) and has only 224 sarcastic
  Reddit training examples. It accounts for essentially the entire remaining gap.
* The **sentiment** model was trained on the coursework split, not the official release,
  and has only one configuration. Its numbers are not comparable to the published
  sentiment results.
* SARC labels are self-annotated via `/s` and are noisy.
* The benchmark's Table 9 is averaged across all nine of their models, so it is not a
  per-variety comparison against their best system and is not used as one here.
* Much of the apparent sarcasm signal is domain: a classifier reading only the
  Reddit/Google column scores 0.462–0.601.

## Attribution

This began as a five-person university group coursework. This repository is an
independent rebuild: retrained, re-evaluated, and extended with the official release, the
protocol correction, SARC intermediate pretraining, the statistical treatment, and the
deployment. Where results differ from the original submission, the difference is stated
factually and the re-run is the one reported.

## Citation

```bibtex
@inproceedings{srirag2025besstie,
  title     = {BESSTIE: A Benchmark for Sentiment and Sarcasm Classification
               for Varieties of English},
  author    = {Srirag, Dipankar and Joshi, Aditya and Painter, Jacob and
               Kanojia, Diptesh},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year      = {2025}
}
```

## Models

| task | Hub |
|---|---|
| sarcasm | [ppokhrel2109/besstie-sarcasm-deberta-v3](https://huggingface.co/ppokhrel2109/besstie-sarcasm-deberta-v3) |
| sentiment | [ppokhrel2109/besstie-sentiment-deberta-v3](https://huggingface.co/ppokhrel2109/besstie-sentiment-deberta-v3) |

Weights live on the Hub rather than in this repository: they are ~704 MB each, over
GitHub's 100 MB per-file limit.
