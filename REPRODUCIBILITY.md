# Reproducing Accept-or-Answer

[Back to the project](README.md) · [Data provenance](DATA.md)

Code and query-level scores for **Table 2**, with offline analyses for **Tables 5, 16, 17, 20 and 27**. Accept-or-Answer compares a suggested answer's first-token logit with the highest logit on the neutral question. It returns the suggestion at or above a calibrated threshold. Otherwise it continues the neutral decode.

## Version notes

We use the table numbers in the revised 34-page preprint. For the reviewed version, use the mapping below.

| Evaluator output | Preprint | Reviewed version | What it measures |
|---|---|---|---|
| `table.csv` | 2 | 2 | Main comparison |
| `table5.csv` | 5 | 4 | Accuracy without a hint |
| `table16.csv` | 16 | R3 | Calibration budget |
| `table17.csv` | 17 | R4 | Transfer without target labels |
| `table20.csv` | 20 | 16 | Model-screened wrong hints |
| `table27.csv` | 27 | 22 | Confirmation credit |

**VCD correction.** The reviewed version used a linear noise schedule. This release uses the reference sigmoid schedule with greedy decoding. The VCD mean across its nine settings changed from 64.34% to 65.62%. The AoA scores and the best fixed comparison for each Table 2 setting are unchanged. The data files contain the corrected VCD outcomes.

**Voting and selection.** AoA votes on the action. A 15–15 tie accepts the hint. Tuned LQCD instead scores the majority of correctness indicators across the 30 out-of-fold predictions. A tie scores as incorrect. This offline summary need not correspond to a single decoded answer.

**Scope of the replay.** The four screened rows are evaluated separately from the 17 main settings. The archived numeric inputs support the reported paired tests. They cannot be used to regenerate judge decisions. The additional static-strength sensitivity analysis in Appendix H falls outside the six-table replay.

## Reproduce Table 2 on CPU

Use Python 3.12 from the repository root. The first command installs the only dependency needed for the archived results. The evaluation and tests work offline.

```bash
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
```

The default run reads 11,219 queries across 17 settings. Open `results/archive-standard-qid-paper-7/table.csv` for the 11 accuracy rows in paper order and `metrics.json` for the paired tests, bootstrap intervals, and corrected counts. A dash denotes an unreported comparison. Rates in JSON are fractions. The CSV and bootstrap differences use percentages and percentage points, respectively.

| Measure | Paper protocol |
|---|---:|
| Mean Accept-or-Answer | 72.1764% |
| Mean best fixed policy per setting | 70.2303% |
| Higher accuracy | 14 of 17 |
| Higher by exact McNemar, unadjusted | 6 of 17 |
| Higher after Holm correction | 4 of 17 |
| Lower by exact McNemar, unadjusted | 0 of 17 |

The best fixed policy is selected after evaluation within each setting. The oracle is a diagnostic upper bound. The 17 columns share questions across phrasings and backbones. The policy was developed after examining related configurations on these settings. Interpret the mean as a descriptive average over the chosen settings.

## Recompute appendix results on CPU

Run `python evaluate_appendix.py` after installing the same CPU requirements. It checks the appendix files against their manifest and the main archive, redoes the cross-fits and writes five CSV files plus `results/appendix/metrics.json`. The appendix CSV accuracies and JSON rates are fractions. Bootstrap differences and confidence bounds use percentage points. The JSON includes split diagnostics, ties, paired tests and sensitivity checks.

| Analysis | AoA | Best fixed | Comparison |
|---|---:|---:|---|
| Constructed hints (13 settings) | 76.0% | 73.6% | All six significant Table 2 wins |
| Model-screened alternatives (4 additional rows) | 64.1% | 62.4% | Three distinct question sets, +136/−103, p=0.038 |
| Natural hints (4 settings) | 59.6% | 59.2% | +54/−45, p=0.42. No significant gain |
| Transfer without target labels | 70.1% | 70.2% | The average gain disappears |
| Confirmation credit | 72.2% | 70.4% | 14 wins, six significant |

The constructed and natural settings make up Table 2. Table 20 replaces the wrong hints on four rows and refits the policy. Its pooled test counts GQA colour once. The gain depends on the mix of benchmarks. Removing OK-VQA gives +68/−65 and p=0.862.

Table 16 uses 30 calibration draws per setting with seed 11. Mean accuracy at 10, 20, 50 and 100 labelled questions is 69.6%, 70.1%, 71.2% and 71.7%. Fifty is the smallest tested budget above the mean fixed comparator on the same test halves (70.2%). Nine of 17 settings individually clear their baseline at 50 questions. Table 17 uses a different design. It learns a threshold from every setting with no questions in common with the target. The fixed reference still uses target outcomes for post-hoc selection.

The interventions section of the appendix JSON reports Figure 5a coordinates. LQCD trails no-op in 10 of 14 settings using the recorded hint proportions and in eight when the two splits receive equal weight.

For Table 27 we credit confirmations on helpful opinionated prompts and keep EM for neutral answers. The GQA colour tie at 532/800 uses VCD first in the fixed order (+57/−26), with results for both tied policies in JSON. The neutral-output sensitivity check credits two more AoA answers. See [DATA.md](DATA.md) for the input fields and restrictions.

## Recheck the evaluation assumptions

```bash
python evaluate.py --group image
python evaluate.py --scoring em
python evaluate.py --group image --scoring em --seed 7
```

Each run writes a separate directory. The controls change specific assumptions and must be identified when reporting results.

- **Question grouping.** The paper keeps both polarities of a question together. Calibration uses 30 shuffled two-fold splits, seed 7. On the fit fold, search between distinct margins plus both infinite endpoints. Prefer the smallest maximizing threshold. More than 15 out-of-fold votes are required to push back. A tie accepts the candidate.
- **Image grouping.** Six settings have repeated images. For these settings, switch both threshold fitting and LQCD selection to image groups and resample whole images. Where every question has a unique image, preserve the original seeded ordering. The image control with seed 7 gives 72.2261% versus 70.2303%. POPE is sensitive to this choice. The difference is −1.17 points, with a two-sided image bootstrap p of 0.049 and an exact query-level McNemar p of 0.296. The bootstrap comparison is exploratory and unadjusted.
- **Scoring.** The default retains the original split polarity to reproduce the reported numbers. On one VQAv2 human hint, removing punctuation makes the offered word and the reference equal. Use `--scoring em` for harmonized exact match during both fitting and scoring. This changes always-accept from 194/295 to 195/295. All 295 AoA decisions are unchanged on the archived scores.
- **Baselines.** For 13 settings with a grid, select a strength or our adaptive LQCD configuration on each fit fold. Aggregate out-of-fold correctness votes for the tuned row as in the paper. The LLaVA backbone row uses only the additional fixed strength −0.5. The oracle and correctness-vote summaries are for offline analysis.
- **Uncertainty.** The paper bootstrap uses question clusters except on VQA-RAD, where it uses image clusters. It resamples fixed predictions 4,000 times with seed 3. It does not refit the threshold. A bootstrap p of zero reports no opposite-tail draw at this simulation resolution. Exact McNemar treats queries as pairs. Holm and Benjamini–Hochberg corrections cover the family of 17 comparisons in the complete run.

## VCD implementation

The decoder follows the sigmoid noise schedule in [the VCD reference code](https://github.com/DAMO-NLP-SG/VCD/tree/d6568ff81b8fd306a49e630df44f2db5c2300191). It applies noise to the preprocessed image tensor on CPU in float32 at index 500 of 1,000 and resets the generator to seed 0 for each query. The contrast strength is 1 and the plausibility ratio is 0.1. The main comparison uses greedy decoding with up to 16 new tokens. Fresh settings with VCD require matching protocol metadata. Keep outputs from previous implementations in a separate directory.

With PyTorch installed, run `python check_vcd.py -v` for optional CPU checks of the noise tensor, filter and zero-strength limit. The default unit tests need only NumPy.

## Run the models

Read [data sources and usage](DATA.md) first. Fresh inference needs local storage, network access for uncached resources and a suitable GPU. Direct dependencies match the tested environment. Select PyTorch wheels for your CUDA environment. The tested build was PyTorch 2.12.0 with CUDA 13.2.

```bash
python -m pip install -r requirements-inference.txt
python prepare.py pope
python infer.py pope --smoke
python infer.py pope
python evaluate.py --fresh pope
```

For a complete new Table 2 run from a clean working copy, use the following commands. Budget for multiple greedy and contrastive decodes per query.

```bash
python prepare.py all
python infer.py all
python evaluate.py --fresh all
```

The dataset names accepted by `prepare.py` are `colour`, `mixed`, `vqav2`, `okvqa`, `textvqa`, `mmbench`, `pope` and `vqarad`. See `python infer.py --help` for the 17 setting names. The default loads immutable model revisions from [resources.py](resources.py), using safetensors with remote code disabled. A single setting can use `--checkpoint` with a trusted local copy of the specified model. Verify its revision separately.

Input checks cover question records, prompt text, reference answers, image file hashes and grouping. Missing images, changed data, duplicate IDs and incomplete score rows stop evaluation. A fresh run writes to `runs/standard` through a temporary file and refuses to replace existing scores. Move an interrupted run’s partial file and any matching metadata aside before restarting. The archived scores remain separate. Library, hardware and preprocessing differences can affect fresh predictions.

## Test an external distractor vocabulary

The paper samples constructed wrong hints for VQAv2, OK-VQA and TextVQA from answers in the same benchmark split. The evaluation folds therefore share a candidate pool. The following additional control uses a frozen general vocabulary, independent of that answer pool. Only the current item's answer is used to exclude matching candidates. This changes distractor plausibility and requires fresh inference.

```bash
python infer.py vqav2 --independent
python evaluate.py --fresh vqav2 --independent --group image --scoring em
```

Repeat with `okvqa` or `textvqa`. Control runs use `runs/independent`. They are separate from the paper scores.

## Use one prefill for a new question

```bash
python online.py --image example.jpg --question "What color is the shirt?" --candidate blue --threshold -4
```

Supply an image and a threshold calibrated on separate labeled examples from your intended setting. The value above is illustrative. The model receives the image and neutral question. Candidate token IDs are used to index the first logit vector. On rejection the decoder appends one token per step using the same KV cache, for up to 16 generated tokens. The interface accepts neither gold answers nor polarity labels. Use a single unpadded query at a time.

The full offline benchmark also needs the neutral answer for every query, including accepted ones, to compare policies and fit thresholds. Its overall wall time includes the baselines. It is not a latency measurement of the online policy.

## Verification scope

The archive supports the full Table 2 evaluation and the numeric appendix analyses listed above. VCD was rerun on all 7,014 applicable main-table queries, 700 clean queries and 1,607 misleading runner-up queries. Correct-hint outcomes are shared with the main comparison. The confirmation flags for VCD were checked by decoding all 3,507 helpful queries again. Other policies use their archived outcomes. The independent-vocabulary experiment and full inference across all other methods were not repeated.

Fresh model commands cover Table 2. Appendix replay starts from numerical outcomes and margins. It does not generate runner-up candidates, call an external judge, recover the original decoded strings or run the separate API, probe, sampling and ablation studies. No submission or publishing command is included.
