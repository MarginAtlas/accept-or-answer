# Table 2 inputs

[Quick start](../../README.md#reproduce-table-2) · [Fresh inference](#fresh-inference) · [Sources](#sources)

## Bundled files

| File | Contents |
|---|---|
| [`scores.csv`](scores.csv) | One row per hinted query. The evaluator computes AoA decisions from margins and labels. |
| [`settings.json`](settings.json) | Sample counts, model, baseline grid and input checksums for each setting. |
| [`gqa_selection.json`](gqa_selection.json) | Fixed question IDs and distractor choices for GQA colour and mixed questions. |
| [`llava_candidates.json`](llava_candidates.json) | Fixed natural suggestions from LLaVA for GQA colour (400) and OK-VQA (399). |
| [`png_checksums.json`](png_checksums.json) | Pixel and file checksums for the PNG inputs. PNG bytes depend on the zlib build, so the input check matches pixels. |

In `scores.csv`, `qid` and `image` index questions and images within a setting. The `cluster` column identifies the bootstrap unit.
The `helpful` column records the original hint label. The `em_hint` column records normalized exact match, which differs for one VQAv2 human hint.
The `margin` column gives the candidate logit minus the highest logit, rounded to five decimal places.
The remaining columns hold correctness indicators for the neutral answer and baselines. Columns starting with `a` give static LQCD strengths. Blank cells indicate unavailable comparisons.

**GQA mixed-type.** Before conducting the experiments reported in Table 2, we excluded 80 of 487 candidate questions whose IDs overlapped with an earlier development set. The remaining 407 questions comprise 199 binary and 208 open-ended questions, each associated with a distinct image. Both hint polarities of each question are kept in the same fold in every split. Appendix E reports sensitivity analyses for image overlap with earlier experiments.

## Evaluation

Each of 30 shuffled two-fold splits (seed 7) keeps both hints for a question together. On each fit fold, AoA chooses the lowest threshold that maximizes accuracy. It votes on the action for each held-out query. A 15–15 tie accepts the hint. The tuned LQCD row votes on correctness, with ties scored as incorrect. LLaVA uses a fixed strength of −0.5.

Table 2 weights the 17 settings equally. The paired tests compare AoA with each setting's highest-scoring fixed policy, chosen after evaluation. Per-setting *p* values are nominal. The JSON file adds Holm and Benjamini–Hochberg counts. The bootstrap uses 4,000 resamples (seed 3) of questions, or images for VQA-RAD, with predictions held fixed. JSON accuracies are fractions. Bootstrap differences are in percentage points.

The 0.85–2.39 interval in the main README comes from Appendix E of the paper. It resamples photographs shared across settings, and this repository does not include those links.

The revised preprint uses the [VCD sigmoid schedule](https://github.com/DAMO-NLP-SG/VCD/blob/d6568ff81b8fd306a49e630df44f2db5c2300191/vcd_utils/vcd_add_noise.py) from Leng et al. (2024) with greedy decoding. This corrects the earlier linear schedule in the reviewed manuscript. It changes VCD scores and leaves the AoA and best fixed rows unchanged.

## Fresh inference

For the CPU replay, the [two quick-start commands](../../README.md#reproduce-table-2) suffice. Fresh inference also needs access to the [upstream inputs](#sources), local storage and a suitable GPU. Use Python 3.12 and a compatible PyTorch build. Run all steps from the same directory, starting at the repository root.

```bash
python -m pip install -e ".[inference]"
python -m aoa.prepare all
python -m aoa.infer all
python -m aoa.evaluate --fresh all
```

To run just POPE, substitute `pope` for `all` in the three module commands. For other settings, prepare the dataset named in `settings.json` before passing the setting name to inference and evaluation. A local GQA image directory can be supplied with `python -m aoa.prepare colour --gqa-pool /path/to/images` or the equivalent for `mixed`.

Keep reconstructed inputs in `private/` and new scores in `runs/`. Input checks cover IDs, images, prompts and labels. Inference refuses to overwrite prior runs. New results go to `results/fresh/<setting>/` or `results/fresh/all/`.

An earlier collection run saved 82 of the 407 GQA mixed images with another JPEG codec. `aoa.prepare` rebuilds them with `jpeglib` and the rest with Pillow. On GQA mixed, AoA scores the hint without a leading article and returns the hint unchanged. The rule reads only the hint.

We verified the bundled CPU evaluation and rebuilt the inputs of all 17 settings from an empty cache on Windows and Ubuntu (x86-64). Model inference across all 17 settings remains unverified.

## Sources

[Dataset and model revisions](../resources.py) are pinned. Follow each provider's terms for access and redistribution. This repository excludes benchmark images, model weights and full response logs.

For VQAv2, OK-VQA, TextVQA, MMBench and POPE we take the first eligible questions in the pinned streams. TextVQA skips empty references, “unanswerable” and “answering does not require reading text in the image”. The Qwen3-VL processor uses an image area cap of 768,000 pixels (`longest_edge`).

| Source | Partition and processing | Attribution and terms |
|---|---|---|
| GQA | Balanced validation questions and images. Fixed ID lists and hints. | Hudson and Manning, [Stanford GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) |
| VQAv2 | Validation, 300 selected open questions. Resampled hints and one annotator's suggestion. | VQA Consortium, [terms for annotations](https://visualqa.org/terms.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selection, normalization, pairing and generated prompts. |
| OK-VQA | val2014, 400 short-answer questions. The reference is the most frequent answer, or the first listed in a tie. It fills at least four of the ten slots, which list five annotators twice each. | Marino et al., [OK-VQA](https://okvqa.allenai.org/download.html) |
| TextVQA | Validation, 400 answerable short-answer examples. The reference is the most frequent answer, or the first listed in a tie. | Singh et al., [TextVQA](https://textvqa.org/dataset/) |
| MMBench | English development set, 300 questions with two to four options. Every prompt asks for A, B, C or D. | Liu et al., [MMBench](https://github.com/open-compass/MMBench) |
| POPE | Test, 300 adversarial questions with opposite yes/no distractors. | Li et al., [POPE](https://github.com/RUCAIBox/POPE) |
| VQA-RAD | Yes/no questions from train and test, then split by image. The holdout has 358 questions (284 train, 74 test) on 89 images. It is not the official test set. | Lau et al., [dataset](https://doi.org/10.17605/OSF.IO/89KPS), [Hub data card](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) |

Model sources are [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [LLaVA-1.6-Mistral-7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf). Their own terms apply. No model weights are distributed.
