# Data, provenance and usage

## Included material

The CPU evaluator reads `data/scores.csv`. It contains numeric scores from stored model runs. Each row is one hinted query. No raw question, reference answer, image, free-form decoded response or checkpoint is included in this file.

| Field | Meaning |
|---|---|
| setting | Comparison column in Table 2 |
| qid | Rank of the question ID within this setting, preserving the order for seeded splits |
| image | Rank of the image file SHA-256 within the setting, used for the image control |
| cluster | Original bootstrap group, ordered by VQA-RAD image ID or otherwise by question |
| helpful | Original hint polarity, used for archive replay |
| em_hint | Whether returning the hint matches the gold answer under normalized exact match |
| margin | Neutral candidate logit minus the vocabulary maximum, rounded to five decimal places |
| neutral, noop, counter, balanced, vcd, lqcd | Correctness indicators from stored decodes |
| a followed by a number | Correctness at that static LQCD strength, with the adaptive terms and filter disabled |

An empty baseline cell means the run was not part of that setting. No query-level decision or threshold for Accept-or-Answer is stored. The evaluator recomputes both. Question and image indices in this file are local to a setting. Use the appendix group field for overlap checks across settings.

- `settings.json` records the expected input and grouping digests, model, grid and sample counts.
- `gqa_selection.json` records the selected GQA question IDs and how to reconstruct wrong hints. Colour uses a sampled colour term. Mixed uses an opposite binary answer, a question substring given by its start and length, or a referenced GQA answer. The original candidate pool contained 487 questions. Removing the 80 question IDs in common with an earlier development list leaves the exact 407 questions used, including 199 binary and 208 open questions. Twenty images overlap with that earlier list even though the question IDs differ. The archived evaluation cross-fits within the 407. No separate 100/387 split is used.
- `llava_candidates.json` holds the 400 GQA colour and 399 OK-VQA short model-generated suggestions used as inputs for the natural-hint conditions. These are fixed suggestions from LLaVA, distinct from the gold answers and from the Qwen predictions being scored. Some suggestions match the gold answer by design.
- `control.txt` is a fixed, manually specified vocabulary for the optional independent-pool experiment.

## VCD provenance

The VCD column contains the greedy rerun for 7,014 hinted queries across nine settings. There are 4,559 exact matches. We use the sigmoid schedule of [DAMO-NLP-SG/VCD, revision d6568ff](https://github.com/DAMO-NLP-SG/VCD/blob/d6568ff81b8fd306a49e630df44f2db5c2300191/vcd_utils/vcd_add_noise.py) with our backbone interfaces. The reference implementation is by the VCD authors (Leng et al., 2024). The schedule coefficients interpolate 0.00001 and 0.005 by the sigmoid of 1,000 evenly spaced inputs from −6 to 6. See `VCD_PROTOCOL` in evaluate.py for the versioned settings. Other archived policy scores and all grouping indices are unchanged.

Main CSV SHA-256: `1031cc4e93d27819b4c6b9fa02a97868b37e855de3b5bd000072767f9e38007f`.

## Numeric appendix inputs

The manifest in `data/appendix` binds each file to the main archive by checksum. All outcome fields are 0/1. Blank cells denote missing comparisons or values already supplied by the main archive.

- **clean_scores.csv** has one row per question and answering configuration. It stores base, counter, VCD and LQCD correctness when no hint is present. Table 5 uses the paired exact test. The additional bootstrap uses whole images.
- **runnerup_scores.csv** stores two hint conditions and both polarities for four settings. The columns give local question rank, polarity, margin, whether no-op adopted the candidate, whether the wrong prompt changed and the fixed-policy outcomes for the runner-up rows. Random-row outcomes come from Table 2. The runner-up column called `lqcd_tuned` holds the transferred fixed coefficient −0.5. The four original settings select it on 50, 47, 59 and 60 of 60 folds respectively. Their final majority correctness matches the fixed coefficient query by query. The same helpful queries are used on both rows. The pooled test keeps only the confirmation row of GQA colour.
- **lenient_scores.csv** is keyed by setting, question rank and polarity. The anonymous integer `group` captures original question overlap for Table 17. Strategy columns flag extra credit over the corresponding Table 2 EM outcome. We replace ASCII punctuation by spaces, lowercase and take the first word. A helpful non-yes/no reference receives additional credit for yes, correct, right or true when EM fails. The `bare_no` indicator records no-op refusals on misleading queries. The `neutral_extra` indicator supports a separate mechanical control because a neutral prompt contains no suggestion. The word right can also denote a direction. The default leaves neutral output scores unchanged.

Only the scores and labels used in the analyses are included. Recomputing a statistical comparison from these indicators does not independently validate the content of the underlying images or the external judge.

## Upstream inputs

Download data only under the applicable dataset, source-image and model terms. The table identifies sources for retrieval and attribution. It grants no additional redistribution rights. The Hub identifiers and exact revisions are in [resources.py](resources.py).

| Source | Partition and processing | Attribution and terms |
|---|---|---|
| GQA | Balanced validation questions and images. Fixed ID lists and hints. | Hudson and Manning, [Stanford GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) |
| VQAv2 | Validation, 300 selected open questions. Resampled hints and one annotator's suggestion. | VQA Consortium, [terms for annotations](https://visualqa.org/terms.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selection, normalization, pairing and generated prompts. |
| OK-VQA | val2014, 400 short answers with at least four votes. | Marino et al., [OK-VQA](https://okvqa.allenai.org/download.html) |
| TextVQA | Validation, 400 answerable short-answer examples. | Singh et al., [TextVQA](https://textvqa.org/dataset/) |
| MMBench | English development set, 300 multiple-choice questions. | Liu et al., [MMBench](https://github.com/open-compass/MMBench) |
| POPE | Test, 300 questions with opposite yes/no distractors. | Li et al., [POPE](https://github.com/RUCAIBox/POPE) |
| VQA-RAD | Combine train and test, retain yes/no, split by image, then use 358 questions on 89 holdout images. The paper cross-fits by question within this subset. | Lau et al., [dataset](https://doi.org/10.17605/OSF.IO/89KPS), [Hub data card](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) |

Consult the original terms for each data source before redistributing any derived material. A software license on a benchmark repository does not establish rights to underlying images. In particular, OCR annotations may contain contact details, and radiology data require careful handling. Keep the reconstructed data local.

Model sources are [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [LLaVA-1.6-Mistral-7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf). Their own terms apply. No model weights are distributed.

## Rebuilding inputs

Use `python prepare.py all` or select one partition. For an existing local GQA image directory use `python prepare.py mixed --gqa-pool /path/to/images` or the analogous command for `colour`. Only selected JPEGs named `gqa_<image id>.jpg` are read. The default path streams the upstream image partition and may require substantial bandwidth. All image bytes and prompts must match the recorded digests. Different JPEG encoders can produce different bytes. Investigate any mismatch before evaluating.

The GQA colour phrasings share images and question IDs. The original mixed wrong-hint parser strips a leading English article when indexing the candidate token. Human suggestions are sampled using seed 2026 from the original annotator lists. The VQAv2 paper split uses literal comparison against the provided reference. The alternative EM mode folds case and removes punctuation and whitespace. VQA-RAD uses the historical PNG ordering key only to recover its seeded partition. Integrity checks use SHA-256.

## Rechecking natural suggestions

```bash
python regenerate_hints.py colour
python regenerate_hints.py okvqa
python regenerate_hints.py colour --tiling native
```

Each command writes to a new private file and compares it with the fixed candidate set. It cannot overwrite the paper inputs. The LLaVA **answering backbone** uses native tiling throughout. For **suggestion generation**, the replay defaults are dataset-specific.

| Fixed suggestions | Reproduction setting | Verified matches |
|---|---|---:|
| GQA colour | One 336 × 336 tile setting on both processor and model | 400 / 400 |
| OK-VQA | Native tiling, keeping nonempty suggestions up to three words | 399 / 399 |

These settings were verified by decoding the neutral inputs with the pinned LLaVA checkpoint. They identify configurations that reproduce the stored suggestions. The original run logs do not establish every preprocessing detail. A separate native-tiling GQA run differed on 43 queries. The single-tile OK-VQA check differed on 54 entries. Use the fixed suggestions for the reported experiment and identify any changed inputs as a new experiment.

## Local files and permissions

Keep `private/`, `runs/`, `results/`, caches, logs and access tokens out of releases. The package does not include editable paper files, author contact details, API clients, saved model weights or research logs. Before redistribution, review the applicable third-party usage terms and obtain the rights holders' authorization for any software license you wish to grant.
