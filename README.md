# Take the Hint or Push Back?

<p align="center"><strong>Deciding When a Vision-Language Model Should Accept the User's Answer</strong></p>
<p align="center">
  Hongze Zhang<sup>1,†</sup> &nbsp; Xiaoyu Tan<sup>2,†</sup> &nbsp; Xihe Qiu<sup>1,*</sup>
</p>
<p align="center">
  <sup>1</sup> Shanghai University of Engineering Science &nbsp;&nbsp; <sup>2</sup> National University of Singapore<br>
  <sup>†</sup> Equal contribution &nbsp;&nbsp; <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=pwW2Wdfbsl"><strong>ICLR 2027 · OpenReview</strong></a> &nbsp; · &nbsp;
  <a href="#getting-started">Quick start</a> &nbsp; · &nbsp;
  <a href="REPRODUCIBILITY.md">Reproduction guide</a> &nbsp; · &nbsp;
  <a href="#contact">Contact</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center"><img src="assets/teaser.png" width="100%" alt="The user suggests gray. The model scores gray on the neutral question, finds its margin below the threshold and answers blue using its cached image and question."></p>

A user suggests that a truck is gray. Should a vision-language model agree? A blanket refusal can throw away a correction just as easily as it can prevent a mistake.

**Accept-or-Answer (AoA)** scores the suggestion using only the image and the neutral question. If the first-token logit of the suggested answer is close enough to the model's top logit, AoA accepts the suggestion. Otherwise it continues decoding from the same cache. The threshold is fitted on labelled questions.

## Results

<p align="center"><img src="assets/results.png" width="100%" alt="Two identical suggestions can have opposite effects. A comparison of interventions and per-setting accuracy differences shows where accepting a hint helps."></p>

Across 17 settings with target calibration, AoA leads in 14. Six gains are significant by the exact McNemar test, four after Holm correction. All six nominal gains occur with constructed hints. The intervals in the figure use a separate clustered bootstrap.

| Evaluation | AoA | Best fixed per setting |
|---|---:|---:|
| All 17 settings | **72.2%** | 70.2% |
| Constructed hints, 13 settings | 76.0% | 73.6% |
| Natural hints, 4 settings | 59.6% | 59.2% |
| Model-screened alternatives, 4 separate comparisons | 64.1% | 62.4% |
| Transfer without target labels for fitting | 70.1% | 70.2% |

The fixed comparator is selected after evaluation from the main grid for each setting. The natural-hint difference is not significant (*p* = 0.42). The screened comparison is exploratory and depends on OK-VQA. The mean advantage disappears when fitting uses no labels from the target setting.

## Getting started

Recompute Table 2 and five appendix tables from the scores in this repository. Use Python 3.12 in a fresh environment and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python evaluate.py
python evaluate_appendix.py
python -m unittest -v
```

After installing NumPy, these commands run offline on CPU. They read **11,219 queries** for Table 2. The main table is written to `results/archive-standard-qid-paper-7/table.csv` and the appendix tables to `results/appendix/`. Each directory also contains `metrics.json`.

To run a model on a new image, see the [single-query example](REPRODUCIBILITY.md#use-one-prefill-for-a-new-question). For fresh benchmark inference, start with the [data requirements](DATA.md) and [model instructions](REPRODUCIBILITY.md#run-the-models).

## Repository

| Path | Purpose |
|---|---|
| [online.py](online.py) | Decide whether to accept a candidate on a new image and question. |
| [evaluate.py](evaluate.py) | Refit thresholds, select comparators and compute the paired tests for Table 2. |
| [evaluate_appendix.py](evaluate_appendix.py) | Recompute Tables 5, 16, 17, 20 and 27 from stored scores. |
| [prepare.py](prepare.py) · [resources.py](resources.py) | Reconstruct inputs from pinned dataset and checkpoint revisions. |
| [infer.py](infer.py) · [contrast.py](contrast.py) | Run benchmark inference and contrastive decoding. |
| [data/](data/) · [DATA.md](DATA.md) | Inspect score fields, fixed candidates, provenance and usage terms. |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Check calibration, alternative scoring, VCD and the scope of verification. |

This release follows the revised preprint, including the corrected VCD noise schedule. The [version notes](REPRODUCIBILITY.md#version-notes) explain the differences from the reviewed manuscript. CPU replay uses archived scores. A complete fresh download and inference run across all settings remains unverified.

## Contact

**Code contact** · [m320125406@sues.edu.cn](mailto:m320125406@sues.edu.cn)<br>
**Corresponding author** · Xihe Qiu

For public feedback, [check existing issues](https://github.com/MarginAtlas/accept-or-answer/issues) or choose a form below.

| Form | When to use it |
|---|---|
| [Bug report](https://github.com/MarginAtlas/accept-or-answer/issues/new?template=01-bug.yml) | A script crashes or behaves unexpectedly. |
| [Reproduction issue](https://github.com/MarginAtlas/accept-or-answer/issues/new?template=02-reproduction.yml) | Your results differ from the paper. Include the table, setting and evaluation mode. |
| [Question](https://github.com/MarginAtlas/accept-or-answer/issues/new?template=03-question.yml) | You have a question about the method, datasets or code. |

For code questions that need a private reply, use the email above. Keep credentials, personal information and restricted images out of reports.

## Citation

```bibtex
@inproceedings{zhang2027take,
  title     = {Take the Hint or Push Back? Deciding When a Vision-Language Model Should Accept the User's Answer},
  author    = {Zhang, Hongze and Tan, Xiaoyu and Qiu, Xihe},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=pwW2Wdfbsl}
}
```

## License and data use

The authors have not specified a software license for this release. See [data provenance and usage terms](DATA.md#upstream-inputs) for the conditions attached to third-party material. The repository excludes benchmark images, model weights and full response logs.
