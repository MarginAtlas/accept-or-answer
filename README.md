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
  <a href="#reproduce-table-2">Reproduce Table 2</a> &nbsp; · &nbsp;
  <a href="aoa/data/README.md">Data and inference</a> &nbsp; · &nbsp;
  <a href="#contact">Contact</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center"><img src="assets/teaser.png" width="100%" alt="The user suggests gray. The model scores gray on the neutral question, rejects it and answers blue using the same cache."></p>

**Accept-or-Answer (AoA)** decides when a vision-language model should accept a user's suggestion.
Given the image and the question alone, it compares the first-token logit of the suggested answer with the top logit.
If the margin reaches a calibrated threshold, AoA returns the suggestion. Otherwise it continues decoding from the same cache.

## Reproduce Table 2

With Python 3.12, run the following from the repository root.

```bash
python -m pip install -e .
python -m aoa.evaluate
```

The evaluator uses NumPy on CPU. It refits thresholds on **11,219 queries across 17 settings** using the included scores.
After installation, this takes no network access, model downloads or GPU.

| Output | Contents |
|---|---|
| `results/table2.csv` | All 11 accuracy rows in paper order, in percent |
| `results/metrics.json` | Per-setting scores, paired tests, bootstrap intervals and corrected counts |

AoA averages **72.2%** against **70.2%** for the best fixed comparator chosen per setting after evaluation.
It leads in 14 settings. Six gains are significant by the exact McNemar test, four after Holm correction.
All six occur with constructed hints. The difference on natural hints is inconclusive (59.6% vs. 59.2%, *p* = 0.42).

<p align="center"><img src="assets/results.png" width="100%" alt="Examples of helpful and misleading hints, the cost of rejecting them, and accuracy differences across 17 settings with clustered bootstrap intervals."></p>

## Repository

| Path | Purpose |
|---|---|
| [`aoa/policy.py`](aoa/policy.py) | Score a candidate and reuse the neutral prompt cache. |
| [`aoa/evaluate.py`](aoa/evaluate.py) | Calibrate thresholds, select baselines and compute Table 2. |
| [`aoa/data/`](aoa/data/) | Inspect the scores, fixed inputs and [instructions for fresh inference](aoa/data/README.md#fresh-inference). |
| [`aoa/prepare.py`](aoa/prepare.py) · [`aoa/resources.py`](aoa/resources.py) | Restore the benchmark inputs from pinned revisions. |
| [`aoa/infer.py`](aoa/infer.py) · [`aoa/contrast.py`](aoa/contrast.py) | Run the models and the contrastive baselines. |

The main branch covers Table 2 of the revised preprint. For Tables 5, 16, 17, 20 and 27, use the [original reproducibility package at commit 49604ef](https://github.com/MarginAtlas/accept-or-answer/tree/49604ef1ffac66c7a493b2eadb0d61617184a5d3).

## Contact

[Open an issue](https://github.com/MarginAtlas/accept-or-answer/issues/new/choose) for bugs, reproduction reports or questions.
For private code inquiries, email [m320125406@sues.edu.cn](mailto:m320125406@sues.edu.cn).
Xihe Qiu is the corresponding author.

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

The authors have not specified a software license. See [data sources and terms](aoa/data/README.md#sources) for third-party material.
