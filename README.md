# Accept-or-Answer (AoA)

<p align="center">
  Hongze Zhang<sup>1,†</sup> &nbsp; Xiaoyu Tan<sup>2,†</sup> &nbsp; Xihe Qiu<sup>1,*</sup><br>
  <sup>1</sup> Shanghai University of Engineering Science &nbsp; <sup>2</sup> National University of Singapore<br>
  <sup>†</sup> Equal contribution &nbsp; <sup>*</sup> Corresponding author
</p>
<p align="center">
  <a href="https://openreview.net/forum?id=pwW2Wdfbsl"><strong>ICLR 2027 · OpenReview</strong></a>
</p>

![The user suggests gray. AoA scores the suggestion on the neutral question, rejects it and answers blue from the same cache.](assets/teaser.png)

**When should a vision-language model trust a user’s hint?** In one pass over the image and the neutral question, AoA compares the hint’s first-token logit with the top logit. It accepts the hint if the margin reaches a calibrated threshold. Otherwise, it decodes an answer from the same cache.

## Main results

With a threshold calibrated for each setting, AoA averaged **72.2%** accuracy versus **70.2%** for the best fixed policy chosen per setting after evaluation. A bootstrap that refits thresholds and comparators gives a [95% interval](aoa/data/README.md#evaluation) of 0.85–2.39 points for the gain. AoA led in 14 of 17 settings. All six nominally significant gains came from constructed hints, and four survived Holm correction. The gain on natural hints was inconclusive (*p* = 0.42). Without labels from the target setting, the average gain disappeared.

![Examples of helpful and misleading hints, the cost of rejecting them, and accuracy gains over the best fixed comparator across 17 settings. The intervals hold predictions fixed.](assets/results.png)

## Reproduce Table 2

Run from the repository root with Python 3.12.

```bash
python -m pip install -e .
python -m aoa.evaluate
```

The CPU evaluator refits thresholds from 11,219 stored query scores and writes `results/table2.csv` and `results/metrics.json`. See [data and inference](aoa/data/README.md#fresh-inference) to run the models.

## Contact

For code questions, [open an issue](https://github.com/MarginAtlas/accept-or-answer/issues/new/choose) or email [m320125406@sues.edu.cn](mailto:m320125406@sues.edu.cn).

## Citation

```bibtex
@inproceedings{zhang2027take,
  title     = {Take the Hint or Push Back? Deciding When a
               Vision-Language Model Should Accept the User's Answer},
  author    = {Zhang, Hongze and Tan, Xiaoyu and Qiu, Xihe},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=pwW2Wdfbsl}
}
```
