# Contributing

For a bug, reproduction report or question, [choose an issue form](https://github.com/MarginAtlas/accept-or-answer/issues/new/choose). Include the commit, command and environment. For numerical differences, give the Table 2 row, setting and expected and observed values.

Before submitting a change, follow the [CPU quick start](README.md#reproduce-table-2), run `python -m unittest discover tests` and describe any changes to the results. For fresh inference, include the model revision and hardware.

Use synthetic examples in public reports. Keep private paths, credentials, benchmark images, prompts, model weights and run outputs out of commits. See the [data sources and terms](aoa/data/README.md#sources).
