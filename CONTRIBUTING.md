# Contributing

## Reproduce a result

Start with the [CPU instructions](README.md#getting-started). When reporting a difference, include the table and setting, the command, your Python and NumPy versions, and the observed and expected numbers. Indicate whether you used archived scores or ran fresh inference. For fresh runs, include the model revision and hardware details.

## Check a change

Run the offline test suite from the repository root.

```bash
python -m unittest -v
```

For changes to evaluation, include a small test that demonstrates the behaviour and say which table or analysis it affects. Keep alternative configurations separate from the archived paper scores. The [reproduction guide](REPRODUCIBILITY.md) explains split, scoring and baseline choices.

## Keep restricted material local

Use synthetic examples for reports where possible. Leave benchmark images, raw prompts, individual response logs, credentials, checkpoints and generated run directories out of contributions. Read [DATA.md](DATA.md) for the sources and usage terms.
