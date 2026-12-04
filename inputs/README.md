# Study inputs

`get_inputs.py` downloads the reading times, GPT-2 and LSTM surprisal tables, Tenure table, and released derivations. It also retrieves the mgproc revision used for the traversal check. [Study release](https://osf.io/8amqp/) · [mgproc revision](https://github.com/CompLab-StonyBrook/mgproc/tree/8e22f3705e5cb2767b64996172377343c34d32af)

## Download

```sh
python -m inputs.get_inputs data
```

The downloader reuses files already present in `data/`. The [parser](../parsing/README.md) uses the stimulus strings from the GPT-2 table. The [published-model replication](../replication/README.md) and [Bayesian analysis](../bayesian/README.md) also read the response and predictor tables.
