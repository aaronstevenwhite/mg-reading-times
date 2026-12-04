# Published-model replication

De Santo fits crossed-effects reading-time models by restricted maximum likelihood. The QVR programs here factor the reader effects in a batch, then factor the Schur complement for the item effects. [`marginal_loss.qvr`](marginal_loss.qvr) combines those factors with the residual sum of squares to evaluate the restricted likelihood.

## Fit the published models

Download the [study inputs](../inputs/README.md) and generate `results/parsed.json` with the [parser](../parsing/README.md).

```sh
python -m replication.prepare_data data results/parsed.json results/replication/designs --released-tenure
python -m replication.fit_marginal results/replication/designs/gpt2-design.npz gpt2 baseline results/replication/gpt2-baseline.json
for family in gpt2 lstm; do
    for model in surprisal tenure; do
        python -m replication.fit_marginal "results/replication/designs/$family-design.npz" "$family" "$model" "results/replication/$family-$model.json"
    done
done
```

The JSON files contain the restricted likelihood, model-comparison statistics, fixed effects, and variance components. With `--released-tenure` the estimates recover the paper’s table and Tenure coefficients to the reported precision. Omitting that flag uses Tenure computed from the QVR proofs.
