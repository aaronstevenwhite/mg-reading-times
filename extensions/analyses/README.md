# Extension comparisons

[`models.toml`](models.toml) names each model’s surprisal source, fixed effects, reader slopes, and reference model. The same [reading-time likelihood](../../bayesian/mixed_reading_time.qvr) fits every specification.

## Fit and compare

```sh
work=results/extensions
python -m extensions.analyses.run "$work/designs" "$work/fits" gpt2-tenure_referent_clock
python -m extensions.analyses.compare "$work/fits" results/bayesian "$work/designs/item-pairs.npz"
```

Use the [predictor designs](../predictors/README.md) and fit the [Bayesian reference models](../../bayesian/README.md) first. With no model names, `run` fits every specification in the TOML file. `compare` writes paired ELPD differences and item-pair standard errors to `comparison.csv`.

## Hold out an item pair

```sh
python -m extensions.analyses.leave_item_out results/extensions/designs results/extensions/item-holdout gpt2-word_clock
```

Each fold omits one pair and fits both the selected model and the corresponding parser-step Tenure model. The output contains paired scores and diagnostics across the 14 folds.
