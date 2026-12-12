# Bayesian reading-time models

The [QVR model](mixed_reading_time.qvr) has one coefficient per predictor, slopes by reader, and an intercept by item. The same program fits GPT-2 or LSTM surprisal, with or without Tenure. Surprisal enters at the current word and two lags, as does Tenure when included. The fits use 70,317 observations from 2,000 readers and 14 item pairs.

Each fold holds out one reading time. Other readings from that reader and item remain in training. The scorer first uses Pareto-smoothed importance sampling, then integrates out the Gaussian coefficients for flagged observations. It refits observations whose approximation is still unreliable. Paired differences in expected log predictive density use reader-clustered standard errors.

## Prepare the data

Activate the [parser environment](../README.md#install-the-parser). Start with the [released data](../inputs/README.md) and the [parser output](../parsing/README.md). The design matrix uses the Tenure values from the parser. The released trees agree with those values on the 28 fitted sentences. A few entries in the released predictor table differ from the trees.

```sh
mkdir -p results/bayesian
python -m bayesian.extension_predictors results/parsed.json results/bayesian/predictors.json
python -m bayesian.prepare_data data results/bayesian/predictors.json results/bayesian/designs
```

## Fit and score the models

Activate the [fitting environment](../README.md#reproduce-the-analyses) for these commands.

```sh
python -m bayesian.check_bayesian_loo
work=results/bayesian
python -m bayesian.fit "$work/designs/gpt2-design.npz" gpt2 controls "$work/gpt2-controls.json"
for family in gpt2 lstm; do
    python -m bayesian.fit "$work/designs/$family-design.npz" "$family" surprisal "$work/$family-surprisal.json"
done
python -m bayesian.fit "$work/designs/gpt2-design.npz" gpt2 tenure "$work/gpt2-tenure.json" --warmup 700 --draws 1500
python -m bayesian.fit "$work/designs/lstm-design.npz" lstm tenure "$work/lstm-tenure.json"
for variant in one_lag excess visits; do
    python -m bayesian.fit "$work/designs/gpt2-design.npz" gpt2 "$variant" "$work/gpt2-$variant.json"
done
python -m bayesian.fit "$work/designs/gpt2-design.npz" gpt2 tenure_visits "$work/gpt2-tenure_visits.json" --draws 1200
python -m bayesian.dispatch_reloo "$work/designs" "$work" \
    gpt2-controls gpt2-surprisal gpt2-tenure lstm-surprisal lstm-tenure \
    gpt2-one_lag gpt2-excess gpt2-visits gpt2-tenure_visits
python -m bayesian.summarize_loo "$work" "$work/figures"
```

The defaults are four chains, 500 warm-up iterations, and 750 draws per chain. The JSON files record the settings, posterior estimates, and sampler diagnostics. The NPZ files contain pointwise scores. The last command writes the comparison CSVs and plots.

The sensitivity fits use the previous word’s Tenure alone, count steps above two, or use node visits since the previous pronounced word. The two-step cutoff follows Graf and Marcinek’s whole-derivation measure. De Santo proposes comparing Tenure with Node Count. [Graf and Marcinek](https://aclanthology.org/W14-2004/) · [De Santo](https://aclanthology.org/2025.cmcl-1.5/)
