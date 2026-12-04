# Extension figures

[`plot.py`](plot.py) reads the paired ELPD comparisons and draws plots for replacing parser-step Tenure, adding predictors alongside it, and holding out item pairs.

## Generate the plots

```sh
work=results/extensions
python -m extensions.figures.plot "$work/fits/comparison.csv" "$work/figures" --holdout "$work/item-holdout"
```

The first two plots use word-level comparisons and item-pair standard errors. When given `--holdout`, the script also plots the differences for each unseen pair. [Generate the comparison files](../analyses/README.md)
