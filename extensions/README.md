# Alternative memory predictors

Tenure counts parser steps while a prediction is pending. The extensions count the pending predictions at a word, the words read during its wait, or the estimated discourse referents introduced during that wait. The predictors use the same derivation and traversal as the parser-step measure.

Stabler considers how many predictions occupy the queue. Gibson measures locality in intervening discourse referents, and Shain et al. compare word and referent counts for a left-corner parser. Here the intervals come from the MG traversal. [Stabler](https://aclanthology.org/W11-0605/) · [Gibson](https://tedlab.mit.edu/tedlab_website/researchpapers/Gibson_2000_DLT.pdf) · [Shain et al.](https://aclanthology.org/W16-4106/)

## Run

Download the [study inputs](../inputs/README.md) and run the [Bayesian reference models](../bayesian/README.md) first. Use the [parser environment](../README.md#install-the-parser) to generate the designs.

```sh
work=results/extensions
python -m extensions.predictors.prepare data "$work/designs"
```

Activate the [fitting environment](../README.md#reproduce-the-analyses) for the analyses and figures.

```sh
work=results/extensions
python -m extensions.analyses.run "$work/designs" "$work/fits"
python -m extensions.analyses.compare "$work/fits" results/bayesian "$work/designs/item-pairs.npz"
python -m extensions.analyses.leave_item_out "$work/designs" "$work/item-holdout" gpt2-word_clock
python -m extensions.figures.plot "$work/fits/comparison.csv" "$work/figures" --holdout "$work/item-holdout"
```

The word-level comparisons use the same held-out observations as the reference models and cluster standard errors by item pair. The item-level comparison excludes both versions of an item before fitting.

## Files

| Directory | Contents |
| --- | --- |
| [predictors](predictors/README.md) | Compute the memory measures and assemble the designs. |
| [analyses](analyses/README.md) | Specify model terms, fit the models, and compare predictions. |
| [figures](figures/README.md) | Plot the paired comparisons. |
