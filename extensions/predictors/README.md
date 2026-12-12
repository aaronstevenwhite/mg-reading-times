# Memory predictors

[`memory.qvr`](memory.qvr) counts pending predictions and sums event weights between a prediction and its scan. Assigning one to each word gives the word count. Assigning one to nominal heads and finite lexical verbs approximates a count of new discourse referents.

## Build the designs

Use the [parser environment](../../README.md#install-the-parser).

```sh
python -m extensions.predictors.prepare data results/extensions/designs
```

The command parses the released stimuli and writes a predictor JSON, designs for both surprisal families, and the item-pair index. With `--referents PATH`, it uses the weights in a predictor JSON after checking the item, condition, and token alignment. [Prepare the released inputs](../../inputs/README.md)
