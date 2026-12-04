# Minimalist Grammar parser

[`mg_parser.qvr`](mg_parser.qvr) defines a deduction signature for Merge and Move and extends it with the study lexicon. Quivers runs the deduction over the sentence and the position facts supplied by [`parse_stimuli.py`](parse_stimuli.py). The full-span query returns the derivation as a proof term.

[`tenure.qvr`](tenure.qvr) orders the nodes by their leftmost leaf in surface order, then by depth. Tenure at a word is the interval between visits to the word’s parent and the word itself. The same traversal gives the number of steps between successive pronounced words.

## Parse

```sh
python -m parsing.parse_stimuli --sentence "The bus driver who the kids followed wondered about the location of a hotel."
python -m parsing.parse_stimuli --chart --sentence "The bus driver who the kids followed wondered about the location of a hotel."
```

The first command prints the proof and word-by-word Tenure as JSON. The second prints the chart’s full-sentence answers and their Boolean weights. To get the proof as a value inside a QVR program, see [the chart-query example](../examples/README.md).

## Check the parser

```sh
mkdir -p results
python -m parsing.parse_stimuli data results/parsed.json
python -m parsing.check_features results/feature-checks.json
python -m parsing.audit_parser data results/parsed.json results/parser-audit.json
python -m parsing.validate_tenure data data/mgproc-8e22f3705e5cb2767b64996172377343c34d32af results/gold-traversal
```

The feature checks change lexical entries and verify that the relevant strings lose their derivations. The audit compares the string-derived proofs with the released derivations and records differences with the predictor table. The last command checks the QVR traversal against mgproc on the released derivations. Get those files with the [input downloader](../inputs/README.md).
