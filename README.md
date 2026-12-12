# mg-reading-times

A QVR reimplementation of Aniello De Santo’s 2025 study of word-by-word reading times in English subject and object relative clauses. The Minimalist Grammar parser returns a derivation for each stimulus. A traversal of that derivation gives each word’s Tenure, which enters the reading-time models alongside GPT-2 or LSTM surprisal. [Paper](https://aclanthology.org/2025.cmcl-1.5/) · [Data and original scripts](https://osf.io/8amqp/)

The released predictors and restricted-likelihood specification recover the paper’s model-comparison table and Tenure coefficients to the reported precision. The Bayesian analyses use parser-derived Tenure and compare predictions by leave-one-out cross-validation. The extensions vary what the parser counts while a prediction is pending.

## Install the parser

Use Python 3.14 and run these commands from the repository root.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-parser.txt
qvr fetch
```

The Python requirements install Quivers 0.88.0 with the `layers` extra.
`qvr fetch` reads the committed [lockfile](qvr.lock) and caches the
`mg` and `grammar` releases from the Quivers package index. Parsing works
offline after this step. See the
[Quivers package guide](https://quivers.dev/reference/qvr/packages/) for how
to update pinned dependencies.

## Parse a sentence

```sh
python -m parsing.parse_stimuli --sentence "The bus driver who the kids followed wondered about the location of a hotel."
```

The command prints the derivation, each word’s address in the tree, and its
Tenure. It runs without downloading the study data.
[Query the chart inside QVR](examples/README.md)

## Reproduce the analyses

```sh
python -m inputs.get_inputs data
mkdir -p results
python -m parsing.parse_stimuli data results/parsed.json
python -m parsing.audit_parser data results/parsed.json results/parser-audit.json
python -m parsing.check_features results/feature-checks.json
```

Use the generated `results/parsed.json` in the
[published-model replication](replication/README.md) and
[Bayesian analysis](bayesian/README.md). The original fitting scripts use
Quivers 0.75.0. Install their [requirements](requirements.txt) in a separate
environment so the parser environment can continue to use Quivers 0.88.0.

```sh
python3.14 -m venv .venv-fit
. .venv-fit/bin/activate
python -m pip install -r requirements.txt
```

The [extensions](extensions/README.md) compare alternative memory measures
and include an evaluation on unseen sentence pairs.

## Repository layout

| Directory | Contents |
| --- | --- |
| [inputs](inputs/README.md) | Download the release data and reference parser. |
| [parsing](parsing/README.md) | Build and query the MG chart. Traverse proofs and check word Tenure. |
| [replication](replication/README.md) | Prepare the released predictors and fit the original crossed-effects models. |
| [bayesian](bayesian/README.md) | Fit and compare Bayesian reading-time models. |
| [extensions](extensions/README.md) | Build and evaluate alternative parser-memory predictors. |
| [examples](examples/README.md) | Run a QVR chart query and score an inside weight. |

This code was architected and implemented with substantial assistance from Claude and ChatGPT.
