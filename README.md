# mg-reading-times

A QVR reimplementation of Aniello De Santo’s 2025 study of word-by-word reading times in English subject and object relative clauses. The Minimalist Grammar parser returns a derivation for each stimulus. A traversal of that derivation gives each word’s Tenure, which enters the reading-time models alongside GPT-2 or LSTM surprisal. [Paper](https://aclanthology.org/2025.cmcl-1.5/) · [Data and original scripts](https://osf.io/8amqp/)

The released predictors and restricted-likelihood specification recover the paper’s model-comparison table and Tenure coefficients to the reported precision. The Bayesian analyses use parser-derived Tenure and compare predictions by leave-one-out cross-validation. The extensions vary what the parser counts while a prediction is pending.

## Quick start

Use Python 3.14. Run the commands in these READMEs from the repository root with the virtual environment active.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m parsing.parse_stimuli --sentence "The bus driver who the kids followed wondered about the location of a hotel."
```

The command prints the derivation, each word’s address in the tree, and its Tenure. It runs without downloading the study data. [Query the chart inside QVR](examples/README.md)

## Reproduce the analyses

```sh
python -m inputs.get_inputs data
mkdir -p results
python -m parsing.parse_stimuli data results/parsed.json
python -m parsing.audit_parser data results/parsed.json results/parser-audit.json
python -m parsing.check_features results/feature-checks.json
```

Use the [published-model replication](replication/README.md) to recover the restricted-likelihood results. The [Bayesian analysis](bayesian/README.md) fits GPT-2 and LSTM surprisal models with and without Tenure and scores held-out reading times. The [extensions](extensions/README.md) compare alternative memory measures and include a separate evaluation on unseen sentence pairs. The commands use Quivers 0.75.0 and write their outputs under `results/`.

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
