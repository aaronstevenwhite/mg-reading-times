# QVR chart examples

## Query the study chart

```sh
python -m examples.run_chart_query "The bus driver who the kids followed wondered about the location of a hotel."
```

The runner loads the study’s [Minimalist Grammar](../parsing/mg_parser.qvr) and adds position facts with `extra_axioms`. [`query_chart.qvr`](query_chart.qvr) receives the chart and matches completed sentence entries that span the input. It returns the matched proof terms as QVR values.

The example returns one proof. Its subtree `branch(word(6), word(3))` joins *followed* and *who* in their base positions. Word indices start at zero.

## Score an inside weight

```sh
python -m examples.score_relative
```

[`relative_score.qvr`](relative_score.qvr) is a short weighted span grammar. Two derivations give the input a total weight of two. The command checks that the QVR program’s returned log weight and score both equal `log(2)`.
