"""Pass every row of the study chart to a QVR program and print its result."""

import argparse
from pathlib import Path

import torch
from quivers.dsl import load
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.program_runtime import run_program
from quivers.qiec.types import TypeApplication

from parsing.parse_stimuli import format_term, grammar, run_chart, tokenize


SOURCE = Path(__file__).with_name("query_chart.qvr")


def encode_chart(module, rows):
    families = {family.id: family for family in module.families}
    constructors = {
        constructor.name: constructor for constructor in module.constructors
    }

    def make(name, *fields):
        constructor = constructors[name]
        return RuntimeConstructor(
            constructor=constructor.id,
            static_arguments=(),
            fields=fields,
            result_type=TypeApplication(
                constructor=families[constructor.family].type_constructor
            ),
        )

    def encode(term):
        if isinstance(term, int):
            return make("Position", torch.tensor(term))
        if isinstance(term, tuple) and term[0] == "atom":
            return make("Atom", term[1])
        head, *arguments = term
        terms = make("Nil")
        for argument in reversed(arguments):
            terms = make("Cons", encode(argument), terms)
        return make("Apply", head, terms)

    chart = make("Empty")
    for item, weight in reversed(list(rows)):
        chart = make("Row", encode(item), weight.bool(), chart)
    return chart


def show_proofs(module, proofs):
    names = {constructor.id: constructor.name for constructor in module.constructors}

    def decode(term):
        name = names[term.constructor]
        if name == "Position":
            return int(term.fields[0])
        if name == "Atom":
            return term.fields[0]
        head, arguments = term.fields
        fields = []
        while names[arguments.constructor] == "Cons":
            first, arguments = arguments.fields
            fields.append(decode(first))
        return (head, *fields)

    while names[proofs.constructor] == "Found":
        proof, proofs = proofs.fields
        yield format_term(decode(proof))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("sentence")
    args = cli.parse_args()
    torch.set_num_threads(1)
    mg, _ = grammar()
    words = tokenize(args.sentence)
    chart = run_chart(mg, words).chart
    module = load(SOURCE).qiec
    assert module is not None
    result = run_program(
        module,
        "query_chart",
        data={"chart": encode_chart(module, chart.items()), "end": len(words)},
        sites={},
    )
    print("\n".join(show_proofs(module, result.value)) or "NoProof")


if __name__ == "__main__":
    main()
