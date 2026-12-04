"""Exercise the feature checks through the same parser used for the experiment."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from quivers.stochastic import Wildcard

from parsing.parse_stimuli import (
    HERE,
    atoms,
    candidates,
    grammar,
    positioned_axioms,
    tokenize,
)

SUBJECT = "The bus driver who followed the kids wondered about the location of a hotel."
OBJECT = "The bus driver who the kids followed wondered about the location of a hotel."


def check_features(output):
    torch.set_num_threads(1)
    source = (HERE / "mg_parser.qvr").read_text()
    parser, _ = grammar()
    words = tokenize(OBJECT)
    assert len(candidates(parser, words)) == 1
    assert len(candidates(parser, tokenize(SUBJECT))) == 1

    # Before embedded T checks case, both dependencies are in the chart.
    at_vp = (
        "expr",
        6,
        7,
        ("Cat", atoms("VRel"), atoms("End")),
        (
            "Store",
            (
                "Chain",
                ("coordinate", 4),
                ("coordinate", 6),
                ("Neg", atoms("Case"), atoms("End")),
            ),
            (
                "Chain",
                ("coordinate", 3),
                ("coordinate", 4),
                ("Neg", atoms("Wh"), atoms("End")),
            ),
        ),
        Wildcard(name="proof"),
    )
    assert parser(words, extra_axioms=positioned_axioms(words)).enumerate(at_vp)

    substitutions = (
        (
            "object_category_must_match_selector",
            '"followed" : Sel(Right, DP, Cat(PredRel, End))',
            '"followed" : Sel(Right, PPn, Cat(PredRel, End))',
            (SUBJECT, OBJECT),
            (),
        ),
        (
            "t_requires_case_licensee",
            "head_features(rel_t,Sel(Right,VRel,Pos(Case,Cat(TRel,End))))",
            "head_features(rel_t,Sel(Right,VRel,Pos(Wh,Cat(TRel,End))))",
            (SUBJECT, OBJECT),
            (),
        ),
        (
            "wh_subject_must_check_licensees_in_order",
            '"who" : Cat(Subj, Neg(Case, Neg(Wh, End)))',
            '"who" : Cat(Subj, Neg(Wh, Neg(Case, End)))',
            (SUBJECT,),
            (OBJECT,),
        ),
        (
            "no_two_active_movers_with_same_first_licensee",
            '"who" : Cat(DP, Neg(Wh, End))',
            '"who" : Cat(DP, Neg(Case, End))',
            (OBJECT,),
            (SUBJECT,),
        ),
    )
    report = {"quivers": version("quivers"), "two_distinct_movers_observed": True}
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "mg_parser.qvr"
        for label, original, changed, ungrammatical, grammatical in substitutions:
            assert source.count(original) == 1
            path.write_text(source.replace(original, changed))
            mutated, _ = grammar(path)
            for sentence in ungrammatical:
                assert not candidates(mutated, tokenize(sentence)), (label, sentence)
            for sentence in grammatical:
                assert len(candidates(mutated, tokenize(sentence))) == 1, (
                    label,
                    sentence,
                )
            report[label] = True
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_json", type=Path)
    check_features(parser.parse_args().output_json)
