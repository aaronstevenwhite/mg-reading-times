"""Read a deduction's inside log weight inside a QVR program."""

import math
from pathlib import Path

from quivers.dsl import load

SOURCE = Path(__file__).with_name("relative_score.qvr")


def main():
    result = load(SOURCE).run(
        "score_relative",
        data={"sentence": ["driver", "who", "followed"]},
    )
    score = float(result.value)
    assert math.isclose(score, math.log(2))
    assert math.isclose(score, float(result.log_joint))
    print(f"Inside log weight and program score: {score:.6f}")


if __name__ == "__main__":
    main()
