import numpy as np

from synthesis.guided import POLICIES, solve
from synthesis.model import native


def test_required_only():
    A = np.zeros((512, 17), dtype=np.int64)
    A[:, 0] = 1
    A[0, :3] = [-1, 1, 1]
    A[1, 1] = -2
    A[2, 0] = -1
    for mode in POLICIES:
        result, events = solve(native(), A, np.ones(512, dtype=int), 0, mode, True)
        assert result["mask"] == 2
        if mode != "direct":
            assert (
                events[0]["w"] == 1
                and 1 in events[0]["added"]
                and 2 not in events[0]["added"]
            )
