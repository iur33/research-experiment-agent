import numpy as np
import pytest

from eval.openlab.numeric import execute
from eval.openlab.study import BASE, Action, action, choose


def test_spectrum():
    p = np.zeros(501)
    p[113] = 0.42
    arrays = {"P": p, "F": np.arange(501) / 8}
    assert execute("i=80+argmax(P[80:]); out=[F[i],P[i]]", arrays) == [14.125, 0.42]
    assert execute("out=[sum(P[F>10])]", arrays) == [0.42]


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "P=0; out=[P]",
        "out=P.shape",
        "out=[open(1)]",
        "out=[1/0]",
        "out=P",
        "out=[2**5]",
        "out=[x for x in P]",
        "out=[P[999]]",
        "out=[late]",
        "out=[P[0]]" * 200,
    ],
)
def test_reject(code):
    with pytest.raises(
        (KeyError, IndexError, TypeError, ValueError, SyntaxError, ArithmeticError)
    ):
        execute(code, {"P": np.arange(501)})


@pytest.mark.parametrize("hz,groups", [(2, []), (11, [4, 4]), (0, [8])])
def test_action_validation(hz, groups):
    with pytest.raises(ValueError):
        action(Action(flip=True, hz=hz, groups=groups, plan="test"))


def test_complete_replacement():
    act = action(Action(flip=True, hz=0, groups=[6, 1], plan="test"))
    assert act == (True, 0, (1, 6))

    class Front:
        def obs(self, a):
            return {"mae": 4 if a == BASE else 3.9}

    assert choose(Front(), [act]) == BASE


def test_no_hidden_windows():
    from eval.openlab.data import Lab

    lab = object.__new__(Lab)
    lab.ref = np.zeros((7, 59))
    first = np.zeros((7, 119))
    first[:, 60:] = 77.0
    lab.cache = {(False, 0): first}
    assert lab.obs(BASE)["mae"] == 0
    assert lab.score(BASE) == 77


def test_calibration_generalizes_without_late_labels():
    from eval.openlab.data import Lab

    lab = object.__new__(Lab)
    lab.ref = np.zeros((7, 59))
    a = np.zeros((7, 119))
    a[1, :59] = 14
    lab.cache = {(False, 0): a}
    assert lab.obs((False, 0, (2,)))["mae"] == 0
    assert lab.score((False, 0, (2,))) == 2
