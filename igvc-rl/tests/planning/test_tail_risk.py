import pytest
from igvc_rl.planning.tail_risk import empirical_cvar


def test_fractional_tail():
    assert empirical_cvar([0, 2, 4, 10], .625) == pytest.approx(8)
    assert empirical_cvar([0, 2, 4, 10], 0) == pytest.approx(4)
    assert empirical_cvar([0, 2, 4, 10], .99) == pytest.approx(10)


def test_monotonicity():
    x = [-2, 0, 1, 9]
    values = [empirical_cvar(x, a) for a in [0, .2, .5, .8, .99]]
    assert values == sorted(values)


def test_invalid():
    for x, a in [([], .9), ([float("nan")], .9), ([1], 1)]:
        with pytest.raises(ValueError):
            empirical_cvar(x, a)
