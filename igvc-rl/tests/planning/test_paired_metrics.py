import pytest
from igvc_rl.planning.paired_metrics import paired_bootstrap


def test_constant_difference():
    result = paired_bootstrap([2, 3, 4], [1, 2, 3], draws=100)
    assert result["mean_difference"] == 1
    assert result["ci95"] == [1, 1]


def test_reproducible():
    assert paired_bootstrap([1, 0, 1], [0, 1, 0], draws=100) == paired_bootstrap([1, 0, 1], [0, 1, 0], draws=100)


def test_invalid():
    with pytest.raises(ValueError):
        paired_bootstrap([1], [0])
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [0, float("nan")])
