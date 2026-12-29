"""Arms compared over seeds, paired by seed."""
from nitpicky_eval.clean_seeds import compare


def test_compare_pairs_by_seed():
    a = [{"seed": 0, "f0.5": 37.0, "recall": 30.0}, {"seed": 1, "f0.5": 38.0, "recall": 31.0}, {"seed": 2, "f0.5": 36.0, "recall": 29.0}]
    b = [{"seed": 2, "f0.5": 36.5, "recall": 33.0}, {"seed": 0, "f0.5": 37.6, "recall": 34.0}, {"seed": 1, "f0.5": 37.7, "recall": 35.0}]
    got = compare(a, b)
    assert got["seeds"] == [0, 1, 2]
    assert abs(got["f0.5"]["mean_diff"] - (0.6 - 0.3 + 0.5) / 3) < 1e-9
    assert got["f0.5"]["b_better"] == 2 and got["recall"]["b_better"] == 3
    assert abs(got["recall"]["mean_diff"] - 4.0) < 1e-9


def test_fit_curve_recovers_power_law():
    from nitpicky_eval.clean_seeds import fit_curve
    ns = [125e3, 250e3, 500e3, 1e6, 2e6, 4e6]
    f = lambda n: 45.0 - 300.0 * n ** -0.4
    fit = fit_curve(ns, [f(n) for n in ns])
    assert abs(fit["predict"](20e6) - f(20e6)) < 0.05
    assert fit["spread"](20e6) < 0.1  # leave-one-out predictions agree on clean data
