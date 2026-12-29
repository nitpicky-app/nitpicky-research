"""Two arms (e.g. final vs recall) compared over the same seeds, paired by seed."""


def compare(a, b):
    """a, b: [{"seed": n, metric: value, ...}]. Per shared metric: the mean of b - a over the shared seeds, and how many seeds b beats a."""
    by_a, by_b = ({r["seed"]: r for r in rows} for rows in (a, b))
    seeds = sorted(by_a.keys() & by_b.keys())
    metrics = sorted(k for k in by_a[seeds[0]].keys() & by_b[seeds[0]].keys() if k != "seed")
    out = {"seeds": seeds}
    for m in metrics:
        diffs = [by_b[s][m] - by_a[s][m] for s in seeds]
        out[m] = {"mean_diff": sum(diffs) / len(diffs), "b_better": sum(d > 0 for d in diffs)}
    return out


def _fit(ns, ys):
    """F = a - b * N^-c by least squares: a grid over c, a and b solved exactly for each c."""
    import numpy as np
    ns, ys = np.asarray(ns, float), np.asarray(ys, float)
    best = None
    for c in np.linspace(0.01, 2.0, 400):
        x = ns ** -c
        A = np.stack([np.ones_like(x), -x], axis=1)
        (a, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
        sse = float(((A @ [a, b]) - ys) @ ((A @ [a, b]) - ys))
        if best is None or sse < best[0]:
            best = (sse, a, b, c)
    _, a, b, c = best
    return lambda n: float(a - b * n ** -c), (float(a), float(b), float(c))


def fit_curve(ns, ys):
    """The data curve: {"a", "b", "c", "predict": N -> F0.5, "spread": N -> max - min of the leave-one-out fits' predictions}."""
    predict, (a, b, c) = _fit(ns, ys)
    loo = [_fit(ns[:i] + ns[i + 1:], ys[:i] + ys[i + 1:])[0] for i in range(len(ns))]
    return {"a": a, "b": b, "c": c, "predict": predict, "spread": lambda n: max(p(n) for p in loo) - min(p(n) for p in loo)}
