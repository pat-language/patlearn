"""patlearn.inspection: permutation importance, as scikit-learn's
sklearn.inspection.permutation_importance."""

from base import Estimator, np_random_state, n_features
from model_selection import score

class Importances:
    """Permutation importances.

    importances_mean: each feature's mean score drop.
    importances_std: its standard deviation over the repeats.
    importances: each feature's drops, one per repeat.
    baseline: the score on the unpermuted samples.
    """
    importances_mean: list[float] = []
    importances_std: list[float] = []
    importances: list[list[float]] = []
    baseline: float = 0.0

def permutation_importance[M: Estimator](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    scoring: str = "accuracy",
    n_repeats: int = 5,
    random_state: int = 0,
) -> Importances throws ValueError:
    """How much the score drops when one feature's column is shuffled,
    repeated n_repeats times per feature. The shuffles are
    scikit-learn's: one seed drawn from RandomState(random_state), a
    RandomState of that seed per feature, the permutation shuffled anew
    (cumulatively) at each repeat.

    model: a fitted model.
    x: the samples.
    y: the targets.
    scoring: the scorer (see model_selection.score).
    n_repeats: the shuffles per feature.
    random_state: the seed.
    returns: the importances.
    throws ValueError: the scorer failed.
    """
    var r = Importances()
    r.baseline = score(scoring, y, model.predict(x))
    var master = np_random_state(random_state)
    var seed = master.randint(0, 2147483648)
    var n = len(x)
    for j in range(n_features(x)):
        var rs = np_random_state(seed)
        var xp = x.clone()
        var idx: list[int] = []
        for i in range(n):
            idx.append(i)
        var drops: list[float] = []
        for rep in range(n_repeats):
            rs.shuffle(idx)
            var col: list[float] = []
            for i in range(n):
                col.append(xp[idx[i], j])
            for i in range(n):
                xp[i, j] = col[i]
            drops.append(r.baseline - score(scoring, y, model.predict(xp)))
        var mean = 0.0
        for d in drops:
            mean += d
        mean = mean / float(n_repeats)
        var v = 0.0
        for d in drops:
            v += (d - mean) * (d - mean)
        r.importances.append(drops)
        r.importances_mean.append(mean)
        r.importances_std.append(sqrt(v / float(n_repeats)))
    return r
