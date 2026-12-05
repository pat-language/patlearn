"""patlearn's side of the benchmark (bench.py the other): one JSON line.

python3 gen.py
pat build --release && target/release/patlearn_bench > results/patlearn.json
"""

from patlearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from patlearn.linear_model import LogisticRegression, LassoCV
from patlearn.model_selection import stratified_kfold, cross_val_score
from patlearn.base import take_rows

def r6(x: float) -> float:
    """x rounded to 6 decimals.

    x: the value.
    returns: the rounded value.
    """
    return floor(x * 1000000.0 + 0.5) / 1000000.0

def ms(t: float) -> str:
    """Seconds to 3 decimals, as text.

    t: the seconds.
    returns: the text.
    """
    return str(floor(t * 1000.0 + 0.5) / 1000.0)

def main() throws IoError, ValueError:
    """Run the ops.

    throws IoError: the data is missing.
    throws ValueError: a fit failed.
    """
    var x: ndarray[float, 2] = load_npy("/tmp/statsbench/lx.npy")?
    var y: ndarray[float, 1] = load_npy("/tmp/statsbench/ly.npy")?
    var out = "{\"engine\": \"patlearn\""
    var best = 1e30
    var res = 0.0
    for rep in range(3):
        var t0 = perf_counter()
        var rf = RandomForestClassifier(n_estimators = 500, oob_score = true)
        rf.fit(x, y)
        res = r6(rf.oob_score_value)
        var dt = perf_counter() - t0
        if dt < best:
            best = dt
    out += ", \"rf_500\": {\"s\": " + ms(best) + ", \"result\": " + str(res) + "}"
    var cols: list[int] = []
    var x500 = x[:, 0:500].clone()
    var t0 = perf_counter()
    var gb = GradientBoostingClassifier()
    gb.fit(x500, y)
    out += ", \"gb_100\": {\"s\": " + ms(perf_counter() - t0) + "}"
    t0 = perf_counter()
    var lg = LogisticRegression(penalty = "l1", C = 0.1)
    lg.fit(x, y)
    var nz = 0
    for v in lg.coef[0]:
        if v != 0.0:
            nz += 1
    out += ", \"lasso_logistic\": {\"s\": " + ms(perf_counter() - t0) + ", \"result\": " + str(nz) + "}"
    t0 = perf_counter()
    var lc = LassoCV()
    lc.fit(x, y)
    out += ", \"lassocv\": {\"s\": " + ms(perf_counter() - t0) + ", \"result\": " + str(lc.alpha) + "}"
    t0 = perf_counter()
    var sc = cross_val_score(
        RandomForestClassifier(n_estimators = 100),
        x,
        y,
        stratified_kfold(y, 5),
    )
    var m = 0.0
    for s in sc:
        m += s
    out += ", \"cv_rf\": {\"s\": " + ms(perf_counter() - t0) + ", \"result\": " + str(r6(m / 5.0)) + "}"
    print(out + "}")
