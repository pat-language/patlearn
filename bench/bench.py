"""scikit-learn's side of the benchmark: one JSON line."""
import json, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
x = np.load("/tmp/statsbench/lx.npy"); y = np.load("/tmp/statsbench/ly.npy")
def best(f, runs=3):
    t = 1e30; r = None
    for _ in range(runs):
        t0 = time.perf_counter(); r = f(); t = min(t, time.perf_counter() - t0)
    return {"s": round(t, 3), "result": r}
ops = {}
ops["rf_500"] = best(lambda: round(RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(x, y).oob_score if False else RandomForestClassifier(500, oob_score=True, random_state=0, n_jobs=-1).fit(x, y).oob_score_, 6))
ops["gb_100"] = best(lambda: round(GradientBoostingClassifier(random_state=0).fit(x[:, :500], y).train_score_[-1], 6), 1)
ops["lasso_logistic"] = best(lambda: int((LogisticRegression(penalty="l1", C=0.1, solver="saga", tol=1e-8, max_iter=10000).fit(x, y).coef_ != 0).sum()), 1)
ops["lassocv"] = best(lambda: round(LassoCV().fit(x, y).alpha_, 8), 1)
ops["cv_rf"] = best(lambda: round(cross_val_score(RandomForestClassifier(100, random_state=0, n_jobs=-1), x, y, cv=StratifiedKFold(5)).mean(), 6), 1)
print(json.dumps({"engine": "scikit-learn"} | ops))
