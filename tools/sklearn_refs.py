"""patlearn's reference values: datasets (tests/data/*.npy) and what
scikit-learn computes on them (tests/expected.txt, `label value` lines,
and the values alone in tests/expected.npy).

    python3 tools/sklearn_refs.py      (from the repository root)

scikit-learn 1.9.1 and NumPy 2.5 made the checked-in files.
tests/test_sklearn.pat recomputes every case in pat and compares.
"""
import os
import warnings

import numpy as np
from sklearn import metrics
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
os.makedirs("tests/data", exist_ok=True)
rs = np.random.RandomState(0)

# the datasets
xr = rs.normal(size=(120, 6))
yr = xr @ np.array([2.0, -1.0, 0.0, 0.5, 0.0, 3.0]) + 1.5 + 0.3 * rs.normal(size=120)
xc = rs.normal(size=(150, 5))
yc = (1.2 * xc[:, 0] - 0.8 * xc[:, 1] + 0.4 * xc[:, 2] * xc[:, 3] + 0.5 * rs.normal(size=150) > 0).astype(float)
x3 = rs.normal(size=(180, 4))
z3 = x3[:, 0] + 0.7 * x3[:, 1] - 0.5 * x3[:, 2] + 0.4 * rs.normal(size=180)
y3 = np.digitize(z3, [-0.5, 0.6]).astype(float)
xw = rs.normal(size=(40, 100))
yw = 3.0 * xw[:, 0] - 2.0 * xw[:, 5] + 1.0 * xw[:, 17] + 0.2 * rs.normal(size=40)
for name, a in [("xr", xr), ("yr", yr), ("xc", xc), ("yc", yc), ("x3", x3), ("y3", y3), ("xw", xw), ("yw", yw)]:
    np.save(f"tests/data/{name}.npy", a)

out = []


def show(label, v):
    out.append(f"{label} {float(v)!r}")


def shows(label, vs):
    for i, v in enumerate(np.ravel(vs)):
        show(f"{label}.{i}", v)


# preprocessing
shows("standard", StandardScaler().fit_transform(xr)[:3])
shows("minmax", MinMaxScaler().fit_transform(xr)[:3])
shows("robust", RobustScaler().fit_transform(xr)[:3])

# metrics
p = LogisticRegression(tol=1e-12, max_iter=10000).fit(xc, yc)
pred = p.predict(xc)
proba = p.predict_proba(xc)
show("accuracy", metrics.accuracy_score(yc, pred))
show("balanced_accuracy", metrics.balanced_accuracy_score(yc, pred))
show("precision", metrics.precision_score(yc, pred))
show("recall", metrics.recall_score(yc, pred))
show("f1", metrics.f1_score(yc, pred))
show("roc_auc", metrics.roc_auc_score(yc, proba[:, 1]))
show("log_loss", metrics.log_loss(yc, proba))
shows("confusion", metrics.confusion_matrix(yc, pred))
p3 = LogisticRegression(tol=1e-12, max_iter=10000).fit(x3, y3).predict(x3)
for avg in ["macro", "weighted", "micro"]:
    show(f"f1_{avg}", metrics.f1_score(y3, p3, average=avg))
    show(f"precision_{avg}", metrics.precision_score(y3, p3, average=avg))
pr = LinearRegression().fit(xr, yr).predict(xr)
show("r2", metrics.r2_score(yr, pr))
show("mse", metrics.mean_squared_error(yr, pr))
show("mae", metrics.mean_absolute_error(yr, pr))

# splits
for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(xr)):
    shows(f"kfold.{k}", te[:4])
for k, (tr, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=1).split(x3, y3)):
    shows(f"skfold.{k}", te[:4])
for k, (tr, te) in enumerate(StratifiedKFold(4).split(x3, y3)):
    shows(f"skfold_plain.{k}", te[:4])
_, _, _, _, itr, ite = train_test_split(xr, yr, np.arange(120), test_size=0.25, random_state=3)
shows("split.test", ite[:6])

# linear models
m = LinearRegression().fit(xr, yr)
shows("ols.coef", m.coef_)
show("ols.intercept", m.intercept_)
m = Ridge(alpha=1.0).fit(xr, yr)
shows("ridge.coef", m.coef_)
show("ridge.intercept", m.intercept_)
m = Ridge(alpha=1.0).fit(xw, yw)
shows("ridge_wide.coef", m.coef_[:8])
m = Lasso(alpha=0.1).fit(xr, yr)
shows("lasso.coef", m.coef_)
show("lasso.intercept", m.intercept_)
show("lasso.n_iter", m.n_iter_)
m = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(xr, yr)
shows("enet.coef", m.coef_)
m = Lasso(alpha=0.05).fit(xw, yw)
shows("lasso_wide.coef", m.coef_[:20])
m = LassoCV().fit(xw, yw)
show("lassocv.alpha", m.alpha_)
shows("lassocv.coef", m.coef_[:20])
for pen, solver in [("l2", "lbfgs"), ("l1", "saga"), ("elasticnet", "saga"), (None, "lbfgs")]:
    m = LogisticRegression(
        penalty=pen, C=0.5, solver=solver, tol=1e-12, max_iter=100000,
        l1_ratio=0.5 if pen == "elasticnet" else None,
    ).fit(xc, yc)
    shows(f"logistic_{pen}.coef", m.coef_)
    show(f"logistic_{pen}.intercept", m.intercept_[0])
m = LogisticRegression(C=0.5, tol=1e-12, max_iter=10000).fit(x3, y3)
shows("logistic_multi.coef", m.coef_)
shows("logistic_multi.intercept", m.intercept_)

# trees
for crit in ["gini", "entropy"]:
    m = DecisionTreeClassifier(criterion=crit, max_depth=4, random_state=0).fit(xc, yc)
    show(f"tree_{crit}.nodes", m.tree_.node_count)
    shows(f"tree_{crit}.importances", m.feature_importances_)
    shows(f"tree_{crit}.proba", m.predict_proba(xc[:5])[:, 1])
m = DecisionTreeClassifier(random_state=0).fit(x3, y3)
show("tree_full.nodes", m.tree_.node_count)
shows("tree_full.importances", m.feature_importances_)
m = DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=0).fit(xr, yr)
show("tree_reg.nodes", m.tree_.node_count)
shows("tree_reg.importances", m.feature_importances_)
shows("tree_reg.pred", m.predict(xr[:5]))

# ensembles
m = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=0).fit(x3, y3)
shows("rfc.proba", m.predict_proba(x3[:3]))
shows("rfc.importances", m.feature_importances_)
show("rfc.oob", m.oob_score_)
m = RandomForestRegressor(n_estimators=50, oob_score=True, random_state=0).fit(xr, yr)
shows("rfr.pred", m.predict(xr[:5]))
shows("rfr.importances", m.feature_importances_)
show("rfr.oob", m.oob_score_)
m = GradientBoostingRegressor(random_state=0).fit(xr, yr)
shows("gbr.pred", m.predict(xr[:5]))
shows("gbr.importances", m.feature_importances_)
m = GradientBoostingRegressor(subsample=0.8, max_depth=2, random_state=7).fit(xr, yr)
shows("gbr_sub.pred", m.predict(xr[:5]))
m = GradientBoostingClassifier(random_state=0).fit(xc, yc)
shows("gbc.proba", m.predict_proba(xc[:5])[:, 1])
shows("gbc.importances", m.feature_importances_)
m = GradientBoostingClassifier(n_estimators=40, random_state=0).fit(x3, y3)
shows("gbc3.proba", m.predict_proba(x3[:3]))

# neighbours, naive Bayes
shows("knn.proba", KNeighborsClassifier(5).fit(x3, y3).predict_proba(x3[:4]))
shows("knn_dist.proba", KNeighborsClassifier(7, weights="distance").fit(xc, yc).predict_proba(xc[100:104]))
shows("knnr.pred", KNeighborsRegressor(5).fit(xr[:90], yr[:90]).predict(xr[90:95]))
m = GaussianNB().fit(x3, y3)
shows("gnb.proba", m.predict_proba(x3[:3]))
shows("gnb.theta", m.theta_)

# clustering, decomposition
m = KMeans(n_clusters=3, random_state=0).fit(x3)
shows("kmeans.labels", m.labels_[:20])
shows("kmeans.centers", m.cluster_centers_)
show("kmeans.inertia", m.inertia_)
m = DBSCAN(eps=0.9, min_samples=4).fit(xr[:, :3])
shows("dbscan.labels", m.labels_[:40])
m = PCA(n_components=3, svd_solver="full").fit(xr)
shows("pca.components", m.components_)
shows("pca.ratio", m.explained_variance_ratio_)
shows("pca.transform", m.transform(xr[:2]))

# permutation importance
m = RandomForestClassifier(n_estimators=30, random_state=0).fit(xc, yc)
pi = permutation_importance(m, xc, yc, n_repeats=4, random_state=2)
shows("perm.mean", pi.importances_mean)

# ---- additions (appended: the cases above keep their random draws)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

rh = np.random.RandomState(2024)
nh = 2000
xh = np.empty((nh + 200, 5))
xh[:, 0] = np.round(rh.uniform(-3, 3, nh + 200), 2)
xh[:, 1] = np.round(rh.normal(size=nh + 200), 2)
xh[:, 2] = np.round(rh.uniform(0, 1, nh + 200), 3)
xh[:, 3] = rh.randint(0, 40, nh + 200).astype(float)
xh[:, 4] = np.round(rh.normal(size=nh + 200), 2)
noise = rh.normal(size=nh + 200)
yh = 2 * np.sin(xh[:, 0]) + xh[:, 1] ** 2 + 3 * xh[:, 2] * xh[:, 3] / 40 + 0.5 * xh[:, 4] + 0.3 * noise
zb = 2 * np.sin(xh[:, 0]) + xh[:, 1] - xh[:, 3] / 20 + xh[:, 4] + 0.8 * noise
ybh = (zb > 0).astype(float)
z3h = xh[:, 0] + xh[:, 1] * xh[:, 4] + 0.5 * xh[:, 2] + 0.5 * noise
y3h = np.digitize(z3h, np.quantile(z3h, [1 / 3, 2 / 3])).astype(float)
xh_tr, xh_te = xh[:nh], xh[nh:]
for name, a in [("xh", xh_tr), ("xh_test", xh_te), ("yh", yh[:nh]), ("ybh", ybh[:nh]), ("y3h", y3h[:nh])]:
    np.save(f"tests/data/{name}.npy", a)
# predictions on 100 training rows and the 200 held-out ones
xh_eval = np.vstack([xh_tr[:100], xh_te])

m = HistGradientBoostingRegressor(max_iter=30, early_stopping=False, random_state=0).fit(xh_tr, yh[:nh])
shows("hgbr.pred", m.predict(xh_eval))
m = HistGradientBoostingRegressor(
    max_iter=25, learning_rate=0.2, max_leaf_nodes=12, max_depth=4, min_samples_leaf=7,
    l2_regularization=1.5, max_bins=63, early_stopping=False, random_state=0,
).fit(xh_tr, yh[:nh])
shows("hgbr_params.pred", m.predict(xh_eval))
m = HistGradientBoostingClassifier(max_iter=30, early_stopping=False, random_state=0).fit(xh_tr, ybh[:nh])
shows("hgbc.decision", m.decision_function(xh_eval))
shows("hgbc.proba", m.predict_proba(xh_eval)[:, 1])
m = HistGradientBoostingClassifier(max_iter=30, early_stopping=False, random_state=0).fit(xh_tr, y3h[:nh])
shows("hgbc3.decision", m.decision_function(xh_eval))
shows("hgbc3.proba", m.predict_proba(xh_eval))
m = HistGradientBoostingClassifier(
    max_iter=20, max_leaf_nodes=None, max_depth=3, min_samples_leaf=40, l2_regularization=0.5,
    early_stopping=False, random_state=0,
).fit(xh_tr, y3h[:nh])
shows("hgbc3_params.proba", m.predict_proba(xh_eval))

# sample weights: non-uniform, some zero (multiples of 1/2, so every sum
# of weights is exact whatever its order)
rw = np.random.RandomState(7)
levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
w_r = levels[rw.randint(0, 6, 120)]
w_c = levels[rw.randint(0, 6, 150)]
w_3 = levels[rw.randint(0, 6, 180)]
w_w = levels[rw.randint(0, 6, 40)]
w_h = levels[rw.randint(0, 6, nh)]
for name, a in [("w_r", w_r), ("w_c", w_c), ("w_3", w_3), ("w_w", w_w), ("w_h", w_h)]:
    np.save(f"tests/data/{name}.npy", a)

m = DecisionTreeClassifier(max_depth=4, random_state=0).fit(xc, yc, sample_weight=w_c)
show("w_tree.nodes", m.tree_.node_count)
shows("w_tree.importances", m.feature_importances_)
shows("w_tree.proba", m.predict_proba(xc[:8])[:, 1])
m = DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=0).fit(xr, yr, sample_weight=w_r)
show("w_tree_reg.nodes", m.tree_.node_count)
shows("w_tree_reg.pred", m.predict(xr[:8]))
m = RandomForestClassifier(n_estimators=20, oob_score=True, random_state=0).fit(x3, y3, sample_weight=w_3)
shows("w_rfc.proba", m.predict_proba(x3[:4]))
shows("w_rfc.importances", m.feature_importances_)
show("w_rfc.oob", m.oob_score_)
m = RandomForestRegressor(n_estimators=20, oob_score=True, random_state=0).fit(xr, yr, sample_weight=w_r)
shows("w_rfr.pred", m.predict(xr[:6]))
show("w_rfr.oob", m.oob_score_)
m = RandomForestRegressor(n_estimators=10, bootstrap=False, max_features=0.5, random_state=3).fit(xr, yr, sample_weight=w_r)
shows("w_rfr_nobs.pred", m.predict(xr[:6]))
m = GradientBoostingRegressor(n_estimators=50, random_state=0).fit(xr, yr, sample_weight=w_r)
shows("w_gbr.pred", m.predict(xr[:6]))
shows("w_gbr.importances", m.feature_importances_)
m = GradientBoostingRegressor(n_estimators=50, subsample=0.8, max_depth=2, random_state=7).fit(xr, yr, sample_weight=w_r)
shows("w_gbr_sub.pred", m.predict(xr[:6]))
m = GradientBoostingClassifier(n_estimators=50, random_state=0).fit(xc, yc, sample_weight=w_c)
shows("w_gbc.proba", m.predict_proba(xc[:6])[:, 1])
m = GradientBoostingClassifier(n_estimators=30, subsample=0.7, random_state=0).fit(x3, y3, sample_weight=w_3)
shows("w_gbc3.proba", m.predict_proba(x3[:4]))
m = LinearRegression().fit(xr, yr, sample_weight=w_r)
shows("w_ols.coef", m.coef_)
show("w_ols.intercept", m.intercept_)
m = Ridge(alpha=1.0).fit(xr, yr, sample_weight=w_r)
shows("w_ridge.coef", m.coef_)
show("w_ridge.intercept", m.intercept_)
m = Ridge(alpha=1.0).fit(xw, yw, sample_weight=w_w)
shows("w_ridge_wide.coef", m.coef_[:8])
show("w_ridge_wide.intercept", m.intercept_)
m = Lasso(alpha=0.1).fit(xr, yr, sample_weight=w_r)
shows("w_lasso.coef", m.coef_)
show("w_lasso.intercept", m.intercept_)
m = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(xr, yr, sample_weight=w_r)
shows("w_enet.coef", m.coef_)
show("w_enet.intercept", m.intercept_)
m = LogisticRegression(C=0.5, tol=1e-12, max_iter=10000).fit(xc, yc, sample_weight=w_c)
shows("w_logistic_l2.coef", m.coef_)
show("w_logistic_l2.intercept", m.intercept_[0])
m = LogisticRegression(penalty="l1", C=0.5, solver="saga", tol=1e-12, max_iter=100000, random_state=0).fit(xc, yc, sample_weight=w_c)
shows("w_logistic_l1.coef", m.coef_)
show("w_logistic_l1.intercept", m.intercept_[0])
m = LogisticRegression(C=0.5, tol=1e-12, max_iter=10000).fit(x3, y3, sample_weight=w_3)
shows("w_logistic_multi.coef", m.coef_)
shows("w_logistic_multi.intercept", m.intercept_)
m = HistGradientBoostingRegressor(max_iter=20, early_stopping=False, random_state=0).fit(xh_tr, yh[:nh], sample_weight=w_h)
shows("w_hgbr.pred", m.predict(xh_eval[::3]))
m = HistGradientBoostingClassifier(max_iter=20, early_stopping=False, random_state=0).fit(xh_tr, ybh[:nh], sample_weight=w_h)
shows("w_hgbc.decision", m.decision_function(xh_eval[::3]))
m = HistGradientBoostingClassifier(max_iter=15, early_stopping=False, random_state=0).fit(xh_tr, y3h[:nh], sample_weight=w_h)
shows("w_hgbc3.proba", m.predict_proba(xh_eval[::3]))

# multinomial L1 (and elastic-net) logistic regression: saga run to a
# tight tolerance; patlearn solves the same objective to its optimum
for pen, l1r, C, tag in [("l1", None, 0.5, "l1"), ("l1", None, 0.05, "l1_strong"), ("elasticnet", 0.5, 0.2, "enet")]:
    m = LogisticRegression(
        penalty=pen, l1_ratio=l1r, C=C, solver="saga", tol=1e-14, max_iter=1000000, random_state=0,
    ).fit(x3, y3)
    shows(f"logistic_multi_{tag}.coef", m.coef_)
    shows(f"logistic_multi_{tag}.intercept", m.intercept_)
    shows(f"logistic_multi_{tag}.proba", m.predict_proba(x3[:5]))
m = LogisticRegression(
    penalty="l1", C=0.5, solver="saga", tol=1e-14, max_iter=1000000, random_state=0,
).fit(x3, y3, sample_weight=w_3)
shows("w_logistic_multi_l1.coef", m.coef_)
shows("w_logistic_multi_l1.intercept", m.intercept_)

with open("tests/expected.txt", "w") as f:
    f.write("\n".join(out) + "\n")
# the values again, in order, for the pat side (no text parsing needed)
np.save("tests/expected.npy", np.array([float(line.split(" ")[1]) for line in out]))
print(len(out), "reference values")
