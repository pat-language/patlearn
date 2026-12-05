"""patlearn against scikit-learn: every case of tools/sklearn_refs.py
recomputed and compared with tests/expected.txt (labels) and
tests/expected.npy (values, in the same order).

Deterministic estimators and the seeded random ones agree to 1e-9
relative (scikit-learn's random streams are reproduced); the logistic
regressions to 1e-6, since scikit-learn's solvers stop on their own
tolerance.
"""

from std.fs import exists as file_exists
from patlearn.base import vec, column, take_rows, take, zeros2
from patlearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from patlearn.naive_bayes import GaussianNB
from patlearn.cluster import KMeans, DBSCAN
from patlearn.decomposition import PCA
from patlearn.inspection import permutation_importance
from patlearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from patlearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss, confusion_matrix, r2_score, mean_squared_error, mean_absolute_error
from patlearn.model_selection import kfold, stratified_kfold, train_test_split
from patlearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LassoCV, LogisticRegression
from patlearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from patlearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from patlearn.hist_gradient_boosting import HistGradientBoostingRegressor, HistGradientBoostingClassifier

def __path(name: str) -> str:
    """A test file's path, from the repository or from tests/.

    name: the file, relative to tests/.
    returns: a path that exists.
    """
    if file_exists(name):
        return name
    return "tests/" + name

class Checker:
    """The reference values and the mismatches found.

    at: each label's position.
    values: the expected values.
    bad: the mismatches, as text.
    seen: the labels checked.
    """
    at: dict[str, int]
    values: ndarray[float, 1]
    bad: list[str] = []
    seen: int = 0

    def check(var self, label: str, v: float, rtol: float = 1e-09):
        """Compare one value.

        label: the case.
        v: patlearn's value.
        rtol: the relative tolerance (absolute below 1).
        """
        self.seen += 1
        match self.at.get(label):
            case Some(i):
                var e = self.values[i]
                var scale = fabs(e)
                if scale < 1.0:
                    scale = 1.0
                if fabs(v - e) > rtol * scale:
                    self.bad.append(label + ": patlearn " + str(v) + ", scikit-learn " + str(e))
            case None:
                self.bad.append(label + ": no reference value")

    def check_all(var self, label: str, vs: list[float], rtol: float = 1e-09):
        """Compare values labeled label.0, label.1, ...

        label: the case.
        vs: patlearn's values.
        rtol: the relative tolerance.
        """
        for i in range(vs.len()):
            self.check(label + "." + str(i), vs[i], rtol)

    def done(self):
        """Fail when a value differed."""
        for b in self.bad:
            print(b)
        assert self.bad.len() == 0, str(self.bad.len()) + " of " + str(self.seen) + " values differ"

def checker() -> Checker throws IoError:
    """The reference values.

    returns: the checker.
    throws IoError: the files are missing.
    """
    var text = read_file(__path("expected.txt"))?
    var at: dict[str, int] = {}
    var k = 0
    for line in text.split("\n"):
        if line.len() == 0:
            continue
        at[line.split(" ")[0]] = k
        k += 1
    var values: ndarray[float, 1] = load_npy(__path("expected.npy"))?
    return Checker(at, values)

def x2(name: str) -> ndarray[float, 2] throws IoError:
    """A dataset's samples.

    name: the file's stem.
    returns: the matrix.
    throws IoError: the file is missing.
    """
    var a: ndarray[float, 2] = load_npy(__path("data/" + name + ".npy"))?
    return a

def y1(name: str) -> ndarray[float, 1] throws IoError:
    """A dataset's targets.

    name: the file's stem.
    returns: the vector.
    throws IoError: the file is missing.
    """
    var a: ndarray[float, 1] = load_npy(__path("data/" + name + ".npy"))?
    return a

def rows(a: ndarray[float, 2], k: int) -> list[float]:
    """The first k rows, flattened.

    a: the matrix.
    k: the rows.
    returns: their values, row by row.
    """
    var out: list[float] = []
    for i in range(k):
        for j in range(a.shape()[1]):
            out.append(a[i, j])
    return out

def head(v: ndarray[float, 1], k: int) -> list[float]:
    """The first k values.

    v: the vector.
    k: the count.
    returns: the values.
    """
    var out: list[float] = []
    for i in range(k):
        out.append(v[i])
    return out

def ints(xs: list[int], k: int) -> list[float]:
    """The first k ints, as floats.

    xs: the ints.
    k: the count.
    returns: the floats.
    """
    var out: list[float] = []
    for i in range(k):
        if i < xs.len():
            out.append(float(xs[i]))
    return out

def test_preprocessing() throws IoError, ValueError:
    """The scalers.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x = x2("xr")
    var s = StandardScaler()
    c.check_all("standard", rows(s.fit_transform(x), 3))
    var m = MinMaxScaler()
    c.check_all("minmax", rows(m.fit_transform(x), 3))
    var r = RobustScaler()
    c.check_all("robust", rows(r.fit_transform(x), 3))
    c.done()

def test_metrics() throws IoError, ValueError:
    """The classification and regression scores.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x = x2("xc")
    var y = y1("yc")
    var m = LogisticRegression(tol = 1e-12)
    m.fit(x, y)
    var p = m.predict(x)
    var pr = m.predict_proba(x)
    c.check("accuracy", accuracy_score(y, p))
    c.check("balanced_accuracy", balanced_accuracy_score(y, p))
    c.check("precision", precision_score(y, p))
    c.check("recall", recall_score(y, p))
    c.check("f1", f1_score(y, p))
    var s: list[float] = []
    for i in range(len(y)):
        s.append(pr[i, 1])
    c.check("roc_auc", roc_auc_score(y, vec(s)), 1e-06)
    c.check("log_loss", log_loss(y, pr, m.classes), 1e-06)
    var cm = confusion_matrix(y, p)
    c.check_all("confusion", [float(cm[0][0]), float(cm[0][1]), float(cm[1][0]), float(cm[1][1])])
    var x3 = x2("x3")
    var y3 = y1("y3")
    var m3 = LogisticRegression(tol = 1e-12)
    m3.fit(x3, y3)
    var p3 = m3.predict(x3)
    for avg in ["macro", "weighted", "micro"]:
        c.check("f1_" + avg, f1_score(y3, p3, average = avg))
        c.check("precision_" + avg, precision_score(y3, p3, average = avg))
    var xr = x2("xr")
    var yr = y1("yr")
    var lr = LinearRegression()
    lr.fit(xr, yr)
    var q = lr.predict(xr)
    c.check("r2", r2_score(yr, q))
    c.check("mse", mean_squared_error(yr, q))
    c.check("mae", mean_absolute_error(yr, q))
    c.done()

def test_splits() throws IoError, ValueError:
    """The folds and the train/test split, with scikit-learn's streams.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var xr = x2("xr")
    var yr = y1("yr")
    var f = kfold(120, 5, shuffle = true, random_state = 0)
    for k in range(5):
        c.check_all("kfold." + str(k), ints(f[k].test, 4))
    var y3 = y1("y3")
    var sf = stratified_kfold(y3, 4, shuffle = true, random_state = 1)
    for k in range(4):
        c.check_all("skfold." + str(k), ints(sf[k].test, 4))
    var sp = stratified_kfold(y3, 4)
    for k in range(4):
        c.check_all("skfold_plain." + str(k), ints(sp[k].test, 4))
    var t = train_test_split(xr, yr, test_size = 0.25, random_state = 3)
    c.check_all("split.test", ints(t.test, 6))
    c.done()

def test_linear() throws IoError, ValueError:
    """Least squares, ridge, lasso and elastic net.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x = x2("xr")
    var y = y1("yr")
    var xw = x2("xw")
    var yw = y1("yw")
    var m = LinearRegression()
    m.fit(x, y)
    c.check_all("ols.coef", m.coef)
    c.check("ols.intercept", m.intercept)
    var r = Ridge(alpha = 1.0)
    r.fit(x, y)
    c.check_all("ridge.coef", r.coef)
    c.check("ridge.intercept", r.intercept)
    var rw = Ridge(alpha = 1.0)
    rw.fit(xw, yw)
    c.check_all("ridge_wide.coef", rw.coef[0:8])
    var l = Lasso(alpha = 0.1)
    l.fit(x, y)
    c.check_all("lasso.coef", l.coef)
    c.check("lasso.intercept", l.intercept)
    c.check("lasso.n_iter", float(l.n_iter))
    var e = ElasticNet(alpha = 0.1, l1_ratio = 0.5)
    e.fit(x, y)
    c.check_all("enet.coef", e.coef)
    var lw = Lasso(alpha = 0.05)
    lw.fit(xw, yw)
    c.check_all("lasso_wide.coef", lw.coef[0:20], 1e-07)
    var cv = LassoCV()
    cv.fit(xw, yw)
    c.check("lassocv.alpha", cv.alpha)
    c.check_all("lassocv.coef", cv.coef[0:20], 1e-07)
    c.done()

def test_logistic() throws IoError, ValueError:
    """Logistic regression, every penalty, binary and multinomial.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x = x2("xc")
    var y = y1("yc")
    for pen in ["l2", "l1", "elasticnet", "none"]:
        var m = LogisticRegression(penalty = pen, C = 0.5, tol = 1e-12)
        m.fit(x, y)
        var name = pen
        if pen == "none":
            name = "None"
        c.check_all("logistic_" + name + ".coef", m.coef[0], 1e-06)
        c.check("logistic_" + name + ".intercept", m.intercept[0], 1e-06)
    var x3 = x2("x3")
    var y3 = y1("y3")
    var mm = LogisticRegression(C = 0.5, tol = 1e-12)
    mm.fit(x3, y3)
    var flat: list[float] = []
    for row in mm.coef:
        for v in row:
            flat.append(v)
    c.check_all("logistic_multi.coef", flat, 1e-06)
    c.check_all("logistic_multi.intercept", mm.intercept, 1e-06)
    c.done()

def test_trees() throws IoError, ValueError:
    """Decision trees: structure, importances and predictions.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x = x2("xc")
    var y = y1("yc")
    for crit in ["gini", "entropy"]:
        var m = DecisionTreeClassifier(criterion = crit, max_depth = 4)
        m.fit(x, y)
        c.check("tree_" + crit + ".nodes", float(m.tree.left.len()))
        c.check_all("tree_" + crit + ".importances", m.feature_importances)
        var p = m.predict_proba(x)
        var p1: list[float] = []
        for i in range(5):
            p1.append(p[i, 1])
        c.check_all("tree_" + crit + ".proba", p1)
    var x3 = x2("x3")
    var y3 = y1("y3")
    var f = DecisionTreeClassifier()
    f.fit(x3, y3)
    c.check("tree_full.nodes", float(f.tree.left.len()))
    c.check_all("tree_full.importances", f.feature_importances)
    var xr = x2("xr")
    var yr = y1("yr")
    var r = DecisionTreeRegressor(max_depth = 5, min_samples_leaf = 3)
    r.fit(xr, yr)
    c.check("tree_reg.nodes", float(r.tree.left.len()))
    c.check_all("tree_reg.importances", r.feature_importances)
    c.check_all("tree_reg.pred", head(r.predict(xr), 5))
    c.done()

def test_ensembles() throws IoError, ValueError:
    """Random forests and gradient boosting, seeded as scikit-learn's.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x3 = x2("x3")
    var y3 = y1("y3")
    var rf = RandomForestClassifier(n_estimators = 50, oob_score = true)
    rf.fit(x3, y3)
    c.check_all("rfc.proba", rows(rf.predict_proba(x3), 3))
    c.check_all("rfc.importances", rf.feature_importances)
    c.check("rfc.oob", rf.oob_score_value)
    var xr = x2("xr")
    var yr = y1("yr")
    var rr = RandomForestRegressor(n_estimators = 50, oob_score = true)
    rr.fit(xr, yr)
    c.check_all("rfr.pred", head(rr.predict(xr), 5))
    c.check_all("rfr.importances", rr.feature_importances)
    c.check("rfr.oob", rr.oob_score_value)
    var g = GradientBoostingRegressor()
    g.fit(xr, yr)
    c.check_all("gbr.pred", head(g.predict(xr), 5))
    c.check_all("gbr.importances", g.feature_importances)
    var gs = GradientBoostingRegressor(subsample = 0.8, max_depth = 2, random_state = 7)
    gs.fit(xr, yr)
    c.check_all("gbr_sub.pred", head(gs.predict(xr), 5))
    var xc = x2("xc")
    var yc = y1("yc")
    var gc = GradientBoostingClassifier()
    gc.fit(xc, yc)
    var p = gc.predict_proba(xc)
    var p1: list[float] = []
    for i in range(5):
        p1.append(p[i, 1])
    c.check_all("gbc.proba", p1)
    c.check_all("gbc.importances", gc.feature_importances)
    var g3 = GradientBoostingClassifier(n_estimators = 40)
    g3.fit(x3, y3)
    c.check_all("gbc3.proba", rows(g3.predict_proba(x3), 3))
    c.done()

def test_neighbors_bayes() throws IoError, ValueError:
    """k-nearest neighbours and Gaussian naive Bayes.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x3 = x2("x3")
    var y3 = y1("y3")
    var k = KNeighborsClassifier(n_neighbors = 5)
    k.fit(x3, y3)
    c.check_all("knn.proba", rows(k.predict_proba(x3), 4))
    var xc = x2("xc")
    var yc = y1("yc")
    var kd = KNeighborsClassifier(n_neighbors = 7, weights = "distance")
    kd.fit(xc, yc)
    var p = kd.predict_proba(xc)
    var four: list[float] = []
    for i in range(100, 104):
        four.append(p[i, 0])
        four.append(p[i, 1])
    c.check_all("knn_dist.proba", four)
    var xr = x2("xr")
    var yr = y1("yr")
    var tr: list[int] = []
    var te: list[int] = []
    for i in range(90):
        tr.append(i)
    for i in range(90, 95):
        te.append(i)
    var kr = KNeighborsRegressor(n_neighbors = 5)
    kr.fit(take_rows(xr, tr), take(yr, tr))
    c.check_all("knnr.pred", head(kr.predict(take_rows(xr, te)), 5))
    var g = GaussianNB()
    g.fit(x3, y3)
    c.check_all("gnb.proba", rows(g.predict_proba(x3), 3))
    var flat: list[float] = []
    for row in g.theta:
        for v in row:
            flat.append(v)
    c.check_all("gnb.theta", flat)
    c.done()

def test_cluster_pca() throws IoError, ValueError:
    """KMeans (scikit-learn's seeds), DBSCAN and PCA.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var x3 = x2("x3")
    var km = KMeans(n_clusters = 3)
    km.fit(x3)
    c.check_all("kmeans.labels", ints(km.labels, 20))
    var flat: list[float] = []
    for row in km.cluster_centers:
        for v in row:
            flat.append(v)
    c.check_all("kmeans.centers", flat)
    c.check("kmeans.inertia", km.inertia)
    var xr = x2("xr")
    var x3c = take_cols(xr, 3)
    var db = DBSCAN(eps = 0.9, min_samples = 4)
    db.fit(x3c)
    c.check_all("dbscan.labels", ints(db.labels, 40))
    var p = PCA(n_components = 3)
    p.fit(xr)
    var comp: list[float] = []
    for row in p.components:
        for v in row:
            comp.append(v)
    c.check_all("pca.components", comp)
    c.check_all("pca.ratio", p.explained_variance_ratio)
    c.check_all("pca.transform", rows(p.transform(xr), 2))
    c.done()

def test_permutation_importance() throws IoError, ValueError:
    """Permutation importance of a forest, scikit-learn's shuffles.

    throws IoError: TODO
    throws ValueError: TODO
    """
    var c = checker()
    var xc = x2("xc")
    var yc = y1("yc")
    var m = RandomForestClassifier(n_estimators = 30)
    m.fit(xc, yc)
    var pi = permutation_importance(m, xc, yc, n_repeats = 4, random_state = 2)
    c.check_all("perm.mean", pi.importances_mean)
    c.done()

def take_cols(x: ndarray[float, 2], k: int) -> ndarray[float, 2]:
    """The first k columns.

    x: the matrix.
    k: the columns.
    returns: the submatrix.
    """
    var out = zeros2(len(x), k)
    for i in range(len(x)):
        for j in range(k):
            out[i, j] = x[i, j]
    return out

def hgb_eval() -> ndarray[float, 2] throws IoError:
    """The samples the histogram boosting predictions are compared on:
    100 training rows, then the 200 held-out ones.

    returns: the 300 rows.
    throws IoError: the files are missing.
    """
    var xtr = x2("xh")
    var xte = x2("xh_test")
    var out = zeros2(300, 5)
    for i in range(300):
        for j in range(5):
            if i < 100:
                out[i, j] = xtr[i, j]
            else:
                out[i, j] = xte[i - 100, j]
    return out

def col(a: ndarray[float, 2], j: int) -> list[float]:
    """A column of a matrix.

    a: the matrix.
    j: the column.
    returns: its values.
    """
    var out: list[float] = []
    for i in range(len(a)):
        out.append(a[i, j])
    return out

def test_hist_gradient_boosting() throws IoError, ValueError:
    """Histogram gradient boosting: regression, binary and multiclass,
    default and non-default tree parameters.

    throws IoError: the reference files are missing.
    throws ValueError: a fit failed.
    """
    var c = checker()
    var x = x2("xh")
    var ev = hgb_eval()
    var r = HistGradientBoostingRegressor(max_iter = 30)
    r.fit(x, y1("yh"))
    c.check_all("hgbr.pred", head(r.predict(ev), 300))
    var rp = HistGradientBoostingRegressor(
        max_iter = 25,
        learning_rate = 0.2,
        max_leaf_nodes = 12,
        max_depth = 4,
        min_samples_leaf = 7,
        l2_regularization = 1.5,
        max_bins = 63,
    )
    rp.fit(x, y1("yh"))
    c.check_all("hgbr_params.pred", head(rp.predict(ev), 300))
    var b = HistGradientBoostingClassifier(max_iter = 30)
    b.fit(x, y1("ybh"))
    c.check_all("hgbc.decision", col(b.decision_function(ev), 0))
    c.check_all("hgbc.proba", col(b.predict_proba(ev), 1))
    var m = HistGradientBoostingClassifier(max_iter = 30)
    m.fit(x, y1("y3h"))
    c.check_all("hgbc3.decision", rows(m.decision_function(ev), 300))
    c.check_all("hgbc3.proba", rows(m.predict_proba(ev), 300))
    var mp = HistGradientBoostingClassifier(
        max_iter = 20,
        max_leaf_nodes = -1,
        max_depth = 3,
        min_samples_leaf = 40,
        l2_regularization = 0.5,
    )
    mp.fit(x, y1("y3h"))
    c.check_all("hgbc3_params.proba", rows(mp.predict_proba(ev), 300))
    c.done()

def flat(rs: list[list[float]]) -> list[float]:
    """Rows of values, end to end.

    rs: the rows.
    returns: the values.
    """
    var out: list[float] = []
    for row in rs:
        for v in row:
            out.append(v)
    return out

def test_weighted_trees_ensembles() throws IoError, ValueError:
    """Sample weights (non-uniform, some zero) in the trees, forests and
    gradient boosting.

    throws IoError: the reference files are missing.
    throws ValueError: a fit failed.
    """
    var c = checker()
    var xc = x2("xc")
    var yc = y1("yc")
    var wc = y1("w_c")
    var xr = x2("xr")
    var yr = y1("yr")
    var wr = y1("w_r")
    var x3 = x2("x3")
    var y3 = y1("y3")
    var w3 = y1("w_3")
    var t = DecisionTreeClassifier(max_depth = 4)
    t.fit_weighted(xc, yc, wc)
    c.check("w_tree.nodes", float(t.tree.left.len()))
    c.check_all("w_tree.importances", t.feature_importances)
    c.check_all("w_tree.proba", head(vec(col(t.predict_proba(xc), 1)), 8))
    var tr = DecisionTreeRegressor(max_depth = 5, min_samples_leaf = 3)
    tr.fit_weighted(xr, yr, wr)
    c.check("w_tree_reg.nodes", float(tr.tree.left.len()))
    c.check_all("w_tree_reg.pred", head(tr.predict(xr), 8))
    var rf = RandomForestClassifier(n_estimators = 20, oob_score = true)
    rf.fit_weighted(x3, y3, w3)
    c.check_all("w_rfc.proba", rows(rf.predict_proba(x3), 4))
    c.check_all("w_rfc.importances", rf.feature_importances)
    c.check("w_rfc.oob", rf.oob_score_value)
    var rr = RandomForestRegressor(n_estimators = 20, oob_score = true)
    rr.fit_weighted(xr, yr, wr)
    c.check_all("w_rfr.pred", head(rr.predict(xr), 6))
    c.check("w_rfr.oob", rr.oob_score_value)
    var rn = RandomForestRegressor(
        n_estimators = 10,
        bootstrap = false,
        max_features = "0.5",
        random_state = 3,
    )
    rn.fit_weighted(xr, yr, wr)
    c.check_all("w_rfr_nobs.pred", head(rn.predict(xr), 6))
    var g = GradientBoostingRegressor(n_estimators = 50)
    g.fit_weighted(xr, yr, wr)
    c.check_all("w_gbr.pred", head(g.predict(xr), 6))
    c.check_all("w_gbr.importances", g.feature_importances)
    var gs = GradientBoostingRegressor(
        n_estimators = 50,
        subsample = 0.8,
        max_depth = 2,
        random_state = 7,
    )
    gs.fit_weighted(xr, yr, wr)
    c.check_all("w_gbr_sub.pred", head(gs.predict(xr), 6))
    var gc = GradientBoostingClassifier(n_estimators = 50)
    gc.fit_weighted(xc, yc, wc)
    c.check_all("w_gbc.proba", head(vec(col(gc.predict_proba(xc), 1)), 6))
    var g3 = GradientBoostingClassifier(n_estimators = 30, subsample = 0.7)
    g3.fit_weighted(x3, y3, w3)
    c.check_all("w_gbc3.proba", rows(g3.predict_proba(x3), 4))
    c.done()

def test_weighted_linear() throws IoError, ValueError:
    """Sample weights in least squares, ridge, lasso, elastic net and
    logistic regression.

    throws IoError: the reference files are missing.
    throws ValueError: a fit failed.
    """
    var c = checker()
    var xr = x2("xr")
    var yr = y1("yr")
    var wr = y1("w_r")
    var m = LinearRegression()
    m.fit_weighted(xr, yr, wr)
    c.check_all("w_ols.coef", m.coef)
    c.check("w_ols.intercept", m.intercept)
    var r = Ridge(alpha = 1.0)
    r.fit_weighted(xr, yr, wr)
    c.check_all("w_ridge.coef", r.coef)
    c.check("w_ridge.intercept", r.intercept)
    var rw = Ridge(alpha = 1.0)
    rw.fit_weighted(x2("xw"), y1("yw"), y1("w_w"))
    c.check_all("w_ridge_wide.coef", rw.coef[0:8])
    c.check("w_ridge_wide.intercept", rw.intercept)
    var l = Lasso(alpha = 0.1)
    l.fit_weighted(xr, yr, wr)
    c.check_all("w_lasso.coef", l.coef)
    c.check("w_lasso.intercept", l.intercept)
    var e = ElasticNet(alpha = 0.1, l1_ratio = 0.5)
    e.fit_weighted(xr, yr, wr)
    c.check_all("w_enet.coef", e.coef)
    c.check("w_enet.intercept", e.intercept)
    var xc = x2("xc")
    var yc = y1("yc")
    var wc = y1("w_c")
    var l2 = LogisticRegression(C = 0.5, tol = 1e-12)
    l2.fit_weighted(xc, yc, wc)
    c.check_all("w_logistic_l2.coef", l2.coef[0], 1e-06)
    c.check("w_logistic_l2.intercept", l2.intercept[0], 1e-06)
    var l1 = LogisticRegression(penalty = "l1", C = 0.5, tol = 1e-12)
    l1.fit_weighted(xc, yc, wc)
    c.check_all("w_logistic_l1.coef", l1.coef[0], 1e-06)
    c.check("w_logistic_l1.intercept", l1.intercept[0], 1e-06)
    var lm = LogisticRegression(C = 0.5, tol = 1e-12)
    lm.fit_weighted(x2("x3"), y1("y3"), y1("w_3"))
    c.check_all("w_logistic_multi.coef", flat(lm.coef), 1e-06)
    c.check_all("w_logistic_multi.intercept", lm.intercept, 1e-06)
    c.done()

def test_weighted_hist_gradient_boosting() throws IoError, ValueError:
    """Sample weights in histogram gradient boosting (weighted bin
    thresholds, baseline, gradients and hessians).

    throws IoError: the reference files are missing.
    throws ValueError: a fit failed.
    """
    var c = checker()
    var x = x2("xh")
    var w = y1("w_h")
    var ev = hgb_eval()
    var every: list[int] = []
    var i = 0
    while i < 300:
        every.append(i)
        i += 3
    var ev3 = take_rows(ev, every)
    var r = HistGradientBoostingRegressor(max_iter = 20)
    r.fit_weighted(x, y1("yh"), w)
    c.check_all("w_hgbr.pred", head(r.predict(ev3), 100))
    var b = HistGradientBoostingClassifier(max_iter = 20)
    b.fit_weighted(x, y1("ybh"), w)
    c.check_all("w_hgbc.decision", col(b.decision_function(ev3), 0))
    var m = HistGradientBoostingClassifier(max_iter = 15)
    m.fit_weighted(x, y1("y3h"), w)
    c.check_all("w_hgbc3.proba", rows(m.predict_proba(ev3), 100))
    c.done()

def test_logistic_multinomial_l1() throws IoError, ValueError:
    """Multinomial logistic regression with the L1 and elastic-net
    penalties, against scikit-learn's saga run to a tight tolerance.

    throws IoError: the reference files are missing.
    throws ValueError: a fit failed.
    """
    var c = checker()
    var x3 = x2("x3")
    var y3 = y1("y3")
    var cases: list[str] = ["l1", "l1_strong", "enet"]
    var pens: list[str] = ["l1", "l1", "elasticnet"]
    var cs: list[float] = [0.5, 0.05, 0.2]
    for k in range(3):
        var m = LogisticRegression(penalty = pens[k], C = cs[k], l1_ratio = 0.5, tol = 1e-12)
        m.fit(x3, y3)
        c.check_all("logistic_multi_" + cases[k] + ".coef", flat(m.coef), 1e-06)
        c.check_all("logistic_multi_" + cases[k] + ".intercept", m.intercept, 1e-06)
        c.check_all("logistic_multi_" + cases[k] + ".proba", rows(m.predict_proba(x3), 5), 1e-06)
    var mw = LogisticRegression(penalty = "l1", C = 0.5, tol = 1e-12)
    mw.fit_weighted(x3, y3, y1("w_3"))
    c.check_all("w_logistic_multi_l1.coef", flat(mw.coef), 1e-06)
    c.check_all("w_logistic_multi_l1.intercept", mw.intercept, 1e-06)
    c.done()
