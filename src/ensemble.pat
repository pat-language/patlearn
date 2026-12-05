"""patlearn.ensemble: random forests and gradient boosting, as
scikit-learn's sklearn.ensemble.

Random forests grow their trees in parallel (`par_map`), each on a
bootstrap sample (counts as sample weights) with `max_features` drawn
per split. The random draws are scikit-learn's (NumPy's RandomState
and the splitter's generator, base.NpRandomState and base.RandR): a
`random_state` gives scikit-learn's forest, in every pat mode. Gradient boosting
fits one squared-error regression tree per stage (and class) on the
loss's negative gradient, the leaves set by a Newton step of the loss.
"""

from base import Estimator, Classifier, NpRandomState, np_random_state, splitter_rng, np_sum, check_xy, check_sample_weight, ones, check_features, n_features, zeros, zeros2, unique, class_index
from tree import Tree, TreeParams, Presort, presort, build_tree, float32_t, feature_importances, resolve_max_features

class __Grown:
    """A tree grown for an ensemble.

    tree: the tree.
    in_bag: each sample's bootstrap count (out-of-bag: 0).
    """
    tree: Tree
    in_bag: list[int]

def __grow(
    xt: ndarray[float, 2],
    yk: list[int],
    yr: list[float],
    n_classes: int,
    p: TreeParams,
    bootstrap: bool,
    n_draw: int,
    sw: list[float],
    seed: int,
) -> __Grown:
    """Grow one tree of a forest: the bootstrap sample drawn with
    replacement from the seed's generator (in proportion to the sample
    weights when there are some), then the tree on the draw counts (or,
    without bootstrap, on the sample weights).

    xt: the float32 features, transposed.
    yk: the class indices (classification).
    yr: the targets (regression).
    n_classes: the classes (0: regression).
    p: the tree parameters.
    bootstrap: draw a bootstrap sample (else every sample once).
    n_draw: the samples drawn.
    sw: the sample weights (empty: none).
    seed: the tree's seed.
    returns: the tree and its sample counts.
    """
    var n = len(xt[0])
    var counts: list[int] = []
    for i in range(n):
        if bootstrap:
            counts.append(0)
        else:
            counts.append(1)
    if bootstrap:
        # _generate_sample_indices: RandomState(seed).randint(0, n, n_draw),
        # or .choice(n, n_draw, p = sw / sum(sw)) under sample weights
        var b = np_random_state(seed)
        if sw.len() == 0:
            for k in range(n_draw):
                var i = b.randint(0, n)
                counts[i] = counts[i] + 1
        else:
            for i in __weighted_choice(b, sw, n_draw):
                counts[i] = counts[i] + 1
    var w: list[float] = []
    if bootstrap or sw.len() == 0:
        for c in counts:
            w.append(float(c))
    else:
        w = sw.clone()
    # the tree's own RandomState(seed) seeds its splitter
    var rs = np_random_state(seed)
    var r = splitter_rng(rs)
    # (a forest tries few features per node: no presort)
    var unsorted = Presort()
    return __Grown(build_tree(xt, yk, yr, w, n_classes, p, r, unsorted), counts)

def __weighted_choice(r: var NpRandomState, sw: list[float], size: int) -> list[int]:
    """RandomState.choice(n, size, replace = True, p = sw / sum(sw)) (the
    legacy algorithm: the cumulative sum of p, divided by its last value,
    searched right of each uniform draw).

    r: the generator.
    sw: the weights.
    size: the draws.
    returns: the drawn indices.
    """
    var total = np_sum(sw)
    var cdf: list[float] = []
    var acc = 0.0
    for v in sw:
        acc = acc + v / total
        cdf.append(acc)
    var last = cdf[cdf.len() - 1]
    for k in range(cdf.len()):
        cdf[k] = cdf[k] / last
    var u: list[float] = []
    for k in range(size):
        u.append(r.random_sample())
    var out: list[int] = []
    for v in u:
        # searchsorted side right: the first position whose value exceeds v
        var lo = 0
        var hi = cdf.len()
        while lo < hi:
            var mid = (lo + hi) / 2
            if cdf[mid] <= v:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo)
    return out

def __seeds(random_state: int, k: int) -> list[int]:
    """The trees' seeds: randint(0, 2^31 - 1) of RandomState(random_state)
    per tree (scikit-learn's _set_random_states).

    random_state: the forest's seed.
    k: the count.
    returns: the seeds.
    """
    var r = np_random_state(random_state)
    var out: list[int] = []
    for i in range(k):
        out.append(r.randint(0, 2147483647))
    return out

def __mean_importances(trees: list[Tree], m: int, normalize_each: bool) -> list[float]:
    """The ensemble's importances: the mean over the trees that split of
    each tree's importances, normalized to sum 1.

    trees: the trees.
    m: the feature count.
    normalize_each: average the trees' normalized importances (forests)
        rather than their raw ones (boosting).
    returns: one importance per feature.
    """
    var acc: list[float] = []
    for j in range(m):
        acc.append(0.0)
    var k = 0
    for t in trees:
        if t.left.len() <= 1:
            continue
        k += 1
        var imp = __raw_importances(t, m)
        if normalize_each:
            imp = feature_importances(t, m)
        for j in range(m):
            acc[j] = acc[j] + imp[j]
    var tot = 0.0
    for j in range(m):
        tot += acc[j]
    if tot > 0.0:
        for j in range(m):
            acc[j] = acc[j] / tot
    return acc

def __raw_importances(t: Tree, m: int) -> list[float]:
    """A tree's importances divided by the root's weight, not normalized.

    t: the tree.
    m: the feature count.
    returns: one value per feature.
    """
    var imp: list[float] = []
    for j in range(m):
        imp.append(0.0)
    for node in range(t.left.len()):
        var l = t.left[node]
        if l < 0:
            continue
        var rr = t.right[node]
        var inner = fma(
            t.weighted_n_node_samples[node],
            t.impurity[node],
            -(t.weighted_n_node_samples[l] * t.impurity[l]),
        )
        imp[t.feature[node]] = imp[t.feature[node]] + fma(-t.weighted_n_node_samples[rr], t.impurity[rr], inner)
    for j in range(m):
        imp[j] = imp[j] / t.weighted_n_node_samples[0]
    return imp

# ---------------------------------------------------------------- random forests

@clone
class RandomForestClassifier:
    """A random forest of classification trees (scikit-learn's
    RandomForestClassifier): the trees' class proportions averaged.

    n_estimators: the trees.
    criterion: "gini" or "entropy".
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("sqrt", "log2", "all",
        an integer or a fraction).
    bootstrap: grow each tree on a bootstrap sample.
    max_samples: the bootstrap sample's size (0: n).
    oob_score: compute the out-of-bag accuracy.
    random_state: the seed.
    trees: the fitted trees.
    classes: the fitted classes, sorted.
    feature_importances: the fitted importances.
    oob_score_value: the out-of-bag accuracy (NaN unless oob_score).
    oob_decision: each sample's out-of-bag class probabilities (zeros
        for a sample in every bootstrap sample, as scikit-learn's).
    n_features_in: the fitted feature count.
    """
    n_estimators: int = 100
    criterion: str = "gini"
    max_depth: int = (-1)
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = "sqrt"
    bootstrap: bool = true
    max_samples: int = 0
    oob_score: bool = false
    random_state: int = 0
    trees: list[Tree] = []
    classes: list[float] = []
    feature_importances: list[float] = []
    oob_score_value: float = nan
    oob_decision: list[list[float]] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Grow the forest.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, or a bad parameter.
        """
        check_xy(x, y, "RandomForestClassifier")
        self.__fit(x, y, [])

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Grow the forest with sample weights (as scikit-learn's fit given
        sample weights: each bootstrap sample drawn in proportion to the
        weights; without bootstrap, the trees weighted).

        x: the samples.
        y: the class labels.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "RandomForestClassifier")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "RandomForestClassifier"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sw: list[float],
    ) throws ValueError:
        """Grow the forest, weighted when weights are given.

        x: the samples.
        y: the class labels.
        sw: the sample weights (empty: none).
        throws ValueError: a bad parameter.
        """
        if self.criterion != "gini" and self.criterion != "entropy":
            raise ValueError("RandomForestClassifier: unknown criterion " + self.criterion)
        if self.n_estimators < 1:
            raise ValueError("RandomForestClassifier: n_estimators must be at least 1")
        self.classes = unique(y)
        var k = self.classes.len()
        var yk: list[int] = []
        for i in range(len(y)):
            yk.append(class_index(self.classes, y[i]))
        var m = n_features(x)
        var p = TreeParams(
            self.criterion,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.min_impurity_decrease,
            resolve_max_features(self.max_features, m, false),
        )
        var xt = float32_t(x)
        var n_draw = len(x)
        if self.max_samples > 0:
            n_draw = self.max_samples
        var bs = self.bootstrap
        var grown = par_map(
            __seeds(self.random_state, self.n_estimators),
            lambda s: __grow(xt, yk, [], k, p, bs, n_draw, sw, s),
        )
        self.trees = []
        for g in grown:
            self.trees.append(g.tree.clone())
        self.feature_importances = __mean_importances(self.trees, m, true)
        self.n_features_in = m
        self.oob_score_value = nan
        self.oob_decision = []
        if self.oob_score and self.bootstrap:
            var n = len(x)
            var acc = zeros2(n, k)
            var seen: list[int] = []
            for i in range(n):
                seen.append(0)
            for g in grown:
                for i in range(n):
                    if g.in_bag[i] == 0:
                        var leaf = g.tree.apply(x, i)
                        for c in range(k):
                            acc[i, c] = acc[i, c] + g.tree.value[leaf][c]
                        seen[i] += 1
            # scikit-learn's _compute_oob_predictions: a sample never out of
            # bag counts once with zero probabilities (its class, the first)
            var right = 0
            for i in range(n):
                var row: list[float] = []
                var d = float(max(seen[i], 1))
                for c in range(k):
                    row.append(acc[i, c] / d)
                self.oob_decision.append(row.clone())
                var best = 0
                for c in range(1, k):
                    if row[c] > row[best]:
                        best = c
                if best == yk[i]:
                    right += 1
            self.oob_score_value = float(right) / float(n)

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The mean of the trees' class proportions.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "RandomForestClassifier")
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for t in self.trees:
            for i in range(len(x)):
                var leaf = t.apply(x, i)
                for c in range(k):
                    out[i, c] = out[i, c] + t.value[leaf][c]
        var nt = float(self.trees.len())
        for i in range(len(x)):
            for c in range(k):
                out[i, c] = out[i, c] / nt
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class (the first on a tie).

        x: the samples.
        returns: the labels.
        throws ValueError: another feature count, or not fitted.
        """
        var p = self.predict_proba(x)
        var out = zeros(len(x))
        for i in range(len(x)):
            var best = 0
            for c in range(1, self.classes.len()):
                if p[i, c] > p[i, best]:
                    best = c
            out[i] = self.classes[best]
        return out

@clone
class RandomForestRegressor:
    """A random forest of regression trees (scikit-learn's
    RandomForestRegressor): the trees' predictions averaged.

    n_estimators: the trees.
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("all", "sqrt", "log2",
        an integer or a fraction).
    bootstrap: grow each tree on a bootstrap sample.
    max_samples: the bootstrap sample's size (0: n).
    oob_score: compute the out-of-bag R².
    random_state: the seed.
    trees: the fitted trees.
    feature_importances: the fitted importances.
    oob_score_value: the out-of-bag R² (NaN unless oob_score).
    oob_prediction: each sample's out-of-bag prediction (0 for a sample
        in every bootstrap sample, as scikit-learn's).
    n_features_in: the fitted feature count.
    """
    n_estimators: int = 100
    max_depth: int = (-1)
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = "all"
    bootstrap: bool = true
    max_samples: int = 0
    oob_score: bool = false
    random_state: int = 0
    trees: list[Tree] = []
    feature_importances: list[float] = []
    oob_score_value: float = nan
    oob_prediction: list[float] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Grow the forest.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or a bad parameter.
        """
        check_xy(x, y, "RandomForestRegressor")
        self.__fit(x, y, [])

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Grow the forest with sample weights (as the classifier's).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "RandomForestRegressor")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "RandomForestRegressor"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sw: list[float],
    ) throws ValueError:
        """Grow the forest, weighted when weights are given.

        x: the samples.
        y: the targets.
        sw: the sample weights (empty: none).
        throws ValueError: a bad parameter.
        """
        if self.n_estimators < 1:
            raise ValueError("RandomForestRegressor: n_estimators must be at least 1")
        var yr: list[float] = []
        for i in range(len(y)):
            yr.append(y[i])
        var m = n_features(x)
        var p = TreeParams(
            "squared_error",
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.min_impurity_decrease,
            resolve_max_features(self.max_features, m, true),
        )
        var xt = float32_t(x)
        var n_draw = len(x)
        if self.max_samples > 0:
            n_draw = self.max_samples
        var bs = self.bootstrap
        var grown = par_map(
            __seeds(self.random_state, self.n_estimators),
            lambda s: __grow(xt, [], yr, 0, p, bs, n_draw, sw, s),
        )
        self.trees = []
        for g in grown:
            self.trees.append(g.tree.clone())
        self.feature_importances = __mean_importances(self.trees, m, true)
        self.n_features_in = m
        self.oob_score_value = nan
        self.oob_prediction = []
        if self.oob_score and self.bootstrap:
            var n = len(x)
            var acc: list[float] = []
            var seen: list[int] = []
            for i in range(n):
                acc.append(0.0)
                seen.append(0)
            for g in grown:
                for i in range(n):
                    if g.in_bag[i] == 0:
                        acc[i] = acc[i] + g.tree.value[g.tree.apply(x, i)][0]
                        seen[i] += 1
            # a sample never out of bag predicts 0 (_compute_oob_predictions)
            var ym = 0.0
            for i in range(n):
                self.oob_prediction.append(acc[i] / float(max(seen[i], 1)))
                ym += y[i]
            ym = ym / float(n)
            var res = 0.0
            var tot = 0.0
            for i in range(n):
                res += (y[i] - self.oob_prediction[i]) * (y[i] - self.oob_prediction[i])
                tot += (y[i] - ym) * (y[i] - ym)
            self.oob_score_value = 1.0 - res / tot

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The mean of the trees' predictions.

        x: the samples.
        returns: the predictions.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "RandomForestRegressor")
        var out = zeros(len(x))
        for t in self.trees:
            for i in range(len(x)):
                out[i] = out[i] + t.value[t.apply(x, i)][0]
        for i in range(len(x)):
            out[i] = out[i] / float(self.trees.len())
        return out

# ---------------------------------------------------------------- gradient boosting

def __sigmoid(z: float) -> float:
    """1 / (1 + exp(-z)), without overflow.

    z: the argument.
    returns: the value.
    """
    if z >= 0.0:
        return 1.0 / (1.0 + exp(-z))
    var e = exp(z)
    return e / (1.0 + e)

def __binomial_gradient(y: float, raw: float) -> float:
    """expit(raw) - y, as scikit-learn's cgradient_half_binomial computes
    it.

    y: the target, 0 or 1.
    raw: the raw prediction.
    returns: the gradient.
    """
    if raw > -37.0:
        var e = exp(-raw)
        return ((1.0 - y) - y * e) / (1.0 + e)
    return exp(raw) - y

def __logit(p: float) -> float:
    """log(p / (1 - p)), as SciPy's logit computes it (log1p near 1/2).

    p: the probability.
    returns: the log-odds.
    """
    if p < 0.3 or p > 0.65:
        return log(p / (1.0 - p))
    var s = 2.0 * (p - 0.5)
    return log1p(s) - log1p(-s)

def __safe_divide(num: float, den: float) -> float:
    """num / den, 0 when |den| < 1e-150 (scikit-learn's _safe_divide).

    num: the numerator.
    den: the denominator.
    returns: the ratio.
    """
    if fabs(den) < 1e-150:
        return 0.0
    return num / den

def __in_bag(n: int, subsample: float, r: var NpRandomState) -> list[float]:
    """The stage's sample mask as weights (scikit-learn's
    _random_sample_mask): max(1, int(subsample n)) samples kept by
    sequential selection on uniform draws, 1.0 in, 0.0 out (all in, and
    nothing drawn, when subsample is 1).

    n: the sample count.
    subsample: the share kept.
    r: the boosting's RandomState.
    returns: the mask.
    """
    var out: list[float] = []
    if subsample >= 1.0:
        for i in range(n):
            out.append(1.0)
        return out
    var k = max(1, int(subsample * float(n)))
    var u: list[float] = []
    for i in range(n):
        u.append(r.random_sample())
    var bagged = 0
    for i in range(n):
        if u[i] * float(n - i) < float(k - bagged):
            out.append(1.0)
            bagged += 1
        else:
            out.append(0.0)
    return out

class __Boosted:
    """The stages of a boosting fit.

    trees: one list of trees per class column (one column for
        regression and two classes).
    init: the initial raw prediction per column.
    """
    trees: list[list[Tree]]
    init: list[float]

def __boost(
    x: ndarray[float, 2],
    y: list[float],
    yk: list[int],
    k: int,
    loss: str,
    n_estimators: int,
    learning_rate: float,
    p: TreeParams,
    subsample: float,
    random_state: int,
    sw: list[float],
) -> __Boosted:
    """scikit-learn's gradient boosting fit: the (weighted) prior as the
    initial raw prediction, then per stage and column a squared-error
    tree on the negative gradient (weighted by the sample weights times
    the stage's subsample mask), its leaves set by the loss's weighted
    Newton step over the in-bag samples, added times the learning rate.

    x: the samples.
    y: the targets (regression), or 0/1 (two classes).
    yk: the class indices (more than two classes).
    k: the classes (0: regression; 2: binary).
    loss: "squared_error", "log_loss".
    n_estimators: the stages.
    learning_rate: the shrinkage.
    p: the tree parameters.
    subsample: the share of samples per stage.
    random_state: the seed.
    sw: the sample weights (ones when unweighted, as scikit-learn's).
    returns: the stages.
    """
    var n = len(x)
    var xt = float32_t(x)
    # every stage's tree splits the same samples: their orders sorted once
    var pre = presort(xt, n)
    var cols = 1
    if k > 2:
        cols = k
    var raw = zeros2(n, cols)
    var init: list[float] = []
    if k == 0:
        # DummyRegressor's (weighted) mean: NumPy's pairwise sums
        var yw: list[float] = []
        for i in range(n):
            yw.append(y[i] * sw[i])
        init.append(np_sum(yw) / np_sum(sw))
    elif k == 2:
        # DummyClassifier's prior: the class weights (bincount), normalized
        var c0 = 0.0
        var c1 = 0.0
        for i in range(n):
            if y[i] == 1.0:
                c1 += sw[i]
            else:
                c0 += sw[i]
        var pr = c1 / (c0 + c1)
        var eps = 2.220446049250313e-16
        if pr < eps:
            pr = eps
        if pr > 1.0 - eps:
            pr = 1.0 - eps
        init.append(__logit(pr))
    else:
        var cnt: list[float] = []
        for c in range(k):
            cnt.append(0.0)
        for i in range(n):
            cnt[yk[i]] = cnt[yk[i]] + sw[i]
        var tot = 0.0
        for c in range(k):
            tot += cnt[c]
        # the symmetric multinomial logit: log(p / gmean(p))
        var lm = 0.0
        var ps: list[float] = []
        for c in range(k):
            var pr = cnt[c] / tot
            var eps = 2.220446049250313e-16
            if pr < eps:
                pr = eps
            if pr > 1.0 - eps:
                pr = 1.0 - eps
            ps.append(pr)
            lm += log(pr)
        var gm = exp(lm / float(k))
        for c in range(k):
            init.append(log(ps[c] / gm))
    for i in range(n):
        for c in range(cols):
            raw[i, c] = init[c]
    var trees: list[list[Tree]] = []
    for c in range(cols):
        trees.append([])
    var r = np_random_state(random_state)
    for stage in range(n_estimators):
        var mask = __in_bag(n, subsample, r)
        var w: list[float] = []
        for i in range(n):
            w.append(sw[i] * mask[i])
        # the negative gradients of the stage, every column at once
        var negg = zeros2(n, cols)
        for i in range(n):
            if k == 0:
                negg[i, 0] = y[i] - raw[i, 0]
            elif k == 2:
                negg[i, 0] = -__binomial_gradient(y[i], raw[i, 0])
            else:
                var zmax = -inf
                for c in range(cols):
                    if raw[i, c] > zmax:
                        zmax = raw[i, c]
                var se = 0.0
                for c in range(cols):
                    se += exp(raw[i, c] - zmax)
                for c in range(cols):
                    var pc = exp(raw[i, c] - zmax) / se
                    var yc = 0.0
                    if yk[i] == c:
                        yc = 1.0
                    negg[i, c] = yc - pc
        for c in range(cols):
            var g: list[float] = []
            for i in range(n):
                g.append(negg[i, c])
            var tr_rng = splitter_rng(r)
            var t = build_tree(xt, [], g, w, 0, p, tr_rng, pre)
            if k != 0:
                # the Newton step per leaf over the in-bag samples, as
                # np.average computes it (pairwise sums, in sample order)
                var nodes = t.left.len()
                var num: list[list[float]] = []
                var den: list[list[float]] = []
                var wl: list[list[float]] = []
                for node in range(nodes):
                    num.append([])
                    den.append([])
                    wl.append([])
                var leaves: list[int] = []
                for i in range(n):
                    var leaf = t.apply(x, i)
                    leaves.append(leaf)
                    if mask[i] == 0.0:
                        continue
                    var yc = y[i]
                    if k > 2:
                        yc = 0.0
                        if yk[i] == c:
                            yc = 1.0
                    var prob = yc - g[i]
                    num[leaf].append(g[i] * w[i])
                    den[leaf].append(prob * (1.0 - prob) * w[i])
                    wl[leaf].append(w[i])
                var factor = 1.0
                if k > 2:
                    factor = float(k - 1) / float(k)
                for node in range(nodes):
                    if t.left[node] < 0:
                        var nu = 0.0
                        var de = 0.0
                        if wl[node].len() > 0:
                            var tw = np_sum(wl[node])
                            if tw > 0.0:
                                nu = np_sum(num[node]) / tw
                                de = np_sum(den[node]) / tw
                        if k > 2:
                            nu = nu * factor
                        t.value[node] = [__safe_divide(nu, de)]
                for i in range(n):
                    raw[i, c] = raw[i, c] + learning_rate * t.value[leaves[i]][0]
            else:
                for i in range(n):
                    raw[i, c] = raw[i, c] + learning_rate * t.value[t.apply(x, i)][0]
            trees[c].append(t)
    return __Boosted(trees, init)

def __raw_predict(
    b_trees: list[list[Tree]],
    init: list[float],
    learning_rate: float,
    x: ndarray[float, 2],
) -> ndarray[float, 2]:
    """The raw predictions of boosted stages.

    b_trees: the trees per column.
    init: the initial raw prediction per column.
    learning_rate: the shrinkage.
    x: the samples.
    returns: one column per tree column.
    """
    var cols = b_trees.len()
    var out = zeros2(len(x), cols)
    for i in range(len(x)):
        for c in range(cols):
            var s = init[c]
            for t in b_trees[c]:
                s += learning_rate * t.value[t.apply(x, i)][0]
            out[i, c] = s
    return out

@clone
class GradientBoostingRegressor:
    """Gradient boosting of regression trees on the squared error
    (scikit-learn's GradientBoostingRegressor): the mean, then
    n_estimators trees on the residuals, shrunk by learning_rate.

    n_estimators: the stages.
    learning_rate: the shrinkage.
    max_depth: each tree's depth.
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("all", "sqrt", "log2",
        an integer or a fraction).
    subsample: the share of samples each stage fits (stochastic
        boosting below 1).
    random_state: the seed.
    trees: the fitted trees, one per stage.
    init: the fitted initial prediction.
    feature_importances: the fitted importances.
    n_features_in: the fitted feature count.
    """
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = "all"
    subsample: float = 1.0
    random_state: int = 0
    trees: list[list[Tree]] = []
    init: list[float] = []
    feature_importances: list[float] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the stages.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or a bad parameter.
        """
        check_xy(x, y, "GradientBoostingRegressor")
        self.__fit(x, y, ones(len(x)))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the stages with sample weights (as scikit-learn's fit given
        sample weights: the weighted prior, the trees weighted, the leaves'
        Newton steps weighted).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "GradientBoostingRegressor")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "GradientBoostingRegressor"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sw: list[float],
    ) throws ValueError:
        """Fit the stages with weights.

        x: the samples.
        y: the targets.
        sw: the sample weights.
        throws ValueError: a bad parameter.
        """
        if self.subsample <= 0.0 or self.subsample > 1.0:
            raise ValueError("GradientBoostingRegressor: subsample must be in (0, 1]")
        var m = n_features(x)
        var p = TreeParams(
            "squared_error",
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.min_impurity_decrease,
            resolve_max_features(self.max_features, m, true),
        )
        var yr: list[float] = []
        for i in range(len(y)):
            yr.append(y[i])
        var b = __boost(
            x,
            yr,
            [],
            0,
            "squared_error",
            self.n_estimators,
            self.learning_rate,
            p,
            self.subsample,
            self.random_state,
            sw,
        )
        self.trees = b.trees.clone()
        self.init = b.init.clone()
        self.feature_importances = __mean_importances(self.trees[0], m, false)
        self.n_features_in = m

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: the predictions.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "GradientBoostingRegressor")
        var raw = __raw_predict(self.trees, self.init, self.learning_rate, x)
        var out = zeros(len(x))
        for i in range(len(x)):
            out[i] = raw[i, 0]
        return out

@clone
class GradientBoostingClassifier:
    """Gradient boosting of regression trees on the log-loss
    (scikit-learn's GradientBoostingClassifier): the log-odds of the
    class priors, then per stage one tree (two classes) or one per class
    on the negative gradient, each leaf a Newton step.

    n_estimators: the stages.
    learning_rate: the shrinkage.
    max_depth: each tree's depth.
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("all", "sqrt", "log2",
        an integer or a fraction).
    subsample: the share of samples each stage fits.
    random_state: the seed.
    trees: the fitted trees, per class column then stage.
    init: the fitted initial raw predictions.
    classes: the fitted classes, sorted.
    feature_importances: the fitted importances.
    n_features_in: the fitted feature count.
    """
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = "all"
    subsample: float = 1.0
    random_state: int = 0
    trees: list[list[Tree]] = []
    init: list[float] = []
    classes: list[float] = []
    feature_importances: list[float] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the stages.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, one class, or a bad
            parameter.
        """
        check_xy(x, y, "GradientBoostingClassifier")
        self.__fit(x, y, ones(len(x)))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the stages with sample weights (as scikit-learn's fit given
        sample weights: the weighted prior, the trees weighted, the leaves'
        Newton steps weighted).

        x: the samples.
        y: the class labels.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "GradientBoostingClassifier")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "GradientBoostingClassifier"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sw: list[float],
    ) throws ValueError:
        """Fit the stages with weights.

        x: the samples.
        y: the class labels.
        sw: the sample weights.
        throws ValueError: a bad parameter.
        """
        if self.subsample <= 0.0 or self.subsample > 1.0:
            raise ValueError("GradientBoostingClassifier: subsample must be in (0, 1]")
        self.classes = unique(y)
        var k = self.classes.len()
        if k < 2:
            raise ValueError("GradientBoostingClassifier: needs at least two classes")
        var m = n_features(x)
        var p = TreeParams(
            "squared_error",
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.min_impurity_decrease,
            resolve_max_features(self.max_features, m, true),
        )
        var y01: list[float] = []
        var yk: list[int] = []
        for i in range(len(y)):
            var c = class_index(self.classes, y[i])
            yk.append(c)
            y01.append(float(c))
        var b = __boost(
            x,
            y01,
            yk,
            k,
            "log_loss",
            self.n_estimators,
            self.learning_rate,
            p,
            self.subsample,
            self.random_state,
            sw,
        )
        self.trees = b.trees.clone()
        self.init = b.init.clone()
        var all: list[Tree] = []
        for col in self.trees:
            for t in col:
                all.append(t.clone())
        self.feature_importances = __mean_importances(all, m, false)
        self.n_features_in = m

    def decision_function(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The raw predictions: one column (the log-odds) for two classes,
        one per class for more.

        x: the samples.
        returns: the scores.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "GradientBoostingClassifier")
        return __raw_predict(self.trees, self.init, self.learning_rate, x)

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The class probabilities.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        var raw = self.decision_function(x)
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            if k == 2:
                var pr = __sigmoid(raw[i, 0])
                out[i, 0] = 1.0 - pr
                out[i, 1] = pr
            else:
                var zmax = -inf
                for c in range(k):
                    if raw[i, c] > zmax:
                        zmax = raw[i, c]
                var s = 0.0
                for c in range(k):
                    s += exp(raw[i, c] - zmax)
                for c in range(k):
                    out[i, c] = exp(raw[i, c] - zmax) / s
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class.

        x: the samples.
        returns: the labels.
        throws ValueError: another feature count, or not fitted.
        """
        var pr = self.predict_proba(x)
        var out = zeros(len(x))
        for i in range(len(x)):
            var best = 0
            for c in range(1, self.classes.len()):
                if pr[i, c] > pr[i, best]:
                    best = c
            out[i] = self.classes[best]
        return out
