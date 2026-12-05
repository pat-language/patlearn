"""patlearn.linear_model: linear and logistic regression, ridge, lasso
and elastic net, as scikit-learn's sklearn.linear_model.

The penalized least squares follow scikit-learn's objective
1 / (2 n) ||y - X w - b||^2 + alpha l1_ratio ||w||_1
+ alpha (1 - l1_ratio) / 2 ||w||^2, solved by its coordinate descent
(cd_fast.enet_coordinate_descent: cyclic, gap-safe screening, the
duality gap against tol ||y||^2). The intercept is never penalized:
X and y are centered first.
"""

from base import Estimator, Classifier, check_xy, check_sample_weight, ones, np_sum, check_features, n_features, zeros, zeros2, vec, mat, col_means, transpose, xt_y, x_w, cholesky_solve, lstsq, gram, unique, class_index, take_rows, take
from model_selection import Fold, kfold
from optimize import lbfgs, ValueGrad

# ---------------------------------------------------------------- shared

class Centered:
    """X and y centered by their means.

    x: the centered samples.
    y: the centered targets.
    x_mean: the column means.
    y_mean: the target mean.
    """
    x: ndarray[float, 2]
    y: ndarray[float, 1]
    x_mean: list[float]
    y_mean: float

def __center(x: ndarray[float, 2], y: ndarray[float, 1], fit_intercept: bool) -> Centered:
    """Center X and y (when fitting an intercept).

    x: the samples.
    y: the targets.
    fit_intercept: center (else the means are 0).
    returns: the centered data.
    """
    var m = n_features(x)
    var xm: list[float] = []
    for j in range(m):
        xm.append(0.0)
    var ym = 0.0
    if not fit_intercept:
        return Centered(x.clone(), y.clone(), xm, ym)
    var means = col_means(x)
    for j in range(m):
        xm[j] = means[j]
    ym = y.mean()
    var xc = x.clone()
    for i in range(len(x)):
        for j in range(m):
            xc[i, j] = x[i, j] - xm[j]
    var yc = y.clone()
    for i in range(len(y)):
        yc[i] = y[i] - ym
    return Centered(xc, yc, xm, ym)

def __center_weighted(
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    sw: list[float],
    fit_intercept: bool,
) -> Centered:
    """Center X and y by their weighted means (np.average: the column sums
    row by row, the target's pairwise, over the weights' pairwise sum),
    then scale each row by the square root of its weight (scikit-learn's
    _preprocess_data and _rescale_data): least squares on the result is
    the weighted least squares.

    x: the samples.
    y: the targets.
    sw: the sample weights.
    fit_intercept: center (else the means are 0).
    returns: the centered, rescaled data.
    """
    var n = len(x)
    var m = n_features(x)
    var xm: list[float] = []
    for j in range(m):
        xm.append(0.0)
    var ym = 0.0
    if fit_intercept:
        var tw = np_sum(sw)
        for i in range(n):
            for j in range(m):
                xm[j] = xm[j] + x[i, j] * sw[i]
        for j in range(m):
            xm[j] = xm[j] / tw
        var yw: list[float] = []
        for i in range(n):
            yw.append(y[i] * sw[i])
        ym = np_sum(yw) / tw
    var xc = x.clone()
    var yc = y.clone()
    for i in range(n):
        var r = sqrt(sw[i])
        for j in range(m):
            xc[i, j] = (x[i, j] - xm[j]) * r
        yc[i] = (y[i] - ym) * r
    return Centered(xc, yc, xm, ym)

def __predict_linear(
    x: ndarray[float, 2],
    coef: list[float],
    intercept: float,
) -> ndarray[float, 1]:
    """X w + b.

    x: the samples.
    coef: the weights.
    intercept: b.
    returns: the predictions.
    """
    var out = zeros(len(x))
    for i in range(len(x)):
        var s = intercept
        for j in range(coef.len()):
            s += x[i, j] * coef[j]
        out[i] = s
    return out

def __intercept(c: Centered, coef: list[float], fit_intercept: bool) -> float:
    """The intercept of centered coefficients: y_mean - x_mean . w.

    c: the centered data.
    coef: the weights.
    fit_intercept: an intercept is fitted (else 0).
    returns: the intercept.
    """
    if not fit_intercept:
        return 0.0
    var s = c.y_mean
    for j in range(coef.len()):
        s -= c.x_mean[j] * coef[j]
    return s

# ---------------------------------------------------------------- least squares

@clone
class LinearRegression:
    """Ordinary least squares (Householder QR; the minimum-norm solution
    when X is rank deficient, as LAPACK's gelsd).

    fit_intercept: fit an intercept.
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_features_in: the fitted feature count.
    """
    fit_intercept: bool = true
    coef: list[float] = []
    intercept: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the weights.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ.
        """
        check_xy(x, y, "LinearRegression")
        self.__solve(x, __center(x, y, self.fit_intercept))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the weights by weighted least squares (scikit-learn's fit
        with sample_weight: weighted centering, rows scaled by the
        square roots of the weights).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, or bad weights.
        """
        check_xy(x, y, "LinearRegression")
        var sw = check_sample_weight(sample_weight, len(x), "LinearRegression")
        self.__solve(x, __center_weighted(x, y, sw, self.fit_intercept))

    def __solve(var self, x: ndarray[float, 2], c: Centered):
        """Solve the centered problem.

        x: the samples.
        c: the centered (and rescaled) data.
        """
        var w = lstsq(c.x, c.y)
        self.coef = []
        for j in range(len(w)):
            self.coef.append(w[j])
        self.intercept = __intercept(c, self.coef, self.fit_intercept)
        self.n_features_in = n_features(x)

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "LinearRegression")
        return __predict_linear(x, self.coef, self.intercept)

@clone
class Ridge:
    """Least squares with an L2 penalty: ||y - X w - b||^2 + alpha
    ||w||^2, solved by Cholesky on X^T X + alpha I, or on X X^T + alpha I
    when features outnumber samples (scikit-learn's cholesky solver).

    alpha: the penalty.
    fit_intercept: fit an intercept.
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_features_in: the fitted feature count.
    """
    alpha: float = 1.0
    fit_intercept: bool = true
    coef: list[float] = []
    intercept: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the weights.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or alpha < 0.
        """
        check_xy(x, y, "Ridge")
        self.__solve(x, __center(x, y, self.fit_intercept))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the weights with sample weights: sum_i w_i (y_i - x_i w -
        b)^2 + alpha ||w||^2 (scikit-learn's weighted centering and
        square-root rescaling).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or alpha < 0.
        """
        check_xy(x, y, "Ridge")
        var sw = check_sample_weight(sample_weight, len(x), "Ridge")
        self.__solve(x, __center_weighted(x, y, sw, self.fit_intercept))

    def __solve(var self, x: ndarray[float, 2], c: Centered) throws ValueError:
        """Solve the centered problem.

        x: the samples.
        c: the centered (and rescaled) data.
        throws ValueError: alpha < 0.
        """
        if self.alpha < 0.0:
            raise ValueError("Ridge: alpha must be at least 0")
        var n = len(x)
        var m = n_features(x)
        self.coef = []
        if m > n:
            # the dual: (X X^T + alpha I) d = y, w = X^T d
            var k = matmul(c.x, transpose(c.x))
            for i in range(n):
                k[i, i] = k[i, i] + self.alpha
            var d = cholesky_solve(k, c.y)
            var w = xt_y(c.x, d)
            for j in range(m):
                self.coef.append(w[j])
        else:
            var g = gram(c.x)
            for j in range(m):
                g[j, j] = g[j, j] + self.alpha
            var w = cholesky_solve(g, xt_y(c.x, c.y))
            for j in range(m):
                self.coef.append(w[j])
        self.intercept = __intercept(c, self.coef, self.fit_intercept)
        self.n_features_in = m

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "Ridge")
        return __predict_linear(x, self.coef, self.intercept)

# ---------------------------------------------------------------- coordinate descent

class Cd:
    """A coordinate descent's result.

    w: the weights.
    gap: the final duality gap.
    tol: the gap tolerance (tol ||y||^2).
    n_iter: the passes made.
    """
    w: list[float]
    gap: float
    tol: float
    n_iter: int

class __Gap:
    """A duality gap and the dual norm of X^T R - beta w.

    gap: the gap.
    dual_norm: the norm.
    """
    gap: float
    dual_norm: float

def __gap(
    xt: ndarray[float, 2],
    y: ndarray[float, 1],
    r: ndarray[float, 1],
    w: list[float],
    alpha: float,
    beta: float,
    xta: var list[float],
) -> __Gap:
    """cd_fast.gap_enet: the duality gap of the elastic net at w (XtA
    left in xta).

    xt: X transposed (features x samples).
    y: the targets.
    r: the residuals y - X w.
    w: the weights.
    alpha: the L1 penalty (times n).
    beta: the L2 penalty (times n).
    xta: X^T R - beta w, out.
    returns: the gap and the dual norm.
    """
    var n = len(y)
    var m = w.len()
    var wl2 = 0.0
    if beta > 0.0:
        for j in range(m):
            wl2 += w[j] * w[j]
    var rn2 = 0.0
    var ry = 0.0
    for i in range(n):
        rn2 += r[i] * r[i]
        ry += r[i] * y[i]
    for j in range(m):
        var s = 0.0
        for i in range(n):
            s += xt[j, i] * r[i]
        xta[j] = s - beta * w[j]
    if alpha == 0.0:
        var dn = 0.0
        for j in range(m):
            dn += xta[j] * xta[j]
        if beta == 0.0:
            return __Gap(dn, dn)
        return __Gap(rn2 + 0.5 * beta * wl2 - ry + 1.0 / (2.0 * beta) * dn, dn)
    var dn = 0.0
    var wl1 = 0.0
    for j in range(m):
        if fabs(xta[j]) > dn:
            dn = fabs(xta[j])
        wl1 += fabs(w[j])
    var primal = 0.5 * (rn2 + beta * wl2) + alpha * wl1
    var scale = 1.0
    if dn > alpha:
        scale = alpha / dn
    var dual = -0.5 * (scale * scale) * (rn2 + beta * wl2) + scale * ry
    return __Gap(primal - dual, dn)

def enet_cd(
    xt: ndarray[float, 2],
    y: ndarray[float, 1],
    w0: list[float],
    alpha: float,
    beta: float,
    max_iter: int,
    tol: float,
) -> Cd:
    """Elastic-net coordinate descent (scikit-learn's
    cd_fast.enet_coordinate_descent, cyclic, with screening):
    minimizes 1/2 ||y - X w||^2 + alpha ||w||_1 + beta / 2 ||w||^2.

    xt: X transposed (features x samples), centered as wanted.
    y: the targets.
    w0: the starting weights.
    alpha: the L1 penalty.
    beta: the L2 penalty.
    max_iter: the most passes.
    tol: the tolerance (on the gap, times ||y||^2; on the largest
        update relative to the largest weight).
    returns: the weights and the convergence record.
    """
    var m = len(xt)
    var n = len(y)
    var w = w0.clone()
    var norm2: list[float] = []
    for j in range(m):
        var s = 0.0
        for i in range(n):
            s += xt[j, i] * xt[j, i]
        norm2.append(s)
    var r = y.clone()
    for j in range(m):
        if w[j] != 0.0:
            for i in range(n):
                r[i] = r[i] - xt[j, i] * w[j]
    var dw_tol = tol
    var yy = 0.0
    for i in range(n):
        yy += y[i] * y[i]
    var gtol = tol * yy
    var xta: list[float] = []
    for j in range(m):
        xta.append(0.0)
    var screening = alpha != 0.0
    var g = __gap(xt, y, r, w, alpha, beta, xta)
    if g.gap <= gtol:
        return Cd(w, g.gap, gtol, 0)
    var active: list[int] = []
    var excluded: list[bool] = []
    for j in range(m):
        active.append(j)
        excluded.append(false)
    if screening:
        __screen(xt, r, w, norm2, xta, g, alpha, beta, active, excluded)
    var it = 0
    while it < max_iter:
        var w_max = 0.0
        var dw_max = 0.0
        for f in range(active.len()):
            var j = active[f]
            if norm2[j] == 0.0:
                continue
            var wj = w[j]
            var tmp = 0.0
            for i in range(n):
                tmp += xt[j, i] * r[i]
            tmp = tmp + wj * norm2[j]
            var mag = fabs(tmp) - alpha
            if mag < 0.0:
                mag = 0.0
            var sg = 0.0
            if tmp > 0.0:
                sg = 1.0
            elif tmp < 0.0:
                sg = -1.0
            w[j] = sg * mag / (norm2[j] + beta)
            if w[j] != wj:
                var d = wj - w[j]
                for i in range(n):
                    r[i] = r[i] + d * xt[j, i]
            var dwj = fabs(w[j] - wj)
            if dwj > dw_max:
                dw_max = dwj
            if fabs(w[j]) > w_max:
                w_max = fabs(w[j])
        if w_max == 0.0 or dw_max / w_max <= dw_tol or it == max_iter - 1:
            g = __gap(xt, y, r, w, alpha, beta, xta)
            if g.gap <= gtol:
                return Cd(w, g.gap, gtol, it + 1)
            if screening:
                __screen(xt, r, w, norm2, xta, g, alpha, beta, active, excluded)
        it += 1
    return Cd(w, g.gap, gtol, max_iter)

def __screen(
    xt: ndarray[float, 2],
    r: var ndarray[float, 1],
    w: var list[float],
    norm2: list[float],
    xta: list[float],
    g: __Gap,
    alpha: float,
    beta: float,
    active: var list[int],
    excluded: var list[bool],
):
    """Gap-safe screening (cd_fast): drop the features whose weight is
    provably 0 at the optimum, zeroing their weight.

    xt: X transposed.
    r: the residuals, updated.
    w: the weights, updated.
    norm2: the squared column norms.
    xta: X^T R - beta w.
    g: the gap and the dual norm.
    alpha: the L1 penalty.
    beta: the L2 penalty.
    active: the features kept, out.
    excluded: the features dropped, updated.
    """
    var n = len(r)
    active.clear()
    var bound = sqrt(2.0 * g.gap) / alpha
    var den = alpha
    if g.dual_norm > den:
        den = g.dual_norm
    for j in range(xta.len()):
        if excluded[j]:
            continue
        if norm2[j] == 0.0:
            w[j] = 0.0
            excluded[j] = true
            continue
        var theta = xta[j] / den
        var dj = (1.0 - fabs(theta)) / sqrt(norm2[j] + beta)
        if dj <= bound:
            active.append(j)
            excluded[j] = false
        else:
            if w[j] != 0.0:
                for i in range(n):
                    r[i] = r[i] + w[j] * xt[j, i]
                w[j] = 0.0
            excluded[j] = true

@clone
class ElasticNet:
    """Least squares with L1 and L2 penalties: 1 / (2 n) ||y - X w -
    b||^2 + alpha l1_ratio ||w||_1 + alpha (1 - l1_ratio) / 2 ||w||^2, by
    coordinate descent.

    alpha: the penalty.
    l1_ratio: the L1 share of it (1: the lasso).
    fit_intercept: fit an intercept.
    max_iter: the most coordinate descent passes.
    tol: the tolerance (see enet_cd).
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_iter: the passes made.
    dual_gap: the final duality gap (divided by n).
    n_features_in: the fitted feature count.
    """
    alpha: float = 1.0
    l1_ratio: float = 0.5
    fit_intercept: bool = true
    max_iter: int = 1000
    tol: float = 0.0001
    coef: list[float] = []
    intercept: float = 0.0
    n_iter: int = 0
    dual_gap: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the weights.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or a penalty out of range.
        """
        check_xy(x, y, "ElasticNet")
        self.__solve(x, __center(x, y, self.fit_intercept))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the weights with sample weights: 1 / (2 n) sum_i w_i (y_i -
        x_i w - b)^2 + the penalty, the weights first rescaled to sum to n
        (scikit-learn's fit with sample_weight).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a penalty
            out of range.
        """
        check_xy(x, y, "ElasticNet")
        var sw = check_sample_weight(sample_weight, len(x), "ElasticNet")
        var scale = float(len(x)) / np_sum(sw)
        for i in range(sw.len()):
            sw[i] = sw[i] * scale
        self.__solve(x, __center_weighted(x, y, sw, self.fit_intercept))

    def __solve(var self, x: ndarray[float, 2], c: Centered) throws ValueError:
        """Solve the centered problem by coordinate descent.

        x: the samples.
        c: the centered (and rescaled) data.
        throws ValueError: a penalty out of range.
        """
        if self.alpha < 0.0 or self.l1_ratio < 0.0 or self.l1_ratio > 1.0:
            raise ValueError("ElasticNet: alpha >= 0 and l1_ratio in [0, 1]")
        var n = float(len(x))
        var w0: list[float] = []
        for j in range(n_features(x)):
            w0.append(0.0)
        var r = enet_cd(
            transpose(c.x),
            c.y,
            w0,
            self.alpha * self.l1_ratio * n,
            self.alpha * (1.0 - self.l1_ratio) * n,
            self.max_iter,
            self.tol,
        )
        self.coef = r.w.clone()
        self.intercept = __intercept(c, self.coef, self.fit_intercept)
        self.n_iter = r.n_iter
        self.dual_gap = r.gap / n
        self.n_features_in = n_features(x)

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "ElasticNet")
        return __predict_linear(x, self.coef, self.intercept)

@clone
class Lasso:
    """Least squares with an L1 penalty: 1 / (2 n) ||y - X w - b||^2 +
    alpha ||w||_1 (ElasticNet with l1_ratio 1).

    alpha: the penalty.
    fit_intercept: fit an intercept.
    max_iter: the most coordinate descent passes.
    tol: the tolerance (see enet_cd).
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_iter: the passes made.
    dual_gap: the final duality gap (divided by n).
    n_features_in: the fitted feature count.
    """
    alpha: float = 1.0
    fit_intercept: bool = true
    max_iter: int = 1000
    tol: float = 0.0001
    coef: list[float] = []
    intercept: float = 0.0
    n_iter: int = 0
    dual_gap: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the weights.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or alpha < 0.
        """
        var e = ElasticNet(
            alpha = self.alpha,
            l1_ratio = 1.0,
            fit_intercept = self.fit_intercept,
            max_iter = self.max_iter,
            tol = self.tol,
        )
        e.fit(x, y)
        self.__take(e)

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the weights with sample weights (ElasticNet.fit_weighted
        with l1_ratio 1).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or alpha < 0.
        """
        var e = ElasticNet(
            alpha = self.alpha,
            l1_ratio = 1.0,
            fit_intercept = self.fit_intercept,
            max_iter = self.max_iter,
            tol = self.tol,
        )
        e.fit_weighted(x, y, sample_weight)
        self.__take(e)

    def __take(var self, e: ElasticNet):
        """Copy an elastic net's fit.

        e: the fitted elastic net.
        """
        self.coef = e.coef.clone()
        self.intercept = e.intercept
        self.n_iter = e.n_iter
        self.dual_gap = e.dual_gap
        self.n_features_in = e.n_features_in

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "Lasso")
        return __predict_linear(x, self.coef, self.intercept)

# ---------------------------------------------------------------- cross-validated penalties

def alpha_grid(
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    l1_ratio: float = 1.0,
    n_alphas: int = 100,
    eps: float = 0.001,
    fit_intercept: bool = true,
) -> list[float]:
    """The penalties of a regularization path (scikit-learn's
    _alpha_grid): from alpha_max, the least alpha whose weights are all
    0, down to eps alpha_max, geometrically.

    x: the samples.
    y: the targets.
    l1_ratio: the L1 share.
    n_alphas: the count.
    eps: the smallest alpha over the largest.
    fit_intercept: center first.
    returns: the alphas, descending.
    """
    var c = __center(x, y, fit_intercept)
    var xy = xt_y(c.x, c.y)
    var big = 0.0
    for j in range(len(xy)):
        if fabs(xy[j]) > big:
            big = fabs(xy[j])
    var amax = big / (float(len(x)) * l1_ratio)
    var out: list[float] = []
    if amax <= 1e-15:
        for k in range(n_alphas):
            out.append(1e-15)
        return out
    var lo = log10(amax * eps)
    var hi = log10(amax)
    for k in range(n_alphas):
        var t = hi
        if n_alphas > 1:
            t = hi + (lo - hi) * float(k) / float(n_alphas - 1)
        out.append(10.0 ** t)
    return out

class PathResult:
    """A cross-validated regularization path.

    alphas: the penalties, descending.
    mse_path: per alpha, the mean squared error on each fold.
    mean_mse: per alpha, the mean over the folds.
    best_alpha: the alpha of the least mean error.
    """
    alphas: list[float] = []
    mse_path: list[list[float]] = []
    mean_mse: list[float] = []
    best_alpha: float = 0.0

def __fold_path(
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    f: Fold,
    alphas: list[float],
    l1_ratio: float,
    fit_intercept: bool,
    max_iter: int,
    tol: float,
) -> list[float]:
    """One fold's test MSE along the path (warm starts down the alphas).

    x: the samples.
    y: the targets.
    f: the fold.
    alphas: the penalties, descending.
    l1_ratio: the L1 share.
    fit_intercept: fit an intercept.
    max_iter: the most passes per alpha.
    tol: the tolerance.
    returns: the MSE per alpha.
    """
    var xtr = take_rows(x, f.train)
    var ytr = take(y, f.train)
    var xte = take_rows(x, f.test)
    var yte = take(y, f.test)
    var c = __center(xtr, ytr, fit_intercept)
    var xt = transpose(c.x)
    var n = float(len(xtr))
    var w: list[float] = []
    for j in range(n_features(x)):
        w.append(0.0)
    var out: list[float] = []
    for a in alphas:
        var r = enet_cd(xt, c.y, w, a * l1_ratio * n, a * (1.0 - l1_ratio) * n, max_iter, tol)
        w = r.w
        var b = __intercept(c, w, fit_intercept)
        var p = __predict_linear(xte, w, b)
        var s = 0.0
        for i in range(len(yte)):
            s += (yte[i] - p[i]) * (yte[i] - p[i])
        out.append(s / float(len(yte)))
    return out

def enet_path_cv(
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    cv: list[Fold],
    l1_ratio: float = 1.0,
    n_alphas: int = 100,
    eps: float = 0.001,
    fit_intercept: bool = true,
    max_iter: int = 1000,
    tol: float = 0.0001,
) -> PathResult:
    """The cross-validated elastic-net path: each fold's test MSE at
    every alpha of alpha_grid (the folds in parallel), and the alpha of
    the least mean.

    x: the samples.
    y: the targets.
    cv: the folds.
    l1_ratio: the L1 share.
    n_alphas: the alpha count.
    eps: the smallest alpha over the largest.
    fit_intercept: fit an intercept.
    max_iter: the most passes per alpha.
    tol: the tolerance.
    returns: the path.
    """
    var r = PathResult()
    r.alphas = alpha_grid(x, y, l1_ratio, n_alphas, eps, fit_intercept)
    var per = par_map(
        cv,
        lambda f: __fold_path(x, y, f, r.alphas, l1_ratio, fit_intercept, max_iter, tol),
    )
    var best = 0
    for k in range(r.alphas.len()):
        var row: list[float] = []
        var s = 0.0
        for p in per:
            row.append(p[k])
            s += p[k]
        r.mse_path.append(row)
        r.mean_mse.append(s / float(per.len()))
        if r.mean_mse[k] < r.mean_mse[best]:
            best = k
    r.best_alpha = r.alphas[best]
    return r

@clone
class LassoCV:
    """The lasso with alpha chosen by cross-validation (scikit-learn's
    LassoCV): the path of alpha_grid on k consecutive folds, the alpha of
    the least mean squared error, refitted on all samples.

    n_alphas: the alphas on the path.
    eps: the smallest alpha over the largest.
    cv: the fold count.
    fit_intercept: fit an intercept.
    max_iter: the most passes per alpha.
    tol: the tolerance.
    alpha: the chosen alpha.
    path: the cross-validated path.
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_features_in: the fitted feature count.
    """
    n_alphas: int = 100
    eps: float = 0.001
    cv: int = 5
    fit_intercept: bool = true
    max_iter: int = 1000
    tol: float = 0.0001
    alpha: float = 0.0
    path: PathResult = (PathResult())
    coef: list[float] = []
    intercept: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Choose alpha and fit.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or too few samples.
        """
        check_xy(x, y, "LassoCV")
        self.path = enet_path_cv(
            x,
            y,
            kfold(len(x), self.cv),
            1.0,
            self.n_alphas,
            self.eps,
            self.fit_intercept,
            self.max_iter,
            self.tol,
        )
        self.alpha = self.path.best_alpha
        var m = Lasso(
            alpha = self.alpha,
            fit_intercept = self.fit_intercept,
            max_iter = self.max_iter,
            tol = self.tol,
        )
        m.fit(x, y)
        self.coef = m.coef.clone()
        self.intercept = m.intercept
        self.n_features_in = m.n_features_in

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "LassoCV")
        return __predict_linear(x, self.coef, self.intercept)

@clone
class ElasticNetCV:
    """The elastic net with alpha (and l1_ratio among candidates) chosen
    by cross-validation (scikit-learn's ElasticNetCV).

    l1_ratios: the L1 shares tried.
    n_alphas: the alphas per path.
    eps: the smallest alpha over the largest.
    cv: the fold count.
    fit_intercept: fit an intercept.
    max_iter: the most passes per alpha.
    tol: the tolerance.
    alpha: the chosen alpha.
    l1_ratio: the chosen L1 share.
    coef: the fitted weights.
    intercept: the fitted intercept.
    n_features_in: the fitted feature count.
    """
    l1_ratios: list[float] = [0.5]
    n_alphas: int = 100
    eps: float = 0.001
    cv: int = 5
    fit_intercept: bool = true
    max_iter: int = 1000
    tol: float = 0.0001
    alpha: float = 0.0
    l1_ratio: float = 0.5
    coef: list[float] = []
    intercept: float = 0.0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Choose alpha and l1_ratio, and fit.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or too few samples.
        """
        check_xy(x, y, "ElasticNetCV")
        var folds = kfold(len(x), self.cv)
        var best = inf
        for l1 in self.l1_ratios:
            var p = enet_path_cv(
                x,
                y,
                folds,
                l1,
                self.n_alphas,
                self.eps,
                self.fit_intercept,
                self.max_iter,
                self.tol,
            )
            for k in range(p.alphas.len()):
                if p.mean_mse[k] < best:
                    best = p.mean_mse[k]
                    self.alpha = p.alphas[k]
                    self.l1_ratio = l1
        var m = ElasticNet(
            alpha = self.alpha,
            l1_ratio = self.l1_ratio,
            fit_intercept = self.fit_intercept,
            max_iter = self.max_iter,
            tol = self.tol,
        )
        m.fit(x, y)
        self.coef = m.coef.clone()
        self.intercept = m.intercept
        self.n_features_in = m.n_features_in

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: X w + b.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "ElasticNetCV")
        return __predict_linear(x, self.coef, self.intercept)

# ---------------------------------------------------------------- logistic regression

def __logexp1(z: float) -> float:
    """log(1 + exp(z)), without overflow.

    z: the argument.
    returns: the value.
    """
    if z > 0.0:
        return z + log(1.0 + exp(-z))
    return log(1.0 + exp(z))

def __sigmoid(z: float) -> float:
    """1 / (1 + exp(-z)), without overflow.

    z: the argument.
    returns: the value.
    """
    if z >= 0.0:
        return 1.0 / (1.0 + exp(-z))
    var e = exp(z)
    return e / (1.0 + e)

def __binary_vg(
    x: ndarray[float, 2],
    y01: list[float],
    sw: list[float],
    s: float,
    lam: float,
    fit_intercept: bool,
    wb: list[float],
) -> ValueGrad:
    """The weighted mean binary log-loss (sum_i w_i loss_i / s) plus lam /
    2 ||w||^2, and its gradient (the intercept last in wb, unpenalized).

    x: the samples.
    y01: the targets, 0 or 1.
    sw: the sample weights.
    s: their sum.
    lam: the L2 strength.
    fit_intercept: wb ends with an intercept.
    wb: the weights (and intercept).
    returns: the value and gradient.
    """
    var n = len(x)
    var m = n_features(x)
    var b = 0.0
    if fit_intercept:
        b = wb[m]
    var g: list[float] = []
    for t in range(wb.len()):
        g.append(0.0)
    var f = 0.0
    for i in range(n):
        var z = b
        for j in range(m):
            z += x[i, j] * wb[j]
        f += sw[i] * (__logexp1(z) - y01[i] * z)
        var d = sw[i] * (__sigmoid(z) - y01[i])
        for j in range(m):
            g[j] = g[j] + d * x[i, j]
        if fit_intercept:
            g[m] = g[m] + d
    f = f / s
    for t in range(wb.len()):
        g[t] = g[t] / s
    for j in range(m):
        f += 0.5 * lam * wb[j] * wb[j]
        g[j] = g[j] + lam * wb[j]
    return ValueGrad(f, g)

def __multi_vg(
    x: ndarray[float, 2],
    yk: list[int],
    k: int,
    sw: list[float],
    s: float,
    lam: float,
    fit_intercept: bool,
    wb: list[float],
) -> ValueGrad:
    """The weighted mean multinomial log-loss plus lam / 2 ||W||^2, and its
    gradient (wb holds K rows of m weights, then K intercepts).

    x: the samples.
    yk: each sample's class index.
    k: the class count.
    sw: the sample weights.
    s: their sum.
    lam: the L2 strength.
    fit_intercept: wb ends with the intercepts.
    wb: the weights (and intercepts).
    returns: the value and gradient.
    """
    var n = len(x)
    var m = n_features(x)
    var g: list[float] = []
    for t in range(wb.len()):
        g.append(0.0)
    var f = 0.0
    var z: list[float] = []
    for c in range(k):
        z.append(0.0)
    for i in range(n):
        var zmax = -inf
        for c in range(k):
            var v = 0.0
            if fit_intercept:
                v = wb[k * m + c]
            for j in range(m):
                v += x[i, j] * wb[c * m + j]
            z[c] = v
            if v > zmax:
                zmax = v
        var se = 0.0
        for c in range(k):
            se += exp(z[c] - zmax)
        var lse = zmax + log(se)
        f += sw[i] * (lse - z[yk[i]])
        for c in range(k):
            var d = exp(z[c] - lse)
            if c == yk[i]:
                d -= 1.0
            d = sw[i] * d
            for j in range(m):
                g[c * m + j] = g[c * m + j] + d * x[i, j]
            if fit_intercept:
                g[k * m + c] = g[k * m + c] + d
    f = f / s
    for t in range(wb.len()):
        g[t] = g[t] / s
    for t in range(k * m):
        f += 0.5 * lam * wb[t] * wb[t]
        g[t] = g[t] + lam * wb[t]
    return ValueGrad(f, g)

def __binary_objective(
    x: ndarray[float, 2],
    y01: list[float],
    sw: list[float],
    s: float,
    l1: float,
    l2: float,
    w: list[float],
    b: float,
) -> float:
    """The weighted mean binary log-loss plus l1 ||w||_1 + l2 / 2 ||w||^2.

    x: the samples.
    y01: the targets.
    sw: the sample weights.
    s: their sum.
    l1: the L1 strength.
    l2: the L2 strength.
    w: the weights.
    b: the intercept.
    returns: the objective.
    """
    var f = 0.0
    for i in range(len(x)):
        var z = b
        for j in range(w.len()):
            z += x[i, j] * w[j]
        f += sw[i] * (__logexp1(z) - y01[i] * z)
    f = f / s
    for j in range(w.len()):
        f += l1 * fabs(w[j]) + 0.5 * l2 * w[j] * w[j]
    return f

class __Prox:
    """A proximal Newton fit.

    w: the weights.
    b: the intercept.
    n_iter: the outer iterations.
    """
    w: list[float]
    b: float
    n_iter: int

def __soft(num: float, l1: float, den: float) -> float:
    """The coordinate update of a lasso: sign(num) max(|num| - l1, 0) /
    den.

    num: the unpenalized numerator.
    l1: the L1 strength.
    den: the curvature plus the L2 strength.
    returns: the new weight.
    """
    var mag = fabs(num) - l1
    if mag <= 0.0:
        return 0.0
    if num < 0.0:
        return -mag / den
    return mag / den

def __kkt(gj: float, wj: float, l1: float) -> float:
    """The violation of a weight's optimality condition (the smooth
    gradient against the L1 subgradient).

    gj: the smooth part's partial derivative (the L2 term included).
    wj: the weight.
    l1: the L1 strength.
    returns: the violation (0 at the optimum).
    """
    if wj > 0.0:
        return fabs(gj + l1)
    if wj < 0.0:
        return fabs(gj - l1)
    var e = fabs(gj) - l1
    if e < 0.0:
        return 0.0
    return e

class __Step:
    """A weighted lasso step on a quadratic model.

    w: the new weights.
    b: the new intercept.
    """
    w: list[float]
    b: float

def __quad_lasso(
    xt: ndarray[float, 2],
    v: list[float],
    res0: list[float],
    w0: list[float],
    b0: float,
    l1: float,
    l2: float,
    fit_intercept: bool,
    tol: float,
) -> __Step:
    """Minimize 1/2 sum_i v_i (res_i - x_i (w - w0) - (b - b0))^2 + l1
    ||w||_1 + l2 / 2 ||w||^2 by cyclic coordinate descent (the intercept
    first, unpenalized): the step of a proximal Newton iteration.

    xt: X transposed.
    v: the curvature weights.
    res0: the working residuals at (w0, b0).
    w0: the current weights.
    b0: the current intercept.
    l1: the L1 strength.
    l2: the L2 strength.
    fit_intercept: move the intercept.
    tol: the largest update that ends the passes.
    returns: the minimizer.
    """
    var m = len(xt)
    var n = v.len()
    var res = res0.clone()
    var nw = w0.clone()
    var nb = b0
    var xv: list[float] = []
    for j in range(m):
        var a = 0.0
        for i in range(n):
            a += v[i] * xt[j, i] * xt[j, i]
        xv.append(a)
    var sv = 0.0
    for i in range(n):
        sv += v[i]
    for inner in range(1000):
        var dmax = 0.0
        if fit_intercept and sv > 0.0:
            var a = 0.0
            for i in range(n):
                a += v[i] * res[i]
            var db = a / sv
            if db != 0.0:
                nb += db
                for i in range(n):
                    res[i] = res[i] - db
                if fabs(db) > dmax:
                    dmax = fabs(db)
        for j in range(m):
            if xv[j] == 0.0:
                continue
            var a = 0.0
            for i in range(n):
                a += v[i] * xt[j, i] * res[i]
            var wj = __soft(a + xv[j] * nw[j], l1, xv[j] + l2)
            var d = wj - nw[j]
            if d != 0.0:
                nw[j] = wj
                for i in range(n):
                    res[i] = res[i] - d * xt[j, i]
                if fabs(d) > dmax:
                    dmax = fabs(d)
        if dmax <= tol:
            break
    return __Step(nw, nb)

def __binary_prox_newton(
    x: ndarray[float, 2],
    y01: list[float],
    sw: list[float],
    s: float,
    l1: float,
    l2: float,
    fit_intercept: bool,
    max_iter: int,
    tol: float,
) -> __Prox:
    """Minimize the weighted mean binary log-loss plus l1 ||w||_1 + l2 / 2
    ||w||^2 by proximal Newton (glmnet): each outer step a weighted
    lasso on the loss's quadratic model, solved by coordinate descent,
    then a step halved until the objective decreases; stops when the
    optimality conditions hold to tol.

    x: the samples.
    y01: the targets.
    sw: the sample weights.
    s: their sum.
    l1: the L1 strength.
    l2: the L2 strength.
    fit_intercept: fit an unpenalized intercept.
    max_iter: the most outer iterations.
    tol: the optimality tolerance (on the mean-scaled gradient).
    returns: the fit.
    """
    var n = len(x)
    var m = n_features(x)
    var xt = transpose(x)
    var w: list[float] = []
    for j in range(m):
        w.append(0.0)
    var b = 0.0
    var obj = __binary_objective(x, y01, sw, s, l1, l2, w, b)
    var eta: list[float] = []
    for i in range(n):
        eta.append(0.0)
    var it = 0
    while it < max_iter:
        # the gradient and the weights of the quadratic model at (w, b)
        var v: list[float] = []
        var res: list[float] = []
        var gb = 0.0
        for i in range(n):
            var p = __sigmoid(eta[i])
            var vi = p * (1.0 - p)
            if vi < 1e-10:
                vi = 1e-10
            v.append(sw[i] * vi / s)
            res.append((y01[i] - p) / vi)
            gb += sw[i] * (p - y01[i]) / s
        # optimality (KKT) at (w, b)
        var kkt = 0.0
        if fit_intercept:
            kkt = fabs(gb)
        for j in range(m):
            var gj = 0.0
            for i in range(n):
                gj += xt[j, i] * (-res[i] * v[i])
            var e = __kkt(gj + l2 * w[j], w[j], l1)
            if e > kkt:
                kkt = e
        if kkt <= tol:
            break
        var st = __quad_lasso(xt, v, res, w, b, l1, l2, fit_intercept, tol * 0.01)
        # the step, halved until the objective decreases
        var t = 1.0
        var accepted = false
        for ls in range(40):
            var tw: list[float] = []
            for j in range(m):
                tw.append(w[j] + t * (st.w[j] - w[j]))
            var tb = b + t * (st.b - b)
            var to = __binary_objective(x, y01, sw, s, l1, l2, tw, tb)
            if to <= obj:
                w = tw
                b = tb
                obj = to
                accepted = true
                break
            t = t * 0.5
        it += 1
        if not accepted:
            break
        for i in range(n):
            var z = b
            for j in range(m):
                z += x[i, j] * w[j]
            eta[i] = z
    return __Prox(w, b, it)

def __multi_scores(x: ndarray[float, 2], w: list[list[float]], b: list[float]) -> ndarray[float, 2]:
    """The linear scores X W^T + b.

    x: the samples.
    w: one row of weights per class.
    b: one intercept per class.
    returns: the scores (samples x classes).
    """
    var k = b.len()
    var m = n_features(x)
    var out = zeros2(len(x), k)
    for i in range(len(x)):
        for c in range(k):
            var z = b[c]
            for j in range(m):
                z += x[i, j] * w[c][j]
            out[i, c] = z
    return out

def __multi_objective(
    x: ndarray[float, 2],
    yk: list[int],
    sw: list[float],
    s: float,
    l1: float,
    l2: float,
    w: list[list[float]],
    b: list[float],
) -> float:
    """The weighted mean multinomial log-loss plus l1 ||W||_1 + l2 / 2
    ||W||^2.

    x: the samples.
    yk: the class indices.
    sw: the sample weights.
    s: their sum.
    l1: the L1 strength.
    l2: the L2 strength.
    w: one row of weights per class.
    b: one intercept per class.
    returns: the objective.
    """
    var z = __multi_scores(x, w, b)
    var k = b.len()
    var f = 0.0
    for i in range(len(x)):
        var zmax = z[i, 0]
        for c in range(1, k):
            if z[i, c] > zmax:
                zmax = z[i, c]
        var se = 0.0
        for c in range(k):
            se += exp(z[i, c] - zmax)
        f += sw[i] * (zmax + log(se) - z[i, yk[i]])
    f = f / s
    for c in range(k):
        for v in w[c]:
            f += l1 * fabs(v) + 0.5 * l2 * v * v
    return f

class __MultiProx:
    """A multinomial proximal Newton fit.

    w: one row of weights per class.
    b: one intercept per class (centered).
    n_iter: the outer iterations.
    """
    w: list[list[float]]
    b: list[float]
    n_iter: int

def __multi_prox_newton(
    x: ndarray[float, 2],
    yk: list[int],
    k: int,
    sw: list[float],
    s: float,
    l1: float,
    l2: float,
    fit_intercept: bool,
    max_iter: int,
    tol: float,
) -> __MultiProx:
    """Minimize the weighted mean multinomial log-loss plus l1 ||W||_1 +
    l2 / 2 ||W||^2 (the intercepts unpenalized) by blockwise proximal
    Newton (glmnet's multinomial): per outer iteration, each class in
    turn takes a weighted lasso step on the loss's quadratic model in its
    own weights (curvature p (1 - p), the exact diagonal block), halved
    until the objective decreases; stops when every optimality condition
    holds to tol. The intercepts, defined up to a common constant, are
    centered.

    x: the samples.
    yk: the class indices.
    k: the classes.
    sw: the sample weights.
    s: their sum.
    l1: the L1 strength.
    l2: the L2 strength.
    fit_intercept: fit unpenalized intercepts.
    max_iter: the most outer iterations.
    tol: the optimality tolerance.
    returns: the fit.
    """
    var n = len(x)
    var m = n_features(x)
    var xt = transpose(x)
    var w: list[list[float]] = []
    var b: list[float] = []
    for c in range(k):
        var row: list[float] = []
        for j in range(m):
            row.append(0.0)
        w.append(row)
        b.append(0.0)
    var obj = __multi_objective(x, yk, sw, s, l1, l2, w, b)
    var it = 0
    while it < max_iter:
        # optimality (KKT) at (W, b)
        var pr = __softmax_rows(__multi_scores(x, w, b))
        var kkt = 0.0
        for c in range(k):
            var d: list[float] = []
            var gb = 0.0
            for i in range(n):
                var yc = 0.0
                if yk[i] == c:
                    yc = 1.0
                d.append(sw[i] * (pr[i, c] - yc) / s)
                gb += d[i]
            if fit_intercept and fabs(gb) > kkt:
                kkt = fabs(gb)
            for j in range(m):
                var gj = 0.0
                for i in range(n):
                    gj += xt[j, i] * d[i]
                var e = __kkt(gj + l2 * w[c][j], w[c][j], l1)
                if e > kkt:
                    kkt = e
        if kkt <= tol:
            break
        var moved = false
        for c in range(k):
            var p = __softmax_rows(__multi_scores(x, w, b))
            var v: list[float] = []
            var res: list[float] = []
            for i in range(n):
                var pc = p[i, c]
                var vi = pc * (1.0 - pc)
                if vi < 1e-10:
                    vi = 1e-10
                var yc = 0.0
                if yk[i] == c:
                    yc = 1.0
                v.append(sw[i] * vi / s)
                res.append((yc - pc) / vi)
            var st = __quad_lasso(xt, v, res, w[c], b[c], l1, l2, fit_intercept, tol * 0.01)
            # the step, halved until the objective decreases; a short full
            # step (every coordinate within 1e-6) is taken as it is: near
            # the optimum its decrease is below the objective's rounding
            var t = 1.0
            var short = fabs(st.b - b[c]) < 1e-06
            for j in range(m):
                if fabs(st.w[j] - w[c][j]) >= 1e-06:
                    short = false
            for ls in range(40):
                var tw = w.clone()
                var tb = b.clone()
                var changed = false
                for j in range(m):
                    tw[c][j] = w[c][j] + t * (st.w[j] - w[c][j])
                    if tw[c][j] != w[c][j]:
                        changed = true
                tb[c] = b[c] + t * (st.b - b[c])
                if tb[c] != b[c]:
                    changed = true
                if not changed:
                    break
                var to = __multi_objective(x, yk, sw, s, l1, l2, tw, tb)
                if to <= obj or (ls == 0 and short):
                    w = tw
                    b = tb
                    if to < obj:
                        obj = to
                    moved = true
                    break
                t = t * 0.5
        it += 1
        if not moved:
            break
    if fit_intercept:
        var mb = 0.0
        for c in range(k):
            mb += b[c]
        mb = mb / float(k)
        for c in range(k):
            b[c] = b[c] - mb
    return __MultiProx(w, b, it)

def __softmax_rows(z: ndarray[float, 2]) -> ndarray[float, 2]:
    """The softmax of each row (the row's maximum subtracted first).

    z: the scores.
    returns: the probabilities.
    """
    var k = z.shape()[1]
    var out = zeros2(len(z), k)
    for i in range(len(z)):
        var zmax = z[i, 0]
        for c in range(1, k):
            if z[i, c] > zmax:
                zmax = z[i, c]
        var se = 0.0
        for c in range(k):
            out[i, c] = exp(z[i, c] - zmax)
            se += out[i, c]
        for c in range(k):
            out[i, c] = out[i, c] / se
    return out

@clone
class LogisticRegression:
    """Logistic regression (scikit-learn's LogisticRegression with the
    lbfgs or saga objective): the (weighted) mean log-loss plus the
    penalty 1 / (C s) (l1_ratio ||w||_1 + (1 - l1_ratio) / 2 ||w||^2),
    s the sample count (or the sum of the sample weights), the
    intercept unpenalized; two classes by the binary loss, more by the
    multinomial one. "l2" and "none" are minimized by L-BFGS, "l1" and
    "elasticnet" by proximal Newton (blockwise over the classes for the
    multinomial loss), each until the gradient (or the optimality
    conditions) is within tol, tighter than scikit-learn's default stop,
    so the fit is the optimum's.

    penalty: "l2", "l1", "elasticnet" or "none".
    C: the inverse penalty strength.
    l1_ratio: the L1 share ("elasticnet").
    fit_intercept: fit intercepts.
    max_iter: the most iterations.
    tol: the gradient tolerance.
    classes: the fitted classes, sorted.
    coef: the fitted weights: one row for two classes (the second's
        log-odds), one row per class for more.
    intercept: the fitted intercepts, one per row of coef (centered for
        more than two classes).
    n_iter: the iterations made.
    n_features_in: the fitted feature count.
    """
    penalty: str = "l2"
    C: float = 1.0
    l1_ratio: float = 0.5
    fit_intercept: bool = true
    max_iter: int = 1000
    tol: float = 1e-08
    classes: list[float] = []
    coef: list[list[float]] = []
    intercept: list[float] = []
    n_iter: int = 0
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the weights.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, one class only, or a bad
            penalty.
        """
        check_xy(x, y, "LogisticRegression")
        self.__fit(x, y, ones(len(x)), float(len(x)))

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the weights with sample weights (as scikit-learn's fit given
        sample weights: each sample's loss weighted, the penalty over the
        sum of the weights).

        x: the samples.
        y: the class labels.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, one class
            only, or a bad penalty.
        """
        check_xy(x, y, "LogisticRegression")
        var sw = check_sample_weight(sample_weight, len(x), "LogisticRegression")
        var s = np_sum(sw)
        self.__fit(x, y, sw, s)

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sw: list[float],
        s: float,
    ) throws ValueError:
        """Fit with sample weights.

        x: the samples.
        y: the class labels.
        sw: the sample weights.
        s: their sum.
        throws ValueError: one class only, or a bad penalty.
        """
        var pen = self.penalty
        if pen != "l2" and pen != "l1" and pen != "elasticnet" and pen != "none":
            raise ValueError("LogisticRegression: unknown penalty " + pen)
        if self.C <= 0.0:
            raise ValueError("LogisticRegression: C must be positive")
        self.classes = unique(y)
        var k = self.classes.len()
        if k < 2:
            raise ValueError("LogisticRegression: needs at least two classes")
        var n = len(x)
        var m = n_features(x)
        var r1 = 0.0
        if pen == "l1":
            r1 = 1.0
        elif pen == "elasticnet":
            r1 = self.l1_ratio
        var lam = 0.0
        if pen != "none":
            lam = 1.0 / (self.C * s)
        var fi = self.fit_intercept
        self.coef = []
        self.intercept = []
        if k == 2:
            var y01: list[float] = []
            for i in range(n):
                if y[i] == self.classes[1]:
                    y01.append(1.0)
                else:
                    y01.append(0.0)
            if r1 > 0.0:
                var pr = __binary_prox_newton(
                    x,
                    y01,
                    sw,
                    s,
                    lam * r1,
                    lam * (1.0 - r1),
                    fi,
                    self.max_iter,
                    self.tol,
                )
                self.coef.append(pr.w.clone())
                self.intercept.append(pr.b)
                self.n_iter = pr.n_iter
            else:
                var w0: list[float] = []
                for j in range(m):
                    w0.append(0.0)
                if fi:
                    w0.append(0.0)
                var res = lbfgs(
                    lambda wb: __binary_vg(x, y01, sw, s, lam, fi, wb),
                    w0,
                    self.tol,
                    self.max_iter,
                )
                self.coef.append(res.x[0:m])
                if fi:
                    self.intercept.append(res.x[m])
                else:
                    self.intercept.append(0.0)
                self.n_iter = res.n_iter
        else:
            var yk: list[int] = []
            for i in range(n):
                yk.append(class_index(self.classes, y[i]))
            if r1 > 0.0:
                var mp = __multi_prox_newton(
                    x,
                    yk,
                    k,
                    sw,
                    s,
                    lam * r1,
                    lam * (1.0 - r1),
                    fi,
                    self.max_iter,
                    self.tol,
                )
                self.coef = mp.w.clone()
                self.intercept = mp.b.clone()
                self.n_iter = mp.n_iter
                self.n_features_in = m
                return
            var w0: list[float] = []
            for t in range(k * m):
                w0.append(0.0)
            if fi:
                for c in range(k):
                    w0.append(0.0)
            var res = lbfgs(
                lambda wb: __multi_vg(x, yk, k, sw, s, lam, fi, wb),
                w0,
                self.tol,
                self.max_iter,
            )
            # the intercepts are defined up to a constant: centered, as
            # scikit-learn's from its zero start
            var mb = 0.0
            if fi:
                for c in range(k):
                    mb += res.x[k * m + c]
                mb = mb / float(k)
            for c in range(k):
                self.coef.append(res.x[c * m:(c + 1) * m])
                if fi:
                    self.intercept.append(res.x[k * m + c] - mb)
                else:
                    self.intercept.append(0.0)
            self.n_iter = res.n_iter
        self.n_features_in = m

    def decision_function(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The linear scores: one column for two classes (the second's
        log-odds), one per class for more.

        x: the samples.
        returns: the scores.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "LogisticRegression")
        var out = zeros2(len(x), self.coef.len())
        for i in range(len(x)):
            for c in range(self.coef.len()):
                var s = self.intercept[c]
                for j in range(self.n_features_in):
                    s += x[i, j] * self.coef[c][j]
                out[i, c] = s
        return out

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The class probabilities, one column per class.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        var z = self.decision_function(x)
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            if k == 2:
                var p = __sigmoid(z[i, 0])
                out[i, 0] = 1.0 - p
                out[i, 1] = p
            else:
                var zmax = -inf
                for c in range(k):
                    if z[i, c] > zmax:
                        zmax = z[i, c]
                var s = 0.0
                for c in range(k):
                    s += exp(z[i, c] - zmax)
                for c in range(k):
                    out[i, c] = exp(z[i, c] - zmax) / s
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class.

        x: the samples.
        returns: the predicted labels.
        throws ValueError: another feature count, or not fitted.
        """
        var z = self.decision_function(x)
        var out = zeros(len(x))
        for i in range(len(x)):
            if self.classes.len() == 2:
                if z[i, 0] > 0.0:
                    out[i] = self.classes[1]
                else:
                    out[i] = self.classes[0]
            else:
                var best = 0
                for c in range(1, self.classes.len()):
                    if z[i, c] > z[i, best]:
                        best = c
                out[i] = self.classes[best]
        return out
