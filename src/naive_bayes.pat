"""patlearn.naive_bayes: Gaussian naive Bayes, as scikit-learn's
sklearn.naive_bayes.GaussianNB."""

from base import Estimator, Classifier, check_xy, check_features, n_features, zeros, zeros2, unique, class_index, col_means, col_vars

@clone
class GaussianNB:
    """Gaussian naive Bayes: per class, independent normal features (the
    class means and variances, each variance plus var_smoothing times the
    largest feature variance) and the class frequencies as priors.

    var_smoothing: the variance added, relative to the largest one.
    classes: the fitted classes, sorted.
    class_prior: each class's frequency.
    theta: each class's feature means.
    variances: each class's feature variances (smoothed).
    n_features_in: the fitted feature count.
    """
    var_smoothing: float = 1e-09
    classes: list[float] = []
    class_prior: list[float] = []
    theta: list[list[float]] = []
    variances: list[list[float]] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Estimate the class distributions.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ.
        """
        check_xy(x, y, "GaussianNB")
        var m = n_features(x)
        var all = col_vars(x, col_means(x))
        var big = 0.0
        for j in range(m):
            if all[j] > big:
                big = all[j]
        var eps = self.var_smoothing * big
        self.classes = unique(y)
        self.theta = []
        self.variances = []
        self.class_prior = []
        for c in self.classes:
            var mu: list[float] = []
            var sq: list[float] = []
            for j in range(m):
                mu.append(0.0)
                sq.append(0.0)
            var cnt = 0.0
            for i in range(len(x)):
                if y[i] == c:
                    cnt += 1.0
                    for j in range(m):
                        mu[j] = mu[j] + x[i, j]
            for j in range(m):
                mu[j] = mu[j] / cnt
            for i in range(len(x)):
                if y[i] == c:
                    for j in range(m):
                        var d = x[i, j] - mu[j]
                        sq[j] = sq[j] + d * d
            for j in range(m):
                sq[j] = sq[j] / cnt + eps
            self.theta.append(mu)
            self.variances.append(sq)
            self.class_prior.append(cnt / float(len(x)))
        self.n_features_in = m

    def joint_log_likelihood(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """log P(c) + log P(x | c), one column per class.

        x: the samples.
        returns: the joint log-likelihoods.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "GaussianNB")
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for c in range(k):
            var norm = 0.0
            for j in range(self.n_features_in):
                norm += log(2.0 * pi * self.variances[c][j])
            for i in range(len(x)):
                var s = 0.0
                for j in range(self.n_features_in):
                    var d = x[i, j] - self.theta[c][j]
                    s += d * d / self.variances[c][j]
                out[i, c] = log(self.class_prior[c]) - 0.5 * norm - 0.5 * s
        return out

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The class probabilities.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        var j = self.joint_log_likelihood(x)
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            var mx = -inf
            for c in range(k):
                if j[i, c] > mx:
                    mx = j[i, c]
            var s = 0.0
            for c in range(k):
                s += exp(j[i, c] - mx)
            var lse = mx + log(s)
            for c in range(k):
                out[i, c] = exp(j[i, c] - lse)
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class.

        x: the samples.
        returns: the labels.
        throws ValueError: another feature count, or not fitted.
        """
        var j = self.joint_log_likelihood(x)
        var out = zeros(len(x))
        for i in range(len(x)):
            var best = 0
            for c in range(1, self.classes.len()):
                if j[i, c] > j[i, best]:
                    best = c
            out[i] = self.classes[best]
        return out
