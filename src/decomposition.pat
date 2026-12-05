"""patlearn.decomposition: principal component analysis, as
scikit-learn's sklearn.decomposition.PCA (the exact solvers).

The components are the eigenvectors of the covariance matrix (std.array's
eigh, LAPACK where present) by decreasing variance, each signed as
scikit-learn's svd_flip with u_based_decision = False: its largest
absolute loading positive.
"""

from base import Transformer, check_features, n_features, zeros, zeros2, col_means, transpose

@clone
class PCA:
    """Principal component analysis.

    n_components: the components kept (0: all, min(n, m)).
    whiten: scale the projections to unit variance.
    components: the fitted components, one row each.
    explained_variance: each component's variance (divided by n - 1).
    explained_variance_ratio: each one's share of the total variance.
    singular_values: the singular values of the centered data.
    mean: the fitted feature means.
    noise_variance: the mean variance of the discarded components.
    n_features_in: the fitted feature count.
    """
    n_components: int = 0
    whiten: bool = false
    components: list[list[float]] = []
    explained_variance: list[float] = []
    explained_variance_ratio: list[float] = []
    singular_values: list[float] = []
    mean: list[float] = []
    noise_variance: float = 0.0
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Find the components.

        x: the samples.
        y: ignored.
        throws ValueError: fewer than two samples, or too many components.
        """
        var n = len(x)
        var m = n_features(x)
        if n < 2:
            raise ValueError("PCA: needs at least two samples")
        var kmax = n
        if m < kmax:
            kmax = m
        var k = self.n_components
        if k == 0:
            k = kmax
        if k < 0 or k > kmax:
            raise ValueError("PCA: n_components must be in 1.." + str(kmax))
        var mu = col_means(x)
        var xc = x.clone()
        for i in range(n):
            for j in range(m):
                xc[i, j] = x[i, j] - mu[j]
        var cov = matmul(transpose(xc), xc)
        for a in range(m):
            for b in range(m):
                cov[a, b] = cov[a, b] / float(n - 1)
        var e = eigh(cov)
        var vals = e[0]
        var vecs = e[1]
        var total = 0.0
        for j in range(m):
            if vals[j] > 0.0:
                total += vals[j]
        self.components = []
        self.explained_variance = []
        self.explained_variance_ratio = []
        self.singular_values = []
        for t in range(k):
            var col = m - 1 - t
            var lam = vals[col]
            if lam < 0.0:
                lam = 0.0
            var row: list[float] = []
            var big = 0.0
            var sign = 1.0
            for j in range(m):
                if fabs(vecs[j, col]) > big:
                    big = fabs(vecs[j, col])
                    sign = 1.0
                    if vecs[j, col] < 0.0:
                        sign = -1.0
            for j in range(m):
                row.append(sign * vecs[j, col])
            self.components.append(row)
            self.explained_variance.append(lam)
            self.explained_variance_ratio.append(lam / total)
            self.singular_values.append(sqrt(lam * float(n - 1)))
        self.noise_variance = 0.0
        if k < kmax:
            var s = 0.0
            for t in range(k, kmax):
                var lam = vals[m - 1 - t]
                if lam > 0.0:
                    s += lam
            self.noise_variance = s / float(kmax - k)
        self.mean = []
        for j in range(m):
            self.mean.append(mu[j])
        self.n_features_in = m

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Project samples on the components.

        x: the samples.
        returns: the projections, one column per component.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "PCA")
        var k = self.components.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            for t in range(k):
                var s = 0.0
                for j in range(self.n_features_in):
                    s += (x[i, j] - self.mean[j]) * self.components[t][j]
                if self.whiten:
                    s = s / sqrt(self.explained_variance[t])
                out[i, t] = s
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then project the same samples.

        x: the samples.
        returns: the projections.
        throws ValueError: see fit.
        """
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, z: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Map projections back to the feature space.

        z: the projections.
        returns: the reconstructed samples.
        throws ValueError: not fitted.
        """
        if self.n_features_in == 0:
            raise ValueError("PCA: not fitted")
        var k = self.components.len()
        var out = zeros2(len(z), self.n_features_in)
        for i in range(len(z)):
            for j in range(self.n_features_in):
                var s = self.mean[j]
                for t in range(k):
                    var v = z[i, t]
                    if self.whiten:
                        v = v * sqrt(self.explained_variance[t])
                    s += v * self.components[t][j]
                out[i, j] = s
        return out
