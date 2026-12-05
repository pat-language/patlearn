"""patlearn.cluster: k-means and DBSCAN, as scikit-learn's
sklearn.cluster.

KMeans seeds with k-means++ drawn from NumPy's RandomState as
scikit-learn draws (a random_state gives scikit-learn's seeds), then
runs Lloyd's iterations on the centered data.
"""

from base import check_features, n_features, zeros, zeros2, col_means, col_vars, np_random_state, NpRandomState, np_sum

def __sqdist_rows(x: ndarray[float, 2], i: int, c: ndarray[float, 2], k: int) -> float:
    """||x_i - c_k||^2.

    x: the samples.
    i: the sample.
    c: the centers.
    k: the center.
    returns: the squared distance.
    """
    var s = 0.0
    for j in range(n_features(x)):
        var d = x[i, j] - c[k, j]
        s += d * d
    return s

def __norms_dist(x: ndarray[float, 2], norms: list[float], at: int) -> list[float]:
    """The squared distances from sample `at` to every sample, as
    scikit-learn's _euclidean_distances through the squared norms
    (||a||^2 - 2 a.b + ||b||^2, clipped at 0).

    x: the samples.
    norms: their squared norms.
    at: the sample.
    returns: one distance per sample.
    """
    var m = n_features(x)
    var out: list[float] = []
    var xa = 0.0
    for j in range(m):
        xa += x[at, j] * x[at, j]
    for i in range(len(x)):
        var dot = 0.0
        for j in range(m):
            dot += x[at, j] * x[i, j]
        var d = -2.0 * dot + xa + norms[i]
        if d < 0.0:
            d = 0.0
        out.append(d)
    return out

def __searchsorted(cum: list[float], v: float) -> int:
    """The first position whose cumulative value is at least v (NumPy's
    searchsorted, side left).

    cum: the cumulative values, ascending.
    v: the value.
    returns: the position.
    """
    var lo = 0
    var hi = cum.len()
    while lo < hi:
        var mid = (lo + hi) / 2
        if cum[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo

def kmeans_plusplus(x: ndarray[float, 2], k: int, rs: var NpRandomState) -> list[int]:
    """k-means++ seeding (scikit-learn's _kmeans_plusplus, unit weights):
    the first center drawn uniformly, each next one the best of
    2 + int(log k) candidates drawn in proportion to the squared
    distance to the nearest center.

    x: the (centered) samples.
    k: the centers.
    rs: the RandomState.
    returns: the chosen samples.
    """
    var n = len(x)
    var m = n_features(x)
    var norms: list[float] = []
    for i in range(n):
        var s = 0.0
        for j in range(m):
            s += x[i, j] * x[i, j]
        norms.append(s)
    var trials = 2 + int(log(float(k)))
    # random_state.choice(n, p = w / w.sum()): the cdf searched (right)
    var cdf: list[float] = []
    var acc = 0.0
    for i in range(n):
        acc += 1.0 / float(n)
        cdf.append(acc)
    var last = cdf[n - 1]
    for i in range(n):
        cdf[i] = cdf[i] / last
    var u = rs.random_sample()
    var first = 0
    while first < n and cdf[first] <= u:
        first += 1
    var chosen = [first]
    var closest = __norms_dist(x, norms, first)
    var pot = np_sum(closest)
    for c in range(1, k):
        var cum: list[float] = []
        var t = 0.0
        for v in closest:
            t += v
            cum.append(t)
        var cands: list[int] = []
        for r in range(trials):
            var id = __searchsorted(cum, rs.random_sample() * pot)
            if id > n - 1:
                id = n - 1
            cands.append(id)
        var best = -1
        var best_pot = inf
        var best_d: list[float] = []
        for id in cands:
            var d = __norms_dist(x, norms, id)
            for i in range(n):
                if closest[i] < d[i]:
                    d[i] = closest[i]
            var p = np_sum(d)
            if p < best_pot:
                best_pot = p
                best = id
                best_d = d
        chosen.append(best)
        closest = best_d
        pot = best_pot
    return chosen

class __Lloyd:
    """One Lloyd step's outcome.

    labels: each sample's nearest center.
    centers: the new centers.
    shift: the summed squared center shift.
    """
    labels: list[int]
    centers: ndarray[float, 2]
    shift: float

def __lloyd_step(x: ndarray[float, 2], c: ndarray[float, 2], update: bool) -> __Lloyd:
    """Assign each sample to its nearest center (||c||^2 - 2 x.c, the
    first on a tie), then move each center to its samples' mean (an
    empty cluster keeps its center).

    x: the samples.
    c: the centers.
    update: compute the new centers.
    returns: the labels, the centers, the shift.
    """
    var n = len(x)
    var m = n_features(x)
    var k = len(c)
    var cn: list[float] = []
    for t in range(k):
        var s = 0.0
        for j in range(m):
            s += c[t, j] * c[t, j]
        cn.append(s)
    var labels: list[int] = []
    for i in range(n):
        var best = 0
        var bd = inf
        for t in range(k):
            var dot = 0.0
            for j in range(m):
                dot += x[i, j] * c[t, j]
            var d = cn[t] - 2.0 * dot
            if d < bd:
                bd = d
                best = t
        labels.append(best)
    if not update:
        return __Lloyd(labels, c.clone(), 0.0)
    var nc = zeros2(k, m)
    var cnt: list[float] = []
    for t in range(k):
        cnt.append(0.0)
    for i in range(n):
        cnt[labels[i]] = cnt[labels[i]] + 1.0
        for j in range(m):
            nc[labels[i], j] = nc[labels[i], j] + x[i, j]
    var shift = 0.0
    for t in range(k):
        var s = 0.0
        for j in range(m):
            if cnt[t] > 0.0:
                nc[t, j] = nc[t, j] / cnt[t]
            else:
                nc[t, j] = c[t, j]
            var d = nc[t, j] - c[t, j]
            s += d * d
        shift += s
    return __Lloyd(labels, nc, shift)

@clone
class KMeans:
    """k-means clustering (scikit-learn's KMeans, lloyd, k-means++
    seeding, one initialization).

    n_clusters: the clusters.
    max_iter: the most Lloyd iterations.
    tol: the tolerance on the center shift, relative to the mean feature
        variance.
    random_state: the seed of the k-means++ draws.
    cluster_centers: the fitted centers.
    labels: each training sample's cluster.
    inertia: the sum of squared distances to the centers.
    n_iter: the iterations made.
    n_features_in: the fitted feature count.
    """
    n_clusters: int = 8
    max_iter: int = 300
    tol: float = 0.0001
    random_state: int = 0
    cluster_centers: list[list[float]] = []
    labels: list[int] = []
    inertia: float = 0.0
    n_iter: int = 0
    n_features_in: int = 0

    def fit(var self, x: ndarray[float, 2]) throws ValueError:
        """Cluster the samples.

        x: the samples.
        throws ValueError: fewer samples than clusters.
        """
        var n = len(x)
        var m = n_features(x)
        if n < self.n_clusters:
            raise ValueError("KMeans: " + str(n) + " samples for " + str(self.n_clusters) + " clusters")
        var mean = col_means(x)
        var v = col_vars(x, mean)
        var tol = 0.0
        for j in range(m):
            tol += v[j]
        tol = tol / float(m) * self.tol
        var xc = x.clone()
        for i in range(n):
            for j in range(m):
                xc[i, j] = x[i, j] - mean[j]
        var rs = np_random_state(self.random_state)
        var seeds = kmeans_plusplus(xc, self.n_clusters, rs)
        var c = zeros2(self.n_clusters, m)
        for t in range(self.n_clusters):
            for j in range(m):
                c[t, j] = xc[seeds[t], j]
        var labels_old: list[int] = []
        var strict = false
        var it = 0
        var labels: list[int] = []
        while it < self.max_iter:
            var st = __lloyd_step(xc, c, true)
            c = st.centers.clone()
            labels = st.labels.clone()
            it += 1
            if labels == labels_old:
                strict = true
                break
            if st.shift <= tol:
                break
            labels_old = labels.clone()
        if not strict:
            labels = __lloyd_step(xc, c, false).labels.clone()
        var inertia = 0.0
        for i in range(n):
            inertia += __sqdist_rows(xc, i, c, labels[i])
        self.cluster_centers = []
        for t in range(self.n_clusters):
            var row: list[float] = []
            for j in range(m):
                row.append(c[t, j] + mean[j])
            self.cluster_centers.append(row)
        self.labels = labels
        self.inertia = inertia
        self.n_iter = it
        self.n_features_in = m

    def predict(self, x: ndarray[float, 2]) -> list[int] throws ValueError:
        """Each sample's nearest center.

        x: the samples.
        returns: the clusters.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "KMeans")
        var out: list[int] = []
        for i in range(len(x)):
            var best = 0
            var bd = inf
            for t in range(self.cluster_centers.len()):
                var s = 0.0
                for j in range(self.n_features_in):
                    var d = x[i, j] - self.cluster_centers[t][j]
                    s += d * d
                if s < bd:
                    bd = s
                    best = t
            out.append(best)
        return out

@clone
class DBSCAN:
    """Density-based clustering (scikit-learn's DBSCAN, Euclidean): the
    samples with at least min_samples neighbours within eps (themselves
    included) are cores; clusters grow from the cores in sample order;
    the rest is noise (-1).

    eps: the neighbourhood radius.
    min_samples: the neighbours a core needs.
    labels: each sample's cluster (-1: noise).
    core_sample_indices: the cores.
    """
    eps: float = 0.5
    min_samples: int = 5
    labels: list[int] = []
    core_sample_indices: list[int] = []

    def fit(var self, x: ndarray[float, 2]):
        """Cluster the samples.

        x: the samples.
        """
        var n = len(x)
        var m = n_features(x)
        var e2 = self.eps * self.eps
        var nb: list[list[int]] = []
        for i in range(n):
            var row: list[int] = []
            for j in range(n):
                var s = 0.0
                for f in range(m):
                    var d = x[i, f] - x[j, f]
                    s += d * d
                if s <= e2:
                    row.append(j)
            nb.append(row)
        var core: list[bool] = []
        self.core_sample_indices = []
        for i in range(n):
            core.append(nb[i].len() >= self.min_samples)
            if core[i]:
                self.core_sample_indices.append(i)
        var labels: list[int] = []
        for i in range(n):
            labels.append(-1)
        var label = 0
        for i in range(n):
            if labels[i] != -1 or not core[i]:
                continue
            # depth-first growth, as scikit-learn's dbscan_inner
            var stack: list[int] = []
            var cur = i
            while true:
                if labels[cur] == -1:
                    labels[cur] = label
                    if core[cur]:
                        for v in nb[cur]:
                            if labels[v] == -1:
                                stack.append(v)
                if stack.len() == 0:
                    break
                cur = stack[stack.len() - 1]
                stack = stack[0:stack.len() - 1]
            label += 1
        self.labels = labels
