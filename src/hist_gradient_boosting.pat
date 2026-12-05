"""patlearn.hist_gradient_boosting: histogram-based gradient boosting, as
scikit-learn's HistGradientBoostingRegressor and
HistGradientBoostingClassifier (sklearn.ensemble._hist_gradient_boosting).

Each feature is binned once (scikit-learn's _BinMapper: at most max_bins
bins; the thresholds are the midpoints of the distinct values when there
are at most max_bins of them, else NumPy's averaged_inverted_cdf
percentiles, or scikit-learn's weighted percentiles under sample
weights). Every tree is grown best first (a heap on the split gain, as
heapq orders scikit-learn's TreeNode) on histograms of the bins: the
float32 gradients and hessians of the loss summed in float64 in the
node's sample order, the larger child's histogram the parent's minus the
smaller child's. A split's gain and a leaf's value are XGBoost's Newton
step with l2_regularization; the leaves are shrunk by the learning rate.
The losses are the half squared error (regression), the half binomial
log-loss (two classes, one tree per iteration) and the half multinomial
log-loss (more classes, one tree per class per iteration), their
gradients computed as scikit-learn's _loss module computes them.

Not supported: missing values when fitting (a NaN at prediction goes to
the child that had more training samples, as scikit-learn sends it when
no value was missing in training), categorical features, monotonic and
interaction constraints, early stopping, feature subsampling
(max_features < 1), and the binning subsample scikit-learn draws above
200000 samples (the thresholds come from every sample here).
"""

from base import Estimator, Classifier, check_xy, check_sample_weight, check_features, n_features, zeros, zeros2, unique, class_index, np_sum, argsort

# ---------------------------------------------------------------- binning

@clone
class BinMapper:
    """The bins of each feature (scikit-learn's _BinMapper, continuous
    features): x falls in bin i when thresholds[i - 1] < x <=
    thresholds[i], so its bin is the count of thresholds below it.

    thresholds: per feature, the ascending bin thresholds.
    n_bins_non_missing: per feature, the bins used (the thresholds + 1).
    """
    thresholds: list[list[float]] = []
    n_bins_non_missing: list[int] = []

    def transform(self, x: ndarray[float, 2]) -> list[list[int]]:
        """The bins of every sample, feature by feature.

        x: the samples.
        returns: one list of bins per feature, in sample order.
        """
        var out: list[list[int]] = []
        for j in range(n_features(x)):
            var col: list[int] = []
            for i in range(len(x)):
                col.append(bin_of(self.thresholds[j], x[i, j]))
            out.append(col)
        return out

def bin_of(t: list[float], v: float) -> int:
    """The bin of a value: the count of thresholds below it (a binary
    search, as _map_col_to_bins).

    t: the ascending thresholds.
    v: the value.
    returns: the bin.
    """
    var left = 0
    var right = t.len()
    while left < right:
        var middle = left + (right - left - 1) / 2
        if v <= t[middle]:
            right = middle
        else:
            left = middle + 1
    return left

def __percentile_thresholds(xs: list[float], max_bins: int) -> list[float]:
    """np.percentile(xs, linspace(0, 100, max_bins + 1)[1:-1],
    method = "averaged_inverted_cdf") of sorted values: at the virtual
    index n q - 1, the next value, or the mean of the two around it when
    the index is whole (NumPy's lerp at 1/2: b - (b - a) / 2).

    xs: the values, sorted.
    max_bins: the bins.
    returns: the max_bins - 1 percentiles.
    """
    var n = xs.len()
    var step = 100.0 / float(max_bins)
    var out: list[float] = []
    for k in range(1, max_bins):
        var q = (float(k) * step) / 100.0
        var vi = float(n) * q - 1.0
        var prev = floor(vi)
        var gamma = vi - prev
        var lo = int(prev)
        var hi = lo + 1
        if lo < 0:
            lo = 0
        if lo > n - 1:
            lo = n - 1
        if hi < 0:
            hi = 0
        if hi > n - 1:
            hi = n - 1
        var a = xs[lo]
        var b = xs[hi]
        if gamma == 0.0:
            out.append(b - (b - a) * 0.5)
        else:
            out.append(b)
    return out

def __search_left(cdf: list[float], v: float) -> int:
    """np.searchsorted(cdf, v) (side left): the first position whose
    value is at least v.

    cdf: the ascending values.
    v: the value.
    returns: the position (cdf.len() when every value is below v).
    """
    var lo = 0
    var hi = cdf.len()
    while lo < hi:
        var mid = (lo + hi) / 2
        if cdf[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo

def __weighted_thresholds(xs: list[float], ws: list[float], max_bins: int) -> list[float]:
    """scikit-learn's _weighted_percentile(xs, ws, p, average = True) at
    each percentile of linspace(0, 100, max_bins + 1)[1:-1]: the first
    value whose cumulative weight reaches p / 100 of the total, or its
    mean with the next value when the cumulative weight lands on the
    rank (within machine epsilon).

    xs: the values, sorted, every weight positive.
    ws: their weights.
    max_bins: the bins.
    returns: the max_bins - 1 percentiles.
    """
    var n = xs.len()
    var cdf: list[float] = []
    var acc = 0.0
    for i in range(n):
        acc = acc + ws[i]
        cdf.append(acc)
    var total = cdf[n - 1]
    var step = 100.0 / float(max_bins)
    var out: list[float] = []
    for k in range(1, max_bins):
        var p = float(k) * step
        var rank = p / 100.0 * total
        if rank == 0.0:
            rank = 5e-324
        var at = __search_left(cdf, rank)
        if at > n - 1:
            at = n - 1
        var above = cdf[at] - rank
        if above > 2.220446049250313e-16:
            out.append(xs[at])
        else:
            var nxt = at + 1
            if nxt > n - 1:
                nxt = n - 1
            out.append((xs[at] + xs[nxt]) / 2.0)
    return out

def find_thresholds(col: list[float], w: list[float], max_bins: int) -> list[float]:
    """A continuous feature's bin thresholds (_find_binning_thresholds):
    the midpoints of consecutive distinct values when there are at most
    max_bins of them, else the percentiles (weighted when weights are
    given, the zero-weight samples left out); duplicates dropped, capped
    at 1e300.

    col: the feature's values.
    w: the sample weights (empty: none).
    max_bins: the bins for non-missing values.
    returns: the ascending thresholds.
    """
    var xs: list[float] = []
    var ws: list[float] = []
    if w.len() == 0:
        xs = col.clone()
        xs.sort()
    else:
        var kept: list[float] = []
        var kw: list[float] = []
        for i in range(col.len()):
            if w[i] != 0.0:
                kept.append(col[i])
                kw.append(w[i])
        var order = argsort(kept)
        for i in order:
            xs.append(kept[i])
            ws.append(kw[i])
    var distinct: list[float] = []
    for v in xs:
        if distinct.len() == 0 or v != distinct[distinct.len() - 1]:
            distinct.append(v)
    var out: list[float] = []
    if distinct.len() <= 1:
        return out
    var raw: list[float] = []
    if distinct.len() <= max_bins:
        for k in range(distinct.len() - 1):
            raw.append((distinct[k] + distinct[k + 1]) / 2.0)
    elif w.len() == 0:
        raw = __percentile_thresholds(xs, max_bins)
    else:
        raw = __weighted_thresholds(xs, ws, max_bins)
    # np.unique when there are duplicates (the percentiles ascend), then
    # the cap
    var sorted_raw = raw.clone()
    sorted_raw.sort()
    for v in sorted_raw:
        if out.len() == 0 or v != out[out.len() - 1]:
            out.append(v)
    if out.len() == raw.len():
        out = raw.clone()
    for k in range(out.len()):
        if out[k] > 1e300:
            out[k] = 1e300
    return out

def fit_bins(x: ndarray[float, 2], w: list[float], max_bins: int) -> BinMapper:
    """Fit the bins of every feature.

    x: the samples.
    w: the sample weights (empty: none).
    max_bins: the bins for non-missing values (at most 255).
    returns: the mapper.
    """
    var b = BinMapper()
    for j in range(n_features(x)):
        var col: list[float] = []
        for i in range(len(x)):
            col.append(x[i, j])
        var t = find_thresholds(col, w, max_bins)
        b.n_bins_non_missing.append(t.len() + 1)
        b.thresholds.append(t)
    return b

# ---------------------------------------------------------------- trees

@clone
class HistTree:
    """A fitted tree, as parallel arrays over its nodes (node 0 the root;
    a leaf's children are -1). The leaves' values are shrunk.

    left: each node's left child (x[feature] <= threshold).
    right: each node's right child.
    feature: each node's split feature (-1 at a leaf).
    threshold: each node's threshold (the bin's upper threshold).
    bin_threshold: each node's split bin.
    missing_left: where a NaN goes (the child with more training samples).
    value: each node's value (a leaf's: its shrunk Newton step).
    count: each node's training samples.
    """
    left: list[int] = []
    right: list[int] = []
    feature: list[int] = []
    threshold: list[float] = []
    bin_threshold: list[int] = []
    missing_left: list[bool] = []
    value: list[float] = []
    count: list[int] = []

    def predict_row(self, x: ndarray[float, 2], i: int) -> float:
        """The value of the leaf a sample falls in.

        x: the samples.
        i: the sample.
        returns: the leaf's value.
        """
        var node = 0
        while self.left[node] >= 0:
            var v = x[i, self.feature[node]]
            if isnan(v):
                if self.missing_left[node]:
                    node = self.left[node]
                else:
                    node = self.right[node]
            elif v <= self.threshold[node]:
                node = self.left[node]
            else:
                node = self.right[node]
        return self.value[node]

    def n_leaves(self) -> int:
        """The leaf count.

        returns: the leaves.
        """
        var k = 0
        for l in self.left:
            if l < 0:
                k += 1
        return k

@clone
class HistParams:
    """A tree's growth parameters (scikit-learn's names; -1 is None).

    max_leaf_nodes: the most leaves (-1: unlimited).
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_leaf: the fewest samples a leaf holds.
    l2_regularization: the L2 penalty on the leaf values.
    shrinkage: the learning rate.
    """
    max_leaf_nodes: int = 31
    max_depth: int = (-1)
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    shrinkage: float = 1.0

class __Grown:
    """A grown tree and its leaf values on the training samples.

    tree: the tree.
    update: each training sample's leaf value.
    """
    tree: HistTree
    update: list[float]

@clone
class __Hist:
    """A node's histograms, every feature's bins end to end.

    g: the gradient sums.
    h: the hessian sums (constant hessians: unused).
    c: the sample counts.
    """
    g: list[float]
    h: list[float]
    c: list[int]

def __brute(
    binned: list[list[int]],
    part: list[int],
    start: int,
    stop: int,
    g: list[float],
    h: list[float],
    const_hess: bool,
    nb: int,
) -> __Hist:
    """A node's histograms from its samples (compute_histograms_brute):
    the sums in the node's sample order.

    binned: the bins, feature by feature.
    part: the partition of the samples.
    start: the node's first position.
    stop: the node's end.
    g: the gradients (float32 values).
    h: the hessians.
    const_hess: the hessians are constant (not summed).
    nb: the bins per feature.
    returns: the histograms.
    """
    var m = binned.len()
    var hg: list[float] = []
    var hh: list[float] = []
    var hc: list[int] = []
    for k in range(m * nb):
        hg.append(0.0)
        hh.append(0.0)
        hc.append(0)
    for f in range(m):
        var base = f * nb
        for q in range(start, stop):
            var i = part[q]
            var b = base + binned[f][i]
            hg[b] = hg[b] + g[i]
            if not const_hess:
                hh[b] = hh[b] + h[i]
            hc[b] += 1
    return __Hist(hg, hh, hc)

def __subtract(parent: __Hist, child: __Hist) -> __Hist:
    """The sibling's histograms: the parent's minus the child's
    (compute_histograms_subtraction).

    parent: the parent's histograms.
    child: one child's.
    returns: the other child's.
    """
    var hg: list[float] = []
    var hh: list[float] = []
    var hc: list[int] = []
    for k in range(parent.g.len()):
        hg.append(parent.g[k] - child.g[k])
        hh.append(parent.h[k] - child.h[k])
        hc.append(parent.c[k] - child.c[k])
    return __Hist(hg, hh, hc)

@clone
class __Split:
    """A node's best split (scikit-learn's split_info_struct).

    gain: the loss reduction (-1: none).
    feature: the feature.
    bin: the last bin going left.
    gl: the left child's gradient sum.
    hl: the left child's hessian sum.
    gr: the right child's gradient sum.
    hr: the right child's hessian sum.
    nl: the left child's samples.
    vl: the left child's value.
    vr: the right child's value.
    """
    gain: float = (-1.0)
    feature: int = 0
    bin: int = 0
    gl: float = 0.0
    hl: float = 0.0
    gr: float = 0.0
    hr: float = 0.0
    nl: int = 0
    vl: float = 0.0
    vr: float = 0.0

def __node_value(sg: float, sh: float, l2: float) -> float:
    """compute_node_value without bounds: -G / (H + l2 + 1e-15).

    sg: the gradient sum.
    sh: the hessian sum.
    l2: the L2 penalty.
    returns: the value.
    """
    return -sg / (sh + l2 + 1e-15)

def __find_split(
    hist: __Hist,
    nb: int,
    n_bins_nm: list[int],
    n: int,
    sum_g: float,
    sum_h: float,
    value: float,
    const_hess: bool,
    min_samples_leaf: int,
    l2: float,
) -> __Split:
    """find_node_split: per feature the best bin scanned left to right
    (a split replaces the best only when its gain is strictly larger, and
    positive), then the best feature (strictly larger gain, the first on
    a tie).

    hist: the node's histograms.
    nb: the bins per feature.
    n_bins_nm: the bins used per feature.
    n: the node's samples.
    sum_g: the node's gradient sum.
    sum_h: the node's hessian sum.
    value: the node's value.
    const_hess: the hessians are constant (the counts are summed).
    min_samples_leaf: the fewest samples a child holds.
    l2: the L2 penalty.
    returns: the best split (gain -1: none).
    """
    var best = __Split()
    var m = n_bins_nm.len()
    var loss_current = sum_g * value
    for f in range(m):
        var end = n_bins_nm[f] - 1
        var base = f * nb
        var sgl = 0.0
        var shl = 0.0
        var nl = 0
        var found = false
        var best_gain = -1.0
        var best_bin = 0
        var best_sgl = 0.0
        var best_shl = 0.0
        var best_nl = 0
        for b in range(end):
            nl += hist.c[base + b]
            var nr = n - nl
            if const_hess:
                shl = shl + float(hist.c[base + b])
            else:
                shl = shl + hist.h[base + b]
            var shr = sum_h - shl
            sgl = sgl + hist.g[base + b]
            var sgr = sum_g - sgl
            if nl < min_samples_leaf:
                continue
            if nr < min_samples_leaf:
                break
            if shl < 0.001:
                continue
            if shr < 0.001:
                break
            var vl = __node_value(sgl, shl, l2)
            var vr = __node_value(sgr, shr, l2)
            var gain = loss_current
            gain = gain - sgl * vl
            gain = gain - sgr * vr
            if gain > best_gain and gain > 0.0:
                found = true
                best_gain = gain
                best_bin = b
                best_sgl = sgl
                best_shl = shl
                best_nl = nl
        if found and (f == 0 or best_gain > best.gain):
            best.gain = best_gain
            best.feature = f
            best.bin = best_bin
            best.gl = best_sgl
            best.hl = best_shl
            best.gr = sum_g - best_sgl
            best.hr = sum_h - best_shl
            best.nl = best_nl
            best.vl = __node_value(best.gl, best.hl, l2)
            best.vr = __node_value(best.gr, best.hr, l2)
    return best

def __heap_push(heap: var list[int], gain: list[float], item: int):
    """heapq.heappush, a node before another when its gain is larger
    (TreeNode.__lt__).

    heap: the heap of nodes.
    gain: each node's split gain.
    item: the node.
    """
    heap.append(item)
    __sift_down(heap, gain, 0, heap.len() - 1)

def __heap_pop(heap: var list[int], gain: list[float]) -> int:
    """heapq.heappop.

    heap: the heap of nodes, not empty.
    gain: each node's split gain.
    returns: the node of largest gain.
    """
    var last = -1
    match heap.pop():
        case Some(v):
            last = v
        case None:
            return -1
    if heap.len() == 0:
        return last
    var top = heap[0]
    heap[0] = last
    __sift_up(heap, gain, 0)
    return top

def __sift_down(heap: var list[int], gain: list[float], startpos: int, pos0: int):
    """heapq._siftdown: move an item up toward the root.

    heap: the heap.
    gain: each node's split gain.
    startpos: the root position.
    pos0: the item's position.
    """
    var pos = pos0
    var item = heap[pos]
    while pos > startpos:
        var parentpos = (pos - 1) / 2
        var parent = heap[parentpos]
        if gain[item] > gain[parent]:
            heap[pos] = parent
            pos = parentpos
            continue
        break
    heap[pos] = item

def __sift_up(heap: var list[int], gain: list[float], pos0: int):
    """heapq._siftup: move the smaller child up until a leaf is reached,
    then sift the item down.

    heap: the heap.
    gain: each node's split gain.
    pos0: the item's position.
    """
    var endpos = heap.len()
    var pos = pos0
    var item = heap[pos]
    var childpos = 2 * pos + 1
    while childpos < endpos:
        var rightpos = childpos + 1
        if rightpos < endpos and not (gain[heap[childpos]] > gain[heap[rightpos]]):
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = item
    __sift_down(heap, gain, pos0, pos)

class __Nodes:
    """The grower's nodes, as parallel arrays.

    depth: each node's depth.
    start: each node's first position in the partition.
    stop: each node's end.
    sum_g: each node's gradient sum.
    sum_h: each node's hessian sum.
    value: each node's value.
    is_leaf: each node is a finalized leaf.
    left: each node's left child (-1: none).
    right: each node's right child.
    split: each node's best split.
    gain: each node's split gain (the heap's key).
    hist: each node's histograms while needed.
    """
    depth: list[int] = []
    start: list[int] = []
    stop: list[int] = []
    sum_g: list[float] = []
    sum_h: list[float] = []
    value: list[float] = []
    is_leaf: list[bool] = []
    left: list[int] = []
    right: list[int] = []
    split: list[__Split] = []
    gain: list[float] = []
    hist: list[__Hist] = []

    def add(
        var self,
        depth: int,
        start: int,
        stop: int,
        sum_g: float,
        sum_h: float,
        value: float,
    ) -> int:
        """Add a node.

        depth: its depth.
        start: its first position.
        stop: its end.
        sum_g: its gradient sum.
        sum_h: its hessian sum.
        value: its value.
        returns: its index.
        """
        self.depth.append(depth)
        self.start.append(start)
        self.stop.append(stop)
        self.sum_g.append(sum_g)
        self.sum_h.append(sum_h)
        self.value.append(value)
        self.is_leaf.append(false)
        self.left.append(-1)
        self.right.append(-1)
        self.split.append(__Split())
        self.gain.append(-1.0)
        self.hist.append(__Hist([], [], []))
        return self.depth.len() - 1

def grow_tree(
    binned: list[list[int]],
    g: list[float],
    h: list[float],
    const_hess: bool,
    n_bins: int,
    n_bins_nm: list[int],
    thresholds: list[list[float]],
    p: HistParams,
) -> __Grown:
    """Grow one tree as scikit-learn's TreeGrower: best first (the node
    of largest gain split next), the histograms of the smaller child
    summed and the larger's by subtraction, max_leaf_nodes, max_depth
    and min_samples_leaf as there; the leaves shrunk at the end.

    binned: the bins, feature by feature.
    g: the gradients (float32 values).
    h: the hessians (float32 values; constant: unused).
    const_hess: the hessians are all 1.
    n_bins: the bins per feature, the missing-value bin included.
    n_bins_nm: the bins used per feature.
    thresholds: the bin thresholds per feature.
    p: the growth parameters.
    returns: the tree and the training samples' leaf values.
    """
    var n = g.len()
    var part: list[int] = []
    for i in range(n):
        part.append(i)
    var nd = __Nodes()
    var heap: list[int] = []
    var leaves: list[int] = []
    var msl = p.min_samples_leaf
    var l2 = p.l2_regularization
    var root_hist = __brute(binned, part, 0, n, g, h, const_hess, n_bins)
    var sum_g = np_sum(root_hist.g[0:n_bins])
    var sum_h = float(n)
    if not const_hess:
        sum_h = np_sum(root_hist.h[0:n_bins])
    var root = nd.add(0, 0, n, sum_g, sum_h, 0.0)
    if n < 2 * msl or sum_h < 0.001:
        nd.is_leaf[root] = true
        leaves.append(root)
    else:
        var sp = __find_split(
            root_hist,
            n_bins,
            n_bins_nm,
            n,
            sum_g,
            sum_h,
            0.0,
            const_hess,
            msl,
            l2,
        )
        var root_gain = sp.gain
        nd.gain[root] = root_gain
        nd.split[root] = sp
        if root_gain <= 0.0:
            nd.is_leaf[root] = true
            leaves.append(root)
        else:
            nd.hist[root] = root_hist
            __heap_push(heap, nd.gain, root)
    while heap.len() > 0:
        var node = __heap_pop(heap, nd.gain)
        var sp = nd.split[node].clone()
        # split_indices: a stable partition of the node's samples
        var lo = nd.start[node]
        var hi = nd.stop[node]
        var lefts: list[int] = []
        var rights: list[int] = []
        for q in range(lo, hi):
            var i = part[q]
            if binned[sp.feature][i] <= sp.bin:
                lefts.append(i)
            else:
                rights.append(i)
        for k in range(lefts.len()):
            part[lo + k] = lefts[k]
        for k in range(rights.len()):
            part[lo + lefts.len() + k] = rights[k]
        var mid = lo + lefts.len()
        var depth = nd.depth[node] + 1
        var n_leaf_nodes = leaves.len() + heap.len() + 2
        var lc = nd.add(depth, lo, mid, sp.gl, sp.hl, sp.vl)
        var rc = nd.add(depth, mid, hi, sp.gr, sp.hr, sp.vr)
        nd.left[node] = lc
        nd.right[node] = rc
        var nl = mid - lo
        var nr = hi - mid
        if p.max_leaf_nodes > 0 and n_leaf_nodes == p.max_leaf_nodes:
            nd.is_leaf[lc] = true
            nd.is_leaf[rc] = true
            leaves.append(lc)
            leaves.append(rc)
            while heap.len() > 0:
                match heap.pop():
                    case Some(v):
                        nd.is_leaf[v] = true
                        leaves.append(v)
                    case None:
                        break
            nd.hist[node] = __Hist([], [], [])
            continue
        if p.max_depth > 0 and depth == p.max_depth:
            nd.is_leaf[lc] = true
            nd.is_leaf[rc] = true
            leaves.append(lc)
            leaves.append(rc)
            nd.hist[node] = __Hist([], [], [])
            continue
        if nl < 2 * msl:
            nd.is_leaf[lc] = true
            leaves.append(lc)
        if nr < 2 * msl:
            nd.is_leaf[rc] = true
            leaves.append(rc)
        if not nd.is_leaf[lc] or not nd.is_leaf[rc]:
            var small = rc
            var large = lc
            if nl < nr:
                small = lc
                large = rc
            var hs = __brute(
                binned,
                part,
                nd.start[small],
                nd.stop[small],
                g,
                h,
                const_hess,
                n_bins,
            )
            var hl = __subtract(nd.hist[node], hs)
            nd.hist[small] = hs
            nd.hist[large] = hl
            for c in [lc, rc]:
                if nd.is_leaf[c]:
                    continue
                var cs = __find_split(
                    nd.hist[c],
                    n_bins,
                    n_bins_nm,
                    nd.stop[c] - nd.start[c],
                    nd.sum_g[c],
                    nd.sum_h[c],
                    nd.value[c],
                    const_hess,
                    msl,
                    l2,
                )
                var cgain = cs.gain
                nd.gain[c] = cgain
                nd.split[c] = cs
                if cgain <= 0.0:
                    nd.is_leaf[c] = true
                    leaves.append(c)
                else:
                    __heap_push(heap, nd.gain, c)
            for c in [lc, rc]:
                if nd.is_leaf[c]:
                    nd.hist[c] = __Hist([], [], [])
        nd.hist[node] = __Hist([], [], [])
    # the shrinkage, then the predictor's arrays
    for leaf in leaves:
        nd.value[leaf] = nd.value[leaf] * p.shrinkage
    var t = HistTree()
    var upd: list[float] = []
    for i in range(n):
        upd.append(0.0)
    for k in range(nd.depth.len()):
        t.count.append(nd.stop[k] - nd.start[k])
        t.value.append(nd.value[k])
        if nd.left[k] >= 0:
            var f = nd.split[k].feature
            var b = nd.split[k].bin
            t.left.append(nd.left[k])
            t.right.append(nd.right[k])
            t.feature.append(f)
            t.bin_threshold.append(b)
            if b == n_bins_nm[f] - 1:
                t.threshold.append(inf)
            else:
                t.threshold.append(thresholds[f][b])
            var cl = nd.stop[nd.left[k]] - nd.start[nd.left[k]]
            var cr = nd.stop[nd.right[k]] - nd.start[nd.right[k]]
            t.missing_left.append(cl > cr)
        else:
            t.left.append(-1)
            t.right.append(-1)
            t.feature.append(-1)
            t.bin_threshold.append(0)
            t.threshold.append(0.0)
            t.missing_left.append(false)
    for leaf in leaves:
        for q in range(nd.start[leaf], nd.stop[leaf]):
            upd[part[q]] = nd.value[leaf]
    return __Grown(t, upd)

# ---------------------------------------------------------------- losses

def __logit(p: float) -> float:
    """scipy.special.logit: log(p / (1 - p)), by log1p near 1/2.

    p: the probability.
    returns: the log-odds.
    """
    if p < 0.3 or p > 0.65:
        return log(p / (1.0 - p))
    var s = 2.0 * (p - 0.5)
    return log1p(s) - log1p(-s)

def __expit(z: float) -> float:
    """scipy.special.expit: 1 / (1 + exp(-z)).

    z: the raw prediction.
    returns: the probability.
    """
    return 1.0 / (1.0 + exp(-z))

def __average(v: list[float], w: list[float]) -> float:
    """np.average: the mean (pairwise sums), weighted when weights are
    given (sum(v w) / sum(w)).

    v: the values.
    w: the weights (empty: none).
    returns: the average.
    """
    if w.len() == 0:
        return np_sum(v) / float(v.len())
    var vw: list[float] = []
    for i in range(v.len()):
        vw.append(v[i] * w[i])
    return np_sum(vw) / np_sum(w)

def __baseline(y: list[float], k: int, w: list[float]) -> list[float]:
    """The loss's fit_intercept_only: the (weighted) mean (regression),
    its logit clipped to [10 eps, 1 - 10 eps] (two classes), or the
    symmetric multinomial logit of the class shares clipped to [eps, 1 -
    eps] (log(p / gmean(p))).

    y: the targets, or the class indices as floats.
    k: the classes (0: regression).
    w: the sample weights (empty: none).
    returns: one raw prediction per tree column.
    """
    var eps = 2.220446049250313e-16
    if k == 0:
        return [__average(y, w)]
    if k == 2:
        var pr = __average(y, w)
        if pr < 10.0 * eps:
            pr = 10.0 * eps
        if pr > 1.0 - 10.0 * eps:
            pr = 1.0 - 10.0 * eps
        return [__logit(pr)]
    var ps: list[float] = []
    var lsum = 0.0
    for c in range(k):
        var ind: list[float] = []
        for v in y:
            if v == float(c):
                ind.append(1.0)
            else:
                ind.append(0.0)
        var pr = __average(ind, w)
        if pr < eps:
            pr = eps
        if pr > 1.0 - eps:
            pr = 1.0 - eps
        ps.append(pr)
        lsum = lsum + log(pr)
    var gm = exp(lsum / float(k))
    var out: list[float] = []
    for c in range(k):
        out.append(log(ps[c] / gm))
    return out

def __f32(v: float) -> float:
    """A float rounded to float32 (G_H_DTYPE).

    v: the value.
    returns: the rounded value.
    """
    return float(float32(v))

class __GradHess:
    """The gradients and hessians of one iteration, per tree column.

    g: the gradients (float32 values).
    h: the hessians (float32 values).
    """
    g: list[list[float]]
    h: list[list[float]]

def __grad_hess(raw: ndarray[float, 2], y: list[float], k: int, w: list[float]) -> __GradHess:
    """The loss's gradient_hessian (scikit-learn's _loss): computed in
    float64 (times the sample weight), stored as float32.

    raw: the raw predictions, one column per tree.
    y: the targets, or the class indices as floats.
    k: the classes (0: regression).
    w: the sample weights (empty: none).
    returns: the gradients and hessians.
    """
    var n = y.len()
    var cols = 1
    if k > 2:
        cols = k
    var gs: list[list[float]] = []
    var hs: list[list[float]] = []
    for c in range(cols):
        gs.append([])
        hs.append([])
    var p: list[float] = []
    for c in range(cols):
        p.append(0.0)
    for i in range(n):
        var sw = 1.0
        if w.len() > 0:
            sw = w[i]
        if k == 0:
            var gr = raw[i, 0] - y[i]
            if w.len() > 0:
                gs[0].append(__f32(sw * gr))
                hs[0].append(__f32(sw * 1.0))
            else:
                gs[0].append(__f32(gr))
                hs[0].append(1.0)
        elif k == 2:
            var r = raw[i, 0]
            var gr = 0.0
            var he = 0.0
            if r > -37.0:
                var e = exp(-r)
                gr = ((1.0 - y[i]) - y[i] * e) / (1.0 + e)
                he = e / ((1.0 + e) * (1.0 + e))
            else:
                he = exp(r)
                gr = he - y[i]
            if w.len() > 0:
                gs[0].append(__f32(sw * gr))
                hs[0].append(__f32(sw * he))
            else:
                gs[0].append(__f32(gr))
                hs[0].append(__f32(he))
        else:
            var mx = raw[i, 0]
            for c in range(1, k):
                if mx < raw[i, c]:
                    mx = raw[i, c]
            var se = 0.0
            for c in range(k):
                p[c] = exp(raw[i, c] - mx)
                se = se + p[c]
            for c in range(k):
                var pc = p[c] / se
                var yc = 0.0
                if y[i] == float(c):
                    yc = 1.0
                if w.len() > 0:
                    gs[c].append(__f32((pc - yc) * sw))
                    hs[c].append(__f32((pc * (1.0 - pc)) * sw))
                else:
                    gs[c].append(__f32(pc - yc))
                    hs[c].append(__f32(pc * (1.0 - pc)))
    return __GradHess(gs, hs)

# ---------------------------------------------------------------- boosting

class __Boosted:
    """A boosting fit.

    mapper: the bins.
    trees: per iteration, one tree per column.
    baseline: the initial raw prediction per column.
    """
    mapper: BinMapper
    trees: list[list[HistTree]]
    baseline: list[float]

def __check_params(
    who: str,
    learning_rate: float,
    max_iter: int,
    max_leaf_nodes: int,
    max_depth: int,
    min_samples_leaf: int,
    l2_regularization: float,
    max_bins: int,
) throws ValueError:
    """Raise on a parameter out of scikit-learn's range.

    who: the estimator, for the message.
    learning_rate: the shrinkage.
    max_iter: the iterations.
    max_leaf_nodes: the most leaves (-1: None).
    max_depth: the deepest leaf (-1: None).
    min_samples_leaf: the fewest samples per leaf.
    l2_regularization: the L2 penalty.
    max_bins: the bins.
    throws ValueError: a parameter out of range.
    """
    if learning_rate <= 0.0:
        raise ValueError(who + ": learning_rate must be positive")
    if max_iter < 1:
        raise ValueError(who + ": max_iter must be at least 1")
    if max_leaf_nodes != -1 and max_leaf_nodes < 2:
        raise ValueError(who + ": max_leaf_nodes must be at least 2 (or -1 for none)")
    if max_depth != -1 and max_depth < 1:
        raise ValueError(who + ": max_depth must be at least 1 (or -1 for none)")
    if min_samples_leaf < 1:
        raise ValueError(who + ": min_samples_leaf must be at least 1")
    if l2_regularization < 0.0:
        raise ValueError(who + ": l2_regularization must be at least 0")
    if max_bins < 2 or max_bins > 255:
        raise ValueError(who + ": max_bins must be in [2, 255]")

def __boost(
    x: ndarray[float, 2],
    y: list[float],
    k: int,
    w: list[float],
    max_iter: int,
    max_bins: int,
    p: HistParams,
) -> __Boosted throws ValueError:
    """scikit-learn's BaseHistGradientBoosting.fit without early stopping:
    the bins, the baseline, then per iteration the gradients and hessians
    at the current raw predictions and one tree per column, each added to
    its column's raw predictions.

    x: the samples (no NaN).
    y: the targets, or the class indices as floats.
    k: the classes (0: regression; 2: binary).
    w: the sample weights (empty: none).
    max_iter: the iterations.
    max_bins: the bins for non-missing values.
    p: the tree parameters.
    returns: the fit.
    throws ValueError: a NaN in X.
    """
    var n = len(x)
    var m = n_features(x)
    for i in range(n):
        for j in range(m):
            if isnan(x[i, j]):
                raise ValueError("HistGradientBoosting: missing values are not supported when fitting")
    var mapper = fit_bins(x, w, max_bins)
    var binned = mapper.transform(x)
    var n_bins = max_bins + 1
    var cols = 1
    if k > 2:
        cols = k
    var base = __baseline(y, k, w)
    var raw = zeros2(n, cols)
    for i in range(n):
        for c in range(cols):
            raw[i, c] = raw[i, c] + base[c]
    var const_hess = k == 0 and w.len() == 0
    var trees: list[list[HistTree]] = []
    for it in range(max_iter):
        var gh = __grad_hess(raw, y, k, w)
        var row: list[HistTree] = []
        for c in range(cols):
            var gr = grow_tree(
                binned,
                gh.g[c],
                gh.h[c],
                const_hess,
                n_bins,
                mapper.n_bins_non_missing,
                mapper.thresholds,
                p,
            )
            for i in range(n):
                raw[i, c] = raw[i, c] + gr.update[i]
            row.append(gr.tree.clone())
        trees.append(row)
    return __Boosted(mapper, trees, base)

def __raw_predict(
    trees: list[list[HistTree]],
    baseline: list[float],
    x: ndarray[float, 2],
) -> ndarray[float, 2]:
    """The raw predictions: the baseline plus every tree's leaf value, in
    iteration order.

    trees: per iteration, one tree per column.
    baseline: the initial raw prediction per column.
    x: the samples.
    returns: one column per tree column.
    """
    var cols = baseline.len()
    var out = zeros2(len(x), cols)
    for i in range(len(x)):
        for c in range(cols):
            out[i, c] = out[i, c] + baseline[c]
    for row in trees:
        for c in range(cols):
            for i in range(len(x)):
                out[i, c] = out[i, c] + row[c].predict_row(x, i)
    return out

# ---------------------------------------------------------------- estimators

@clone
class HistGradientBoostingRegressor:
    """Histogram-based gradient boosting on the squared error
    (scikit-learn's HistGradientBoostingRegressor, early_stopping =
    False).

    learning_rate: the shrinkage of the leaves.
    max_iter: the boosting iterations (trees).
    max_leaf_nodes: the most leaves per tree (-1: unlimited).
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_leaf: the fewest samples a leaf holds.
    l2_regularization: the L2 penalty on the leaf values.
    max_bins: the bins per feature (at most 255).
    random_state: the seed (unused without early stopping, subsampling
        or the binning subsample; kept for scikit-learn's signature).
    bin_mapper: the fitted bins.
    trees: the fitted trees, one per iteration.
    baseline: the fitted initial prediction.
    n_iter: the iterations made.
    n_features_in: the fitted feature count.
    """
    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31
    max_depth: int = (-1)
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    max_bins: int = 255
    random_state: int = 0
    bin_mapper: BinMapper = (BinMapper())
    trees: list[list[HistTree]] = []
    baseline: list[float] = []
    n_iter: int = 0
    n_features_in: int = 0

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        w: list[float],
    ) throws ValueError:
        """Fit, weighted when weights are given.

        x: the samples.
        y: the targets.
        w: the sample weights (empty: none).
        throws ValueError: shapes that differ, a NaN, or a bad parameter.
        """
        check_xy(x, y, "HistGradientBoostingRegressor")
        __check_params(
            "HistGradientBoostingRegressor",
            self.learning_rate,
            self.max_iter,
            self.max_leaf_nodes,
            self.max_depth,
            self.min_samples_leaf,
            self.l2_regularization,
            self.max_bins,
        )
        var yr: list[float] = []
        for i in range(len(y)):
            yr.append(y[i])
        var p = HistParams(
            self.max_leaf_nodes,
            self.max_depth,
            self.min_samples_leaf,
            self.l2_regularization,
            self.learning_rate,
        )
        var b = __boost(x, yr, 0, w, self.max_iter, self.max_bins, p)
        self.bin_mapper = b.mapper.clone()
        self.trees = b.trees.clone()
        self.baseline = b.baseline.clone()
        self.n_iter = self.trees.len()
        self.n_features_in = n_features(x)

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the trees.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, a NaN, or a bad parameter.
        """
        self.__fit(x, y, [])

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the trees with sample weights (as scikit-learn's fit given
        sample weights: weighted bin thresholds, baseline, gradients and
        hessians).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, a NaN, or a
            bad parameter.
        """
        check_xy(x, y, "HistGradientBoostingRegressor")
        self.__fit(
            x,
            y,
            check_sample_weight(sample_weight, len(x), "HistGradientBoostingRegressor"),
        )

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """Predict.

        x: the samples.
        returns: the predictions.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "HistGradientBoostingRegressor")
        var raw = __raw_predict(self.trees, self.baseline, x)
        var out = zeros(len(x))
        for i in range(len(x)):
            out[i] = raw[i, 0]
        return out

@clone
class HistGradientBoostingClassifier:
    """Histogram-based gradient boosting on the log-loss (scikit-learn's
    HistGradientBoostingClassifier, early_stopping = False): one tree per
    iteration on the binomial loss for two classes, one per class on the
    multinomial loss for more.

    learning_rate: the shrinkage of the leaves.
    max_iter: the boosting iterations.
    max_leaf_nodes: the most leaves per tree (-1: unlimited).
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_leaf: the fewest samples a leaf holds.
    l2_regularization: the L2 penalty on the leaf values.
    max_bins: the bins per feature (at most 255).
    random_state: the seed (unused, as for the regressor).
    bin_mapper: the fitted bins.
    trees: the fitted trees, per iteration then column.
    baseline: the fitted initial raw predictions.
    classes: the fitted classes, sorted.
    n_iter: the iterations made.
    n_features_in: the fitted feature count.
    """
    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31
    max_depth: int = (-1)
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    max_bins: int = 255
    random_state: int = 0
    bin_mapper: BinMapper = (BinMapper())
    trees: list[list[HistTree]] = []
    baseline: list[float] = []
    classes: list[float] = []
    n_iter: int = 0
    n_features_in: int = 0

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        w: list[float],
    ) throws ValueError:
        """Fit, weighted when weights are given.

        x: the samples.
        y: the class labels.
        w: the sample weights (empty: none).
        throws ValueError: shapes that differ, one class, a NaN, or a bad
            parameter.
        """
        check_xy(x, y, "HistGradientBoostingClassifier")
        __check_params(
            "HistGradientBoostingClassifier",
            self.learning_rate,
            self.max_iter,
            self.max_leaf_nodes,
            self.max_depth,
            self.min_samples_leaf,
            self.l2_regularization,
            self.max_bins,
        )
        self.classes = unique(y)
        var k = self.classes.len()
        if k < 2:
            raise ValueError("HistGradientBoostingClassifier: needs at least two classes")
        var yk: list[float] = []
        for i in range(len(y)):
            yk.append(float(class_index(self.classes, y[i])))
        var p = HistParams(
            self.max_leaf_nodes,
            self.max_depth,
            self.min_samples_leaf,
            self.l2_regularization,
            self.learning_rate,
        )
        var b = __boost(x, yk, k, w, self.max_iter, self.max_bins, p)
        self.bin_mapper = b.mapper.clone()
        self.trees = b.trees.clone()
        self.baseline = b.baseline.clone()
        self.n_iter = self.trees.len()
        self.n_features_in = n_features(x)

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit the trees.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, one class, a NaN, or a bad
            parameter.
        """
        self.__fit(x, y, [])

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit the trees with sample weights.

        x: the samples.
        y: the class labels.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, one class, a
            NaN, or a bad parameter.
        """
        check_xy(x, y, "HistGradientBoostingClassifier")
        self.__fit(
            x,
            y,
            check_sample_weight(sample_weight, len(x), "HistGradientBoostingClassifier"),
        )

    def decision_function(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The raw predictions: one column (the log-odds of the second
        class) for two classes, one per class for more.

        x: the samples.
        returns: the scores.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "HistGradientBoostingClassifier")
        return __raw_predict(self.trees, self.baseline, x)

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The class probabilities (expit, or the softmax).

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        var raw = self.decision_function(x)
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            if k == 2:
                var pr = __expit(raw[i, 0])
                out[i, 1] = pr
                out[i, 0] = 1.0 - pr
            else:
                var mx = raw[i, 0]
                for c in range(1, k):
                    if raw[i, c] > mx:
                        mx = raw[i, c]
                var s = 0.0
                var e: list[float] = []
                for c in range(k):
                    e.append(exp(raw[i, c] - mx))
                    s = s + e[c]
                for c in range(k):
                    out[i, c] = e[c] / s
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class (two classes: the second when the raw
        prediction is positive).

        x: the samples.
        returns: the labels.
        throws ValueError: another feature count, or not fitted.
        """
        var raw = self.decision_function(x)
        var out = zeros(len(x))
        for i in range(len(x)):
            if self.classes.len() == 2:
                if raw[i, 0] > 0.0:
                    out[i] = self.classes[1]
                else:
                    out[i] = self.classes[0]
            else:
                var best = 0
                for c in range(1, self.classes.len()):
                    if raw[i, c] > raw[i, best]:
                        best = c
                out[i] = self.classes[best]
        return out
