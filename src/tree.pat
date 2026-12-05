"""patlearn.tree: CART decision trees, as scikit-learn's
sklearn.tree (BestSplitter, depth-first growth).

The features are rounded to float32 as scikit-learn's trees read them;
every threshold is the midpoint of two consecutive distinct values; a
split replaces the best one only when strictly better, the features
visited in a random order of which `max_features`
non-constant ones are tried, drawn as scikit-learn's splitter draws
them (a random_state gives scikit-learn's tree). The criteria are gini, entropy (log base 2)
and squared_error; leaves are the class proportions or the mean.
"""

from base import Estimator, Classifier, RandR, np_random_state, splitter_rng, check_xy, check_sample_weight, ones, check_features, n_features, zeros, zeros2, unique, class_index, argsort

@clone
class Tree:
    """A fitted tree, as parallel arrays over its nodes (node 0 the
    root; a leaf's children are -1).

    left: each node's left child (samples with x[feature] <= threshold).
    right: each node's right child.
    feature: each node's split feature (-1 at a leaf).
    threshold: each node's threshold.
    impurity: each node's impurity.
    n_node_samples: each node's sample count.
    weighted_n_node_samples: each node's sample weight.
    value: each node's value: the class proportions, or the mean.
    n_outputs: the values per node (the classes, or 1).
    """
    left: list[int] = []
    right: list[int] = []
    feature: list[int] = []
    threshold: list[float] = []
    impurity: list[float] = []
    n_node_samples: list[int] = []
    weighted_n_node_samples: list[float] = []
    value: list[list[float]] = []
    n_outputs: int = 1

    def apply(self, x: ndarray[float, 2], i: int) -> int:
        """The leaf a sample falls in.

        x: the samples.
        i: the sample.
        returns: the leaf's node.
        """
        var node = 0
        while self.left[node] >= 0:
            var v = float(float32(x[i, self.feature[node]]))
            if v <= self.threshold[node]:
                node = self.left[node]
            else:
                node = self.right[node]
        return node

    def max_depth(self) -> int:
        """The depth of the deepest leaf (the root alone: 0).

        returns: the depth.
        """
        var depth: list[int] = []
        for node in range(self.left.len()):
            depth.append(0)
        var best = 0
        # a child is added after its parent: one pass in node order
        for node in range(self.left.len()):
            if self.left[node] >= 0:
                depth[self.left[node]] = depth[node] + 1
                depth[self.right[node]] = depth[node] + 1
            if depth[node] > best:
                best = depth[node]
        return best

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
class TreeParams:
    """A tree's growth parameters (scikit-learn's names).

    criterion: "gini", "entropy" or "squared_error".
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split (0: all).
    """
    criterion: str = "gini"
    max_depth: int = (-1)
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: int = 0

class __Crit:
    """scikit-learn's Criterion state over samples[start:end]: the node's
    weighted sums, the left part's and the right part's, updated as its
    update() does (forward from the last position, or backward from the
    end when that is nearer), so every sum is the same float.

    cls: classification.
    crit: the criterion.
    k: the classes (classification).
    start: the node's first position.
    end: the node's end.
    pos: the current split position.
    wn: the node's weight.
    total: the node's class weights, or [sum w y].
    sq_total: the node's sum of (w y) y (regression).
    left: the left part's sums.
    right: the right part's sums.
    wl: the left part's weight.
    wr: the right part's weight.
    """
    cls: bool
    crit: str
    k: int
    start: int = 0
    end: int = 0
    pos: int = 0
    wn: float = 0.0
    total: list[float] = []
    sq_total: float = 0.0
    left: list[float] = []
    right: list[float] = []
    wl: float = 0.0
    wr: float = 0.0

    def init(
        var self,
        samples: list[int],
        start: int,
        end: int,
        yk: list[int],
        yr: list[float],
        w: list[float],
    ):
        """The node's sums, in the order of its samples.

        samples: the samples.
        start: the node's first position.
        end: the node's end.
        yk: the class indices.
        yr: the targets.
        w: the weights.
        """
        self.start = start
        self.end = end
        self.total = []
        var width = 1
        if self.cls:
            width = self.k
        for c in range(width):
            self.total.append(0.0)
        self.sq_total = 0.0
        self.wn = 0.0
        for q in range(start, end):
            var i = samples[q]
            if self.cls:
                self.total[yk[i]] = self.total[yk[i]] + w[i]
            else:
                var wy = w[i] * yr[i]
                self.total[0] = self.total[0] + wy
                self.sq_total = fma(wy, yr[i], self.sq_total)
            self.wn = self.wn + w[i]
        self.reset()

    def reset(var self):
        """Everything right: pos = start."""
        self.pos = self.start
        self.left = []
        for v in self.total:
            self.left.append(0.0)
        self.right = self.total.clone()
        self.wl = 0.0
        self.wr = self.wn

    def update(
        var self,
        new_pos: int,
        samples: list[int],
        yk: list[int],
        yr: list[float],
        w: list[float],
    ):
        """Move the split to new_pos.

        new_pos: the new position.
        samples: the samples.
        yk: the class indices.
        yr: the targets.
        w: the weights.
        """
        if new_pos - self.pos <= self.end - new_pos:
            for q in range(self.pos, new_pos):
                var i = samples[q]
                if self.cls:
                    self.left[yk[i]] = self.left[yk[i]] + w[i]
                else:
                    self.left[0] = fma(w[i], yr[i], self.left[0])
                self.wl = self.wl + w[i]
        else:
            # reverse_reset: everything left, then the right part removed
            self.left = self.total.clone()
            self.wl = self.wn
            var q = self.end - 1
            while q >= new_pos:
                var i = samples[q]
                if self.cls:
                    self.left[yk[i]] = self.left[yk[i]] - w[i]
                else:
                    self.left[0] = fma(-w[i], yr[i], self.left[0])
                self.wl = self.wl - w[i]
                q -= 1
        self.wr = self.wn - self.wl
        for c in range(self.total.len()):
            self.right[c] = self.total[c] - self.left[c]
        self.pos = new_pos

    def node_impurity(self) -> float:
        """The node's impurity.

        returns: the impurity.
        """
        if self.cls:
            return __class_impurity(self.crit, self.total, self.wn)
        var m = self.total[0] / self.wn
        return self.sq_total / self.wn - m * m

    def proxy(self) -> float:
        """The proxy improvement of the current split.

        returns: the proxy.
        """
        if self.cls:
            # -wr ir - wl il, the left product fused (clang's contraction)
            var ir = __class_impurity(self.crit, self.right, self.wr)
            var il = __class_impurity(self.crit, self.left, self.wl)
            return fma(-self.wr, ir, -(self.wl * il))
        return self.left[0] * self.left[0] / self.wl + self.right[0] * self.right[0] / self.wr

    def children(self, samples: list[int], yr: list[float], w: list[float]) -> list[float]:
        """The children's impurities of the current split.

        samples: the samples.
        yr: the targets.
        w: the weights.
        returns: [left, right].
        """
        if self.cls:
            return [
                __class_impurity(self.crit, self.left, self.wl),
                __class_impurity(self.crit, self.right, self.wr),
            ]
        var sql = 0.0
        for q in range(self.start, self.pos):
            var i = samples[q]
            sql = fma(w[i] * yr[i], yr[i], sql)
        var sqr = self.sq_total - sql
        var il = sql / self.wl
        var ir = sqr / self.wr
        var ml = self.left[0] / self.wl
        var mr = self.right[0] / self.wr
        return [il - ml * ml, ir - mr * mr]

def __class_impurity(crit: str, s: list[float], w: float) -> float:
    """Gini or entropy of class weights.

    crit: "gini" or "entropy".
    s: the class weights.
    w: their total.
    returns: the impurity.
    """
    if crit == "gini":
        var sq = 0.0
        for c in s:
            sq = fma(c, c, sq)
        return 1.0 - sq / (w * w)
    var e = 0.0
    for c in s:
        if c > 0.0:
            var p = c / w
            e = fma(-p, log(p) / log(2.0), e)
    return e

class __Split:
    """A node's best split.

    pos: where the samples split (end: none found).
    feature: the feature.
    threshold: the threshold.
    improvement: the weighted impurity decrease.
    il: the left child's impurity.
    ir: the right child's impurity.
    nconst: the features known constant for the children.
    """
    pos: int
    feature: int
    threshold: float
    improvement: float = 0.0
    il: float = 0.0
    ir: float = 0.0
    nconst: int = 0

class Presort:
    """Each feature's samples in ascending order, computed once for the
    trees of a fit (gradient boosting's). A feature without tied values
    has one sorted order, so a node's samples come out of the global
    order (those of the node, in order) exactly as the introsort would
    order them; a feature with ties takes the introsort. Empty: every
    node sorts.

    order: the samples of feature f in ascending order at
        order[f n .. (f + 1) n].
    tied: whether two samples share a value of the feature.
    n: the samples.
    mark: the node's samples, marked with its stamp.
    stamp: the current node's.
    """
    order: ndarray[int, 1] = (ndarray(0, 0))
    tied: list[bool] = []
    n: int = 0
    mark: list[int] = []
    stamp: int = 0

def presort(xt: ndarray[float, 2], n: int) -> Presort:
    """Every feature's ascending order and ties.

    xt: the features, transposed (features x samples).
    n: the samples.
    returns: the presort.
    """
    var m = len(xt)
    var p = Presort()
    p.order = ndarray(m * n, 0)
    p.n = n
    for i in range(n):
        p.mark.append(0)
    for f in range(m):
        var vals: list[float] = []
        for i in range(n):
            vals.append(xt[f, i])
        var o = argsort(vals)
        var tied = false
        for i in range(n):
            p.order[f * n + i] = o[i]
            if i > 0 and vals[o[i]] == vals[o[i - 1]]:
                tied = true
        p.tied.append(tied)
    return p

def build_tree(
    xt: ndarray[float, 2],
    yk: list[int],
    yr: list[float],
    w: list[float],
    n_classes: int,
    p: TreeParams,
    r: var RandR,
    pre: var Presort,
) -> Tree:
    """Grow a tree depth first, as scikit-learn's DepthFirstTreeBuilder
    with the BestSplitter: the same sample orders, sums and draws. The sums use fused
    multiply-adds where scikit-learn's compiled criterion does (its arm64
    build contracts `sum += w * y`): exact ties between features then
    break as there.

    xt: the features rounded to float32, transposed (features x samples).
    yk: the class index of each sample (classification).
    yr: the target of each sample (regression).
    w: each sample's weight (a zero weight leaves it out).
    n_classes: the classes (0: regression).
    p: the parameters.
    r: the splitter's generator (the feature order).
    pre: the features' presorted orders (empty: none).
    returns: the tree.
    """
    var t = Tree()
    var cls = n_classes > 0
    var m = len(xt)
    var samples: list[int] = []
    var wtot = 0.0
    for i in range(w.len()):
        if w[i] != 0.0:
            samples.append(i)
            wtot += w[i]
    var xf: list[float] = []
    for q in range(samples.len()):
        xf.append(0.0)
    var max_depth = p.max_depth
    if max_depth < 0:
        max_depth = 2147483647
    var mf = p.max_features
    if mf <= 0 or mf > m:
        mf = m
    var features: list[int] = []
    var constant: list[int] = []
    for j in range(m):
        features.append(j)
        constant.append(0)
    if cls:
        t.n_outputs = n_classes
    var c = __Crit(cls, p.criterion, n_classes)
    var eps = 2.220446049250313e-16
    # the stack: start, end, depth, parent, is_left, impurity, n_constant
    var st_start: list[int] = [0]
    var st_end: list[int] = [samples.len()]
    var st_depth: list[int] = [0]
    var st_parent: list[int] = [-1]
    var st_left: list[bool] = [false]
    var st_imp: list[float] = [inf]
    var st_nconst: list[int] = [0]
    var first = true
    while st_start.len() > 0:
        var top = st_start.len() - 1
        var start = st_start[top]
        var end = st_end[top]
        var depth = st_depth[top]
        var parent = st_parent[top]
        var is_left = st_left[top]
        var imp = st_imp[top]
        var nconst = st_nconst[top]
        st_start = st_start[0:top]
        st_end = st_end[0:top]
        st_depth = st_depth[0:top]
        st_parent = st_parent[0:top]
        st_left = st_left[0:top]
        st_imp = st_imp[0:top]
        st_nconst = st_nconst[0:top]
        var n_node = end - start
        c.init(samples, start, end, yk, yr, w)
        var wn = c.wn
        var is_leaf = depth >= max_depth or n_node < p.min_samples_split or n_node < 2 * p.min_samples_leaf
        if first:
            imp = c.node_impurity()
            first = false
        is_leaf = is_leaf or imp <= eps
        var sp = __Split(end, -1, 0.0)
        sp.nconst = nconst
        if not is_leaf:
            sp = __best_split(
                xt,
                yk,
                yr,
                w,
                samples,
                xf,
                start,
                end,
                c,
                imp,
                wtot,
                p.min_samples_leaf,
                mf,
                features,
                constant,
                nconst,
                r,
                pre,
            )
            is_leaf = sp.pos >= end or sp.improvement + eps < p.min_impurity_decrease
        var node = t.left.len()
        t.left.append(-1)
        t.right.append(-1)
        t.impurity.append(imp)
        t.n_node_samples.append(n_node)
        t.weighted_n_node_samples.append(wn)
        if cls:
            var v: list[float] = []
            for s in c.total:
                v.append(s / wn)
            t.value.append(v)
        else:
            t.value.append([c.total[0] / wn])
        if parent >= 0:
            if is_left:
                t.left[parent] = node
            else:
                t.right[parent] = node
        if is_leaf:
            t.feature.append(-1)
            t.threshold.append(-2.0)
        else:
            t.feature.append(sp.feature)
            t.threshold.append(sp.threshold)
            # the right child pushed first: the left one is grown first
            st_start.append(sp.pos)
            st_end.append(end)
            st_depth.append(depth + 1)
            st_parent.append(node)
            st_left.append(false)
            st_imp.append(sp.ir)
            st_nconst.append(sp.nconst)
            st_start.append(start)
            st_end.append(sp.pos)
            st_depth.append(depth + 1)
            st_parent.append(node)
            st_left.append(true)
            st_imp.append(sp.il)
            st_nconst.append(sp.nconst)
    return t

def __best_split(
    xt: ndarray[float, 2],
    yk: list[int],
    yr: list[float],
    w: list[float],
    samples: var list[int],
    xf: var list[float],
    start: int,
    end: int,
    c: var __Crit,
    impurity: float,
    wtot: float,
    min_leaf: int,
    max_features: int,
    features: var list[int],
    constant: var list[int],
    n_known_constants: int,
    r: var RandR,
    pre: var Presort,
) -> __Split:
    """scikit-learn's node_split_best: the features drawn in a random
    order (the known constant ones set aside), each non-constant one's
    samples sorted by value (introsort, three-way) and every threshold
    between distinct values scored by the proxy improvement; the best
    split's samples partitioned in place.

    xt: the features, transposed.
    yk: the class indices.
    yr: the targets.
    w: the weights.
    samples: the samples, reordered as scikit-learn's.
    xf: the feature-value buffer.
    start: the node's first position.
    end: the node's end.
    c: the criterion, initialized on the node.
    impurity: the node's impurity.
    wtot: the total weight of the samples.
    min_leaf: the fewest samples a child holds.
    max_features: the features to try.
    features: the feature order, updated as scikit-learn's.
    constant: the constant features, updated as scikit-learn's.
    n_known_constants: the features known constant from the parent.
    r: the splitter's generator.
    pre: the features' presorted orders (empty: none).
    returns: the best split (pos = end: none).
    """
    var n_features = features.len()
    var best = __Split(end, -1, 0.0)
    var best_proxy = -inf
    var f_i = n_features
    var n_visited = 0
    var n_found_constants = 0
    var n_drawn_constants = 0
    var n_total_constants = n_known_constants
    # a large node takes its tie-free features' orders out of the presort
    # (a pass over every sample, against a sort of the node's)
    var n_node = end - start
    var from_pre = pre.n > 0 and pre.n <= 2 * n_node * int(log2(float(max(n_node, 2))))
    if from_pre:
        pre.stamp += 1
        for q in range(start, end):
            pre.mark[samples[q]] = pre.stamp
    while f_i > n_total_constants and (n_visited < max_features or n_visited <= n_found_constants + n_drawn_constants):
        n_visited += 1
        var f_j = r.rand_int(n_drawn_constants, f_i - n_found_constants)
        if f_j < n_known_constants:
            var tmp = features[n_drawn_constants]
            features[n_drawn_constants] = features[f_j]
            features[f_j] = tmp
            n_drawn_constants += 1
            continue
        f_j += n_found_constants
        var feat = features[f_j]
        if from_pre and not pre.tied[feat]:
            var q = start
            var base = feat * pre.n
            for i in range(pre.n):
                var sm = pre.order[base + i]
                if pre.mark[sm] == pre.stamp:
                    samples[q] = sm
                    xf[q] = xt[feat, sm]
                    q += 1
        else:
            for q in range(start, end):
                xf[q] = xt[feat, samples[q]]
            __introsort3(xf, samples, start, end - start)
        if xf[end - 1] <= __plus_threshold(xf[start]):
            var tmp = features[f_j]
            features[f_j] = features[n_total_constants]
            features[n_total_constants] = tmp
            n_found_constants += 1
            n_total_constants += 1
            continue
        f_i -= 1
        var tmp2 = features[f_i]
        features[f_i] = features[f_j]
        features[f_j] = tmp2
        c.reset()
        var q = start
        while q < end:
            # next_p: past the values within the threshold of the last
            q += 1
            while q < end and xf[q] <= __plus_threshold(xf[q - 1]):
                q += 1
            if q == end:
                continue
            var n_left = q - start
            var n_right = end - q
            if n_left < min_leaf or n_right < min_leaf:
                continue
            c.update(q, samples, yk, yr, w)
            var proxy = c.proxy()
            if proxy > best_proxy:
                best_proxy = proxy
                best = __Split(q, feat, xf[q - 1] / 2.0 + xf[q] / 2.0)
    if best.pos < end:
        # partition_samples_final: two pointers, swapping the right ones
        # to the end
        var ps = start
        var pe = end
        while ps < pe:
            if xt[best.feature, samples[ps]] <= best.threshold:
                ps += 1
            else:
                pe -= 1
                var t = samples[ps]
                samples[ps] = samples[pe]
                samples[pe] = t
        c.reset()
        c.update(best.pos, samples, yk, yr, w)
        var ch = c.children(samples, yr, w)
        best.il = ch[0]
        best.ir = ch[1]
        best.improvement = (c.wn / wtot) * fma(-(c.wl / c.wn), best.il, fma(-(c.wr / c.wn), best.ir, impurity))
    # the known constant features keep their order for the children;
    # the new ones are appended
    for k in range(n_known_constants):
        features[k] = constant[k]
    for k in range(n_found_constants):
        constant[n_known_constants + k] = features[n_known_constants + k]
    best.nconst = n_total_constants
    return best

def __plus_threshold(v: float) -> float:
    """v + FEATURE_THRESHOLD (1e-7) in float32, as scikit-learn's splitter
    adds its float32 constant to a float32 feature value.

    v: a feature value (a float32's).
    returns: the sum, rounded to float32.
    """
    var t: float32 = float32(v) + float32(1e-07)
    return float(t)

def __swap2(v: var list[float], s: var list[int], i: int, j: int):
    """Swap two entries of the values and of the samples.

    v: the values.
    s: the samples.
    i, j: the positions.
    """
    var tv = v[i]
    v[i] = v[j]
    v[j] = tv
    var ts = s[i]
    s[i] = s[j]
    s[j] = ts

def __introsort3(v: var list[float], s: var list[int], base: int, n: int):
    """scikit-learn's simultaneous_sort with three-way partitioning
    (introsort: median-of-3 pivots, heapsort past 2 log2 n levels,
    insertion sort below 16) on v[base:base + n], s alongside.

    v: the values.
    s: the samples.
    base: the first position.
    n: the count.
    """
    if n == 0:
        return
    __intro3(v, s, base, n, 2 * int(log2(float(n))))

def __intro3(v: var list[float], s: var list[int], base0: int, n0: int, maxd0: int):
    """introsort_3way on v[base:base + n].

    v: the values.
    s: the samples.
    base0: the first position.
    n0: the count.
    maxd0: the depth left.
    """
    var base = base0
    var n = n0
    var maxd = maxd0
    while n > 15:
        if maxd <= 0:
            __heapsort(v, s, base, n)
            return
        maxd -= 1
        var a = v[base]
        var b = v[base + n / 2]
        var cc = v[base + n - 1]
        var pivot = b
        if a < b:
            if b < cc:
                pivot = b
            elif a < cc:
                pivot = cc
            else:
                pivot = a
        elif b < cc:
            if a < cc:
                pivot = a
            else:
                pivot = cc
        else:
            pivot = b
        var i = 0
        var l = 0
        var rr = n
        while i < rr:
            var x = v[base + i]
            if x < pivot:
                __swap2(v, s, base + i, base + l)
                i += 1
                l += 1
            elif x > pivot:
                rr -= 1
                __swap2(v, s, base + i, base + rr)
            else:
                i += 1
        __intro3(v, s, base, l, maxd)
        base = base + rr
        n = n - rr
    # insertion sort
    for i in range(1, n):
        var tv = v[base + i]
        var ts = s[base + i]
        var j = i
        while j > 0 and v[base + j - 1] > tv:
            v[base + j] = v[base + j - 1]
            s[base + j] = s[base + j - 1]
            j -= 1
        v[base + j] = tv
        s[base + j] = ts

def __heapsort(v: var list[float], s: var list[int], base: int, n: int):
    """scikit-learn's heapsort on v[base:base + n].

    v: the values.
    s: the samples.
    base: the first position.
    n: the count.
    """
    var start = (n - 2) / 2
    var end = n
    while true:
        __sift_down(v, s, base, start, end)
        if start == 0:
            break
        start -= 1
    end = n - 1
    while end > 0:
        __swap2(v, s, base, base + end)
        __sift_down(v, s, base, 0, end)
        end = end - 1

def __sift_down(v: var list[float], s: var list[int], base: int, start: int, end: int):
    """Sift an entry down the heap.

    v: the values.
    s: the samples.
    base: the heap's first position.
    start: the entry.
    end: the heap's size.
    """
    var root = start
    while true:
        var child = root * 2 + 1
        var maxind = root
        if child < end and v[base + maxind] < v[base + child]:
            maxind = child
        if child + 1 < end and v[base + maxind] < v[base + child + 1]:
            maxind = child + 1
        if maxind == root:
            break
        __swap2(v, s, base + root, base + maxind)
        root = maxind

def float32_t(x: ndarray[float, 2]) -> ndarray[float, 2]:
    """X rounded to float32 and transposed (features x samples): what a
    tree reads.

    x: the samples.
    returns: the rounded transpose.
    """
    var n = len(x)
    var m = n_features(x)
    var out = zeros2(m, n)
    for i in range(n):
        for j in range(m):
            out[j, i] = float(float32(x[i, j]))
    return out

def feature_importances(t: Tree, m: int) -> list[float]:
    """The impurity-based importances: each feature's weighted impurity
    decrease over its splits, normalized to sum 1 (all 0 for a single
    leaf).

    t: the tree.
    m: the feature count.
    returns: one importance per feature.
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
    var tot = 0.0
    for j in range(m):
        imp[j] = imp[j] / t.weighted_n_node_samples[0]
        tot += imp[j]
    if tot > 0.0:
        for j in range(m):
            imp[j] = imp[j] / tot
    return imp

def resolve_max_features(spec: str, m: int, default_all: bool) -> int throws ValueError:
    """The feature count of a max_features setting: "sqrt", "log2",
    "all" (or ""), an integer, or a fraction in (0, 1].

    spec: the setting.
    m: the feature count.
    default_all: what "" means (all features, else sqrt).
    returns: the count, at least 1.
    throws ValueError: an unreadable setting.
    """
    if spec == "" and default_all or spec == "all":
        return m
    if spec == "sqrt" or spec == "":
        return max(1, int(sqrt(float(m))))
    if spec == "log2":
        return max(1, int(log2(float(m))))
    if spec.contains("."):
        var f = float(spec)
        if f <= 0.0 or f > 1.0:
            raise ValueError("max_features: a fraction is in (0, 1], got " + spec)
        return max(1, int(f * float(m)))
    var k = int(spec)
    if k < 1:
        raise ValueError("max_features: at least 1, got " + spec)
    if k > m:
        return m
    return k

# ---------------------------------------------------------------- estimators

@clone
class DecisionTreeClassifier:
    """A classification tree (scikit-learn's DecisionTreeClassifier).

    criterion: "gini" or "entropy".
    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("", "sqrt", "log2", an
        integer or a fraction; "": all).
    random_state: the seed of the feature order (scikit-learn's
        random_state: the same seed, the same tree).
    tree: the fitted tree.
    classes: the fitted classes, sorted.
    feature_importances: the fitted importances.
    n_features_in: the fitted feature count.
    """
    criterion: str = "gini"
    max_depth: int = (-1)
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = ""
    random_state: int = 0
    tree: Tree = (Tree())
    classes: list[float] = []
    feature_importances: list[float] = []
    n_features_in: int = 0

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit with sample weights (scikit-learn's fit with sample_weight:
        the criterion's sums weighted, the zero-weight samples left out).

        x: the samples.
        y: the class labels.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "DecisionTreeClassifier")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "DecisionTreeClassifier"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        w: list[float],
    ) throws ValueError:
        """Fit with weights.

        x: the samples.
        y: the class labels.
        w: one weight per sample.
        throws ValueError: a bad parameter.
        """
        if self.criterion != "gini" and self.criterion != "entropy":
            raise ValueError("DecisionTreeClassifier: unknown criterion " + self.criterion)
        self.classes = unique(y)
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
            resolve_max_features(self.max_features, m, true),
        )
        var rs = np_random_state(self.random_state)
        var r = splitter_rng(rs)
        var unsorted = Presort()
        self.tree = build_tree(float32_t(x), yk, [], w, self.classes.len(), p, r, unsorted)
        self.feature_importances = feature_importances(self.tree, m)
        self.n_features_in = m

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, or a bad parameter.
        """
        check_xy(x, y, "DecisionTreeClassifier")
        self.__fit(x, y, ones(len(x)))

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The class proportions of each sample's leaf.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "DecisionTreeClassifier")
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            var leaf = self.tree.apply(x, i)
            for c in range(k):
                out[i, c] = self.tree.value[leaf][c]
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The most probable class of each sample's leaf (the first on a
        tie).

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
class DecisionTreeRegressor:
    """A regression tree (scikit-learn's DecisionTreeRegressor, the
    squared_error criterion).

    max_depth: the deepest a leaf goes (-1: unlimited).
    min_samples_split: the fewest samples a split node holds.
    min_samples_leaf: the fewest samples a leaf holds.
    min_impurity_decrease: the least weighted impurity decrease of a
        split.
    max_features: the features tried per split ("", "sqrt", "log2", an
        integer or a fraction; "": all).
    random_state: the seed of the feature order (scikit-learn's
        random_state: the same seed, the same tree).
    tree: the fitted tree.
    feature_importances: the fitted importances.
    n_features_in: the fitted feature count.
    """
    max_depth: int = (-1)
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0
    max_features: str = ""
    random_state: int = 0
    tree: Tree = (Tree())
    feature_importances: list[float] = []
    n_features_in: int = 0

    def fit_weighted(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        sample_weight: ndarray[float, 1],
    ) throws ValueError:
        """Fit with sample weights (scikit-learn's fit with sample_weight:
        the criterion's sums weighted, the zero-weight samples left out).

        x: the samples.
        y: the targets.
        sample_weight: one non-negative weight per sample.
        throws ValueError: shapes that differ, bad weights, or a bad
            parameter.
        """
        check_xy(x, y, "DecisionTreeRegressor")
        self.__fit(x, y, check_sample_weight(sample_weight, len(x), "DecisionTreeRegressor"))

    def __fit(
        var self,
        x: ndarray[float, 2],
        y: ndarray[float, 1],
        w: list[float],
    ) throws ValueError:
        """Fit with weights.

        x: the samples.
        y: the targets.
        w: one weight per sample.
        throws ValueError: a bad parameter.
        """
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
        var rs = np_random_state(self.random_state)
        var r = splitter_rng(rs)
        var unsorted = Presort()
        self.tree = build_tree(float32_t(x), [], yr, w, 0, p, r, unsorted)
        self.feature_importances = feature_importances(self.tree, m)
        self.n_features_in = m

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Fit.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or a bad parameter.
        """
        check_xy(x, y, "DecisionTreeRegressor")
        self.__fit(x, y, ones(len(x)))

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The mean target of each sample's leaf.

        x: the samples.
        returns: the predictions.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "DecisionTreeRegressor")
        var out = zeros(len(x))
        for i in range(len(x)):
            out[i] = self.tree.value[self.tree.apply(x, i)][0]
        return out
