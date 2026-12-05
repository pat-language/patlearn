"""patlearn.base: the estimator traits, the random generator, and the
array helpers the estimators share.

X is an `ndarray[float, 2]` (samples x features), y an
`ndarray[float, 1]`; class labels are float values.
"""

trait Estimator:
    """A model fitted to samples and targets, that predicts targets."""
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError

trait Classifier:
    """A model that predicts class probabilities (the columns in the
    order of its sorted classes)."""
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError

trait Transformer:
    """A transform fitted to samples (the targets ignored)."""
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError
# ---------------------------------------------------------------- random

class Rng:
    """xoshiro256** (Blackman and Vigna), seeded by SplitMix64: the same
    stream for a seed in every pat mode and on every machine.

    s0, s1, s2, s3: the state.
    """
    s0: uint64
    s1: uint64
    s2: uint64
    s3: uint64

    def next_u64(var self) -> uint64:
        """The next 64 random bits.

        returns: the bits.
        """
        var r = __rotl(self.s1.wrapping_mul(5), 7).wrapping_mul(9)
        var t = self.s1 << 17
        self.s2 = self.s2 ^ self.s0
        self.s3 = self.s3 ^ self.s1
        self.s1 = self.s1 ^ self.s2
        self.s0 = self.s0 ^ self.s3
        self.s2 = self.s2 ^ t
        self.s3 = __rotl(self.s3, 45)
        return r

    def uniform(var self) -> float:
        """A float uniform in [0, 1) (the top 53 bits).

        returns: the float.
        """
        return float(self.next_u64() >> 11) * 1.1102230246251565e-16

    def randint(var self, n: int) -> int:
        """An int uniform in [0, n) (Lemire's multiply-shift, unbiased by
        rejection), n > 0.

        n: the bound.
        returns: the int.
        """
        var bound = uint64(n)
        var thresh = uint64(0).wrapping_sub(bound) % bound
        while true:
            var r = self.next_u64()
            # the high and low 64 bits of r * bound
            var lo = r.wrapping_mul(bound)
            if lo >= thresh:
                return int(__mulhi(r, bound))
        return 0

    def normal(var self) -> float:
        """A standard normal draw (Box-Muller, one of the pair).

        returns: the draw.
        """
        var u = 0.0
        while u == 0.0:
            u = self.uniform()
        var v = self.uniform()
        return sqrt(-2.0 * log(u)) * cos(2.0 * pi * v)

    def shuffle(var self, xs: var list[int]):
        """Shuffle a list in place (Fisher-Yates, from the end).

        xs: the list.
        """
        var i = xs.len() - 1
        while i > 0:
            var j = self.randint(i + 1)
            var t = xs[i]
            xs[i] = xs[j]
            xs[j] = t
            i -= 1

    def permutation(var self, n: int) -> list[int]:
        """A random permutation of 0..n-1.

        n: the size.
        returns: the permutation.
        """
        var out: list[int] = []
        for i in range(n):
            out.append(i)
        self.shuffle(out)
        return out

    def seed(var self) -> int:
        """A seed for a child generator (63 random bits).

        returns: the seed.
        """
        return int(self.next_u64() >> 1)

def rng(seed: int) -> Rng:
    """A generator from a seed (its state from SplitMix64).

    seed: the seed.
    returns: the generator.
    """
    var x = uint64(0)
    if seed >= 0:
        x = uint64(seed)
    else:
        x = uint64(-(seed + 1)) ^ uint64(18446744073709551615)
    var s: list[uint64] = []
    for i in range(4):
        x = x.wrapping_add(11400714819323198485)
        var z = x
        z = (z ^ (z >> 30)).wrapping_mul(13787848793156543929)
        z = (z ^ (z >> 27)).wrapping_mul(10723151780598845931)
        s.append(z ^ (z >> 31))
    return Rng(s[0], s[1], s[2], s[3])

def __rotl(x: uint64, k: int) -> uint64:
    """Rotate left.

    x: the bits.
    k: the count (1..63).
    returns: the rotated bits.
    """
    return (x << k) | (x >> (64 - k))

def __mulhi(a: uint64, b: uint64) -> uint64:
    """The high 64 bits of a * b.

    a, b: the factors.
    returns: the high word.
    """
    var mask = uint64(4294967295)
    var a0 = a & mask
    var a1 = a >> 32
    var b0 = b & mask
    var b1 = b >> 32
    var p00 = a0 * b0
    var p01 = a0 * b1
    var p10 = a1 * b0
    var p11 = a1 * b1
    var mid = (p00 >> 32) + (p01 & mask) + (p10 & mask)
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32)

# ---------------------------------------------------------------- NumPy's streams

class NpRandomState:
    """NumPy's legacy RandomState (MT19937), as scikit-learn draws: the
    same seed gives the same integers, uniforms and shuffles as
    `np.random.RandomState(seed)`, so the random estimators reproduce
    scikit-learn's for a random_state.

    key: the Mersenne Twister state.
    pos: the next word's position (624: regenerate).
    """
    key: list[uint32]
    pos: int

    def next_u32(var self) -> uint32:
        """The next 32 bits (genrand_int32).

        returns: the bits.
        """
        if self.pos >= 624:
            __mt_generate(self.key)
            self.pos = 0
        var y = self.key[self.pos]
        self.pos += 1
        y = y ^ (y >> 11)
        y = y ^ ((y << 7) & uint32(2636928640))
        y = y ^ ((y << 15) & uint32(4022730752))
        y = y ^ (y >> 18)
        return y

    def randint(var self, low: int, high: int) -> int:
        """An int in [low, high) (NumPy's legacy masked rejection on
        32-bit draws; high - low at most 2^32).

        low: the least value.
        high: the bound.
        returns: the int.
        """
        var rng = high - low - 1
        if rng <= 0:
            return low
        var mask = __gen_mask(rng)
        while true:
            var v = int(self.next_u32()) & mask
            if v <= rng:
                return low + v
        return low

    def random_sample(var self) -> float:
        """A float in [0, 1) (53 bits from two draws).

        returns: the float.
        """
        var a = int(self.next_u32() >> 5)
        var b = int(self.next_u32() >> 6)
        return (float(a) * 67108864.0 + float(b)) / 9007199254740992.0

    def shuffle(var self, xs: var list[int]):
        """Shuffle in place (NumPy's legacy shuffle: Fisher-Yates from the
        end, each index by masked rejection).

        xs: the list.
        """
        var i = xs.len() - 1
        while i > 0:
            var j = 0
            var mask = __gen_mask(i)
            while true:
                j = int(self.next_u32()) & mask
                if j <= i:
                    break
            var t = xs[i]
            xs[i] = xs[j]
            xs[j] = t
            i -= 1

    def permutation(var self, n: int) -> list[int]:
        """A permutation of 0..n-1 (NumPy's legacy permutation).

        n: the size.
        returns: the permutation.
        """
        var out: list[int] = []
        for i in range(n):
            out.append(i)
        self.shuffle(out)
        return out

def np_random_state(seed: int) -> NpRandomState:
    """`np.random.RandomState(seed)`.

    seed: the seed, in [0, 2^32).
    returns: the generator.
    """
    var key: list[uint32] = []
    var s = uint32(seed & 4294967295)
    for i in range(624):
        key.append(s)
        s = uint32(1812433253).wrapping_mul(s ^ (s >> 30)).wrapping_add(uint32(i + 1))
    return NpRandomState(key, 624)

def __gen_mask(rng: int) -> int:
    """The smallest 2^k - 1 at least rng.

    rng: the range.
    returns: the mask.
    """
    var m = rng
    m = m | (m >> 1)
    m = m | (m >> 2)
    m = m | (m >> 4)
    m = m | (m >> 8)
    m = m | (m >> 16)
    m = m | (m >> 32)
    return m

def __mt_generate(mt: var list[uint32]):
    """The Mersenne Twister's next 624 words, in place.

    mt: the state.
    """
    var upper = uint32(2147483648)
    var lower = uint32(2147483647)
    var a = uint32(2567483615)
    for i in range(624):
        var y = (mt[i] & upper) | (mt[(i + 1) % 624] & lower)
        var v = mt[(i + 397) % 624] ^ (y >> 1)
        if (y & uint32(1)) != uint32(0):
            v = v ^ a
        mt[i] = v

class RandR:
    """scikit-learn's tree splitter generator (our_rand_r: a 32-bit
    xorshift), seeded from a RandomState as the splitter is.

    s: the state.
    """
    s: uint32

    def rand_int(var self, low: int, high: int) -> int:
        """An int in [low, high) (rand_int: low + our_rand_r % (high -
        low)).

        low: the least value.
        high: the bound.
        returns: the int.
        """
        if self.s == uint32(0):
            self.s = uint32(1)
        self.s = self.s ^ (self.s << 13)
        self.s = self.s ^ (self.s >> 17)
        self.s = self.s ^ (self.s << 5)
        var r = int(self.s % uint32(2147483648))
        return low + r % (high - low)

def splitter_rng(rs: var NpRandomState) -> RandR:
    """A splitter's generator, seeded by randint(0, RAND_R_MAX) of a
    RandomState (scikit-learn's Splitter.init).

    rs: the RandomState.
    returns: the generator.
    """
    return RandR(uint32(rs.randint(0, 2147483647)))

# ---------------------------------------------------------------- validation

def check_xy(x: ndarray[float, 2], y: ndarray[float, 1], who: str) throws ValueError:
    """Raise unless x and y describe the same samples.

    x: the samples.
    y: the targets.
    who: the estimator, for the message.
    throws ValueError: no samples, or a length mismatch.
    """
    if len(x) == 0:
        raise ValueError(who + ": no samples")
    if len(y) != len(x):
        raise ValueError(who + ": X has " + str(len(x)) + " samples, y " + str(len(y)))

def check_features(x: ndarray[float, 2], n: int, who: str) throws ValueError:
    """Raise unless x has the feature count a model was fitted with.

    x: the samples.
    n: the fitted feature count.
    who: the estimator, for the message.
    throws ValueError: another count, or a model not fitted (n = 0).
    """
    if n == 0:
        raise ValueError(who + ": not fitted")
    if x.shape()[1] != n:
        raise ValueError(who + ": X has " + str(x.shape()[1]) + " features, the model " + str(n))

def check_sample_weight(
    sample_weight: ndarray[float, 1],
    n: int,
    who: str,
) -> list[float] throws ValueError:
    """The sample weights of a weighted fit, as a list.

    sample_weight: one weight per sample.
    n: the sample count.
    who: the estimator, for the message.
    returns: the weights.
    throws ValueError: another length, a negative or NaN weight, or all
        weights zero.
    """
    if len(sample_weight) != n:
        raise ValueError(who + ": sample_weight has " + str(len(sample_weight)) + " values, X " + str(n) + " samples")
    var out: list[float] = []
    var positive = false
    for i in range(n):
        var v = sample_weight[i]
        if isnan(v) or v < 0.0:
            raise ValueError(who + ": the sample weights must be non-negative")
        if v > 0.0:
            positive = true
        out.append(v)
    if not positive:
        raise ValueError(who + ": the sample weights are all zero")
    return out

def ones(n: int) -> list[float]:
    """A list of ones (unit sample weights).

    n: the length.
    returns: the list.
    """
    var out: list[float] = []
    for i in range(n):
        out.append(1.0)
    return out

# ---------------------------------------------------------------- arrays

def n_features(x: ndarray[float, 2]) -> int:
    """The feature count.

    x: the samples.
    returns: the column count.
    """
    return x.shape()[1]

def zeros(n: int) -> ndarray[float, 1]:
    """A vector of zeros.

    n: the length.
    returns: the vector.
    """
    var out: ndarray[float, 1] = ndarray(n, 0.0)
    return out

def zeros2(n: int, m: int) -> ndarray[float, 2]:
    """A matrix of zeros.

    n: the rows.
    m: the columns.
    returns: the matrix.
    """
    var out: ndarray[float, 2] = ndarray((n, m), 0.0)
    return out

def vec(xs: list[float]) -> ndarray[float, 1]:
    """A vector from a list.

    xs: the values.
    returns: the vector.
    """
    if xs.len() == 0:
        return zeros(0)
    var out: ndarray[float, 1] = ndarray(xs)
    return out

def mat(rows: list[list[float]]) -> ndarray[float, 2]:
    """A matrix from its rows.

    rows: the rows (of one length).
    returns: the matrix.
    """
    if rows.len() == 0:
        return zeros2(0, 0)
    var out: ndarray[float, 2] = ndarray(rows)
    return out

def take_rows(x: ndarray[float, 2], idx: list[int]) -> ndarray[float, 2]:
    """The rows at some indices, in their order.

    x: the matrix.
    idx: the row indices.
    returns: the gathered rows.
    """
    var m = n_features(x)
    var out = zeros2(idx.len(), m)
    for r in range(idx.len()):
        var i = idx[r]
        for j in range(m):
            out[r, j] = x[i, j]
    return out

def take(y: ndarray[float, 1], idx: list[int]) -> ndarray[float, 1]:
    """The elements at some indices, in their order.

    y: the vector.
    idx: the indices.
    returns: the gathered elements.
    """
    var out = zeros(idx.len())
    for r in range(idx.len()):
        out[r] = y[idx[r]]
    return out

def transpose(x: ndarray[float, 2]) -> ndarray[float, 2]:
    """The transpose.

    x: the matrix.
    returns: x's transpose, contiguous.
    """
    var n = len(x)
    var m = n_features(x)
    var out = zeros2(m, n)
    for i in range(n):
        for j in range(m):
            out[j, i] = x[i, j]
    return out

def col_means(x: ndarray[float, 2]) -> ndarray[float, 1]:
    """Each column's mean.

    x: the matrix.
    returns: the means.
    """
    var n = len(x)
    var m = n_features(x)
    var out = zeros(m)
    for i in range(n):
        for j in range(m):
            out[j] = out[j] + x[i, j]
    for j in range(m):
        out[j] = out[j] / float(n)
    return out

def col_vars(x: ndarray[float, 2], means: ndarray[float, 1]) -> ndarray[float, 1]:
    """Each column's population variance (divided by n, as NumPy's var
    and scikit-learn's scalers).

    x: the matrix.
    means: the column means.
    returns: the variances.
    """
    var n = len(x)
    var m = n_features(x)
    var out = zeros(m)
    for i in range(n):
        for j in range(m):
            var d = x[i, j] - means[j]
            out[j] = out[j] + d * d
    for j in range(m):
        out[j] = out[j] / float(n)
    return out

def column(x: ndarray[float, 2], j: int) -> list[float]:
    """A column as a list.

    x: the matrix.
    j: the column.
    returns: its values.
    """
    var out: list[float] = []
    for i in range(len(x)):
        out.append(x[i, j])
    return out

def to_list(y: ndarray[float, 1]) -> list[float]:
    """A vector's values.

    y: the vector.
    returns: the list.
    """
    var out: list[float] = []
    for i in range(len(y)):
        out.append(y[i])
    return out

def argsort(xs: list[float]) -> list[int]:
    """The indices that sort a list ascending (stable: equal values keep
    their order).

    xs: the values.
    returns: the indices.
    """
    var idx: list[int] = []
    for i in range(xs.len()):
        idx.append(i)
    __merge_sort(xs, idx)
    return idx

def __merge_sort(xs: list[float], idx: var list[int]):
    """Stable merge sort of indices by their values.

    xs: the values.
    idx: the indices, sorted in place.
    """
    var n = idx.len()
    if n < 2:
        return
    var buf = idx.clone()
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = lo + width
            if mid > n:
                mid = n
            var hi = lo + 2 * width
            if hi > n:
                hi = n
            var a = lo
            var b = mid
            var k = lo
            while a < mid and b < hi:
                if xs[idx[b]] < xs[idx[a]]:
                    buf[k] = idx[b]
                    b += 1
                else:
                    buf[k] = idx[a]
                    a += 1
                k += 1
            while a < mid:
                buf[k] = idx[a]
                a += 1
                k += 1
            while b < hi:
                buf[k] = idx[b]
                b += 1
                k += 1
            lo = hi
        for i in range(n):
            idx[i] = buf[i]
        width = width * 2

def unique(y: ndarray[float, 1]) -> list[float]:
    """The distinct values, ascending (NumPy's unique; NaN excluded).

    y: the values.
    returns: the sorted distinct values.
    """
    var xs = to_list(y)
    var order = argsort(xs)
    var out: list[float] = []
    for i in order:
        if isnan(xs[i]):
            continue
        if out.len() == 0 or xs[i] != out[out.len() - 1]:
            out.append(xs[i])
    return out

def class_index(classes: list[float], v: float) -> int:
    """A label's position among the sorted classes (-1 when absent).

    classes: the sorted classes.
    v: the label.
    returns: its index.
    """
    var lo = 0
    var hi = classes.len()
    while lo < hi:
        var mid = (lo + hi) / 2
        if classes[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    if lo < classes.len() and classes[lo] == v:
        return lo
    return -1

def dot_row(x: ndarray[float, 2], i: int, w: ndarray[float, 1]) -> float:
    """Row i of x times a vector.

    x: the matrix.
    i: the row.
    w: the weights (one per column).
    returns: the dot product.
    """
    var s = 0.0
    for j in range(len(w)):
        s += x[i, j] * w[j]
    return s

# ---------------------------------------------------------------- linear algebra

def center(x: ndarray[float, 2]) -> ndarray[float, 2]:
    """The columns minus their means.

    x: the matrix.
    returns: the centered copy.
    """
    var m = col_means(x)
    var out = x.clone()
    for i in range(len(x)):
        for j in range(len(m)):
            out[i, j] = x[i, j] - m[j]
    return out

def gram(x: ndarray[float, 2]) -> ndarray[float, 2]:
    """X^T X (through BLAS).

    x: the matrix.
    returns: the Gram matrix of its columns.
    """
    return matmul(transpose(x), x)

def xt_y(x: ndarray[float, 2], y: ndarray[float, 1]) -> ndarray[float, 1]:
    """X^T y.

    x: the matrix.
    y: a vector of len(x).
    returns: one value per column.
    """
    var m = n_features(x)
    var out = zeros(m)
    for i in range(len(x)):
        var yi = y[i]
        for j in range(m):
            out[j] = out[j] + x[i, j] * yi
    return out

def x_w(x: ndarray[float, 2], w: ndarray[float, 1]) -> ndarray[float, 1]:
    """X w.

    x: the matrix.
    w: one weight per column.
    returns: one value per row.
    """
    var out = zeros(len(x))
    for i in range(len(x)):
        out[i] = dot_row(x, i, w)
    return out

def cholesky_solve(
    a: ndarray[float, 2],
    b: ndarray[float, 1],
) -> ndarray[float, 1] throws ValueError:
    """Solve A z = b for a symmetric positive definite A (Cholesky
    factorization, then the two triangular solves).

    a: the matrix.
    b: the right-hand side.
    returns: z.
    throws ValueError: A is not positive definite.
    """
    var n = len(a)
    var l = zeros2(n, n)
    for j in range(n):
        var s = a[j, j]
        for k in range(j):
            s -= l[j, k] * l[j, k]
        if s <= 0.0:
            raise ValueError("cholesky_solve: the matrix is not positive definite")
        var d = sqrt(s)
        l[j, j] = d
        for i in range(j + 1, n):
            var t = a[i, j]
            for k in range(j):
                t -= l[i, k] * l[j, k]
            l[i, j] = t / d
    var z = zeros(n)
    for i in range(n):
        var t = b[i]
        for k in range(i):
            t -= l[i, k] * z[k]
        z[i] = t / l[i, i]
    var out = zeros(n)
    var i = n - 1
    while i >= 0:
        var t = z[i]
        for k in range(i + 1, n):
            t -= l[k, i] * out[k]
        out[i] = t / l[i, i]
        i -= 1
    return out

def lstsq(x: ndarray[float, 2], y: ndarray[float, 1]) -> ndarray[float, 1]:
    """The least-squares solution of X w = y: by Householder QR when X
    has full column rank, else the minimum-norm solution (as LAPACK's
    gelsd) through the eigendecomposition of X^T X.

    x: the matrix (n x m).
    y: the targets.
    returns: w.
    """
    var n = len(x)
    var m = n_features(x)
    if n >= m:
        var a = x.clone()
        var b = y.clone()
        var full = true
        var rdiag = zeros(m)
        var scale = 0.0
        for k in range(m):
            for i in range(n):
                if fabs(a[i, k]) > scale:
                    scale = fabs(a[i, k])
        for k in range(m):
            var nrm = 0.0
            for i in range(k, n):
                nrm = hypot(nrm, a[i, k])
            if nrm <= 1e-12 * scale * float(n):
                full = false
                break
            if a[k, k] < 0.0:
                nrm = -nrm
            for i in range(k, n):
                a[i, k] = a[i, k] / nrm
            a[k, k] = a[k, k] + 1.0
            for j in range(k + 1, m):
                var s = 0.0
                for i in range(k, n):
                    s += a[i, k] * a[i, j]
                s = -s / a[k, k]
                for i in range(k, n):
                    a[i, j] = a[i, j] + s * a[i, k]
            var s = 0.0
            for i in range(k, n):
                s += a[i, k] * b[i]
            s = -s / a[k, k]
            for i in range(k, n):
                b[i] = b[i] + s * a[i, k]
            rdiag[k] = -nrm
        if full:
            var w = zeros(m)
            var k = m - 1
            while k >= 0:
                var t = b[k]
                for j in range(k + 1, m):
                    t -= a[k, j] * w[j]
                w[k] = t / rdiag[k]
                k -= 1
            return w
    # rank deficient or wide: w = V diag(1 / lambda) V^T X^T y over the
    # eigenvalues above the cutoff
    var g = gram(x)
    var e = eigh(g)
    var vals = e[0]
    var vecs = e[1]
    var big = 0.0
    for k in range(m):
        if vals[k] > big:
            big = vals[k]
    var cut = big * float(max(n, m)) * 2.220446049250313e-16
    var xty = xt_y(x, y)
    var w = zeros(m)
    for k in range(m):
        if vals[k] > cut:
            var s = 0.0
            for j in range(m):
                s += vecs[j, k] * xty[j]
            s = s / vals[k]
            for j in range(m):
                w[j] = w[j] + s * vecs[j, k]
    return w

def np_sum(xs: list[float]) -> float:
    """A sum as NumPy's add.reduce computes it (pairwise summation: eight
    accumulators over blocks of up to 128, the halves summed
    recursively), so a mean matches NumPy's to the last bit.

    xs: the values.
    returns: the sum.
    """
    return __pairwise(xs, 0, xs.len())

def __pairwise(xs: list[float], at: int, n: int) -> float:
    """NumPy's pairwise_sum over xs[at:at + n].

    xs: the values.
    at: the first position.
    n: the count.
    returns: the sum.
    """
    if n < 8:
        var res = 0.0
        for i in range(n):
            res = res + xs[at + i]
        return res
    if n <= 128:
        var r: list[float] = []
        for k in range(8):
            r.append(xs[at + k])
        var i = 8
        while i < n - n % 8:
            for k in range(8):
                r[k] = r[k] + xs[at + i + k]
            i += 8
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res = res + xs[at + i]
            i += 1
        return res
    var n2 = n / 2
    n2 = n2 - n2 % 8
    return __pairwise(xs, at, n2) + __pairwise(xs, at + n2, n - n2)
