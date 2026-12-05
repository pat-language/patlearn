"""patlearn.optimize: minimizers of smooth functions, for the
estimators whose loss has no closed form (logistic regression)."""

class ValueGrad:
    """A function's value and gradient at a point.

    f: the value.
    g: the gradient.
    """
    f: float
    g: list[float]

class Minimum:
    """A minimizer's result.

    x: the point reached.
    f: the value there.
    grad_max: the largest absolute gradient component there.
    n_iter: the iterations made.
    converged: whether the gradient tolerance was met.
    """
    x: list[float]
    f: float
    grad_max: float
    n_iter: int
    converged: bool

def __dot(a: list[float], b: list[float]) -> float:
    """a . b.

    a, b: the vectors.
    returns: their dot product.
    """
    var s = 0.0
    for i in range(a.len()):
        s += a[i] * b[i]
    return s

def __amax(a: list[float]) -> float:
    """The largest absolute component.

    a: the vector.
    returns: max |a_i|.
    """
    var m = 0.0
    for v in a:
        if fabs(v) > m:
            m = fabs(v)
    return m

def lbfgs(
    f: fn(list[float]) -> ValueGrad,
    x0: list[float],
    gtol: float = 1e-08,
    max_iter: int = 1000,
    memory: int = 10,
) -> Minimum:
    """Minimize a smooth function by L-BFGS (the two-loop recursion,
    the steps chosen by backtracking to the Armijo condition, a pair
    kept only when its curvature is positive), until the largest
    gradient component is at most gtol.

    f: the function's value and gradient.
    x0: the start.
    gtol: the gradient tolerance.
    max_iter: the most iterations.
    memory: the correction pairs kept.
    returns: the minimum reached.
    """
    var n = x0.len()
    var x = x0.clone()
    var vg = f(x)
    var ss: list[list[float]] = []
    var ys: list[list[float]] = []
    var rho: list[float] = []
    var it = 0
    while it < max_iter:
        var gmax = __amax(vg.g)
        if gmax <= gtol:
            return Minimum(x, vg.f, gmax, it, true)
        # the direction: -H g by the two-loop recursion
        var q = vg.g.clone()
        var k = ss.len()
        var al: list[float] = []
        for i in range(k):
            al.append(0.0)
        var i = k - 1
        while i >= 0:
            al[i] = rho[i] * __dot(ss[i], q)
            for t in range(n):
                q[t] = q[t] - al[i] * ys[i][t]
            i -= 1
        var gamma = 1.0
        if k > 0:
            gamma = __dot(ss[k - 1], ys[k - 1]) / __dot(ys[k - 1], ys[k - 1])
        else:
            gamma = 1.0 / __dot(vg.g, vg.g) ** 0.5
            if gamma > 1.0:
                gamma = 1.0
        for t in range(n):
            q[t] = q[t] * gamma
        for j in range(k):
            var b = rho[j] * __dot(ys[j], q)
            for t in range(n):
                q[t] = q[t] + ss[j][t] * (al[j] - b)
        var d: list[float] = []
        for t in range(n):
            d.append(-q[t])
        var slope = __dot(vg.g, d)
        if slope >= 0.0:
            # not a descent direction: restart from the gradient
            ss.clear()
            ys.clear()
            rho.clear()
            for t in range(n):
                d[t] = -vg.g[t]
            slope = __dot(vg.g, d)
        var step = 1.0
        var xn = x.clone()
        var vn = vg
        var ok = false
        for ls in range(60):
            for t in range(n):
                xn[t] = x[t] + step * d[t]
            vn = f(xn)
            if vn.f <= vg.f + 1e-4 * step * slope:
                ok = true
                break
            step = step * 0.5
        if not ok:
            return Minimum(x, vg.f, gmax, it, false)
        var s: list[float] = []
        var y: list[float] = []
        for t in range(n):
            s.append(xn[t] - x[t])
            y.append(vn.g[t] - vg.g[t])
        var sy = __dot(s, y)
        if sy > 1e-12 * __dot(y, y) ** 0.5 * __dot(s, s) ** 0.5:
            if ss.len() == memory:
                ss = ss[1:memory]
                ys = ys[1:memory]
                rho = rho[1:memory]
            ss.append(s)
            ys.append(y)
            rho.append(1.0 / sy)
        var fprev = vg.f
        x = xn.clone()
        vg = vn
        it += 1
        if fabs(fprev - vg.f) <= 2.220446049250313e-16 * (fabs(fprev) + 1.0) and __amax(vg.g) <= gtol * 1e4:
            return Minimum(x, vg.f, __amax(vg.g), it, __amax(vg.g) <= gtol)
    return Minimum(x, vg.f, __amax(vg.g), it, __amax(vg.g) <= gtol)
