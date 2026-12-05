"""patlearn.preprocessing: scalers, encoders and imputation, as
scikit-learn's sklearn.preprocessing and sklearn.impute.

Each transformer is fitted on training samples (`fit`), then applied
to any samples of the same features (`transform`); `fit_transform`
does both on one matrix.
"""

from base import Transformer, check_features, n_features, zeros, zeros2, col_means, col_vars, column, unique, class_index, to_list, argsort, vec

# ---------------------------------------------------------------- scalers

@clone
class StandardScaler:
    """Center and scale each feature: (x - mean) / std, the population
    standard deviation (a constant feature's scale is 1).

    with_mean: center.
    with_std: scale.
    mean: the fitted means.
    scale: the fitted scales.
    variance: the fitted variances.
    n_features_in: the fitted feature count.
    """
    with_mean: bool = true
    with_std: bool = true
    mean: list[float] = []
    scale: list[float] = []
    variance: list[float] = []
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Learn the means and scales.

        x: the samples.
        y: ignored.
        throws ValueError: no samples.
        """
        if len(x) == 0:
            raise ValueError("StandardScaler: no samples")
        var m = col_means(x)
        var v = col_vars(x, m)
        self.mean = to_list(m)
        self.variance = to_list(v)
        self.scale = []
        for j in range(len(v)):
            # scikit-learn's _is_constant_feature: a variance within the
            # rounding of the mean's is 0, its scale 1
            var nn = float(len(x)) * 2.220446049250313e-16
            if v[j] <= nn * v[j] + (nn * m[j]) * (nn * m[j]):
                self.scale.append(1.0)
            else:
                self.scale.append(sqrt(v[j]))
        self.n_features_in = len(v)

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Scale samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "StandardScaler")
        var out = x.clone()
        for i in range(len(x)):
            for j in range(self.n_features_in):
                var v = x[i, j]
                if self.with_mean:
                    v = v - self.mean[j]
                if self.with_std:
                    v = v / self.scale[j]
                out[i, j] = v
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then scale the same samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: no samples.
        """
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Undo the scaling.

        x: scaled samples.
        returns: the samples in the original units.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "StandardScaler")
        var out = x.clone()
        for i in range(len(x)):
            for j in range(self.n_features_in):
                var v = x[i, j]
                if self.with_std:
                    v = v * self.scale[j]
                if self.with_mean:
                    v = v + self.mean[j]
                out[i, j] = v
        return out

@clone
class MinMaxScaler:
    """Scale each feature to a range: (x - min) / (max - min) mapped to
    [lo, hi] (a constant feature's range is 1).

    lo: the range's lower end.
    hi: the range's upper end.
    data_min: the fitted minima.
    data_max: the fitted maxima.
    scale: the fitted factors.
    min: the fitted offsets (x * scale + min).
    n_features_in: the fitted feature count.
    """
    lo: float = 0.0
    hi: float = 1.0
    data_min: list[float] = []
    data_max: list[float] = []
    scale: list[float] = []
    min: list[float] = []
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Learn the minima and maxima.

        x: the samples.
        y: ignored.
        throws ValueError: no samples, or lo >= hi.
        """
        if len(x) == 0:
            raise ValueError("MinMaxScaler: no samples")
        if self.lo >= self.hi:
            raise ValueError("MinMaxScaler: the range's lower end must be below its upper end")
        var m = n_features(x)
        self.data_min = []
        self.data_max = []
        self.scale = []
        self.min = []
        for j in range(m):
            var a = x[0, j]
            var b = x[0, j]
            for i in range(len(x)):
                if x[i, j] < a:
                    a = x[i, j]
                if x[i, j] > b:
                    b = x[i, j]
            self.data_min.append(a)
            self.data_max.append(b)
            var rng = b - a
            if rng < 10.0 * 2.220446049250313e-16:
                rng = 1.0
            var sc = (self.hi - self.lo) / rng
            self.scale.append(sc)
            self.min.append(self.lo - a * sc)
        self.n_features_in = m

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Scale samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "MinMaxScaler")
        var out = x.clone()
        for i in range(len(x)):
            for j in range(self.n_features_in):
                out[i, j] = x[i, j] * self.scale[j] + self.min[j]
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then scale the same samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: no samples.
        """
        self.fit(x)
        return self.transform(x)

def __percentile(xs: list[float], q: float) -> float:
    """NumPy's percentile (linear interpolation) of sorted values.

    xs: the values, ascending.
    q: the percentile, 0..100.
    returns: the percentile.
    """
    var h = (float(xs.len()) - 1.0) * q / 100.0
    var lo = int(floor(h))
    var hi = lo + 1
    if hi >= xs.len():
        return xs[xs.len() - 1]
    return xs[lo] + (h - float(lo)) * (xs[hi] - xs[lo])

@clone
class RobustScaler:
    """Center on the median and scale by the interquartile range (a zero
    range's scale is 1): outliers barely move the fit.

    with_centering: center on the median.
    with_scaling: scale by the IQR.
    center: the fitted medians.
    scale: the fitted IQRs.
    n_features_in: the fitted feature count.
    """
    with_centering: bool = true
    with_scaling: bool = true
    center: list[float] = []
    scale: list[float] = []
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Learn the medians and IQRs.

        x: the samples.
        y: ignored.
        throws ValueError: no samples.
        """
        if len(x) == 0:
            raise ValueError("RobustScaler: no samples")
        self.center = []
        self.scale = []
        for j in range(n_features(x)):
            var c = column(x, j)
            c.sort()
            self.center.append(__percentile(c, 50.0))
            var iqr = __percentile(c, 75.0) - __percentile(c, 25.0)
            if iqr < 10.0 * 2.220446049250313e-16:
                iqr = 1.0
            self.scale.append(iqr)
        self.n_features_in = n_features(x)

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Scale samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "RobustScaler")
        var out = x.clone()
        for i in range(len(x)):
            for j in range(self.n_features_in):
                var v = x[i, j]
                if self.with_centering:
                    v = v - self.center[j]
                if self.with_scaling:
                    v = v / self.scale[j]
                out[i, j] = v
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then scale the same samples.

        x: the samples.
        returns: the scaled samples.
        throws ValueError: no samples.
        """
        self.fit(x)
        return self.transform(x)

# ---------------------------------------------------------------- encoders

@clone
class LabelEncoder:
    """Text labels to class numbers 0.0, 1.0, ... (the classes sorted)
    and back.

    classes: the fitted classes, sorted.
    """
    classes: list[str] = []

    def fit(var self, labels: list[str]):
        """Learn the classes.

        labels: the labels.
        """
        var seen: set[str] = set()
        var out: list[str] = []
        for l in labels:
            if not seen.contains(l):
                seen.add(l)
                out.append(l)
        out.sort()
        self.classes = out

    def transform(self, labels: list[str]) -> ndarray[float, 1] throws ValueError:
        """Encode labels.

        labels: the labels.
        returns: their class numbers.
        throws ValueError: a label not seen in fit.
        """
        var at: dict[str, int] = {}
        for i in range(self.classes.len()):
            at[self.classes[i]] = i
        var out = zeros(labels.len())
        for i in range(labels.len()):
            match at.get(labels[i]):
                case Some(k):
                    out[i] = float(k)
                case None:
                    raise ValueError("LabelEncoder: unseen label " + labels[i])
        return out

    def fit_transform(var self, labels: list[str]) -> ndarray[float, 1] throws ValueError:
        """Fit, then encode the same labels.

        labels: the labels.
        returns: their class numbers.
        throws ValueError: never (the labels are the fitted ones).
        """
        self.fit(labels)
        return self.transform(labels)

    def inverse_transform(self, y: ndarray[float, 1]) -> list[str] throws ValueError:
        """Decode class numbers.

        y: the class numbers.
        returns: the labels.
        throws ValueError: a number that is not a class.
        """
        var out: list[str] = []
        for i in range(len(y)):
            var k = int(y[i])
            if float(k) != y[i] or k < 0 or k >= self.classes.len():
                raise ValueError("LabelEncoder: " + str(y[i]) + " is not a class number")
            out.append(self.classes[k])
        return out

@clone
class OneHotEncoder:
    """Each categorical feature (float codes) to one 0/1 column per
    category, the categories sorted; a category unseen in fit raises
    (scikit-learn's handle_unknown = "error").

    categories: the fitted categories, per feature.
    n_features_in: the fitted feature count.
    """
    categories: list[list[float]] = []
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Learn the categories.

        x: the samples.
        y: ignored.
        throws ValueError: no samples.
        """
        if len(x) == 0:
            raise ValueError("OneHotEncoder: no samples")
        self.categories = []
        for j in range(n_features(x)):
            self.categories.append(unique(vec(column(x, j))))
        self.n_features_in = n_features(x)

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Encode samples.

        x: the samples.
        returns: the indicator columns, feature by feature.
        throws ValueError: another feature count, an unseen category, or
            not fitted.
        """
        check_features(x, self.n_features_in, "OneHotEncoder")
        var width = 0
        for c in self.categories:
            width += c.len()
        var out = zeros2(len(x), width)
        for i in range(len(x)):
            var base = 0
            for j in range(self.n_features_in):
                var k = class_index(self.categories[j], x[i, j])
                if k < 0:
                    raise ValueError("OneHotEncoder: feature " + str(j) + " has the unseen category " + str(x[i, j]))
                out[i, base + k] = 1.0
                base += self.categories[j].len()
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then encode the same samples.

        x: the samples.
        returns: the indicator columns.
        throws ValueError: no samples.
        """
        self.fit(x)
        return self.transform(x)

# ---------------------------------------------------------------- imputation

@clone
class SimpleImputer:
    """Replace missing values (NaN) by a per-feature statistic of the
    observed ones: "mean", "median", "most_frequent" (the smallest of the
    most frequent) or "constant" (fill_value).

    strategy: the statistic.
    fill_value: the constant.
    statistics: the fitted replacement per feature (NaN: a feature with
        no observed value, kept missing).
    n_features_in: the fitted feature count.
    """
    strategy: str = "mean"
    fill_value: float = 0.0
    statistics: list[float] = []
    n_features_in: int = 0

    @trait(Transformer)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1] = zeros(0)) throws ValueError:
        """Learn the replacements.

        x: the samples.
        y: ignored.
        throws ValueError: no samples, or an unknown strategy.
        """
        if len(x) == 0:
            raise ValueError("SimpleImputer: no samples")
        var s = self.strategy
        if s != "mean" and s != "median" and s != "most_frequent" and s != "constant":
            raise ValueError("SimpleImputer: unknown strategy " + s)
        self.statistics = []
        for j in range(n_features(x)):
            var obs: list[float] = []
            for i in range(len(x)):
                if not isnan(x[i, j]):
                    obs.append(x[i, j])
            if s == "constant":
                self.statistics.append(self.fill_value)
            elif obs.len() == 0:
                self.statistics.append(nan)
            elif s == "mean":
                var t = 0.0
                for v in obs:
                    t += v
                self.statistics.append(t / float(obs.len()))
            elif s == "median":
                obs.sort()
                self.statistics.append(__percentile(obs, 50.0))
            else:
                obs.sort()
                var best = obs[0]
                var bc = 0
                var i = 0
                while i < obs.len():
                    var k = i
                    while k < obs.len() and obs[k] == obs[i]:
                        k += 1
                    if k - i > bc:
                        bc = k - i
                        best = obs[i]
                    i = k
                self.statistics.append(best)
        self.n_features_in = n_features(x)

    @trait(Transformer)
    def transform(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fill the missing values.

        x: the samples.
        returns: the samples filled.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "SimpleImputer")
        var out = x.clone()
        for i in range(len(x)):
            for j in range(self.n_features_in):
                if isnan(x[i, j]):
                    out[i, j] = self.statistics[j]
        return out

    def fit_transform(var self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """Fit, then fill the same samples.

        x: the samples.
        returns: the samples filled.
        throws ValueError: no samples, or an unknown strategy.
        """
        self.fit(x)
        return self.transform(x)
