"""patlearn.neighbors: k-nearest neighbours, as scikit-learn's
sklearn.neighbors (Euclidean distance, brute force).

The neighbours of a sample are its k nearest training samples, the
nearer first, the earlier training sample first at an equal distance.
"""

from base import Estimator, Classifier, check_xy, check_features, n_features, zeros, zeros2, unique, class_index, argsort

def __neighbors(train: ndarray[float, 2], x: ndarray[float, 2], i: int, k: int) -> list[int]:
    """The k nearest training samples of sample i of x.

    train: the training samples.
    x: the samples.
    i: the sample.
    k: the neighbours.
    returns: their indices, nearest first.
    """
    var m = n_features(train)
    var d: list[float] = []
    for t in range(len(train)):
        var s = 0.0
        for j in range(m):
            var e = x[i, j] - train[t, j]
            s += e * e
        d.append(s)
    var order = argsort(d)
    return order[0:k]

def __distance(train: ndarray[float, 2], x: ndarray[float, 2], i: int, t: int) -> float:
    """The Euclidean distance of sample i of x to training sample t.

    train: the training samples.
    x: the samples.
    i: the sample.
    t: the training sample.
    returns: the distance.
    """
    var s = 0.0
    for j in range(n_features(train)):
        var e = x[i, j] - train[t, j]
        s += e * e
    return sqrt(s)

@clone
class KNeighborsClassifier:
    """k-nearest-neighbour classification: the neighbours' class shares
    ("uniform") or their shares weighted by 1 / distance ("distance"; a
    neighbour at distance 0 takes the whole vote).

    n_neighbors: k.
    weights: "uniform" or "distance".
    classes: the fitted classes, sorted.
    x_train: the training samples.
    y_train: their class indices.
    n_features_in: the fitted feature count.
    """
    n_neighbors: int = 5
    weights: str = "uniform"
    classes: list[float] = []
    x_train: ndarray[float, 2] = (zeros2(0, 0))
    y_train: list[int] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Keep the training samples.

        x: the samples.
        y: the class labels.
        throws ValueError: shapes that differ, or fewer samples than k.
        """
        check_xy(x, y, "KNeighborsClassifier")
        if self.n_neighbors > len(x):
            raise ValueError("KNeighborsClassifier: n_neighbors > samples")
        if self.weights != "uniform" and self.weights != "distance":
            raise ValueError("KNeighborsClassifier: unknown weights " + self.weights)
        self.classes = unique(y)
        self.y_train = []
        for i in range(len(y)):
            self.y_train.append(class_index(self.classes, y[i]))
        self.x_train = x.clone()
        self.n_features_in = n_features(x)

    @trait(Classifier)
    def predict_proba(self, x: ndarray[float, 2]) -> ndarray[float, 2] throws ValueError:
        """The neighbours' (weighted) class shares.

        x: the samples.
        returns: the probabilities.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "KNeighborsClassifier")
        var k = self.classes.len()
        var out = zeros2(len(x), k)
        for i in range(len(x)):
            var nb = __neighbors(self.x_train, x, i, self.n_neighbors)
            var votes: list[float] = []
            for c in range(k):
                votes.append(0.0)
            var zero = false
            if self.weights == "distance":
                for t in nb:
                    if __distance(self.x_train, x, i, t) == 0.0:
                        zero = true
            for t in nb:
                var w = 1.0
                if self.weights == "distance":
                    var d = __distance(self.x_train, x, i, t)
                    if zero:
                        w = 0.0
                        if d == 0.0:
                            w = 1.0
                    else:
                        w = 1.0 / d
                votes[self.y_train[t]] = votes[self.y_train[t]] + w
            var s = 0.0
            for v in votes:
                s += v
            for c in range(k):
                out[i, c] = votes[c] / s
        return out

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The class of the largest share (the smallest class on a tie).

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
class KNeighborsRegressor:
    """k-nearest-neighbour regression: the neighbours' mean target
    ("uniform") or their mean weighted by 1 / distance ("distance").

    n_neighbors: k.
    weights: "uniform" or "distance".
    x_train: the training samples.
    y_train: their targets.
    n_features_in: the fitted feature count.
    """
    n_neighbors: int = 5
    weights: str = "uniform"
    x_train: ndarray[float, 2] = (zeros2(0, 0))
    y_train: list[float] = []
    n_features_in: int = 0

    @trait(Estimator)
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError:
        """Keep the training samples.

        x: the samples.
        y: the targets.
        throws ValueError: shapes that differ, or fewer samples than k.
        """
        check_xy(x, y, "KNeighborsRegressor")
        if self.n_neighbors > len(x):
            raise ValueError("KNeighborsRegressor: n_neighbors > samples")
        self.y_train = []
        for i in range(len(y)):
            self.y_train.append(y[i])
        self.x_train = x.clone()
        self.n_features_in = n_features(x)

    @trait(Estimator)
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError:
        """The neighbours' (weighted) mean target.

        x: the samples.
        returns: the predictions.
        throws ValueError: another feature count, or not fitted.
        """
        check_features(x, self.n_features_in, "KNeighborsRegressor")
        var out = zeros(len(x))
        for i in range(len(x)):
            var nb = __neighbors(self.x_train, x, i, self.n_neighbors)
            var s = 0.0
            var ws = 0.0
            var exact = 0.0
            var n_exact = 0.0
            for t in nb:
                var w = 1.0
                if self.weights == "distance":
                    var d = __distance(self.x_train, x, i, t)
                    if d == 0.0:
                        exact += self.y_train[t]
                        n_exact += 1.0
                        continue
                    w = 1.0 / d
                s += w * self.y_train[t]
                ws += w
            if n_exact > 0.0:
                out[i] = exact / n_exact
            else:
                out[i] = s / ws
        return out
