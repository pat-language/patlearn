"""patlearn.metrics: classification and regression scores, as
scikit-learn's sklearn.metrics computes them.

Labels are floats; a binary score's positive class is `pos_label`
(1.0 by default). A ratio with a zero denominator is 0.0 (scikit-learn's
zero_division default, without its warning).
"""

from base import unique, to_list, argsort, class_index, zeros

def __check(a: ndarray[float, 1], b: ndarray[float, 1], who: str) throws ValueError:
    """Raise unless two vectors have one length (not zero).

    a, b: the vectors.
    who: the metric.
    throws ValueError: lengths differ or are zero.
    """
    if len(a) != len(b):
        raise ValueError(who + ": lengths " + str(len(a)) + " and " + str(len(b)))
    if len(a) == 0:
        raise ValueError(who + ": no samples")

def __div(a: float, b: float) -> float:
    """a / b, 0 when b is 0.

    a, b: the operands.
    returns: the ratio.
    """
    if b == 0.0:
        return 0.0
    return a / b

# ---------------------------------------------------------------- classification

def accuracy_score(y_true: ndarray[float, 1], y_pred: ndarray[float, 1]) -> float throws ValueError:
    """The fraction of correct predictions.

    y_true: the labels.
    y_pred: the predicted labels.
    returns: the accuracy.
    throws ValueError: lengths differ.
    """
    __check(y_true, y_pred, "accuracy_score")
    var k = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            k += 1
    return float(k) / float(len(y_true))

def __labels(y_true: ndarray[float, 1], y_pred: ndarray[float, 1]) -> list[float]:
    """The sorted union of the labels of two vectors.

    y_true, y_pred: the vectors.
    returns: the labels.
    """
    var both = to_list(y_true)
    for v in to_list(y_pred):
        both.append(v)
    var out: ndarray[float, 1] = ndarray(both)
    return unique(out)

def confusion_matrix(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> list[list[int]] throws ValueError:
    """The confusion matrix: row i the true class i, column j the
    predicted class j, the classes sorted (the union of both vectors).

    y_true: the labels.
    y_pred: the predicted labels.
    returns: the counts.
    throws ValueError: lengths differ.
    """
    __check(y_true, y_pred, "confusion_matrix")
    var lab = __labels(y_true, y_pred)
    var out: list[list[int]] = []
    for i in range(lab.len()):
        var row: list[int] = []
        for j in range(lab.len()):
            row.append(0)
        out.append(row)
    for i in range(len(y_true)):
        var a = class_index(lab, y_true[i])
        var b = class_index(lab, y_pred[i])
        out[a][b] += 1
    return out

def balanced_accuracy_score(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """The mean recall over the true classes.

    y_true: the labels.
    y_pred: the predicted labels.
    returns: the balanced accuracy.
    throws ValueError: lengths differ.
    """
    var cm = confusion_matrix(y_true, y_pred)
    var s = 0.0
    var k = 0
    for i in range(cm.len()):
        var row = 0
        for v in cm[i]:
            row += v
        if row > 0:
            s += float(cm[i][i]) / float(row)
            k += 1
    return s / float(k)

class PRF:
    """Per-class precision, recall, F-score and support.

    labels: the classes.
    precision: each class's precision.
    recall: each class's recall.
    f: each class's F-beta.
    support: each class's true count.
    """
    labels: list[float] = []
    precision: list[float] = []
    recall: list[float] = []
    f: list[float] = []
    support: list[int] = []

def precision_recall_fscore(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
    beta: float = 1.0,
) -> PRF throws ValueError:
    """Per-class precision, recall, F-beta and support (scikit-learn's
    precision_recall_fscore_support with average = None).

    y_true: the labels.
    y_pred: the predicted labels.
    beta: the recall's weight in the F score.
    returns: the per-class table.
    throws ValueError: lengths differ.
    """
    var cm = confusion_matrix(y_true, y_pred)
    var r = PRF()
    r.labels = __labels(y_true, y_pred)
    var b2 = beta * beta
    for c in range(cm.len()):
        var tp = float(cm[c][c])
        var pred = 0.0
        var actual = 0
        for i in range(cm.len()):
            pred += float(cm[i][c])
            actual += cm[c][i]
        var p = __div(tp, pred)
        var rc = __div(tp, float(actual))
        r.precision.append(p)
        r.recall.append(rc)
        r.f.append(__div((1.0 + b2) * p * rc, b2 * p + rc))
        r.support.append(actual)
    return r

def __average(
    r: PRF,
    which: int,
    average: str,
    pos_label: float,
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """One of precision (0), recall (1), F (2), averaged.

    r: the per-class table.
    which: the score.
    average: "binary" (pos_label's), "macro", "weighted" or "micro".
    pos_label: the positive class for "binary".
    y_true, y_pred: the labels (for "micro").
    returns: the score.
    throws ValueError: an unknown average, or "binary" on more than two
        classes.
    """
    var vals = r.precision
    if which == 1:
        vals = r.recall
    elif which == 2:
        vals = r.f
    if average == "binary":
        if r.labels.len() > 2:
            raise ValueError("binary average on " + str(r.labels.len()) + " classes: use macro, weighted or micro")
        var k = class_index(r.labels, pos_label)
        if k < 0:
            return 0.0
        return vals[k]
    if average == "macro":
        var s = 0.0
        for v in vals:
            s += v
        return s / float(vals.len())
    if average == "weighted":
        var s = 0.0
        var w = 0
        for i in range(vals.len()):
            s += vals[i] * float(r.support[i])
            w += r.support[i]
        return __div(s, float(w))
    if average == "micro":
        # micro precision = recall = F = accuracy over the labels
        return accuracy_score(y_true, y_pred)
    raise ValueError("unknown average " + average)

def precision_score(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
    average: str = "binary",
    pos_label: float = 1.0,
) -> float throws ValueError:
    """Precision: tp / (tp + fp).

    y_true: the labels.
    y_pred: the predicted labels.
    average: "binary", "macro", "weighted" or "micro".
    pos_label: the positive class (binary).
    returns: the precision.
    throws ValueError: lengths differ, or a bad average.
    """
    return __average(precision_recall_fscore(y_true, y_pred), 0, average, pos_label, y_true, y_pred)

def recall_score(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
    average: str = "binary",
    pos_label: float = 1.0,
) -> float throws ValueError:
    """Recall (sensitivity): tp / (tp + fn).

    y_true: the labels.
    y_pred: the predicted labels.
    average: "binary", "macro", "weighted" or "micro".
    pos_label: the positive class (binary).
    returns: the recall.
    throws ValueError: lengths differ, or a bad average.
    """
    return __average(precision_recall_fscore(y_true, y_pred), 1, average, pos_label, y_true, y_pred)

def f1_score(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
    average: str = "binary",
    pos_label: float = 1.0,
) -> float throws ValueError:
    """F1: the harmonic mean of precision and recall.

    y_true: the labels.
    y_pred: the predicted labels.
    average: "binary", "macro", "weighted" or "micro".
    pos_label: the positive class (binary).
    returns: the F1 score.
    throws ValueError: lengths differ, or a bad average.
    """
    return __average(precision_recall_fscore(y_true, y_pred), 2, average, pos_label, y_true, y_pred)

class Roc:
    """A ROC curve (scikit-learn's roc_curve with drop_intermediate).

    fpr: the false positive rates.
    tpr: the true positive rates.
    thresholds: the score thresholds (the first is inf).
    """
    fpr: list[float] = []
    tpr: list[float] = []
    thresholds: list[float] = []

def roc_curve(
    y_true: ndarray[float, 1],
    y_score: ndarray[float, 1],
    pos_label: float = 1.0,
) -> Roc throws ValueError:
    """The ROC curve of scores against binary labels: the points where
    the threshold passes a distinct score, collinear points dropped.

    y_true: the labels.
    y_score: the scores (higher: more positive).
    pos_label: the positive class.
    returns: the curve.
    throws ValueError: lengths differ.
    """
    __check(y_true, y_score, "roc_curve")
    var n = len(y_true)
    var sc = to_list(y_score)
    # descending scores: the stable ascending order reversed (NumPy's
    # argsort(kind="mergesort")[::-1])
    var asc = argsort(sc)
    var order: list[int] = []
    var k = n - 1
    while k >= 0:
        order.append(asc[k])
        k -= 1
    var tps: list[float] = []
    var fps: list[float] = []
    var thr: list[float] = []
    var tp = 0.0
    for i in range(n):
        if y_true[order[i]] == pos_label:
            tp += 1.0
        if i == n - 1 or sc[order[i + 1]] != sc[order[i]]:
            tps.append(tp)
            fps.append(float(i + 1) - tp)
            thr.append(sc[order[i]])
    # drop the points between collinear neighbours (second differences 0)
    var keep: list[int] = []
    for i in range(tps.len()):
        if i == 0 or i == tps.len() - 1:
            keep.append(i)
        elif fps[i + 1] - 2.0 * fps[i] + fps[i - 1] != 0.0 or tps[i + 1] - 2.0 * tps[i] + tps[i - 1] != 0.0:
            keep.append(i)
    var r = Roc()
    r.fpr.append(0.0)
    r.tpr.append(0.0)
    r.thresholds.append(inf)
    var fl = fps[fps.len() - 1]
    var tl = tps[tps.len() - 1]
    for i in keep:
        if fl <= 0.0:
            r.fpr.append(nan)
        else:
            r.fpr.append(fps[i] / fl)
        if tl <= 0.0:
            r.tpr.append(nan)
        else:
            r.tpr.append(tps[i] / tl)
        r.thresholds.append(thr[i])
    return r

def auc(x: list[float], y: list[float]) -> float throws ValueError:
    """The area under a curve by the trapezoidal rule (x monotonic).

    x: the abscissae.
    y: the ordinates.
    returns: the area.
    throws ValueError: fewer than 2 points, or x not monotonic.
    """
    if x.len() < 2 or x.len() != y.len():
        raise ValueError("auc: at least 2 points of equal lengths")
    var dir = 1.0
    var dec = false
    var inc = false
    for i in range(1, x.len()):
        if x[i] < x[i - 1]:
            dec = true
        if x[i] > x[i - 1]:
            inc = true
    if dec and inc:
        raise ValueError("auc: x is neither increasing nor decreasing")
    if dec:
        dir = -1.0
    var s = 0.0
    for i in range(1, x.len()):
        s += (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0
    return dir * s

def roc_auc_score(
    y_true: ndarray[float, 1],
    y_score: ndarray[float, 1],
    pos_label: float = 1.0,
) -> float throws ValueError:
    """The area under the ROC curve of binary labels.

    y_true: the labels (two classes).
    y_score: the scores.
    pos_label: the positive class.
    returns: the AUC.
    throws ValueError: lengths differ, or a single class.
    """
    var cl = unique(y_true)
    if cl.len() != 2:
        raise ValueError("roc_auc_score: needs two classes in y_true, got " + str(cl.len()))
    var r = roc_curve(y_true, y_score, pos_label)
    return auc(r.fpr, r.tpr)

def log_loss(
    y_true: ndarray[float, 1],
    proba: ndarray[float, 2],
    classes: list[float],
) -> float throws ValueError:
    """The mean negative log-likelihood of the labels under predicted
    probabilities (rows renormalized, clipped to [eps, 1 - eps] with
    eps the float epsilon).

    y_true: the labels.
    proba: one row per sample, one column per class.
    classes: the classes of the columns, sorted.
    returns: the loss.
    throws ValueError: a label outside the classes, or shapes that differ.
    """
    var n = len(y_true)
    if len(proba) != n or proba.shape()[1] != classes.len():
        raise ValueError("log_loss: proba is not samples x classes")
    var eps = 2.220446049250313e-16
    var s = 0.0
    for i in range(n):
        var k = class_index(classes, y_true[i])
        if k < 0:
            raise ValueError("log_loss: label " + str(y_true[i]) + " not among the classes")
        var tot = 0.0
        for j in range(classes.len()):
            tot += proba[i, j]
        var p = proba[i, k] / tot
        if p < eps:
            p = eps
        if p > 1.0 - eps:
            p = 1.0 - eps
        s -= log(p)
    return s / float(n)

# ---------------------------------------------------------------- regression

def mean_squared_error(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """The mean squared error.

    y_true: the targets.
    y_pred: the predictions.
    returns: the MSE.
    throws ValueError: lengths differ.
    """
    __check(y_true, y_pred, "mean_squared_error")
    var s = 0.0
    for i in range(len(y_true)):
        s += (y_true[i] - y_pred[i]) * (y_true[i] - y_pred[i])
    return s / float(len(y_true))

def root_mean_squared_error(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """The root of the mean squared error.

    y_true: the targets.
    y_pred: the predictions.
    returns: the RMSE.
    throws ValueError: lengths differ.
    """
    return sqrt(mean_squared_error(y_true, y_pred))

def mean_absolute_error(
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """The mean absolute error.

    y_true: the targets.
    y_pred: the predictions.
    returns: the MAE.
    throws ValueError: lengths differ.
    """
    __check(y_true, y_pred, "mean_absolute_error")
    var s = 0.0
    for i in range(len(y_true)):
        s += fabs(y_true[i] - y_pred[i])
    return s / float(len(y_true))

def r2_score(y_true: ndarray[float, 1], y_pred: ndarray[float, 1]) -> float throws ValueError:
    """The coefficient of determination: 1 - SS_res / SS_tot (1.0 for a
    perfect fit of constant targets, 0.0 for an imperfect one, as
    scikit-learn's force_finite).

    y_true: the targets.
    y_pred: the predictions.
    returns: R².
    throws ValueError: lengths differ.
    """
    __check(y_true, y_pred, "r2_score")
    var m = y_true.mean()
    var res = 0.0
    var tot = 0.0
    for i in range(len(y_true)):
        res += (y_true[i] - y_pred[i]) * (y_true[i] - y_pred[i])
        tot += (y_true[i] - m) * (y_true[i] - m)
    if tot == 0.0:
        if res == 0.0:
            return 1.0
        return 0.0
    return 1.0 - res / tot
