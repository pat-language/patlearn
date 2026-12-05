"""patlearn.model_selection: train/test splits, k-fold splits and
cross-validation, as scikit-learn's sklearn.model_selection.

The splits are scikit-learn's exactly, the shuffled ones too: they
draw from NumPy's RandomState (base.NpRandomState) as scikit-learn
does, so a random_state gives scikit-learn's folds. A stratified
train_test_split keeps the class proportions by largest remainders,
not by StratifiedShuffleSplit's draws.
"""

from base import Estimator, Classifier, np_random_state, take_rows, take, unique, class_index, zeros, to_list
from metrics import accuracy_score, balanced_accuracy_score, r2_score, mean_squared_error, mean_absolute_error, f1_score, roc_auc_score, log_loss

class Fold:
    """One split of the samples.

    train: the training sample indices.
    test: the test sample indices.
    """
    train: list[int]
    test: list[int]

class Split:
    """A train/test split of X and y.

    x_train: the training samples.
    x_test: the test samples.
    y_train: the training targets.
    y_test: the test targets.
    train: the training sample indices.
    test: the test sample indices.
    """
    x_train: ndarray[float, 2]
    x_test: ndarray[float, 2]
    y_train: ndarray[float, 1]
    y_test: ndarray[float, 1]
    train: list[int]
    test: list[int]

def __complement(n: int, test: list[int]) -> list[int]:
    """The indices 0..n-1 not in test, ascending.

    n: the sample count.
    test: the test indices.
    returns: the others.
    """
    var mark: list[bool] = []
    for i in range(n):
        mark.append(false)
    for i in test:
        mark[i] = true
    var out: list[int] = []
    for i in range(n):
        if not mark[i]:
            out.append(i)
    return out

def __encode_by_appearance(y: ndarray[float, 1]) -> list[int]:
    """Each label's class number, the classes numbered in order of first
    appearance (scikit-learn's StratifiedKFold encoding).

    y: the labels.
    returns: the class numbers.
    """
    var cls = unique(y)
    var first: list[int] = []
    for c in cls:
        first.append(-1)
    var enc: list[int] = []
    for i in range(len(y)):
        var k = class_index(cls, y[i])
        if first[k] < 0:
            first[k] = i
        enc.append(k)
    # rank the sorted classes by their first appearance
    var rank: list[int] = []
    for c in cls:
        rank.append(0)
    for a in range(cls.len()):
        for b in range(cls.len()):
            if first[b] < first[a]:
                rank[a] += 1
    var out: list[int] = []
    for k in enc:
        out.append(rank[k])
    return out

def kfold(
    n: int,
    n_splits: int = 5,
    shuffle: bool = false,
    random_state: int = 0,
) -> list[Fold] throws ValueError:
    """K consecutive folds (scikit-learn's KFold): the first n % k folds
    one sample larger; with shuffle, the samples permuted first.

    n: the sample count.
    n_splits: the fold count (at least 2).
    shuffle: permute the samples first.
    random_state: the permutation's seed.
    returns: the folds.
    throws ValueError: fewer than 2 folds or more folds than samples.
    """
    if n_splits < 2:
        raise ValueError("kfold: n_splits must be at least 2")
    if n_splits > n:
        raise ValueError("kfold: " + str(n_splits) + " folds for " + str(n) + " samples")
    var idx: list[int] = []
    for i in range(n):
        idx.append(i)
    if shuffle:
        var r = np_random_state(random_state)
        r.shuffle(idx)
    var out: list[Fold] = []
    var start = 0
    for f in range(n_splits):
        var size = n / n_splits
        if f < n % n_splits:
            size += 1
        # the test indices ascending, as scikit-learn's mask gives them
        var test = idx[start:start + size]
        test.sort()
        out.append(Fold(__complement(n, test), test))
        start += size
    return out

def stratified_kfold(
    y: ndarray[float, 1],
    n_splits: int = 5,
    shuffle: bool = false,
    random_state: int = 0,
) -> list[Fold] throws ValueError:
    """K folds that keep the class proportions (scikit-learn's
    StratifiedKFold): the classes, in order of first appearance, dealt
    round-robin over the folds; with shuffle, each class's fold
    assignment permuted.

    y: the class labels.
    n_splits: the fold count (at least 2).
    shuffle: permute within the classes.
    random_state: the permutation's seed.
    returns: the folds (test indices ascending).
    throws ValueError: fewer than 2 folds, or more folds than the
        largest class's samples.
    """
    if n_splits < 2:
        raise ValueError("stratified_kfold: n_splits must be at least 2")
    var n = len(y)
    var enc = __encode_by_appearance(y)
    var nc = unique(y).len()
    var counts: list[int] = []
    for k in range(nc):
        counts.append(0)
    for k in enc:
        counts[k] += 1
    var big = 0
    for c in counts:
        if c > big:
            big = c
    if n_splits > big:
        raise ValueError("stratified_kfold: n_splits=" + str(n_splits) + " is greater than every class's size")
    # the sorted codes dealt to the folds: alloc[f][k]
    var order = enc.clone()
    order.sort()
    var alloc: list[list[int]] = []
    for f in range(n_splits):
        var row: list[int] = []
        for k in range(nc):
            row.append(0)
        alloc.append(row)
    for i in range(n):
        alloc[i % n_splits][order[i]] += 1
    var fold_of: list[int] = []
    for i in range(n):
        fold_of.append(0)
    var r = np_random_state(random_state)
    for k in range(nc):
        var ff: list[int] = []
        for f in range(n_splits):
            for t in range(alloc[f][k]):
                ff.append(f)
        if shuffle:
            r.shuffle(ff)
        var at = 0
        for i in range(n):
            if enc[i] == k:
                fold_of[i] = ff[at]
                at += 1
    var out: list[Fold] = []
    for f in range(n_splits):
        var test: list[int] = []
        var train: list[int] = []
        for i in range(n):
            if fold_of[i] == f:
                test.append(i)
            else:
                train.append(i)
        out.append(Fold(train, test))
    return out

def train_test_split(
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    test_size: float = 0.25,
    random_state: int = 0,
    stratify: bool = false,
) -> Split throws ValueError:
    """A random train/test split: ceil(test_size * n) test samples (with
    stratify, about the same share of each class in both parts).

    x: the samples.
    y: the targets.
    test_size: the test share, in (0, 1).
    random_state: the seed.
    stratify: keep the class proportions of y.
    returns: the split.
    throws ValueError: lengths differ or a test share outside (0, 1).
    """
    var n = len(x)
    if len(y) != n:
        raise ValueError("train_test_split: X has " + str(n) + " samples, y " + str(len(y)))
    if test_size <= 0.0 or test_size >= 1.0:
        raise ValueError("train_test_split: test_size must be in (0, 1)")
    var n_test = int(ceil(test_size * float(n)))
    var r = np_random_state(random_state)
    var test: list[int] = []
    var train: list[int] = []
    if not stratify:
        var perm = r.permutation(n)
        test = perm[0:n_test]
        train = perm[n_test:n]
    else:
        var cls = unique(y)
        var members: list[list[int]] = []
        for c in cls:
            members.append([])
        for i in range(n):
            members[class_index(cls, y[i])].append(i)
        # each class's test count: its share, floored, then the samples
        # left given to the largest remainders
        var want: list[int] = []
        var rem: list[float] = []
        var given = 0
        for k in range(cls.len()):
            var exact = float(n_test) * float(members[k].len()) / float(n)
            var w = int(floor(exact))
            want.append(w)
            rem.append(exact - float(w))
            given += w
        while given < n_test:
            var best = 0
            for k in range(cls.len()):
                if rem[k] > rem[best]:
                    best = k
            want[best] += 1
            rem[best] = -1.0
            given += 1
        for k in range(cls.len()):
            r.shuffle(members[k])
            for t in range(members[k].len()):
                if t < want[k]:
                    test.append(members[k][t])
                else:
                    train.append(members[k][t])
        r.shuffle(test)
        r.shuffle(train)
    return Split(
        take_rows(x, train),
        take_rows(x, test),
        take(y, train),
        take(y, test),
        train,
        test,
    )

# ---------------------------------------------------------------- cross-validation

def score(
    scoring: str,
    y_true: ndarray[float, 1],
    y_pred: ndarray[float, 1],
) -> float throws ValueError:
    """A score of predictions, larger is better (scikit-learn's scorer
    names): "accuracy", "balanced_accuracy", "f1", "r2",
    "neg_mean_squared_error", "neg_root_mean_squared_error",
    "neg_mean_absolute_error".

    scoring: the scorer.
    y_true: the targets.
    y_pred: the predictions.
    returns: the score.
    throws ValueError: an unknown scorer, or lengths that differ.
    """
    match scoring:
        case "accuracy":
            return accuracy_score(y_true, y_pred)
        case "balanced_accuracy":
            return balanced_accuracy_score(y_true, y_pred)
        case "f1":
            return f1_score(y_true, y_pred)
        case "r2":
            return r2_score(y_true, y_pred)
        case "neg_mean_squared_error":
            return -mean_squared_error(y_true, y_pred)
        case "neg_root_mean_squared_error":
            return -sqrt(mean_squared_error(y_true, y_pred))
        case "neg_mean_absolute_error":
            return -mean_absolute_error(y_true, y_pred)
        case _:
            pass
    raise ValueError("unknown scoring " + scoring + " (roc_auc and neg_log_loss: cross_val_score_proba)")

def __fold_score[M: Estimator + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    f: Fold,
    scoring: str,
) -> float throws ValueError:
    """Fit a clone on a fold's training part, score it on its test part.

    model: the unfitted model.
    x: the samples.
    y: the targets.
    f: the fold.
    scoring: the scorer.
    returns: the score.
    throws ValueError: the fit or the scorer failed.
    """
    var m = model.clone()
    m.fit(take_rows(x, f.train), take(y, f.train))
    return score(scoring, take(y, f.test), m.predict(take_rows(x, f.test)))

def cross_val_score[M: Estimator + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    cv: list[Fold],
    scoring: str = "accuracy",
) -> list[float] throws ValueError:
    """The score of the model on each fold, fitted on the others (the
    folds in parallel).

    model: the unfitted model (cloned per fold).
    x: the samples.
    y: the targets.
    cv: the folds (kfold, stratified_kfold).
    scoring: the scorer (see score).
    returns: one score per fold.
    throws ValueError: a fit or the scorer failed.
    """
    score(scoring, y, y)
    return par_map(cv, lambda f: __fold_score(model, x, y, f, scoring))

def __fold_score_proba[M: Estimator + Classifier + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    f: Fold,
    scoring: str,
) -> float throws ValueError:
    """A fold's probability score (see cross_val_score_proba).

    model: the unfitted model.
    x: the samples.
    y: the labels.
    f: the fold.
    scoring: "roc_auc" or "neg_log_loss".
    returns: the score.
    throws ValueError: the fit or the scorer failed.
    """
    var m = model.clone()
    m.fit(take_rows(x, f.train), take(y, f.train))
    var p = m.predict_proba(take_rows(x, f.test))
    var yt = take(y, f.test)
    var cls = unique(take(y, f.train))
    if scoring == "roc_auc":
        var s = zeros(len(yt))
        for i in range(len(yt)):
            s[i] = p[i, cls.len() - 1]
        return roc_auc_score(yt, s, pos_label = cls[cls.len() - 1])
    return -log_loss(yt, p, cls)

def cross_val_score_proba[M: Estimator + Classifier + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    cv: list[Fold],
    scoring: str = "roc_auc",
) -> list[float] throws ValueError:
    """The probability score of a classifier on each fold: "roc_auc"
    (binary: the larger class is positive) or "neg_log_loss".

    model: the unfitted classifier.
    x: the samples.
    y: the labels.
    cv: the folds.
    scoring: the scorer.
    returns: one score per fold.
    throws ValueError: a fit failed or an unknown scorer.
    """
    if scoring != "roc_auc" and scoring != "neg_log_loss":
        raise ValueError("cross_val_score_proba: unknown scoring " + scoring)
    return par_map(cv, lambda f: __fold_score_proba(model, x, y, f, scoring))

def cross_val_predict[M: Estimator + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    cv: list[Fold],
) -> ndarray[float, 1] throws ValueError:
    """Each sample's prediction by the model fitted on the folds that do
    not hold it (the folds partition the samples).

    model: the unfitted model.
    x: the samples.
    y: the targets.
    cv: the folds.
    returns: the out-of-fold predictions.
    throws ValueError: a fit failed.
    """
    var parts = par_map(cv, lambda f: __fold_predict(model, x, y, f))
    var out = zeros(len(y))
    for k in range(cv.len()):
        for t in range(cv[k].test.len()):
            out[cv[k].test[t]] = parts[k][t]
    return out

def __fold_predict[M: Estimator + Clone](
    model: M,
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    f: Fold,
) -> list[float] throws ValueError:
    """A fold's test predictions.

    model: the unfitted model.
    x: the samples.
    y: the targets.
    f: the fold.
    returns: the predictions, in test order.
    throws ValueError: the fit failed.
    """
    var m = model.clone()
    m.fit(take_rows(x, f.train), take(y, f.train))
    return to_list(m.predict(take_rows(x, f.test)))

class SearchResult:
    """A parameter search.

    params: the parameter values tried.
    mean_scores: their mean cross-validated scores.
    best_index: the best one's position (the first of the best).
    best_param: the best value.
    best_score: its mean score.
    """
    params: list[float] = []
    mean_scores: list[float] = []
    best_index: int = 0
    best_param: float = 0.0
    best_score: float = 0.0

def grid_search[M: Estimator + Clone](
    make: fn(float) -> M,
    params: list[float],
    x: ndarray[float, 2],
    y: ndarray[float, 1],
    cv: list[Fold],
    scoring: str = "accuracy",
) -> SearchResult throws ValueError:
    """Cross-validate a model per parameter value and keep the best
    (scikit-learn's GridSearchCV over one parameter): `make` builds the
    model of a value, `make(r.best_param)` the chosen one.

    make: the model of a parameter value.
    params: the values.
    x: the samples.
    y: the targets.
    cv: the folds.
    scoring: the scorer (see score).
    returns: the scores and the best value.
    throws ValueError: no values, or a fit failed.
    """
    if params.len() == 0:
        raise ValueError("grid_search: no parameter values")
    var r = SearchResult()
    for p in params:
        var s = cross_val_score(make(p), x, y, cv, scoring)
        var t = 0.0
        for v in s:
            t += v
        r.params.append(p)
        r.mean_scores.append(t / float(s.len()))
    for i in range(r.params.len()):
        if r.mean_scores[i] > r.mean_scores[r.best_index]:
            r.best_index = i
    r.best_param = r.params[r.best_index]
    r.best_score = r.mean_scores[r.best_index]
    return r
