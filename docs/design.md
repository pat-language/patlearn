# patlearn — design

Machine learning in pat, after scikit-learn: the estimators a
biostatistics analysis reaches for (random forests, gradient boosting,
lasso and elastic net, logistic regression, cross-validation), with
scikit-learn's algorithms and defaults, so that a model fitted in pat
and one fitted in Python agree.

## Data

- **X** is an `ndarray[float, 2]` (samples x features, row-major); **y**
  an `ndarray[float, 1]`. Class labels are float values (0.0, 1.0, ...);
  `LabelEncoder` maps text labels to them and back.
- `from_frame(df, cols)` and `target(df, col)` (module `data`) take X
  and y from a std.dataframe frame; a fitted model's per-feature
  results (coefficients, importances) come back as frames with the
  feature names.
- Linear algebra goes through std.array: `matmul` (BLAS), `inv`, `eigh`
  (LAPACK). What std.array lacks and several estimators share (column
  means, row gathers, transposes, sorts) lives in `patlearn.base`.

## Estimators

Pat has generics with trait bounds, no trait objects. An estimator is a
class implementing

```pat
trait Estimator:
    def fit(var self, x: ndarray[float, 2], y: ndarray[float, 1]) throws ValueError
    def predict(self, x: ndarray[float, 2]) -> ndarray[float, 1] throws ValueError
```

plus `Classifier` (`predict_proba`, `classes`) and `Transformer`
(`fit`, `transform`). The model-agnostic tools are generic over these
bounds: `cross_val_score[M: Estimator + Clone](model, x, y, cv, scoring)`
fits a clone per fold. A parameter search takes a factory closure from
a parameter set to a model (`grid_search(lambda p: Lasso(alpha = p),
alphas, x, y, cv)`), since there is no reflection over fields.

Constructor parameters are the class fields, with scikit-learn's names
and defaults (`RandomForestClassifier(n_estimators = 100, max_features
= "sqrt", random_state = 0)`); fitted attributes carry scikit-learn's
names without the trailing underscore (`coef`, `intercept`,
`feature_importances`, `classes`).

## Scope (version 1)

| module | contents |
|---|---|
| `preprocessing` | StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder, SimpleImputer |
| `metrics` | accuracy, balanced accuracy, precision / recall / F1, confusion matrix, ROC curve and AUC, log loss, R², MSE, MAE |
| `model_selection` | train_test_split, KFold, StratifiedKFold, cross_val_score, cross_val_predict, grid_search |
| `linear_model` | LinearRegression, Ridge, Lasso, ElasticNet, LassoCV, ElasticNetCV, LogisticRegression (L2, L1, elastic net), LogisticRegressionCV |
| `tree` | DecisionTreeClassifier, DecisionTreeRegressor |
| `ensemble` | RandomForestClassifier / Regressor, GradientBoostingClassifier / Regressor, feature importances |
| `hist_gradient_boosting` | HistGradientBoostingClassifier / Regressor |
| `inspection` | permutation_importance |
| `neighbors` | KNeighborsClassifier / Regressor |
| `naive_bayes` | GaussianNB |
| `cluster` | KMeans, DBSCAN |
| `decomposition` | PCA |

## Algorithms

Each follows scikit-learn's source (the `.pyx` files ship with the
wheel):

- **Lasso / ElasticNet**: `cd_fast.enet_coordinate_descent` — cyclic
  coordinate descent, the duality gap checked against `tol * ||y||²`;
  X and y centered when fitting an intercept. LassoCV builds the same
  alpha grid (`eps = 1e-3`, 100 alphas, log-spaced from alpha_max) and
  warm-starts along it.
- **LogisticRegression**: the penalized log-likelihood minimized to
  convergence (L-BFGS for L2, proximal Newton with coordinate descent
  for L1 and elastic net, as glmnet — blockwise over the classes for the
  multinomial loss); the intercept is not penalized (scikit-learn's
  lbfgs and saga solvers' objective: the mean loss plus the penalty
  over C n). saga's iterates follow a random sample order, so the
  multinomial L1 fit is compared with saga run to tol 1e-14.
- **Trees**: CART as `_splitter.BestSplitter`: features visited in a
  random order, every threshold the midpoint of two consecutive
  distinct values, a split kept only when strictly better; criteria
  gini, entropy, squared_error and friedman_mse; scikit-learn's
  stopping rules (max_depth, min_samples_split, min_samples_leaf,
  min_impurity_decrease, max_leaf_nodes as best-first growth).
- **Random forests**: bootstrap samples and per-node feature sampling
  (`max_features`), the trees fitted in parallel (`par_map`);
  impurity-based importances averaged over the trees.
- **Gradient boosting**: `GradientBoostingClassifier` /
  `Regressor` — the prior as the initial prediction (log-odds, class
  priors, the mean), one friedman_mse regression tree per stage and
  class on the negative gradient, leaves updated by the loss's Newton
  step, shrinkage by learning_rate, optional subsample.
- **Histogram gradient boosting**: `HistGradientBoostingClassifier` /
  `Regressor` as `sklearn.ensemble._hist_gradient_boosting` without
  early stopping — `_BinMapper`'s thresholds (midpoints of the distinct
  values up to max_bins of them, else NumPy's averaged_inverted_cdf
  percentiles, or the weighted percentiles under sample weights), the
  loss's gradients and hessians rounded to float32, histograms summed
  in float64 in the node's sample order (the larger child's by
  subtraction), best-first growth on a heapq heap ordered as
  `TreeNode.__lt__`, XGBoost's gain and leaf value with
  l2_regularization, max_leaf_nodes / max_depth / min_samples_leaf as
  the grower applies them, shrunk leaves. Not supported: missing values
  at fit, categorical features, monotonic and interaction constraints,
  max_features < 1, and the binning subsample above 200000 samples.
- **Sample weights**: `fit_weighted(x, y, sample_weight)` next to
  `fit` on the trees, forests, both boostings and the linear models
  (the traits keep `fit(x, y)`). Each follows scikit-learn's
  `fit(..., sample_weight=...)`: weighted criteria; forests draw each
  bootstrap sample in proportion to the weights (`RandomState.choice`);
  gradient boosting weights the prior, the trees and the leaves' Newton
  steps; least squares, ridge and the elastic net center by weighted
  means and scale rows by the weights' square roots (the elastic net's
  weights first rescaled to sum to n); logistic regression weights each
  sample's loss, the penalty over the weights' sum.
- **PCA**: the covariance's `eigh`, components signed as scikit-learn's
  `svd_flip` with `u_based_decision = False`.

## Randomness

The random estimators draw exactly what scikit-learn draws:

- `base.NpRandomState` is NumPy's legacy RandomState (MT19937, masked
  rejection for bounded integers, 53-bit doubles, Fisher-Yates
  shuffles), the generator scikit-learn's `check_random_state(int)`
  returns;
- `base.RandR` is the tree splitter's own 32-bit xorshift (our_rand_r),
  seeded by `randint(0, RAND_R_MAX)` of the tree's RandomState.

So a `random_state` gives scikit-learn's shuffled folds, train/test
split, bootstrap samples, per-node feature orders, boosting subsamples,
k-means++ seeds and permutation-importance shuffles. Trees mirror the
splitter's arithmetic too (the node's sample order, introsort, the
criterion's forward and reverse updates), since an exact tie between
two features' proxy improvements is broken by that arithmetic.

## Verification

`tools/sklearn_refs.py` (scikit-learn 1.9) writes the
reference datasets (`tests/data/*.npy`) and expected values
(`tests/expected.txt`); `tests/` (a `pat test` project) compares:

- **deterministic estimators** to 1e-9 relative: scalers, linear and
  ridge regression, PCA, the metrics, a decision tree and gradient
  boosting on data without tied splits (the same tree structure and
  leaf values), Lasso and ElasticNet at the same `tol` and `max_iter`;
- **logistic regression** to 1e-6 (both sides converged to the one
  optimum at a tight tolerance);
- **random estimators** (forests, k-means, subsampled boosting,
  permutation importance) to 1e-9 as well, with the same random_state.

## Order of work

1. `base`, `data`, `preprocessing`, `metrics`, `model_selection`
   (splits, cross-validation).
2. `linear_model`: LinearRegression, Ridge, Lasso, ElasticNet, LassoCV,
   LogisticRegression (L2 then L1).
3. `tree`, then `ensemble`: random forests, gradient boosting.
4. `neighbors`, `naive_bayes`, `cluster`, `decomposition`,
   `inspection`.
5. A benchmark against scikit-learn (fit and predict times on a
   microbiome-shaped table).

## Status (2026-11-15)

Steps 1 to 4 are in, with histogram gradient boosting, sample weights
and multinomial L1 / elastic-net logistic regression. tests/: the 5157
reference values of tools/sklearn_refs.py (scikit-learn 1.9.1) match to
1e-9 relative (logistic regression 1e-6), in the compiled modes and in
the interpreter — forests, boosting, k-means, permutation importance and
the shuffled splits included, from the same random_state. The histogram
boosting's predictions agree to the last bit.

What exactness took, beyond the algorithms: NumPy's legacy RandomState
and the splitter's xorshift; the splitter's float32 features and
float32 FEATURE_THRESHOLD; its sample orders (three-way introsort, the
two-pointer partition) and the criterion's forward and reverse updates;
NumPy's pairwise sums (np.mean, np.average); SciPy's logit; and the
fused multiply-adds of scikit-learn's arm64 build (`sum += w * y` and
the like, through std.math's fma). On an x86-64 build of scikit-learn,
which does not fuse, an exact tie between two features' improvements
can break the other way.

Not yet: max_leaf_nodes in the CART trees (best-first growth),
StratifiedShuffleSplit's draws (a stratified train_test_split keeps the
proportions by largest remainders).

## Performance

bench/ fits on the stats benchmark's synthetic table (pat's
bench/stats/gen.py: 500 samples x 5000 CLR taxa, two cohorts), best of
3 for the forest, one run otherwise, an Apple M2 Pro (12 cores;
scikit-learn with n_jobs=-1):

| op | patlearn (s) | scikit-learn (s) | ratio | result (both) |
|---|---|---|---|---|
| RandomForestClassifier, 500 trees, OOB | 0.80 | 0.60 | 1.3 | OOB accuracy 0.976 |
| 5-fold CV of a 100-tree forest | 0.54 | 0.56 | 1.0 | mean accuracy 0.982 |
| GradientBoostingClassifier, 100 stages, 500 taxa | 2.34 | 2.84 | 0.82 | probabilities equal to ~1e-15 |
| LogisticRegression L1, C = 0.1 (saga, tol 1e-8) | 23.9 | 134 | 0.18 | 112 / 113 nonzero |
| LassoCV, 100 alphas x 5 folds | 6.14 | 3.46 | 1.8 | alpha 0.00367917 |

(What pat brought there: the alias information of its ndarray and list
accesses, the transposed matmul, memmove copies.) Gradient boosting sorts each
feature's samples once per fit (tree.Presort): a node takes a tie-free
feature's sorted samples out of that order in one pass over the samples,
which is the order scikit-learn's introsort gives (a feature without
ties has one); a feature with ties, and a small node, run the introsort.
Its per-element cost stays about 4x C's: pat's indexing semantics (a
negative index from the end, the bounds check, overflow-checked index
arithmetic); the
coordinate descent's to its inner products, where scikit-learn calls
BLAS.
