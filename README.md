# patlearn

Machine learning in [pat](../pat), after scikit-learn: the same
estimators, algorithms, defaults and random streams, so a model fitted
in pat and one fitted in Python agree.

```pat
from patlearn.ensemble import RandomForestClassifier
from patlearn.model_selection import stratified_kfold, cross_val_score

def main() throws IoError, ValueError:
    """Cross-validate a forest."""
    var x: ndarray[float, 2] = load_npy("x.npy")?
    var y: ndarray[float, 1] = load_npy("y.npy")?
    var rf = RandomForestClassifier(n_estimators = 500, random_state = 0)
    print(cross_val_score(rf, x, y, stratified_kfold(y, 5), "balanced_accuracy"))
```

## Modules

| module | contents |
|---|---|
| `preprocessing` | StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder, SimpleImputer |
| `metrics` | accuracy, balanced accuracy, precision, recall, F1 (binary, macro, weighted, micro), confusion matrix, ROC curve and AUC, log loss, R², MSE, RMSE, MAE |
| `model_selection` | train_test_split, kfold, stratified_kfold, cross_val_score, cross_val_score_proba, cross_val_predict, grid_search |
| `linear_model` | LinearRegression, Ridge, Lasso, ElasticNet, LassoCV, ElasticNetCV, LogisticRegression (l2, l1, elasticnet, none; binary and multinomial) |
| `tree` | DecisionTreeClassifier, DecisionTreeRegressor |
| `ensemble` | RandomForestClassifier / Regressor (out-of-bag scores), GradientBoostingClassifier / Regressor |
| `hist_gradient_boosting` | HistGradientBoostingClassifier / Regressor (binned, best-first trees) |
| `neighbors` | KNeighborsClassifier, KNeighborsRegressor |
| `naive_bayes` | GaussianNB |
| `cluster` | KMeans, DBSCAN |
| `decomposition` | PCA |
| `inspection` | permutation_importance |
| `data` | from_frame, target, labels (std.dataframe in), feature_frame (out) |

X is an `ndarray[float, 2]`, y an `ndarray[float, 1]`; class labels are
floats (`LabelEncoder` maps text labels). Estimators are classes with
scikit-learn's parameter names and defaults; fitted attributes drop
scikit-learn's trailing underscore (`coef`, `feature_importances`).
Model-agnostic tools are generic over the `Estimator` trait. The
trees, forests, boostings and linear models also take sample weights:
`model.fit_weighted(x, y, sample_weight)`.

## Agreement with scikit-learn

`tests/` (a `pat test` project) recomputes the cases of
`tools/sklearn_refs.py` — scikit-learn 1.9.1's values on fixed datasets —
and compares to 1e-9 relative (logistic regression: 1e-6, scikit-learn's
solvers stopping on their own tolerance). The random estimators draw
from NumPy's legacy RandomState and the tree splitter's generator as
scikit-learn does, so a `random_state` gives scikit-learn's folds,
forests, boosting stages and k-means seeds.

```console
$ python3 tools/sklearn_refs.py    # regenerate the references
$ cd tests && pat test
```

docs/design.md describes the choices.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.

Some routines are translations of scikit-learn's, NumPy's and SciPy's
source (BSD 3-Clause); their notices are in [THIRD_PARTY.md](THIRD_PARTY.md).

### Contribution

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.
