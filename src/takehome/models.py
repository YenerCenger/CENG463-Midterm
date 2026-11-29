"""Model builders shared by Q2, Q4 and Q5, so a finalized candidate is rebuilt identically everywhere.

Every builder returns a Pipeline whose last step is named "clf"; hyperparameter grids therefore
use names such as "clf__C".
"""

import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder

from .config import SEED
from .prep import CATEGORICAL, NUMERIC, make_preprocessor, recode_pdays

# Several numeric columns have few distinct values (previous, pdays after recoding, the macro
# indicators), so quantile binning merges empty bins. sklearn warns about each merge; the merge
# is the intended behaviour, so the warning is silenced here only.
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")


def make_dummy() -> DummyClassifier:
    """Majority-class baseline. It ignores the features, so it needs no preprocessing."""
    return DummyClassifier(strategy="most_frequent")


def make_lr(C=1.0, class_weight=None) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))])


def make_knn(n_neighbors=15, weights="uniform") -> Pipeline:
    return Pipeline([("prep", make_preprocessor()),
                     ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, n_jobs=1))])


def make_gaussian_nb(var_smoothing=1e-9) -> Pipeline:
    """Gaussian NB on the standard representation (scaled numerics + one-hot categoricals)."""
    return Pipeline([("prep", make_preprocessor()), ("clf", GaussianNB(var_smoothing=var_smoothing))])


def binary_preprocessor(n_bins=5) -> Pipeline:
    """All-binary representation for Bernoulli NB: numerics are quantile-binned and one-hot
    encoded (bin edges learned on training rows only), categoricals are one-hot encoded."""
    columns = ColumnTransformer(
        [
            ("num", make_pipeline(
                SimpleImputer(strategy="median"),
                KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf"),
            ), list(NUMERIC)),
            ("flag", "passthrough", ["never_contacted"]),
            ("cat", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), list(CATEGORICAL)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("pdays", FunctionTransformer(recode_pdays)), ("columns", columns)])


def make_bernoulli_nb(n_bins=5, alpha=1.0, fit_prior=True) -> Pipeline:
    return Pipeline([("prep", binary_preprocessor(n_bins)),
                     ("clf", BernoulliNB(alpha=alpha, fit_prior=fit_prior))])


def tree_preprocessor() -> Pipeline:
    """Trees split on thresholds, so scaling changes nothing; numerics are only imputed."""
    return make_preprocessor(scale=False)


def make_tree(criterion="gini", max_depth=None, min_samples_leaf=1, ccp_alpha=0.0,
              class_weight=None) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                                    min_samples_leaf=min_samples_leaf, ccp_alpha=ccp_alpha,
                                                    class_weight=class_weight, random_state=SEED))])


def make_rf(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=1,
            n_jobs=1) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                                    max_features=max_features, min_samples_leaf=min_samples_leaf,
                                                    n_jobs=n_jobs, random_state=SEED))])


def make_ada(n_estimators=200, learning_rate=0.5, max_depth=1) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth),
                                                n_estimators=n_estimators, learning_rate=learning_rate,
                                                random_state=SEED))])


def make_gb(n_estimators=300, learning_rate=0.1, max_depth=3) -> Pipeline:
    return Pipeline([("prep", tree_preprocessor()),
                     ("clf", GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                                        max_depth=max_depth, random_state=SEED))])


BUILDERS = {
    "dummy": make_dummy,
    "logreg": make_lr,
    "knn": make_knn,
    "gaussian_nb": make_gaussian_nb,
    "bernoulli_nb": make_bernoulli_nb,
    "tree": make_tree,
    "random_forest": make_rf,
    "adaboost": make_ada,
    "gradient_boosting": make_gb,
}


def build(name: str, params: dict):
    """Rebuild a model from its builder name and plain keyword parameters."""
    return BUILDERS[name](**params)


def oversample(X, y, seed=SEED):
    """Random oversampling of the minority class to a 1:1 ratio. Apply to training rows only."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y.to_numpy() == 1)
    neg = np.flatnonzero(y.to_numpy() == 0)
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    return X.iloc[idx], y.iloc[idx]
