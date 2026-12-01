"""SHAP values for a fitted pipeline, one column per clinical variable."""
import numpy as np
import shap

PREFIXES = ("num__", "cat__", "remainder__")


def _strip(name: str) -> str:
    for p in PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def _base(name: str, categorical) -> str:
    """The input column a transformed column came from ("Epilepsy type_F" -> "Epilepsy type")."""
    for col in categorical:
        if name.startswith(f"{col}_"):
            return col
    return name


def compute_shap(model, X, seed=42):
    """
    SHAP values on the matrix the classifier sees (after preprocessing and
    feature selection), with one-hot columns summed back into their variable.

    Returns (shap_values, feature_values, names). Tree models use
    TreeExplainer; other families use a permutation explainer on the predicted
    probability, seeded so the values are reproducible.
    """
    pre = model.named_steps["preprocessor"]
    selector = model.named_steps.get("selector")
    clf = model.named_steps["model"]

    Xt = pre.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = [_strip(n) for n in pre.get_feature_names_out().tolist()]
    if selector is not None:
        keep = selector.get_support()
        Xt = selector.transform(Xt)
        names = [n for n, k in zip(names, keep) if k]

    if hasattr(clf, "feature_importances_"):
        sv = shap.TreeExplainer(clf).shap_values(Xt)
        if isinstance(sv, list) and len(sv) == 2:
            sv = sv[1]
    else:
        sv = shap.Explainer(clf.predict_proba, Xt, feature_names=names, seed=seed)(Xt).values
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    categorical = X.select_dtypes(include=["object", "str"]).columns.tolist()
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(_base(n, categorical), []).append(i)
    shap_cols, value_cols = [], []
    for idx in groups.values():
        shap_cols.append(sv[:, idx].sum(axis=1))
        value_cols.append(Xt[:, idx[0]] if len(idx) == 1 else Xt[:, idx].max(axis=1))
    return np.column_stack(shap_cols), np.column_stack(value_cols), list(groups)
