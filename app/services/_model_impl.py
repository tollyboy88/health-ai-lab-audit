"""
Core ML implementation for DKA risk prediction.
Imported by model_service.py. Kept separate to stay under Windows FS size limits.
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 classification_report)
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from app.services.feature_engineering import get_feature_columns
from app.config.settings import MODEL_PATH, MODELS_DIR


def _save_model(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def _load_model(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# -- Pure-numpy fallback classifier -------------------------------------------

class _NaiveBayes:
    def __init__(self, **kw):
        self.classes_ = None
        self._mu = {}
        self._va = {}
        self._pr = {}

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n = len(y)
        for c in self.classes_:
            m = (y == c)
            mu = np.nanmean(X[m], axis=0)
            va = np.nanvar(X[m], axis=0)
            # Guard all-NaN columns (e.g. anion_gap when chloride absent)
            self._mu[c] = np.where(np.isnan(mu), 0.0, mu)
            self._va[c] = np.where(np.isnan(va), 1.0, va) + 1e-9
            self._pr[c] = m.sum() / n
        return self

    def _ll(self, X, c):
        mu, va = self._mu[c], self._va[c]
        return -0.5 * np.sum(np.log(2 * np.pi * va) + (X - mu) ** 2 / va, axis=1)

    def predict_proba(self, X):
        lp = np.column_stack(
            [self._ll(X, c) + np.log(self._pr[c]) for c in self.classes_]
        )
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @property
    def feature_importances_(self):
        if 1 not in self._mu or 0 not in self._mu:
            return np.ones(len(next(iter(self._mu.values()))))
        return np.abs(self._mu[1] - self._mu[0])


class _SimplePipeline:
    """Impute -> scale -> classify, no sklearn required."""

    def __init__(self, clf):
        self._clf = clf
        self._col_means = None
        self._col_stds  = None

    def _to_arr(self, X):
        if isinstance(X, pd.DataFrame):
            return X.values.astype(float)
        return np.array(X, dtype=float)

    def _impute(self, X):
        out = X.copy()
        for j in range(X.shape[1]):
            bad = np.isnan(out[:, j])
            if bad.any():
                fill = self._col_means[j]
                out[bad, j] = 0.0 if np.isnan(fill) else fill
        return out

    def _scale(self, X):
        return (X - self._col_means) / (self._col_stds + 1e-9)

    def fit(self, X, y):
        X = self._to_arr(X)
        y = np.array(y)
        means = np.nanmean(X, axis=0)
        stds  = np.nanstd(X, axis=0)
        # Guard: all-NaN columns get mean=0, std=1 so NaN never propagates
        self._col_means = np.where(np.isnan(means), 0.0, means)
        self._col_stds  = np.where(np.isnan(stds),  1.0, stds)
        self._clf.fit(self._scale(self._impute(X)), y)
        return self

    def predict_proba(self, X):
        X = self._to_arr(X)
        return self._clf.predict_proba(self._scale(self._impute(X)))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def named_steps(self):
        return {"imputer": self, "scaler": self, "clf": self._clf}


# -- Helpers ------------------------------------------------------------------

def _roc_auc_np(y_true, y_score):
    order = np.argsort(y_score)[::-1]
    yt = y_true[order]
    n_pos = int(yt.sum())
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = fp = auc = 0
    for label in yt:
        if label == 1:
            tp += 1
        else:
            fp += 1
            auc += tp
    return auc / (n_pos * n_neg)


def _split_patients(arr, test_frac=0.2, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(arr))
    n_test = max(1, int(len(arr) * test_frac))
    return arr[idx[n_test:]], arr[idx[:n_test]]


# -- Pipeline factory ---------------------------------------------------------

def build_pipeline(random_state=42):
    if SKLEARN_AVAILABLE:
        if XGB_AVAILABLE:
            clf = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=random_state, n_jobs=-1,
            )
        else:
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     clf),
        ])
    return _SimplePipeline(_NaiveBayes())


# -- Cross-validated AUC ------------------------------------------------------

def _cross_val_auc(X, y, patient_ids, feature_cols, random_state=42, n_folds=5):
    """
    Patient-level k-fold cross-validation.
    Groups patients into folds so no patient appears in both train and test
    within the same fold -- prevents data leakage.
    Returns mean and std ROC-AUC across folds.
    """
    patients = np.array(patient_ids.unique())
    rng = np.random.RandomState(random_state)
    shuffled = rng.permutation(patients)

    fold_aucs = []
    splits = np.array_split(shuffled, n_folds)

    for i, test_pts in enumerate(splits):
        train_pts = np.concatenate([s for j, s in enumerate(splits) if j != i])
        tr_mask = patient_ids.isin(train_pts)
        te_mask = patient_ids.isin(test_pts)

        X_tr = X[tr_mask]
        X_te = X[te_mask]
        y_tr = np.array(y[tr_mask])
        y_te = np.array(y[te_mask])

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue   # skip degenerate folds

        pipe = build_pipeline(random_state + i)
        pipe.fit(X_tr, y_tr)
        proba = np.array(pipe.predict_proba(X_te))[:, 1]

        if SKLEARN_AVAILABLE:
            auc = float(roc_auc_score(y_te, proba))
        else:
            auc = float(_roc_auc_np(y_te, proba))
        fold_aucs.append(auc)

    if not fold_aucs:
        return {"mean": None, "std": None, "n_folds": 0}

    arr = np.array(fold_aucs)
    return {
        "mean":      round(float(arr.mean()), 4),
        "std":       round(float(arr.std()),  4),
        "n_folds":   len(fold_aucs),
        "fold_aucs": [round(a, 4) for a in fold_aucs],
    }


# -- Train --------------------------------------------------------------------

def train_model(feature_df, save_path=None, random_state=42):
    feature_cols   = get_feature_columns()
    available_cols = [c for c in feature_cols if c in feature_df.columns]

    X = feature_df[available_cols]
    y = feature_df["dka_risk_label"]

    patients = np.array(feature_df["patient_id"].unique())
    if SKLEARN_AVAILABLE:
        train_pts, rest = train_test_split(
            patients, test_size=0.20, random_state=random_state)
        val_pts, test_pts = train_test_split(
            rest, test_size=0.50, random_state=random_state)
    else:
        train_pts, rest   = _split_patients(patients, 0.20, random_state)
        val_pts, test_pts = _split_patients(rest,     0.50, random_state)

    def mask(pts):
        return feature_df["patient_id"].isin(pts)

    X_tr, y_tr = X[mask(train_pts)], y[mask(train_pts)]
    X_va, y_va = X[mask(val_pts)],   y[mask(val_pts)]
    X_te, y_te = X[mask(test_pts)],  y[mask(test_pts)]

    pipeline = build_pipeline(random_state)
    pipeline.fit(X_tr, y_tr)

    def evaluate(Xd, yd, name):
        ya = np.array(yd)
        if len(ya) == 0 or len(np.unique(ya)) < 2:
            return {"split": name, "roc_auc": None, "note": "insufficient data"}
        proba  = np.array(pipeline.predict_proba(Xd))[:, 1]
        preds  = np.array(pipeline.predict(Xd))
        if SKLEARN_AVAILABLE:
            auc    = float(roc_auc_score(ya, proba))
            ap     = float(average_precision_score(ya, proba))
            report = classification_report(ya, preds, output_dict=True,
                                           zero_division=0)
        else:
            auc    = float(_roc_auc_np(ya, proba))
            ap     = float(ya.mean())
            report = {}
        return {"split": name, "roc_auc": round(auc, 4),
                "avg_precision": round(ap, 4), "n_samples": len(ya),
                "n_positive": int(ya.sum()), "classification_report": report}

    backend = "XGBoost" if XGB_AVAILABLE else ("sklearn" if SKLEARN_AVAILABLE else "numpy")
    metrics = {
        "train": evaluate(X_tr, y_tr, "train"),
        "val":   evaluate(X_va, y_va, "val"),
        "test":  evaluate(X_te, y_te, "test"),
        "pos_rate_train":  round(float(y_tr.mean()), 4),
        "feature_columns": available_cols,
        "model_backend":   backend,
    }

    # Cross-validated AUC -- more reliable with small N (uses all patients)
    cv_auc = _cross_val_auc(X, y, feature_df["patient_id"], available_cols, random_state)
    metrics["cv_roc_auc_mean"] = cv_auc["mean"]
    metrics["cv_roc_auc_std"]  = cv_auc["std"]
    metrics["cv_n_folds"]      = cv_auc["n_folds"]
    metrics["cv_fold_aucs"]    = cv_auc.get("fold_aucs", [])

    clf_step = pipeline.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        imps = np.array(clf_step.feature_importances_)
    elif hasattr(clf_step, "coef_"):
        imps = np.abs(clf_step.coef_[0])
    else:
        imps = np.ones(len(available_cols))

    metrics["feature_importances"] = dict(sorted(
        {k: round(float(v), 6) for k, v in zip(available_cols, imps)}.items(),
        key=lambda x: x[1], reverse=True
    ))

    if save_path is None:
        save_path = MODEL_PATH
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    _save_model({"pipeline": pipeline, "feature_cols": available_cols}, save_path)
    metrics["model_saved_to"] = str(save_path)
    metrics["pipeline"]       = pipeline
    return metrics


# -- Inference ----------------------------------------------------------------

def load_pipeline(model_path=None):
    return _load_model(model_path or MODEL_PATH)


def predict_patient(patient_features, pipeline_obj=None, model_path=None):
    if pipeline_obj is None:
        pipeline_obj = load_pipeline(model_path)
    pipeline     = pipeline_obj["pipeline"]
    feature_cols = pipeline_obj["feature_cols"]
    row   = pd.DataFrame([{c: patient_features.get(c, np.nan) for c in feature_cols}])
    proba = float(pipeline.predict_proba(row)[0][1])
    band  = "HIGH" if proba >= 0.75 else ("MODERATE" if proba >= 0.40 else "LOW")
    return {"risk_score": round(proba, 4), "risk_label": int(proba >= 0.5),
            "confidence_band": band}
