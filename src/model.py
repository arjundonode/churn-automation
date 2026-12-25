"""Step 4-6: train several models, evaluate, keep the best one."""
import logging
from datetime import datetime, timezone

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

log = logging.getLogger("pipeline")


def build(estimator):
    """Preprocessing and model in ONE object, so training and prediction match."""
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("num", numeric, config.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         config.CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42),
    "gradient_boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=3, random_state=42),
}


def evaluate(model, test):
    """ROC-AUC, plus what the business cares about: how many leavers we catch."""
    prob = model.predict_proba(test[config.FEATURES])[:, 1]
    y = test[config.TARGET].to_numpy()
    top_n = max(1, int(len(y) * config.CONTACT_FRACTION))
    top = prob.argsort()[::-1][:top_n]
    return {
        "auc": float(roc_auc_score(y, prob)),
        "precision_top": float(y[top].mean()),
        "recall_top": float(y[top].sum() / max(1, y.sum())),
    }


def train_best(train):
    """Choose a model using cross-validation on training data only."""
    scores = {}
    for name, estimator in CANDIDATES.items():
        cv = cross_val_score(build(estimator), train[config.FEATURES],
                             train[config.TARGET], cv=5, scoring="roc_auc")
        scores[name] = float(cv.mean())
        log.info("%-20s cross-validation AUC = %.4f", name, scores[name])
    best = max(scores, key=scores.get)
    model = build(CANDIDATES[best]).fit(train[config.FEATURES], train[config.TARGET])
    return best, model, scores


def promote(name, model, train, test):
    """Champion vs challenger: replace the live model only if the new one is better."""
    new = evaluate(model, test)
    champion = joblib.load(config.MODEL_FILE) if config.MODEL_FILE.exists() else None

    if new["auc"] < config.MIN_AUC:
        decision = "rejected: below minimum AUC"
    elif champion and new["auc"] <= evaluate(champion["model"], test)["auc"]:
        decision = "kept old champion"
    else:
        decision = "promoted new model"
        config.MODEL_DIR.mkdir(exist_ok=True)
        champion = {
            "name": name,
            "model": model,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # saved with the model so we can detect drift later
            "reference": train[config.FEATURES].copy(),
        }
        joblib.dump(champion, config.MODEL_FILE)

    if champion is None:
        raise RuntimeError(f"No usable model. AUC was {new['auc']:.3f}")
    log.info("Model decision: %s", decision)
    return champion, decision
