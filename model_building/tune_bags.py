from itertools import product
from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import BaggingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss,
                             classification_report)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from model_building.split import INPUTS, RESPONSE

def build_candidate(depth, leaf, sample_fraction):
    features = ColumnTransformer([
        ("continuous", SimpleImputer(strategy="median"), make_column_selector(dtype_include=np.number)),
        ("labels", Pipeline([("missing", SimpleImputer(strategy="most_frequent")),
                             ("indicator", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         make_column_selector(dtype_exclude=np.number))
    ])
    base_tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42)
    ensemble = BaggingClassifier(estimator=base_tree, n_estimators=45, max_samples=sample_fraction,
                                 bootstrap=True, random_state=42, n_jobs=1)
    return Pipeline([("encode", features), ("bagging", ensemble)])

def run_experiments():
    fit = pd.read_csv("splits/fit.csv")
    test = pd.read_csv("splits/test.csv")
    fit_x, fit_y = fit[INPUTS], fit[RESPONSE]
    test_x, test_y = test[INPUTS], test[RESPONSE]
    partitions = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(fit_x, fit_y))
    history = []
    for depth, leaf, fraction in product([7, None], [2, 8], [.7, 1.0]):
        prototype = build_candidate(depth, leaf, fraction)
        fold_scores = []
        for in_fold, out_fold in partitions:
            fitted = clone(prototype).fit(fit_x.iloc[in_fold], fit_y.iloc[in_fold])
            positive = fitted.predict_proba(fit_x.iloc[out_fold])[:, 1]
            fold_scores.append(average_precision_score(fit_y.iloc[out_fold], positive))
        history.append(dict(max_depth=depth, min_samples_leaf=leaf, max_samples=fraction,
                            n_estimators=45, cv_ap=float(np.mean(fold_scores)),
                            cv_sd=float(np.std(fold_scores)), **{
                                f"fold_{i+1}": value for i, value in enumerate(fold_scores)}))
    chosen = max(history, key=lambda trial: trial["cv_ap"])
    settings = {key: chosen[key] for key in ["max_depth", "min_samples_leaf", "max_samples", "n_estimators"]}
    champion = build_candidate(chosen["max_depth"], chosen["min_samples_leaf"], chosen["max_samples"])
    champion.fit(fit_x, fit_y)
    probability = champion.predict_proba(test_x)[:, 1]
    prediction = champion.predict(test_x)
    scores = dict(average_precision=average_precision_score(test_y, probability),
                  roc_auc=roc_auc_score(test_y, probability), accuracy=accuracy_score(test_y, prediction),
                  precision=precision_score(test_y, prediction, zero_division=0),
                  recall=recall_score(test_y, prediction, zero_division=0),
                  f1=f1_score(test_y, prediction, zero_division=0),
                  brier=brier_score_loss(test_y, probability), cv_average_precision=chosen["cv_ap"])
    Path("experiments").mkdir(exist_ok=True)
    trials = pd.DataFrame(history).sort_values("cv_ap", ascending=False)
    trials.to_csv("experiments/trials.csv", index=False)
    pd.DataFrame(dict(actual=test_y, probability=probability, prediction=prediction)).to_csv(
        "experiments/holdout.csv", index=False)
    Path("deployment").mkdir(exist_ok=True)
    joblib.dump(champion, "deployment/model.joblib", compress=3)
    info = dict(model="Bagged decision trees", features=INPUTS, parameters=settings,
                metrics=scores, threshold=.5)
    Path("deployment/model_metadata.json").write_text(json.dumps(info, indent=2))
    if os.getenv("ENABLE_MLFLOW") == "1":
        import mlflow
        mlflow.set_tracking_uri("sqlite:///experiments/tracking.db")
        mlflow.set_experiment("bagging-wellness")
        with mlflow.start_run(run_name="bagging-champion"):
            mlflow.log_params(settings)
            mlflow.log_metrics(scores)
            for index, record in enumerate(history):
                with mlflow.start_run(run_name=f"bag-{index+1}", nested=True):
                    mlflow.log_params({k: record[k] for k in settings})
                    mlflow.log_metrics({k: v for k, v in record.items() if k.startswith("cv_") or k.startswith("fold_")})
            mlflow.log_artifact("experiments/trials.csv")
    print(trials.round(4).to_string(index=False))
    print("Best configuration:", settings)
    print(classification_report(test_y, prediction, digits=3, zero_division=0))
    print(pd.Series(scores).round(4).to_string())

if __name__ == "__main__":
    run_experiments()
