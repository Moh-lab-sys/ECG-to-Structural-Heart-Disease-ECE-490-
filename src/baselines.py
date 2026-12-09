"""Measurement baselines on the official EchoNext split.

These are the comparison points for the waveform model. They see only the
tabular inputs (no waveform), with the same split, labels and evaluation as
the waveform model, so the comparison is fair:

- age_sex_lr:       logistic regression on age and sex only;
- measurements_lr:  logistic regression on age, sex, the 5 ECG measurements
                    and the "was missing" flags;
- measurements_xgb: XGBoost on the same inputs (same settings as the team
                    notebook: 500 trees, learning rate 0.05, depth 5).

Fixes compared with the notebook version: the official patient-level split
instead of a random split by ECG; missing values filled with the training
median (not the mean of all data) plus a missing flag; care setting and
race/ethnicity left out of the inputs.

One model is fitted per label, on the training ECGs where that label is known.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

BASELINES = {
    # name: (tabular kind, model type)
    "age_sex_lr": ("age_sex", "lr"),
    "measurements_lr": ("all", "lr"),
    "measurements_xgb": ("all", "xgb"),
}


def _new_model(kind, seed):
    if kind == "lr":
        return LogisticRegression(max_iter=2000)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", random_state=seed,
                         n_jobs=-1, eval_metric="logloss")


def fit_predict(kind, x_train, y_train, x_eval_list, seed=0):
    """One model per label; returns predicted probabilities for each array in x_eval_list."""
    outs = [np.zeros((len(x), y_train.shape[1]), dtype=np.float32) for x in x_eval_list]
    for j in range(y_train.shape[1]):
        keep = ~np.isnan(y_train[:, j])
        model = _new_model(kind, seed)
        model.fit(x_train[keep], y_train[keep, j].astype(int))
        for out, x in zip(outs, x_eval_list):
            out[:, j] = model.predict_proba(x)[:, 1]
    return outs


def run_baseline(data, name, seed=0):
    """Validation and test probabilities of one baseline, from echonext.load_data() output."""
    tab_kind, model_kind = BASELINES[name]
    prep = data["prep"]
    x = {s: prep.transform(data["rows"][s], tab_kind) for s in ("train", "val", "test")}
    val_probs, test_probs = fit_predict(model_kind, x["train"], data["labels"]["train"],
                                        [x["val"], x["test"]], seed=seed)
    return val_probs, test_probs


if __name__ == "__main__":
    # Smoke test on synthetic tabular data: the measurement models should beat
    # the age/sex model, because the planted signal is in the QRS column.
    import pandas as pd
    from echonext import MEASUREMENTS, TabularPrep

    rng = np.random.default_rng(0)

    def fake_rows(n):
        rows = pd.DataFrame({"age_at_ecg": rng.normal(60, 15, n), "sex": rng.choice(["male", "female"], n)})
        for c in MEASUREMENTS:
            rows[c] = rng.normal(100, 20, n)
        rows.loc[rng.random(n) < 0.1, "pr_interval"] = np.nan
        y = (rng.random((n, 4)) < 1 / (1 + np.exp(-(rows["qrs_duration"].to_numpy()[:, None] - 110) / 10))).astype(float)
        y[rng.random(y.shape) < 0.03] = np.nan
        return rows, y

    data = {"rows": {}, "labels": {}}
    for split, n in (("train", 3000), ("val", 800), ("test", 800)):
        data["rows"][split], data["labels"][split] = fake_rows(n)
    data["prep"] = TabularPrep(data["rows"]["train"])

    from metrics import auroc_ci_table
    for name in BASELINES:
        _, test_probs = run_baseline(data, name)
        table = auroc_ci_table(test_probs, data["labels"]["test"], ["A", "B", "C", "D"], n_boot=100)
        print(f"{name}: mean test AUROC {table['auroc'].mean():.3f}")
