"""Run the source-specific benchmarks and regenerate their tables and figures."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, root_mean_squared_error,
)
from sklearn.model_selection import KFold, PredefinedSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from sources import LIFESTYLE, N_FOLDS, ROOT, SEED, load_regression_rows

COMMON = ["age", "gender", "height_m", "weight_kg", "bmi", "avg_heart_rate",
          "resting_heart_rate", "workout_type", "session_duration_hours"]
FEATURES = {
    "gym_members": COMMON + ["water_intake_liters", "fat_percentage", "workout_frequency"],
    "health_fitness": COMMON + ["blood_pressure_systolic", "stress_level"],
}
# No weight, height, BMI or columns derived from the definition of the target.
SURVEY = ["Age", "Gender", "family_history_with_overweight", "FAVC", "FCVC", "NCP",
          "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "TUE", "CALC", "MTRANS"]
POSITIVE = {"Overweight_Level_I", "Overweight_Level_II", "Obesity_Type_I",
            "Obesity_Type_II", "Obesity_Type_III"}
NEGATIVE = {"Insufficient_Weight", "Normal_Weight"}


def preprocess(X, *, linear=False):
    """Select columns by schema. Each estimator learns all statistics inside its fold."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X if c not in num]
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                            drop="first" if linear else None)), cat),
    ])


def checked_splits(splitter, X, y=None, groups=None):
    """Require out-of-fold coverage and reject any overlap in validation."""
    splits = list(splitter.split(X, y, groups)) if groups is not None else list(splitter.split(X))
    visits = np.zeros(len(X), dtype=int)
    for train, valid in splits:
        if np.intersect1d(train, valid).size:
            raise ValueError("Validation rows found in the training fold")
        if groups is not None and set(groups.iloc[train]).intersection(groups.iloc[valid]):
            raise ValueError("A group appears in both training and validation")
        visits[valid] += 1
    if len(splits) != N_FOLDS or (visits != 1).any():
        raise ValueError("Each row needs exactly one held-out prediction")
    return splits


def regression_data(frame, source):
    data = frame.loc[(frame.source == source) & frame.calories_burned.notna()].reset_index(drop=True)
    if source == "health_fitness":
        if "participant_fold" not in data:
            raise ValueError("Use the original local fitness file with participant IDs")
        folds = data.participant_fold
        if folds.isna().any() or set(folds) != set(range(N_FOLDS)):
            raise ValueError("Missing or invalid participant folds")
        splitter = PredefinedSplit(folds.astype(int))
    elif source == "gym_members":
        splitter = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    else:
        raise ValueError("No regression task for this source")
    return data, checked_splits(splitter, data)


def classification_data(frame):
    # Restrict to explicit labels in this source, never treating 'unknown' as a negative.
    data = frame.dropna(subset=["NObeyesdad"]).drop_duplicates().reset_index(drop=True)
    if not set(data.NObeyesdad).issubset(POSITIVE | NEGATIVE):
        raise ValueError("Unexpected weight category")
    X = data[SURVEY]
    y = data.NObeyesdad.isin(POSITIVE).astype(int)
    groups = pd.util.hash_pandas_object(X, index=False)
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    splits = checked_splits(cv, X, y, groups)
    return X, y, splits


def regression_scores(y, pred):
    return dict(mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred),
                r2=r2_score(y, pred))


def classification_scores(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), tn=tn, fp=fp, fn=fn, tp=tp)


def benchmark(master, survey):
    """Predict every eligible row once. No pooled cross-source score is computed."""
    totals, by_fold, subgroups, importance, predictions = [], [], [], [], []
    for src, columns in FEATURES.items():
        if src not in set(master.source):
            continue
        data, splits = regression_data(master, src)
        X, y = data[columns], data.calories_burned
        estimators = {
            "Median baseline": DummyRegressor(strategy="median"),
            "Linear regression": LinearRegression(),
            "Random forest": RandomForestRegressor(n_estimators=100, random_state=SEED),
            "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
        }
        for name, estimator in estimators.items():
            out = np.full(len(y), np.nan)
            for k, (tr, va) in enumerate(splits):
                model = make_pipeline(preprocess(X, linear=name == "Linear regression"), clone(estimator))
                model.fit(X.iloc[tr], y.iloc[tr])
                out[va] = model.predict(X.iloc[va])
                by_fold.append(dict(source=src, model=name, fold=k, n=len(va),
                                    **regression_scores(y.iloc[va], out[va])))
                if name == "Random forest":
                    result = permutation_importance(model, X.iloc[va], y.iloc[va],
                                                    scoring="neg_mean_absolute_error",
                                                    random_state=SEED + k, n_repeats=3)
                    for col, delta in zip(columns, result.importances_mean):
                        importance.append(dict(source=src, fold=k, feature=col, increase_mae=delta))
            totals.append(dict(source=src, model=name, n=len(y), **regression_scores(y, out)))
            predictions.append(pd.DataFrame(dict(source=src, model=name, observed=y, predicted=out)))
            if src == "gym_members":
                for level, group in data.groupby("experience_level"):
                    ix = group.index
                    subgroups.append(dict(model=name, experience=int(level), n=len(ix),
                                          mae=mean_absolute_error(y.iloc[ix], out[ix])))
    X, y, splits = classification_data(survey)
    classes, class_folds = [], []
    for name, estimator in [
        ("Majority baseline", DummyClassifier(strategy="most_frequent")),
        ("Random forest", RandomForestClassifier(n_estimators=100, random_state=SEED)),
    ]:
        out = np.full(len(y), -1)
        for k, (tr, va) in enumerate(splits):
            model = make_pipeline(preprocess(X), clone(estimator))
            model.fit(X.iloc[tr], y.iloc[tr])
            out[va] = model.predict(X.iloc[va])
            class_folds.append(dict(model=name, fold=k, n=len(va),
                                    **classification_scores(y.iloc[va], out[va])))
        classes.append(dict(model=name, n=len(y), **classification_scores(y, out)))
    tables = {"regression": totals, "regression_folds": by_fold, "gym_experience": subgroups,
              "permutation": importance, "classification": classes, "classification_folds": class_folds}
    return {key: pd.DataFrame(rows) for key, rows in tables.items()}, pd.concat(predictions, ignore_index=True)


def run(output=ROOT / "runs", fitness_csv=None):
    """Write aggregate results only. Retain the separate reference tables in results/."""
    master = load_regression_rows(fitness_csv)
    if "health_fitness" not in set(master.source):
        print("Running gym and survey benchmarks. Set FITNESS_CSV to include grouped fitness data.")
    survey = pd.read_csv(ROOT / LIFESTYLE)
    tables, predictions = benchmark(master, survey)
    folder = Path(output) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        table.to_csv(folder / (key + ".csv"), index=False, float_format="%.8f", lineterminator="\n")
    from figures import render
    render(master, tables, predictions, Path(output) / "visuals")
    return tables


if __name__ == "__main__":
    results = run()
    for key in ("regression", "classification", "gym_experience"):
        print(results[key].round(4).to_string(index=False))
