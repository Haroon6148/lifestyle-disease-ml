"""Prepare the regression inputs in memory. Do not serialize participant data."""
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
GYM = "gym_members_exercise_tracking.csv"
LIFESTYLE = "ObesityDataSet_raw_and_data_sinthetic.csv"
SEED = 42
N_FOLDS = 5


def participant_folds(ids):
    """Return only fold numbers. Participant IDs and dates stay in the raw file."""
    if ids.isna().any():
        raise ValueError("Missing participant ID in the fitness sample")
    folds = np.full(len(ids), -1, dtype=int)
    splitter = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(splitter.split(ids, groups=ids)):
        if set(ids.iloc[train]).intersection(ids.iloc[test]):
            raise ValueError("Participant overlap between training and validation")
        folds[test] = fold
    if (folds < 0).any():
        raise ValueError("Incomplete fold assignment")
    return folds


def load_regression_rows(fitness_csv=None):
    """Use the gym file and optionally a local CSV with participant identifiers."""
    raw_path = fitness_csv or os.getenv("FITNESS_CSV")
    gym = pd.read_csv(ROOT / GYM).rename(columns={
        "Age": "age", "Gender": "gender", "Weight (kg)": "weight_kg",
        "Height (m)": "height_m", "Avg_BPM": "avg_heart_rate",
        "Resting_BPM": "resting_heart_rate", "Calories_Burned": "calories_burned",
        "Workout_Frequency (days/week)": "workout_frequency", "BMI": "bmi",
        "Water_Intake (liters)": "water_intake_liters", "Fat_Percentage": "fat_percentage",
        "Workout_Type": "workout_type", "Experience_Level": "experience_level",
        "Session_Duration (hours)": "session_duration_hours",
    }).drop(columns="Max_BPM")
    gym["source"] = "gym_members"
    if not raw_path:
        return gym

    required = [
        "participant_id", "age", "gender", "weight_kg", "height_cm", "bmi", "avg_heart_rate",
        "resting_heart_rate", "calories_burned", "blood_pressure_systolic", "stress_level",
        "duration_minutes", "activity_type",
    ]
    sample = pd.read_csv(raw_path, usecols=required).sample(n=5000, random_state=SEED)
    fit = sample.reset_index(drop=True).copy()
    fit["participant_fold"] = participant_folds(fit.pop("participant_id"))
    fit["height_m"] = fit.pop("height_cm") / 100
    fit["session_duration_hours"] = fit.pop("duration_minutes") / 60
    fit["workout_type"] = fit.pop("activity_type")
    fit["source"] = "health_fitness"
    return pd.concat([gym, fit], ignore_index=True)
