"""Fast integrity checks for the data, splits and committed evaluation results."""
import os
import unittest

import numpy as np
import pandas as pd

from sources import GYM, LIFESTYLE, N_FOLDS, ROOT, SEED, load_regression_rows, participant_folds
from evaluate import FEATURES, SURVEY, classification_data, preprocess, regression_data


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = load_regression_rows()
        cls.survey = pd.read_csv(ROOT / LIFESTYLE)

    def assert_coverage(self, folds, n):
        self.assertEqual(len(folds), N_FOLDS)
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(n))
        for train, val in folds:
            self.assertFalse(set(train) & set(val))
            self.assertEqual(len(train) + len(val), n)

    def test_only_recorded_calorie_targets(self):
        m = self.master
        expected = {"gym_members": 973}
        if os.getenv("FITNESS_CSV"):
            expected["health_fitness"] = 5000
        self.assertEqual(m.groupby("source").calories_burned.count().to_dict(), expected)
        self.assertEqual(len(m), sum(expected.values()))
        self.assertEqual(len(self.survey), 2111)
        self.assertNotIn("calories_burned", self.survey.columns)
        np.testing.assert_allclose(m.loc[m.source == "gym_members", "calories_burned"],
                                   pd.read_csv(ROOT / GYM).Calories_Burned)
        self.assertFalse({"participant_id", "date", "health_condition"} & set(m.columns))

    def test_regression_eligibility_and_features(self):
        for source in self.master.source.unique():
            features = FEATURES[source]
            data, folds = regression_data(self.master, source)
            self.assert_coverage(folds, len(data))
            self.assertFalse({"calories_burned", "participant_fold", "source",
                              "participant_id", "experience_level"} & set(features))
            self.assertFalse(data[features].isna().all().any())
            missing = self.master.copy()
            missing.loc[missing.index[missing.source == source][0], "calories_burned"] = np.nan
            filtered, _ = regression_data(missing, source)
            self.assertEqual(len(filtered), len(data) - 1)
            self.assertTrue(filtered.calories_burned.notna().all())
        with self.assertRaises(ValueError):
            regression_data(self.master, "obesity_lifestyle")

    def test_fitness_folds_are_used_and_required(self):
        frame = pd.DataFrame({"source": "health_fitness", "calories_burned": range(50),
                              "participant_fold": np.arange(50) % N_FOLDS})
        data, folds = regression_data(frame, "health_fitness")
        for k, (train, val) in enumerate(folds):
            self.assertEqual(set(data.participant_fold.iloc[val]), {k})
            self.assertNotIn(k, set(data.participant_fold.iloc[train]))
        corrupt = frame.copy()
        corrupt.loc[corrupt.index[-1], "participant_fold"] = np.nan
        with self.assertRaises(ValueError):
            regression_data(corrupt, "health_fitness")

    def test_group_assignment_preserves_repeated_people(self):
        ids = pd.Series([f"person-{x}" for x in range(30)] * 3)
        assigned = participant_folds(ids)
        self.assertEqual(set(assigned), set(range(N_FOLDS)))
        self.assertTrue(pd.Series(assigned).groupby(ids).nunique().eq(1).all())
        np.testing.assert_array_equal(assigned, participant_folds(ids))
        ids.iloc[0] = None
        with self.assertRaises(ValueError):
            participant_folds(ids)

    @unittest.skipUnless(os.getenv("FITNESS_CSV"), "Optional check against the original local CSV")
    def test_real_participant_separation_and_values(self):
        sample = pd.read_csv(os.environ["FITNESS_CSV"]).sample(n=5000, random_state=SEED)
        ids = sample.participant_id.reset_index(drop=True)
        data, folds = regression_data(self.master, "health_fitness")
        np.testing.assert_allclose(sample.calories_burned, data.calories_burned)
        self.assertEqual(ids.nunique(), 2430)
        np.testing.assert_array_equal(participant_folds(ids), data.participant_fold)
        for train, val in folds:
            self.assertFalse(set(ids.iloc[train]) & set(ids.iloc[val]))

    def test_survey_groups_and_labels(self):
        X, y, folds = classification_data(self.survey)
        self.assert_coverage(folds, len(y))
        self.assertEqual((len(y), int(y.sum())), (2087, 1538))
        self.assertFalse({"height", "weight", "bmi", "nobeyesdad"} & {c.lower() for c in SURVEY})
        keys = pd.util.hash_pandas_object(X, index=False)
        for train, val in folds:
            self.assertFalse(set(keys.iloc[train]) & set(keys.iloc[val]))
        extra = self.survey.iloc[[0]].assign(NObeyesdad=None)
        _, with_missing, _ = classification_data(pd.concat([self.survey, extra]))
        pd.testing.assert_series_equal(y, with_missing)
        with self.assertRaises(ValueError):
            classification_data(self.survey.assign(NObeyesdad="Unknown"))

    def test_preprocessing_learns_from_training_data_only(self):
        train = pd.DataFrame({"value": [1., 3., np.nan], "kind": ["A", "B", "A"]})
        holdout = pd.DataFrame({"value": [np.nan, 1000.], "kind": ["C", "A"]})
        pipeline = preprocess(train).fit(train)
        transformed = pipeline.transform(holdout)
        np.testing.assert_allclose(transformed[0], [2., 0., 0.])
        self.assertEqual(transformed[1, 0], 1000.)

    def test_summary_matches_held_out_folds(self):
        def load(name):
            return pd.read_csv(ROOT / "results" / (name + ".csv"))

        by_fold = load("regression_folds")
        by_level = load("gym_experience")
        for row in load("regression").itertuples():
            sub = by_fold[(by_fold.source == row.source) & (by_fold.model == row.model)]
            self.assertEqual(len(sub), N_FOLDS)
            self.assertEqual(sub.n.sum(), row.n)
            self.assertAlmostEqual(np.average(sub.mae, weights=sub.n), row.mae)
            self.assertAlmostEqual(np.sqrt(np.average(sub.rmse ** 2, weights=sub.n)), row.rmse)
            if row.source == "gym_members":
                levels = by_level[by_level.model == row.model]
                self.assertEqual(levels.n.sum(), row.n)
                self.assertAlmostEqual(np.average(levels.mae, weights=levels.n), row.mae)
        cm = ["tn", "fp", "fn", "tp"]
        counts = load("classification_folds").groupby("model")[cm].sum()
        scores = load("classification").set_index("model")
        pd.testing.assert_frame_equal(counts, scores[cm])
        self.assertTrue((counts.sum(axis=1) == scores.n).all())
        np.testing.assert_allclose((counts.tn + counts.tp) / scores.n, scores.accuracy)


if __name__ == "__main__":
    unittest.main()
