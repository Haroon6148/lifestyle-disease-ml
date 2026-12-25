# Exercise calorie estimation and lifestyle survey classification

How well does a model estimate the calorie value recorded for an exercise session? The answer depends on the dataset. Gradient boosting had the smallest error on the gym records. On the fitness sample, where all sessions from each participant stayed together, linear regression had the smallest error.

The second experiment uses lifestyle survey responses to classify **recorded weight categories**. The data cannot establish who will develop a disease.

[Gym exploration](01_EDA_gym_members.ipynb) · [Model evaluation](02_ML_pipeline.ipynb) · [Results by fold](results/) · [Reproduce the analysis](#reproduce-the-analysis)

## What changed

An earlier version filled missing calorie targets with the median, allowed the same fitness participant to appear in training and validation, and counted missing health histories as negative labels. I withdrew those scores. This version preserves missing outcomes, fits preprocessing on each training fold and compares every model with a simple baseline.

## Calorie estimation

The three sources in the full experiment contain **8,084 rows**. Only **5,973** have recorded calorie values. The two sources with recorded values have disjoint ranges. Pooling them would reward a model for distinguishing the sources, even if it predicted poorly within each source.

| Source | Rows | Recorded calorie range | Validation |
| --- | ---: | ---: | --- |
| Gym members | 973 | 303–1,783 | Five shuffled folds by row. No participant IDs available. |
| Health and fitness | 5,000 | 1.1–79.8 | Five folds grouped by 2,430 participants. |
| Lifestyle survey | 2,111 | Missing throughout | Excluded from calorie estimation. |

Inputs include session duration, activity type and average heart rate. These are estimates for completed sessions. Each model predicts every eligible row once while that row is held out. The metrics below use all of those predictions within one source. MAE and RMSE use the original recorded scale of each file. Their units and measurement methods have not been independently verified.

| Source | Model | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | --- | ---: | ---: | ---: |
| Gym | Training median | 215.76 | 272.93 | −0.0031 |
| Gym | Linear regression | 30.42 | 40.02 | 0.9784 |
| Gym | Random forest | 32.13 | 41.70 | 0.9766 |
| Gym | **Gradient boosting** | **15.07** | **19.77** | **0.9947** |
| Fitness | Training median | 7.59 | 10.26 | −0.0563 |
| Fitness | **Linear regression** | **6.03** | **7.76** | **0.3958** |
| Fitness | Random forest | 6.20 | 8.02 | 0.3547 |
| Fitness | Gradient boosting | 6.07 | 7.87 | 0.3795 |

![Out-of-fold calorie estimates against recorded values, with separate scales for gym and fitness data](visuals/model_comparison.png)

**Where do the models struggle?** In the fitness sample, the models underestimate many of the largest recorded values. In the gym sample, gradient boosting had an MAE of 13.29 for beginners, 13.36 for intermediate members and 22.20 for advanced members. The advanced group also had longer sessions on average. These comparisons are descriptive and use absolute error on the original scale.

[Errors by experience](results/gym_experience.csv) · [Regression folds](results/regression_folds.csv) · [Correlations by source](visuals/master_correlation.png) · [Held-out feature importance](visuals/feature_importance.png)

## Lifestyle survey

The original survey file contains 2,111 rows. Removing 24 exact duplicates leaves **2,087**. The positive group contains 1,538 records labeled overweight or obese. The other 549 are labeled normal or insufficient weight. Height, weight, BMI and the target label are excluded from the predictors. The five stratified folds keep identical predictor profiles together.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority class | 73.69% | 50.00% | 73.69% | 100.00% | 84.86% |
| Random forest | 92.53% | 90.42% | 94.99% | 94.86% | 94.93% |

**Interpretation matters.** [UCI](https://doi.org/10.24432/C5H31Z) reports that 77% of the original dataset was generated synthetically using SMOTE. Related synthetic examples may span folds. These results describe this dataset only. They cannot establish clinical accuracy, future disease risk or performance on a new population.

![Confusion matrices for the majority baseline and random forest](visuals/disease_risk_analysis.png)

[Classification folds](results/classification_folds.csv) · [Confusion counts and metrics](results/classification.csv)

## Reproduce the analysis

Run the following from the project root in a fresh Python 3.12 environment. The gym and lifestyle survey benchmarks run from the two source CSV files in the repository. The fitness benchmark requires a separate local file with participant IDs.

**Data note.** The legacy `master_health_fitness.csv` contains imputed outcomes and lacks participant identifiers. The revised notebooks and Python scripts ignore it. Use the source files below for all new analyses.

```bash
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
```

- [evaluate.py](evaluate.py) trains the models, writes six aggregate CSVs under `runs/results/` and calls [figures.py](figures.py) for four plots under `runs/visuals/`. The checked-in [reference results](results/) and plots cover the full experiment and remain unchanged when you rerun the models. The split and model seed is 42. Forests use 100 trees. Permutation importance measures the increase in validation MAE over three shuffles per feature in each fold.
- Numeric medians, categorical modes and one-hot encodings are fit on the training rows. The explicit predictor lists omit source and fold number. Experience level is reserved for subgroup reporting. The cross-validation comparisons have no independent external test set.
- To explore interactively, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab`. The [first notebook](01_EDA_gym_members.ipynb) regenerates the four gym exploration plots. The [second notebook](02_ML_pipeline.ipynb) calls the same evaluation code as the command line. Either can run first.

### Data sources and optional fitness benchmark

The gym input is [Gym Members Exercise Tracking](gym_members_exercise_tracking.csv). The [lifestyle input](ObesityDataSet_raw_and_data_sinthetic.csv) comes from the UCI Machine Learning Repository, [Estimation of Obesity Levels Based on Eating Habits and Physical Condition](https://doi.org/10.24432/C5H31Z) (2019), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis groups the seven labels into two categories, removes duplicate rows for classification.

[sources.py](sources.py) reads a local fitness CSV only when `FITNESS_CSV` is set. It samples 5,000 rows without replacement using seed 42, converts minutes to hours and centimeters to meters, and uses participant IDs to assign folds in memory. The original file order matters. The model never receives IDs or fold numbers as inputs. Only aggregate scores and plots are saved.

If you have the original fitness file, keep it outside the repository. In a POSIX shell, run

```bash
export FITNESS_CSV=/path/to/health_fitness_dataset.csv
python evaluate.py
python -m unittest -v
```

In PowerShell, set `$env:FITNESS_CSV` to the local file path before running the two Python commands. The optional test verifies that no participant appears on both sides of a split. Without the original file, this check is skipped and the other tests run using repository files alone.

## Author

**Haroon Shoaib** · BS Computer Science, COMSATS University Islamabad (2026)
[GitHub](https://github.com/Haroon6148) · [LinkedIn](https://linkedin.com/in/haroon-shoaib-84a8783b9)
