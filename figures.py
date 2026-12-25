"""Plots for the two calorie scales and the survey classification experiment."""
import matplotlib.pyplot as plt
import numpy as np

SOURCES = {"gym_members": "Gym sessions", "health_fitness": "Fitness sample"}
NAVY, TEAL, BLUE, GRAY = "#142d42", "#03756d", "#3363a4", "#506579"


def finish(fig, path, title, note):
    fig.suptitle(title, x=.04, y=.96, ha="left", fontsize=17, weight="bold", color=NAVY)
    fig.text(.04, .045, note, fontsize=9.5, color=GRAY)
    fig.tight_layout(rect=(.023, .09, .985, .915), w_pad=3)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def render(master, tables, predictions, folder):
    folder.mkdir(exist_ok=True, parents=True)
    sources = {k: v for k, v in SOURCES.items() if k in set(predictions.source)}
    n = len(sources)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a9becc", "text.color": NAVY,
                         "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                         "font.size": 10, "axes.titleweight": "bold", "axes.titlepad": 12}):
        fig, panels = plt.subplots(n, 3, squeeze=False, figsize=(12, 4.6 if n == 1 else 7.8))
        scores = tables["regression"]
        for row, (source, name) in enumerate(sources.items()):
            for ax, model in zip(panels[row], ["Linear regression", "Random forest", "Gradient boosting"]):
                d = predictions[(predictions.source == source) & (predictions.model == model)]
                metric = scores[(scores.source == source) & (scores.model == model)].iloc[0]
                lo, hi = (-100, 1900) if row == 0 else (-10, 85)
                # Only show aggregates, with approximately 10% of each sample per point.
                ordered = d.sort_values("observed", kind="stable")
                bins = np.array_split(np.arange(len(ordered)), 10)
                x = [ordered.observed.iloc[ix].mean() for ix in bins]
                y = [ordered.predicted.iloc[ix].mean() for ix in bins]
                ax.plot(x, y, "o-", ms=5, color=[TEAL, BLUE][row], lw=2)
                ax.plot([lo, hi], [lo, hi], lw=1, color=NAVY, linestyle="--")
                ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Recorded value", ylabel="Prediction")
                ax.set_title(f"{model}   /   MAE {metric.mae:.2f}", fontsize=10.4)
                if ax is panels[row, 0]:
                    ax.set_ylabel(name + "\nPrediction", weight="bold")
        finish(fig, folder / "model_comparison.png", "Calorie estimates on held-out rows",
               "Dots show average held-out predictions by decile of recorded values. Dashes show perfect agreement.")

        fig, panels = plt.subplots(1, n, figsize=(12 if n == 2 else 10.5, 5.3))
        imp = tables["permutation"]
        for ax, (source, name) in zip(np.atleast_1d(panels), sources.items()):
            values = imp[imp.source == source].groupby("feature").increase_mae.mean().nlargest(6).sort_values()
            ax.barh(values.index.str.replace("_", " "), values, color=TEAL, height=.54)
            ax.set_title(name, loc="left")
            ax.set_xlabel("Increase in MAE when shuffled")
            ax.axvline(0, color=GRAY, lw=.8)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.2)
        finish(fig, folder / "feature_importance.png", "Which inputs did the random forest use?",
               "Six highest mean changes in held-out error per source, averaged across five folds and three shuffles. Associations can overlap.")

        fig, panels = plt.subplots(1, n, figsize=(12 if n == 2 else 10.5, 5.2))
        for ax, (source, name) in zip(np.atleast_1d(panels), sources.items()):
            subset = master[master.source == source]
            values = subset.select_dtypes("number").drop(
                columns=["participant_fold", "calories_burned"], errors="ignore").corrwith(
                subset.calories_burned).dropna().sort_values(key=abs).tail(7)
            ax.barh(values.index.str.replace("_", " "), values, color=[BLUE if v < 0 else TEAL for v in values], height=.55)
            ax.set_title(name, loc="left")
            ax.set(xlim=(-1, 1), xlabel="Pearson correlation")
            ax.axvline(0, color=GRAY, lw=.8)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.2)
        finish(fig, folder / "master_correlation.png", "Correlation with recorded calorie values",
               "Seven strongest absolute correlations among numeric fields in each source. These are descriptive associations.")

        fig, panels = plt.subplots(1, 2, figsize=(10.8, 5.6))
        for ax, r in zip(panels, tables["classification"].itertuples()):
            cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for (i, j), count in np.ndenumerate(cm):
                ax.text(j, i, f"{count:,}\n{count / cm[i].sum():.1%}", va="center", ha="center",
                        fontsize=12, weight="bold", color="white" if count > .55 * cm[i].sum() else NAVY)
            ax.set_title(f"{r.model}  /  Balanced accuracy {r.balanced_accuracy:.1%}", fontsize=10)
            ax.set(xlabel="Predicted category", ylabel="Recorded category")
            ax.set_xticks([0, 1], ["Other", "OW / OB"])
            ax.set_yticks([0, 1], ["Other", "OW / OB"])
        finish(fig, folder / "disease_risk_analysis.png", "Classification of recorded survey categories",
               "OW / OB = overweight or obesity label. Percentages use row totals. This comparison does not forecast disease.")
