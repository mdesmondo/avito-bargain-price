#feature_importance.py

"""Важность признаков CatBoost на обучающей выборке"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from price import clean_train, extract, make_catboost, read_data, training_data

def run(data, out):
    train = clean_train(read_data(data / "train.csv"))
    x, y = training_data(train, extract(train))
    model = make_catboost()
    model.fit(x, y)
    weights = model.get_feature_importance(type="PredictionValuesChange", thread_count=4)
    report = pd.Series(weights, index=x.columns, name="importance").sort_values(ascending=False)
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "feature_importance.csv", index_label="feature")

    top = report.head(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top, color="#02066e")
    ax.set_title("15 самых важных признаков CatBoost", loc="left", pad=15)
    ax.set_xlabel("Важность по PredictionValuesChange, %")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)
    print(report.head(15).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.out)

