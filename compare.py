# compare.py
"""Сравнение моделей на одинаковых разбиениях train"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from price import (
    NONE, BASE_THRESHOLDS, add_combined_scores, text_matrix, text_predict, VERTICALS, add_scores, extract, load_data, make_catboost,
    extended_matrix, combine_catboost, matrix, measure, predict, rule, training_data,
)

SEED = 42
FIXED = dict.fromkeys(VERTICALS, 0.50)


def models():
    """Настройки моделей для сравнения"""
    from lightgbm import LGBMClassifier
    # для каждого фолда создаем модель заново
    return {
        "CatBoost": make_catboost,
        "LogisticRegression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, n_jobs=4, random_state=SEED),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=250, learning_rate=.07, num_leaves=31, n_jobs=4,
            deterministic=True, force_col_wise=True, verbosity=-1, random_state=SEED),
    }


def assign_folds(train):
    """Разбиение чатов на 5 фолдов с учетом категории и наличия цены"""
    # одинаковые переписки с разными id оставляем в одном фолде
    groups = pd.factorize(train.payload)[0]
    strata = train.vertical + "_" + train.target.ne(NONE).astype(str)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.zeros(len(train), dtype=int)
    for k, (learn, hold) in enumerate(cv.split(train, strata, groups), 1):
        assert not set(groups[learn]).intersection(groups[hold])
        assert not folds[hold].any()
        folds[hold] = k
    assert (folds > 0).all()
    return folds


def train_predict(make, x, y, z):
    """Обучение модели и получение вероятностей класса 1"""
    # для логистической регрессии скейлер обучается внутри пайплайна на обучающей части
    model = make()
    model.fit(x, y)
    return model.predict_proba(z)[:, 1]


def run(data, out):
    """Сравниваем модели при общем пороге, отдельно проверяем итоговые пороги"""
    train, val = load_data(data)
    keep = ~val.payload.isin(train.payload).to_numpy()
    print("Совпадений payload train/val:", sum(~keep))
    folds = assign_folds(train)
    train_groups, val_groups = extract(train), extract(val)
    x, y = training_data(train, train_groups)
    z = matrix(val_groups)
    # каждый кандидат остаётся в том же фолде, что и его чат
    rowfold = np.repeat(folds, [len(group) for group in train_groups])
    print("Размер обучающей таблицы", x.shape)
    summary, split_results = [], []

    def record(name, oof, pred):
        scores = []
        for k in range(1, 6):
            idx = folds == k
            result = measure(train[idx], oof[idx])
            split_results.append(dict(model=name, fold=k, chats=int(idx.sum()), **result))
            scores.append(result["macro"])
        val_scores = measure(val, pred)
        summary.append(dict(
            model=name, cv_mean=np.mean(scores), cv_std=np.std(scores, ddof=1),
            **val_scores, no_overlap=measure(val[keep], pred[keep])["macro"],
        ))
        print(name, "CV", round(np.mean(scores), 6), "val", round(val_scores["macro"], 6))

    record("Rules", np.array(list(map(rule, train_groups))), np.array(list(map(rule, val_groups))))
    for name, make in models().items():
        probs = np.full(len(x), np.nan)
        for k in range(1, 6):
            mask = rowfold == k
            probs[mask] = train_predict(make, x[~mask], y[~mask], x[mask])
        if not np.isfinite(probs).all():
            raise ValueError(f"Есть пропуски в прогнозах {name}")
        add_scores(train_groups, probs)
        val_probs = train_predict(make, x, y, z)
        add_scores(val_groups, val_probs)
        record(name, predict(train, train_groups, FIXED, new_services=False, refine=False), predict(val, val_groups, FIXED, new_services=False, refine=False))
        if name == "CatBoost":
            record("CatBoost_previous", predict(train, train_groups, BASE_THRESHOLDS, new_services=False, refine=False),
                   predict(val, val_groups, BASE_THRESHOLDS, new_services=False, refine=False))

            # для логистической регрессии берём те же фолды, что и для CatBoost
            tx = text_matrix(train, train_groups)
            text_oof = np.zeros(len(y))
            for k in range(1, 6):
                mask = rowfold == k
                text_oof[mask] = text_predict(tx[~mask], y[~mask], tx[mask])
            text_val = text_predict(tx, y, text_matrix(val, val_groups))
            add_combined_scores(train, train_groups, probs, text_oof)
            add_combined_scores(val, val_groups, val_probs, text_val)
            record("CatBoost_text", predict(train, train_groups, new_services=False, refine=False), predict(val, val_groups, new_services=False, refine=False))

            ex = extended_matrix(train_groups)
            extra_oof = np.zeros(len(y))
            for k in range(1, 6):
                mask = rowfold == k
                extra_oof[mask] = train_predict(make, ex[~mask], y[~mask], ex[mask])
            extra_val = train_predict(make, ex, y, extended_matrix(val_groups))
            mixed = combine_catboost(train, train_groups, probs, extra_oof)
            mixed_val = combine_catboost(val, val_groups, val_probs, extra_val)
            add_combined_scores(train, train_groups, mixed, text_oof)
            add_combined_scores(val, val_groups, mixed_val, text_val)
            record("CatBoost_84605", predict(train, train_groups, new_services=False, refine=False), predict(val, val_groups, new_services=False, refine=False))
            record("CatBoost_85646", predict(train, train_groups, refine=False),
                   predict(val, val_groups, refine=False))
            record("CatBoost_final", predict(train, train_groups), predict(val, val_groups))

    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, float_format="%.8f")
    pd.DataFrame(split_results).to_csv(out / "folds.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.data, args.out)
