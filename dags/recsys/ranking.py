"""Применение обученной модели ранжирования к пулу кандидатов"""

import pandas as pd
from catboost import Pool


def rerank(
    model,
    candidates: pd.DataFrame,
    feature_columns: list[str],
    k: int = 20,
    model_type: str = "classifier",
    embedding_col: str | None = None,
) -> pd.DataFrame:
    """Считает score модели и возвращает топ-K объектов каждого пользователя"""
    if k <= 0:
        raise ValueError("K должен быть положительным")

    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or not all(isinstance(name, str) and name for name in feature_columns)
        or len(set(feature_columns)) != len(feature_columns)
    ):
        raise ValueError("JSON признаков должен содержать непустой список уникальных имён.")

    missing = [name for name in feature_columns if name not in candidates.columns]
    if missing:
        raise ValueError(f"Не найдены признаки модели: {missing}")

    model_features = getattr(model, "feature_names_", None)
    if model_features is not None and list(model_features) != feature_columns:
        raise ValueError("Имена или порядок признаков в JSON не совпадают с моделью CatBoost.")
    if candidates.empty:
        raise ValueError("Таблица признаков пуста, публиковать рекомендации не из чего.")

    pool_args = {"data": candidates[feature_columns]}
    if embedding_col:
        pool_args["embedding_features"] = [embedding_col]

    pool = Pool(**pool_args)
    result = candidates[["uid", "item_id"]].copy()
    if model_type == "ranker":
        result["ranker_score"] = model.predict(pool)
    elif model_type == "classifier":
        result["ranker_score"] = model.predict_proba(pool)[:, 1]
    else:
        raise ValueError(f"Неизвестный model_type: {model_type}")

    result = result.sort_values(
        ["uid", "ranker_score", "item_id"], ascending=[True, False, True]
    )
    result["rank"] = result.groupby("uid").cumcount() + 1
    return result.loc[
        result["rank"] <= k,
        ["uid", "item_id", "rank", "ranker_score"],
    ]
