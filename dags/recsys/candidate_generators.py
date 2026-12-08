"""Утилиты объединения кандидатов из нескольких рекомендателей"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"uid", "item_id", "score", "rank", "source"}


def merge_candidates(candidate_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Объединяет выдачи моделей и создаёт признаки источников кандидата

    Один объект может прийти из нескольких моделей. В результате остаётся одна
    строка на пару ``uid — item_id`` с лучшим скором/рангом и отдельными признаками
    каждого источника
    """
    if not candidate_tables:
        raise ValueError("Список таблиц кандидатов пуст")

    combined = pd.concat(candidate_tables, ignore_index=True)
    missing = REQUIRED_COLUMNS - set(combined.columns)
    if missing:
        raise ValueError(f"В кандидатах отсутствуют колонки: {sorted(missing)}")

    base = combined.groupby(["uid", "item_id"], as_index=False).agg(
        best_candidate_score=("score", "max"),
        best_source_rank=("rank", "min"),
        n_sources=("source", "nunique"),
    )

    source_names = sorted(combined["source"].dropna().unique())
    for source in source_names:
        part = combined.loc[
            combined["source"] == source,
            ["uid", "item_id", "score", "rank"],
        ].drop_duplicates(["uid", "item_id"])
        part = part.rename(
            columns={"score": f"score_{source}", "rank": f"rank_{source}"}
        )
        part[f"is_from_{source}"] = 1
        base = base.merge(part, on=["uid", "item_id"], how="left")
        base[f"is_from_{source}"] = (
            base[f"is_from_{source}"].fillna(0).astype("int8")
        )

    if base.empty:
        base.insert(2, "sources", pd.Series(dtype="object"))
        return base

    flags = base[[f"is_from_{source}" for source in source_names]].to_numpy()
    codes, inverse = np.unique(np.packbits(flags, axis=1), axis=0, return_inverse=True)
    combinations = np.unpackbits(codes, axis=1, count=len(source_names))
    labels = np.array([
        ",".join(name for name, present in zip(source_names, row) if present)
        for row in combinations
    ], dtype=object)
    base.insert(2, "sources", labels[inverse])
    return base
