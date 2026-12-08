"""Признаки двухуровневой модели рекомендаций для пакетного инференса."""

from dataclasses import dataclass

import pandas as pd

from .preprocessing import SECONDS_IN_DAY

ITEM_COLUMNS = ["item_id", "track_length_seconds", "album_id", "artist_id"]
CANDIDATE_SOURCES = ("album_artist", "als", "itemknn", "popular")
HISTORY_COLUMNS = [
    "item_unique_users_last_30d",
    "item_unique_users_all_time",
    "artist_unique_users_all_time",
    "liked_tracks_by_artist_before",
    "unique_listened_tracks_before",
]


@dataclass(frozen=True)
class RankerStatistics:
    items: pd.DataFrame
    recent_item_users: pd.Series
    item_users: pd.Series
    artist_users: pd.Series
    user_tracks: pd.Series
    liked_tracks: pd.Series


def prepare_ranker_statistics(
    train: pd.DataFrame,
    likes: pd.DataFrame,
    item_catalog: pd.DataFrame,
    popularity_window_days: int = 30,
) -> RankerStatistics:
    """Рассчитывает агрегаты для всех порций кандидатов за один проход."""
    if popularity_window_days < 1:
        raise ValueError("Окно популярности должно быть положительным.")
    window_columns = ["history_start_day", "history_end_day"]
    if not set(window_columns).issubset(train.columns):
        raise ValueError("В train нет границ истории. Повторите задачу preprocess_data.")

    windows = train[window_columns].drop_duplicates()
    if len(windows) != 1 or windows.isna().any().any():
        raise ValueError("В train должно быть одно историческое окно.")
    history_start_day, history_end_day = map(int, windows.iloc[0])
    if history_start_day >= history_end_day:
        raise ValueError("Некорректные границы исторического окна.")
    if not train["day"].between(history_start_day, history_end_day - 1).all():
        raise ValueError("В train есть события за пределами исторического окна.")

    items = train[ITEM_COLUMNS].drop_duplicates("item_id")
    artist_by_item = (
        item_catalog.loc[item_catalog["artist_id"].ne(-1), ["item_id", "artist_id"]]
        .dropna()
        .drop_duplicates("item_id")
        .set_index("item_id")["artist_id"]
    )

    recent_start_day = max(history_start_day, history_end_day - popularity_window_days)
    recent_item_users = (
        train.loc[train["day"].ge(recent_start_day), ["item_id", "uid"]]
        .groupby("item_id", sort=False)["uid"]
        .nunique()
    )
    pairs = train[["uid", "item_id"]].drop_duplicates()
    item_users = pairs.groupby("item_id", sort=False).size()
    user_tracks = pairs.groupby("uid", sort=False).size()
    artist_users = (
        pairs.assign(artist_id=pairs["item_id"].map(artist_by_item))
        .groupby("artist_id", sort=False)["uid"]
        .nunique()
    )
    # День n начинается с (n - 1) * 86400. Верхняя граница исключена.
    likes_start = (history_start_day - 1) * SECONDS_IN_DAY
    likes_end = (history_end_day - 1) * SECONDS_IN_DAY
    historical_likes = likes.loc[
        likes["timestamp"].ge(likes_start) & likes["timestamp"].lt(likes_end),
        ["uid", "item_id"],
    ]
    liked_tracks = (
        historical_likes.assign(artist_id=historical_likes["item_id"].map(artist_by_item))
        .groupby(["uid", "artist_id"], sort=False)["item_id"]
        .nunique()
    )
    return RankerStatistics(items, recent_item_users, item_users, artist_users, user_tracks, liked_tracks)


def apply_ranker_statistics(
    candidates: pd.DataFrame,
    statistics: RankerStatistics,
    n_candidates: int = 100,
) -> pd.DataFrame:
    """Добавляет признаки к одной порции кандидатов."""
    if n_candidates < 1:
        raise ValueError("Число кандидатов должно быть положительным.")
    if candidates.duplicated(["uid", "item_id"]).any():
        raise ValueError("В кандидатах есть повторяющиеся пары uid и item_id.")
    result = candidates.merge(statistics.items, on="item_id", how="left", validate="many_to_one")
    result["item_unique_users_last_30d"] = result["item_id"].map(statistics.recent_item_users)
    result["item_unique_users_all_time"] = result["item_id"].map(statistics.item_users)
    result["artist_unique_users_all_time"] = result["artist_id"].map(statistics.artist_users)
    result["unique_listened_tracks_before"] = result["uid"].map(statistics.user_tracks)

    candidate_artists = pd.MultiIndex.from_frame(result[["uid", "artist_id"]])
    result["liked_tracks_by_artist_before"] = statistics.liked_tracks.reindex(candidate_artists).to_numpy()

    # Восстанавливаем столбцы всех источников, даже если один не вернул кандидатов.
    for source in CANDIDATE_SOURCES:
        for prefix, default, dtype in (
            ("score", 0, "float64"),
            ("rank", 2 * n_candidates, "int32"),
            ("is_from", 0, "int8"),
        ):
            column = f"{prefix}_{source}"
            result[column] = (
                result[column].fillna(default).astype(dtype)
                if column in result
                else pd.Series(default, index=result.index, dtype=dtype)
            )

    result[HISTORY_COLUMNS] = result[HISTORY_COLUMNS].fillna(0).astype("int32")
    return result



def build_ranker_table(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    likes: pd.DataFrame,
    popularity_window_days: int = 30,
    *,
    item_catalog: pd.DataFrame,
    n_candidates: int = 100,
) -> pd.DataFrame:
    """Добавляет признаки ко всей переданной таблице кандидатов."""
    statistics = prepare_ranker_statistics(train, likes, item_catalog, popularity_window_days)
    return apply_ranker_statistics(candidates, statistics, n_candidates)
