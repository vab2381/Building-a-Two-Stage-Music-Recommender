"""Простые генераторы кандидатов для рекомендательной системы.

Все модели имеют одинаковый интерфейс:

    model = SomeModel(...)
    model.fit(interactions, item_features=None)
    recommendations = model.recommend(users, n_recommendations=100)

Метод ``recommend`` всегда возвращает pandas.DataFrame с колонками:
    uid, item_id, score, rank

Зависимости:
    pip install pandas numpy scipy implicit
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


RECOMMENDATION_COLUMNS = ["uid", "item_id", "score", "rank"]


def _empty_recommendations() -> pd.DataFrame:
    """Создаёт пустой DataFrame с единым контрактом рекомендаций."""
    return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)


def _check_columns(df: pd.DataFrame, required: set[str], dataframe_name: str) -> None:
    """Проверяет наличие обязательных колонок."""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"В {dataframe_name} отсутствуют колонки: {sorted(missing)}"
        )


def _normalize_users(users: Iterable[Any]) -> list[Any]:
    """Удаляет дубли пользователей, сохраняя исходный порядок."""
    return list(dict.fromkeys(users))


class BaseRecommender(ABC):
    """Общий интерфейс для всех генераторов рекомендаций."""

    def __init__(self, user_col: str = "uid", item_col: str = "item_id") -> None:
        self.user_col = user_col
        self.item_col = item_col
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        interactions: pd.DataFrame,
        item_features: pd.DataFrame | None = None,
    ) -> "BaseRecommender":
        """Обучает модель и возвращает self."""

    @abstractmethod
    def recommend(
        self,
        users: Iterable[Any],
        n_recommendations: int = 100,
    ) -> pd.DataFrame:
        """Возвращает рекомендации в формате uid, item_id, score, rank."""

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Сначала вызовите метод fit().")


class PopularRecommender(BaseRecommender):
    """Рекомендует самые популярные ещё не просмотренные айтемы."""

    def __init__(
        self,
        user_col: str = "uid",
        item_col: str = "item_id",
        weight_col: str | None = None,
    ) -> None:
        super().__init__(user_col=user_col, item_col=item_col)
        self.weight_col = weight_col

    def fit(
        self,
        interactions: pd.DataFrame,
        item_features: pd.DataFrame | None = None,
    ) -> "PopularRecommender":
        required = {self.user_col, self.item_col}
        if self.weight_col is not None:
            required.add(self.weight_col)
        _check_columns(interactions, required, "interactions")

        data = interactions.dropna(subset=[self.user_col, self.item_col]).copy()

        if self.weight_col is None:
            popularity = data.groupby(self.item_col).size()
        else:
            data[self.weight_col] = pd.to_numeric(
                data[self.weight_col], errors="coerce"
            ).fillna(0.0)
            popularity = data.groupby(self.item_col)[self.weight_col].sum()

        self.popular_items_ = (
            popularity
            .rename("score")
            .reset_index()
            .sort_values(["score", self.item_col], ascending=[False, True])
            .reset_index(drop=True)
        )
        self.seen_by_user_ = (
            data.groupby(self.user_col)[self.item_col].apply(set).to_dict()
        )
        self.is_fitted = True
        return self

    def recommend(
        self,
        users: Iterable[Any],
        n_recommendations: int = 100,
    ) -> pd.DataFrame:
        self._check_is_fitted()
        if n_recommendations <= 0:
            return _empty_recommendations()

        rows: list[dict[str, Any]] = []
        popular_pairs = list(
            self.popular_items_[[self.item_col, "score"]].itertuples(
                index=False, name=None
            )
        )

        for user_id in _normalize_users(users):
            seen = self.seen_by_user_.get(user_id, set())
            rank = 0
            for item_id, score in popular_pairs:
                if item_id in seen:
                    continue
                rank += 1
                rows.append({
                    "uid": user_id,
                    "item_id": item_id,
                    "score": float(score),
                    "rank": rank,
                })
                if rank >= n_recommendations:
                    break

        return pd.DataFrame(rows, columns=RECOMMENDATION_COLUMNS)


class ALSRecommender(BaseRecommender):
    """Коллаборативная модель ALS из библиотеки implicit."""

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 20,
        random_state: int = 42,
        weight_col: str | None = None,
        binary: bool = False,
        user_col: str = "uid",
        item_col: str = "item_id",
    ) -> None:
        super().__init__(user_col=user_col, item_col=item_col)
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state
        self.weight_col = weight_col
        self.binary = binary

    def fit(
        self,
        interactions: pd.DataFrame,
        item_features: pd.DataFrame | None = None,
    ) -> "ALSRecommender":
        try:
            from implicit.als import AlternatingLeastSquares
        except ImportError as error:
            raise ImportError(
                "Для ALSRecommender установите зависимость: pip install implicit"
            ) from error

        required = {self.user_col, self.item_col}
        if self.weight_col is not None:
            required.add(self.weight_col)
        _check_columns(interactions, required, "interactions")

        columns = [self.user_col, self.item_col]
        if self.weight_col is not None:
            columns.append(self.weight_col)

        data = interactions[columns].dropna(
            subset=[self.user_col, self.item_col]
        ).copy()

        unique_users = pd.unique(data[self.user_col])
        unique_items = pd.unique(data[self.item_col])

        self.user_to_idx_ = {value: idx for idx, value in enumerate(unique_users)}
        self.item_to_idx_ = {value: idx for idx, value in enumerate(unique_items)}
        self.idx_to_item_ = np.asarray(unique_items, dtype=object)

        rows = data[self.user_col].map(self.user_to_idx_).to_numpy(np.int32)
        cols = data[self.item_col].map(self.item_to_idx_).to_numpy(np.int32)

        if self.weight_col is None:
            values = np.ones(len(data), dtype=np.float32)
        else:
            values = pd.to_numeric(
                data[self.weight_col], errors="coerce"
            ).fillna(0.0).to_numpy(np.float32)

        self.user_item_matrix_ = csr_matrix(
            (values, (rows, cols)),
            shape=(len(unique_users), len(unique_items)),
            dtype=np.float32,
        )
        self.user_item_matrix_.sum_duplicates()
        if self.binary:
            self.user_item_matrix_.data[:] = 1.0
        self.user_item_matrix_.eliminate_zeros()

        self.model_ = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
        self.model_.fit(self.user_item_matrix_)
        self.is_fitted = True
        return self

    def recommend(
        self,
        users: Iterable[Any],
        n_recommendations: int = 100,
    ) -> pd.DataFrame:
        self._check_is_fitted()
        if n_recommendations <= 0:
            return _empty_recommendations()

        rows: list[dict[str, Any]] = []

        for user_id in _normalize_users(users):
            user_idx = self.user_to_idx_.get(user_id)
            if user_idx is None:
                continue

            item_indices, scores = self.model_.recommend(
                userid=user_idx,
                user_items=self.user_item_matrix_[user_idx],
                N=n_recommendations,
                filter_already_liked_items=True,
            )

            for rank, (item_idx, score) in enumerate(
                zip(item_indices, scores), start=1
            ):
                rows.append({
                    "uid": user_id,
                    "item_id": self.idx_to_item_[int(item_idx)],
                    "score": float(score),
                    "rank": rank,
                })

        return pd.DataFrame(rows, columns=RECOMMENDATION_COLUMNS)


class AlbumArtistRecommender(BaseRecommender):
    """Контентная модель по совпадению альбома и исполнителя.

    Сначала добавляет треки того же альбома, затем треки того же исполнителя.
    Популярность используется как простой tie-breaker.
    """

    def __init__(
        self,
        album_col: str = "album_id",
        artist_col: str = "artist_id",
        max_history_items: int = 50,
        user_col: str = "uid",
        item_col: str = "item_id",
    ) -> None:
        super().__init__(user_col=user_col, item_col=item_col)
        self.album_col = album_col
        self.artist_col = artist_col
        self.max_history_items = max_history_items

    def fit(
        self,
        interactions: pd.DataFrame,
        item_features: pd.DataFrame | None = None,
    ) -> "AlbumArtistRecommender":
        if item_features is None:
            raise ValueError("Для AlbumArtistRecommender передайте item_features.")

        _check_columns(
            interactions, {self.user_col, self.item_col}, "interactions"
        )
        _check_columns(
            item_features,
            {self.item_col, self.album_col, self.artist_col},
            "item_features",
        )

        data = interactions.dropna(subset=[self.user_col, self.item_col]).copy()
        features = (
            item_features[[self.item_col, self.album_col, self.artist_col]]
            .dropna(subset=[self.item_col])
            .drop_duplicates(self.item_col)
            .copy()
        )
        features[[self.album_col, self.artist_col]] = features[
            [self.album_col, self.artist_col]
        ].replace(-1, np.nan)

        popularity = data.groupby(self.item_col).size().rename("popularity")
        features = features.merge(popularity, on=self.item_col, how="left")
        features["popularity"] = features["popularity"].fillna(0).astype(float)

        self.item_metadata_ = features.set_index(self.item_col)[
            [self.album_col, self.artist_col]
        ].to_dict("index")

        self.album_items_ = self._build_group_index(features, self.album_col)
        self.artist_items_ = self._build_group_index(features, self.artist_col)

        history = (
            data.groupby([self.user_col, self.item_col], as_index=False)
            .size()
            .rename(columns={"size": "weight"})
            .sort_values(
                [self.user_col, "weight", self.item_col],
                ascending=[True, False, True],
            )
            .groupby(self.user_col, group_keys=False)
            .head(self.max_history_items)
        )
        self.history_by_user_ = {
            uid: list(group[[self.item_col, "weight"]].itertuples(index=False, name=None))
            for uid, group in history.groupby(self.user_col)
        }
        self.seen_by_user_ = (
            data.groupby(self.user_col)[self.item_col].apply(set).to_dict()
        )
        self.is_fitted = True
        return self

    def _build_group_index(
        self, features: pd.DataFrame, group_col: str
    ) -> dict[Any, list[tuple[Any, float]]]:
        result: dict[Any, list[tuple[Any, float]]] = {}
        valid = features.dropna(subset=[group_col])
        for group_id, group in valid.groupby(group_col, sort=False):
            ordered = group.sort_values(
                ["popularity", self.item_col], ascending=[False, True]
            )
            result[group_id] = list(
                ordered[[self.item_col, "popularity"]].itertuples(
                    index=False, name=None
                )
            )
        return result

    def recommend(
        self,
        users: Iterable[Any],
        n_recommendations: int = 100,
    ) -> pd.DataFrame:
        self._check_is_fitted()
        if n_recommendations <= 0:
            return _empty_recommendations()

        rows: list[dict[str, Any]] = []

        for user_id in _normalize_users(users):
            history = self.history_by_user_.get(user_id, [])
            seen = self.seen_by_user_.get(user_id, set())
            scores: dict[Any, float] = {}

            for history_item, history_weight in history:
                metadata = self.item_metadata_.get(history_item)
                if metadata is None:
                    continue

                album_id = metadata[self.album_col]
                artist_id = metadata[self.artist_col]

                # Тот же альбом получает больший базовый вес.
                if pd.notna(album_id):
                    for item_id, popularity in self.album_items_.get(album_id, []):
                        if item_id == history_item or item_id in seen:
                            continue
                        scores[item_id] = scores.get(item_id, 0.0) + (
                            2.0 + popularity * 1e-6
                        ) * float(history_weight)

                if pd.notna(artist_id):
                    for item_id, popularity in self.artist_items_.get(artist_id, []):
                        if item_id == history_item or item_id in seen:
                            continue
                        scores[item_id] = scores.get(item_id, 0.0) + (
                            1.0 + popularity * 1e-6
                        ) * float(history_weight)

            best = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[
                :n_recommendations
            ]
            for rank, (item_id, score) in enumerate(best, start=1):
                rows.append({
                    "uid": user_id,
                    "item_id": item_id,
                    "score": float(score),
                    "rank": rank,
                })

        return pd.DataFrame(rows, columns=RECOMMENDATION_COLUMNS)



class InteractionItemKNNRecommender(BaseRecommender):
    """ItemKNN на основе истории взаимодействий пользователей.

    Каждый айтем представляется вектором длины num_users:

        item_vector[j] = число взаимодействий пользователя j с айтемом

    Для пользователя строится профиль как сумма векторов айтемов из его
    истории. Свежие взаимодействия могут получать больший вес через
    временной decay.

    После этого профиль пользователя сравнивается с векторами всех айтемов
    по cosine similarity.

    Важно:
        Размерность эмбеддинга равна количеству пользователей. Поэтому модель
        может требовать много памяти при очень большом числе пользователей.
    """

    def __init__(
        self,
        timestamp_col: str = "timestamp",
        decay_hours: float | None = None,
        decay_value: float = 0.9,
        binary: bool = False,
        batch_size: int = 128,
        user_col: str = "uid",
        item_col: str = "item_id",
    ) -> None:
        super().__init__(user_col=user_col, item_col=item_col)

        self.timestamp_col = timestamp_col
        self.decay_hours = decay_hours
        self.decay_value = decay_value
        self.binary = binary
        self.batch_size = batch_size

    def fit(
        self,
        interactions: pd.DataFrame,
        item_features: pd.DataFrame | None = None,
    ) -> "InteractionItemKNNRecommender":
        required_columns = {
            self.user_col,
            self.item_col,
        }

        if self.decay_hours is not None:
            required_columns.add(self.timestamp_col)

        _check_columns(
            interactions,
            required_columns,
            "interactions",
        )

        columns = [
            self.user_col,
            self.item_col,
        ]

        if self.decay_hours is not None:
            columns.append(self.timestamp_col)

        data = interactions[columns].dropna(
            subset=[self.user_col, self.item_col]
        ).copy()

        if data.empty:
            raise ValueError(
                "В interactions нет корректных взаимодействий."
            )

        unique_users = pd.unique(data[self.user_col])
        unique_items = pd.unique(data[self.item_col])

        self.user_to_index_ = {
            user_id: index
            for index, user_id in enumerate(unique_users)
        }
        self.item_to_index_ = {
            item_id: index
            for index, item_id in enumerate(unique_items)
        }

        self.index_to_item_ = np.asarray(
            unique_items,
            dtype=object,
        )

        user_indices = data[self.user_col].map(
            self.user_to_index_
        ).to_numpy(dtype=np.int32)

        item_indices = data[self.item_col].map(
            self.item_to_index_
        ).to_numpy(dtype=np.int32)

        # Обычная user-item матрица.
        # Она задаёт векторы айтемов в пространстве пользователей.
        interaction_values = np.ones(
            len(data),
            dtype=np.float32,
        )

        self.user_item_matrix_ = csr_matrix(
            (
                interaction_values,
                (user_indices, item_indices),
            ),
            shape=(
                len(unique_users),
                len(unique_items),
            ),
            dtype=np.float32,
        )

        self.user_item_matrix_.sum_duplicates()

        if self.binary:
            self.user_item_matrix_.data[:] = 1.0

        self.user_item_matrix_.eliminate_zeros()

        # Отдельная матрица используется для построения профилей.
        # В ней старые события могут иметь меньший вес.
        weighted_values = self._calculate_weights(data)

        self.weighted_user_item_matrix_ = csr_matrix(
            (
                weighted_values,
                (user_indices, item_indices),
            ),
            shape=self.user_item_matrix_.shape,
            dtype=np.float32,
        )

        self.weighted_user_item_matrix_.sum_duplicates()
        self.weighted_user_item_matrix_.eliminate_zeros()

        # Один айтем — один вектор по пользователям.
        self.item_embeddings_ = self.user_item_matrix_.T.tocsr()

        # Нормализуем айтемы для cosine similarity.
        self.item_embeddings_ = self._normalize_sparse_rows(
            self.item_embeddings_
        )

        self.seen_by_user_ = (
            data.groupby(self.user_col)[self.item_col]
            .apply(set)
            .to_dict()
        )

        self.is_fitted = True
        return self

    def _calculate_weights(
        self,
        data: pd.DataFrame,
    ) -> np.ndarray:
        """Рассчитывает временные веса взаимодействий."""

        if self.decay_hours is None:
            return np.ones(
                len(data),
                dtype=np.float32,
            )

        if self.decay_hours < 0:
            raise ValueError(
                "decay_hours должен быть положительным числом или None."
            )

        if not 0 < self.decay_value <= 1:
            raise ValueError(
                "decay_value должен находиться в диапазоне (0, 1]."
            )

        timestamps = pd.to_numeric(
            data[self.timestamp_col],
            errors="coerce",
        )

        if timestamps.isna().any():
            raise ValueError(
                f"Колонка {self.timestamp_col!r} должна содержать "
                "числовые Unix timestamps."
            )

        latest_timestamp = timestamps.groupby(
            data[self.user_col]
        ).transform("max")

        age_seconds = (
            latest_timestamp - timestamps
        ).clip(lower=0)

        if self.decay_hours == 0:
            # Оставляем только самые свежие события пользователя.
            weights = (
                age_seconds == 0
            ).astype(np.float32)

            return weights.to_numpy()

        age_hours = age_seconds / 3600.0

        # decay_value показывает, какая доля веса остаётся
        # спустя decay_hours часов.
        weights = self.decay_value ** (
            age_hours / self.decay_hours
        )

        return weights.to_numpy(dtype=np.float32)

    @staticmethod
    def _normalize_sparse_rows(
        matrix: csr_matrix,
    ) -> csr_matrix:
        """Выполняет L2-нормализацию строк sparse-матрицы."""

        matrix = matrix.tocsr().astype(np.float32)

        row_norms = np.sqrt(
            np.asarray(
                matrix.multiply(matrix).sum(axis=1)
            ).reshape(-1)
        )

        nonzero_rows = row_norms > 0
        inverse_norms = np.zeros_like(
            row_norms,
            dtype=np.float32,
        )

        inverse_norms[nonzero_rows] = (
            1.0 / row_norms[nonzero_rows]
        )

        return matrix.multiply(
            inverse_norms[:, None]
        ).tocsr()

    def recommend(
        self,
        users: Iterable[Any],
        n_recommendations: int = 100,
    ) -> pd.DataFrame:
        self._check_is_fitted()

        if n_recommendations <= 0:
            return _empty_recommendations()

        users = _normalize_users(users)

        known_users = [
            user_id
            for user_id in users
            if user_id in self.user_to_index_
        ]

        if not known_users:
            return _empty_recommendations()

        rows: list[dict[str, Any]] = []

        for batch_start in range(
            0,
            len(known_users),
            self.batch_size,
        ):
            batch_users = known_users[
                batch_start:
                batch_start + self.batch_size
            ]

            batch_user_indices = np.asarray(
                [
                    self.user_to_index_[user_id]
                    for user_id in batch_users
                ],
                dtype=np.int32,
            )

            weighted_history = (
                self.weighted_user_item_matrix_[
                    batch_user_indices
                ]
            )

            # Строим профили пользователей.
            #
            # weighted_history:
            #     batch_size x num_items
            #
            # user_item_matrix_.T:
            #     num_items x num_users
            #
            # user_profiles:
            #     batch_size x num_users
            user_profiles = (
                weighted_history
                @ self.user_item_matrix_.T
            ).tocsr()

            user_profiles = self._normalize_sparse_rows(
                user_profiles
            )

            # Сравниваем пользовательские профили
            # с нормализованными векторами айтемов.
            #
            # item_embeddings_:
            #     num_items x num_users
            #
            # user_profiles.T:
            #     num_users x batch_size
            #
            # scores:
            #     batch_size x num_items
            scores = (
                self.item_embeddings_
                @ user_profiles.T
            ).T.toarray()

            for user_position, user_id in enumerate(batch_users):
                user_scores = scores[user_position]

                seen_items = self.seen_by_user_.get(
                    user_id,
                    set(),
                )

                for item_id in seen_items:
                    item_index = self.item_to_index_.get(item_id)

                    if item_index is not None:
                        user_scores[item_index] = -np.inf

                valid_items_count = np.isfinite(
                    user_scores
                ).sum()

                top_size = min(
                    n_recommendations,
                    valid_items_count,
                )

                if top_size == 0:
                    continue

                if top_size < len(user_scores):
                    top_indices = np.argpartition(
                        user_scores,
                        -top_size,
                    )[-top_size:]
                else:
                    top_indices = np.arange(
                        len(user_scores)
                    )

                top_indices = top_indices[
                    np.argsort(
                        user_scores[top_indices]
                    )[::-1]
                ]

                rank = 0

                for item_index in top_indices:
                    score = user_scores[item_index]

                    if not np.isfinite(score):
                        continue

                    if score <= 0:
                        continue

                    rank += 1

                    rows.append({
                        "uid": user_id,
                        "item_id": self.index_to_item_[
                            int(item_index)
                        ],
                        "score": float(score),
                        "rank": rank,
                    })

                    if rank >= n_recommendations:
                        break

        return pd.DataFrame(
            rows,
            columns=RECOMMENDATION_COLUMNS,
        )


