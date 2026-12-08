"""Airflow-callable этапы batch-инференса рекомендательной системы"""

import ctypes
import hashlib
import logging
import subprocess
import sys
from contextlib import contextmanager
from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .candidate_generators import merge_candidates
from .models import (
    PopularRecommender,
    ALSRecommender,
    AlbumArtistRecommender,
    InteractionItemKNNRecommender
)
from .config import Settings
from .features import ITEM_COLUMNS, apply_ranker_statistics, prepare_ranker_statistics
from .io_utils import get_s3_client, load_json, load_pickle, open_input_dataset, read_table, write_table
from .preprocessing import prepare_interactions
from .ranking import rerank

logger = logging.getLogger(__name__)
SETTINGS = Settings()


def _input_dataset(settings: Settings, path: str):
    return open_input_dataset(
        settings.s3_bucket,
        path,
        endpoint=settings.s3_endpoint_url,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
    )


def preprocess_data(settings: Settings = SETTINGS) -> dict[str, str]:
    """Готовит историю взаимодействий для генерации кандидатов."""
    with TemporaryDirectory() as directory:
        output = Path(directory) / "train.parquet"
        row_count = prepare_interactions(
            listens=_input_dataset(settings, settings.listens_path),
            item_features=_input_dataset(settings, settings.item_features_path),
            history_start_days_ago=settings.history_start_days_ago,
            history_end_days_ago=settings.history_end_days_ago,
            min_item_interactions=settings.min_item_interactions,
            output_path=output,
        )
        get_s3_client().upload_file(str(output), settings.s3_bucket, settings.train_path)
    uri = f"s3://{settings.s3_bucket}/{settings.train_path}"
    logger.info("Published train: rows=%d, path=%s", row_count, uri)
    return {"train": uri}


@contextmanager
def _implicit_runtime(settings: Settings):
    """Подключает пакет ALS, если его нет в окружении воркера."""
    if find_spec("implicit") is not None:
        yield
        return

    wheel_name = "implicit-0.7.3-cp312-cp312-manylinux2014_x86_64.whl"
    files = {
        wheel_name: "0de3734a74db5248b474ebf2c2e9dcf9ab16de137a009436f6ae8f8880486ac2",
        "libgomp-bookworm-amd64.so.1": "f9a9ad78a8dc39c0e90a265ffa551fae6c92a40f360889b44a7e141f9a2adfb1",
    }
    with TemporaryDirectory() as directory:
        client = get_s3_client()
        for filename, expected_sha256 in files.items():
            local_file = Path(directory) / filename
            key = f"data/recsys/dependencies/{filename}"
            client.download_file(settings.s3_bucket, key, str(local_file))
            with local_file.open("rb") as package:
                if hashlib.file_digest(package, "sha256").hexdigest() != expected_sha256:
                    raise ValueError(f"Контрольная сумма {filename} в S3 не совпадает.")

        # Airflow не содержит системную библиотеку GCC OpenMP, требуемую implicit.
        ctypes.CDLL(str(Path(directory) / "libgomp-bookworm-amd64.so.1"), mode=ctypes.RTLD_GLOBAL)
        wheel_path = Path(directory) / wheel_name
        dependencies = Path(directory) / "packages"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
             "--target", str(dependencies), str(wheel_path)],
            check=True,
        )
        sys.path.insert(0, str(dependencies))
        try:
            yield
        finally:
            sys.path.remove(str(dependencies))


def generate_candidates(settings: Settings = SETTINGS) -> str:
    """Обучает генераторы, объединяет их рекомендации и пишет кандидатов в S3."""
    train = read_table(
        settings.s3_bucket, settings.train_path,
        columns=["uid", "item_id", "album_id", "artist_id"],
    )
    logger.info("Loaded train rows=%d", len(train))
    users = train["uid"].unique()
    items = train[["item_id", "album_id", "artist_id"]].drop_duplicates("item_id")
    interactions = train[["uid", "item_id"]].astype({"uid": "uint32", "item_id": "uint32"})
    del train

    recommenders = {
        "popular": PopularRecommender(),
        "als": ALSRecommender(factors=64, random_state=settings.random_state, iterations=3),
        "album_artist": AlbumArtistRecommender(max_history_items=50),
        "itemknn": InteractionItemKNNRecommender(batch_size=64),
    }

    all_recs = []
    with _implicit_runtime(settings):
        while recommenders:
            model_name = next(iter(recommenders))
            model = recommenders.pop(model_name)
            logger.info("Fitting %s", model_name)
            model.fit(interactions, items)
            batches = []
            user_iter = iter(users)
            while user_batch := list(islice(user_iter, 256)):
                batch = model.recommend(user_batch, n_recommendations=settings.top_k_candidates)
                batches.append(batch.astype({"uid": "uint32", "item_id": "uint32", "rank": "uint16"}))
            del model
            recs = pd.concat(batches, ignore_index=True)
            recs["source"] = model_name
            logger.info("Generated %d recommendations from %s", len(recs), model_name)
            all_recs.append(recs)

    del interactions
    # Группы пользователей не пересекаются, поэтому объединяем кандидатов
    # и записываем Parquet по группам с ограниченным объёмом памяти.
    recs_by_user = [frame.set_index("uid", drop=False).sort_index() for frame in all_recs]
    del all_recs
    columns = ["uid", "item_id", "sources", "best_candidate_score", "best_source_rank", "n_sources"]
    source_names = ("album_artist", "als", "itemknn", "popular")
    for source in source_names:
        columns.extend([f"score_{source}", f"rank_{source}", f"is_from_{source}"])
    with TemporaryDirectory() as directory:
        output = Path(directory) / "candidates.parquet"
        row_count = 0
        writer = None
        try:
            user_iter = iter(sorted(users))
            while user_batch := list(islice(user_iter, 256)):
                parts = [frame.loc[user_batch[0]:user_batch[-1]] for frame in recs_by_user]
                candidates = merge_candidates(parts).reindex(columns=columns)
                if candidates.empty:
                    continue
                for source in source_names:
                    candidates[f"score_{source}"] = candidates[f"score_{source}"].astype("float64")
                    candidates[f"rank_{source}"] = candidates[f"rank_{source}"].astype("float64")
                    flag = f"is_from_{source}"
                    candidates[flag] = candidates[flag].fillna(0).astype("int8")
                table = pa.Table.from_pandas(candidates, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output, table.schema)
                writer.write_table(table)
                row_count += len(candidates)
        finally:
            if writer is not None:
                writer.close()
        if not row_count:
            raise ValueError("Генераторы не вернули кандидатов.")
        get_s3_client().upload_file(str(output), settings.s3_bucket, settings.candidates_path)
    uri = f"s3://{settings.s3_bucket}/{settings.candidates_path}"
    logger.info("Published candidates: rows=%d, path=%s", row_count, uri)
    return uri


def build_ranker_features(settings: Settings = SETTINGS):
    """Строит таблицу признаков ранжировщика и сохраняет её в S3"""
    train = read_table(
        settings.s3_bucket,
        settings.train_path,
        columns=["uid", "day", "history_start_day", "history_end_day", *ITEM_COLUMNS],
    )
    likes = _input_dataset(settings, settings.likes_path).to_table(
        columns=["uid", "item_id", "timestamp"]
    ).to_pandas()
    item_catalog = _input_dataset(settings, settings.item_features_path).to_table(
        columns=["item_id", "artist_id"]
    ).to_pandas()

    statistics = prepare_ranker_statistics(train, likes, item_catalog, settings.popularity_window_days)
    del train, likes, item_catalog

    with TemporaryDirectory() as directory:
        input_path = Path(directory) / "candidates.parquet"
        output_path = Path(directory) / "ranker_features.parquet"
        client = get_s3_client()
        client.download_file(settings.s3_bucket, settings.candidates_path, str(input_path))
        candidates = pq.ParquetFile(input_path)
        writer = None
        rows = 0
        try:
            for batch in candidates.iter_batches(batch_size=65536):
                table = apply_ranker_statistics(batch.to_pandas(), statistics, settings.top_k_candidates)
                arrow_table = pa.Table.from_pandas(table, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output_path, arrow_table.schema)
                writer.write_table(arrow_table)
                rows += len(table)
        finally:
            if writer is not None:
                writer.close()
        if rows == 0:
            raise ValueError("Таблица кандидатов пуста.")
        client.upload_file(str(output_path), settings.s3_bucket, settings.ranker_table_path)
    uri = f"s3://{settings.s3_bucket}/{settings.ranker_table_path}"
    logger.info("Published ranker features: rows=%d, path=%s", rows, uri)
    return uri


def rerank_candidates(settings: Settings = SETTINGS) -> str:
    """Загружает модель и признаки, публикует Parquet и возвращает его URI."""
    model = load_pickle(
        settings.s3_bucket,
        str(settings.model_path),
    )

    features = load_json(
        settings.s3_bucket,
        str(settings.model_features_path),
    )

    embedding = (
        settings.embedding_col
        if settings.use_embeddings
        else None
    )

    # Переносим последнего пользователя каждой порции в следующую,
    # чтобы топ-K никогда не считался по неполной истории кандидатов.
    parts = []
    remainder = None
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ranker_features.parquet"
        get_s3_client().download_file(settings.s3_bucket, settings.ranker_table_path, str(path))
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=65536, columns=["uid", "item_id", *features]):
            rows = batch.to_pandas()
            if remainder is not None:
                rows = pd.concat([remainder, rows], ignore_index=True)
            count = int(rows["uid"].ne(rows["uid"].iloc[-1]).sum())
            if not rows["uid"].is_monotonic_increasing:
                raise ValueError("Таблица признаков должна быть отсортирована по uid.")
            remainder = rows.iloc[count:]
            if count:
                parts.append(rerank(
                    model, rows.iloc[:count], features, settings.top_k_final,
                    settings.model_type, embedding,
                ))
        if remainder is None:
            raise ValueError("Таблица признаков ранжировщика пуста.")
        parts.append(rerank(
            model, remainder, features, settings.top_k_final, settings.model_type, embedding,
        ))
    recs = pd.concat(parts, ignore_index=True)

    uri = write_table(recs, settings.s3_bucket, settings.published_recs_path)
    logger.info(
        "Published recommendations: rows=%d, users=%d, path=%s",
        len(recs), recs["uid"].nunique(), uri,
    )
    return uri
