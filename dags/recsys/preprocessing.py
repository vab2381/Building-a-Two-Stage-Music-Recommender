"""Подготовка исторической выборки для пакетного расчёта рекомендаций."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

SECONDS_IN_DAY: Final[int] = 24 * 60 * 60
TARGET_THRESHOLD_PCT: Final[int] = 50
HISTORY_PARTITIONS: Final[int] = 32

logger = logging.getLogger(__name__)


def prepare_interactions(
    listens: ds.Dataset,
    item_features: ds.Dataset,
    history_start_days_ago: int,
    history_end_days_ago: int,
    min_item_interactions: int = 100,
    *,
    output_path: Path,
) -> int:
    """Записывает train в Parquet и возвращает число сохранённых событий."""
    if not history_start_days_ago > history_end_days_ago >= 0:
        raise ValueError("Начало истории должно предшествовать границе тестового окна.")
    if min_item_interactions < 1:
        raise ValueError("Минимальное число взаимодействий должно быть положительным.")

    required = ["uid", "item_id", "timestamp", "played_ratio_pct"]
    missing = set(required) - set(listens.schema.names)
    if missing:
        raise ValueError(f"В listens отсутствуют колонки: {sorted(missing)}")
    listen_columns = required + (["is_organic"] if "is_organic" in listens.schema.names else [])

    item_columns = [
        column
        for column in ("item_id", "album_id", "artist_id", "track_length_seconds")
        if column in item_features.schema.names
    ]
    if "item_id" not in item_columns:
        raise ValueError("В item_features отсутствует колонка item_id.")

    latest_timestamp = None
    for batch in listens.to_batches(columns=["timestamp"], batch_readahead=1, use_threads=False):
        batch_max = pc.max(batch.column(0)).as_py()
        if batch_max is not None and (latest_timestamp is None or batch_max > latest_timestamp):
            latest_timestamp = batch_max
    if latest_timestamp is None:
        raise ValueError("В истории взаимодействий нет событий с датой.")

    max_day = latest_timestamp // SECONDS_IN_DAY + 1
    window_start_day = max_day - history_start_days_ago
    window_end_day = max_day - history_end_days_ago
    logger.info("Окно train: T=%d, дни %d–%d", max_day, window_start_day, window_end_day - 1)

    timestamp = ds.field("timestamp")
    window_filter = (
        (timestamp >= (window_start_day - 1) * SECONDS_IN_DAY)
        & (timestamp < (window_end_day - 1) * SECONDS_IN_DAY)
    )
    items = item_features.to_table(columns=item_columns).to_pandas().dropna(subset=["item_id"])
    if items["item_id"].duplicated().any():
        raise ValueError("В item_features есть повторяющиеся item_id.")
    id_defaults = {column: -1 for column in ("album_id", "artist_id") if column in items}
    items = items.fillna(id_defaults).dropna()

    with TemporaryDirectory(dir=output_path.parent) as temporary_dir:
        # Все события одного трека записываются в одну часть. Это сохраняет точные
        # частоты и позволяет удалять дубликаты даже между входными порциями.
        partitions = [Path(temporary_dir) / f"{index}.arrow" for index in range(HISTORY_PARTITIONS)]
        with ExitStack() as open_writers:
            writers = {}
            for batch in listens.to_batches(
                columns=listen_columns,
                filter=window_filter,
                batch_size=131072,
                batch_readahead=1,
                use_threads=False,
            ):
                history = batch.to_pandas().dropna(subset=required)
                history = history[history["item_id"].isin(items["item_id"])]
                for shard, rows in history.groupby(history["item_id"] % HISTORY_PARTITIONS, sort=False):
                    table = pa.Table.from_pandas(rows, preserve_index=False).replace_schema_metadata(None)
                    if shard not in writers:
                        writers[shard] = open_writers.enter_context(ipc.new_file(partitions[shard], table.schema))
                    writers[shard].write_table(table)

        train_rows = 0
        with ExitStack() as output_stack:
            writer = None
            for partition in partitions:
                if not partition.exists():
                    continue
                with pa.memory_map(str(partition), "r") as source:
                    history = ipc.open_file(source).read_all().to_pandas().drop_duplicates()
                counts = history.groupby("item_id", sort=False).size()
                eligible = counts[counts >= min_item_interactions].index
                train = history[history["item_id"].isin(eligible)].merge(
                    items, on="item_id", how="inner", validate="many_to_one"
                )
                if train.empty:
                    continue
                train["day"] = (train["timestamp"] // SECONDS_IN_DAY + 1).astype("int32")
                train["target"] = train["played_ratio_pct"].ge(TARGET_THRESHOLD_PCT).astype("int8")
                train["history_start_day"] = window_start_day
                train["history_end_day"] = window_end_day
                table = pa.Table.from_pandas(train, preserve_index=False)
                if writer is None:
                    writer = output_stack.enter_context(pq.ParquetWriter(output_path, table.schema))
                writer.write_table(table)
                train_rows += len(train)

    if train_rows == 0:
        raise ValueError("Историческая выборка train пуста после фильтрации.")
    return train_rows
