"""Чтение и запись parquet/JSON/pickle артефактов в S3"""

import io
import json
import pickle
from typing import Any

import boto3
import pandas as pd
import pyarrow.dataset as ds
from pyarrow.fs import S3FileSystem
from airflow.models import Variable

import logging
logger = logging.getLogger(__name__)

def get_s3_client():
    """Создаёт boto3 S3 client из Airflow Variables."""
    client_kwargs = {}

    access_key = Variable.get(
        "s3_access_key",
        default_var=None,
    )
    secret_key = Variable.get(
        "s3_secret_key",
        default_var=None,
    )
    endpoint_url = Variable.get(
        "s3_endpoint_url",
        default_var=None,
    )

    if access_key and secret_key:
        client_kwargs.update(
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )

    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url

    return boto3.client("s3", **client_kwargs)



def open_input_dataset(
    bucket: str,
    path: str,
    *,
    endpoint: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
) -> ds.Dataset:
    """Открывает Parquet или Arrow IPC по ключу бакета либо по полному S3 URI."""
    if path.startswith(("s3://", "s3a://")):
        object_path = path.split("://", 1)[1]
    else:
        object_path = f"{bucket}/{path.lstrip('/')}"
    filesystem = S3FileSystem(
        access_key=access_key,
        secret_key=secret_key,
        endpoint_override=endpoint,
        region="ru-central1",
    )
    file_format = "ipc" if object_path.endswith(".arrow") else "parquet"
    logger.info("Reading %s from s3://%s", file_format, object_path)
    return ds.dataset(object_path, filesystem=filesystem, format=file_format)


def read_table(bucket: str, key: str, *, columns: list[str] | None = None) -> pd.DataFrame:
    """Читает одиночный parquet или Spark parquet dataset из S3."""

    key = str(key).strip("/")
    s3 = get_s3_client()

    # Сначала проверяем одиночный объект
    try:
        response = s3.get_object(
            Bucket=bucket,
            Key=key,
        )

        logger.info(
            "Reading parquet object s3://%s/%s",
            bucket,
            key,
        )

        return pd.read_parquet(
            io.BytesIO(response["Body"].read()), columns=columns
        )

    except s3.exceptions.NoSuchKey:
        pass

    except Exception as exc:
        error_code = (
            getattr(exc, "response", {})
            .get("Error", {})
            .get("Code")
        )

        if error_code not in {"404", "NoSuchKey", "NotFound"}:
            raise

    # Если одиночного объекта нет, считаем key префиксом Spark dataset
    prefix = f"{key}/"

    paginator = s3.get_paginator("list_objects_v2")

    parquet_keys: list[str] = []

    for page in paginator.paginate(
        Bucket=bucket,
        Prefix=prefix,
    ):
        for obj in page.get("Contents", []):
            object_key = obj["Key"]

            if object_key.endswith(".parquet"):
                parquet_keys.append(object_key)

    if not parquet_keys:
        raise FileNotFoundError(
            f"Не найден parquet-файл или Spark dataset: "
            f"s3://{bucket}/{key}"
        )

    parquet_keys.sort()

    logger.info(
        "Reading Spark parquet dataset s3://%s/%s, files=%d",
        bucket,
        key,
        len(parquet_keys),
    )

    parts: list[pd.DataFrame] = []

    for parquet_key in parquet_keys:
        response = s3.get_object(
            Bucket=bucket,
            Key=parquet_key,
        )

        part = pd.read_parquet(
            io.BytesIO(response["Body"].read()), columns=columns
        )

        parts.append(part)

    return pd.concat(
        parts,
        ignore_index=True,
    )


def write_table(
    df: pd.DataFrame,
    bucket: str,
    key: str,
) -> str:
    buffer = io.BytesIO()

    df.to_parquet(
        buffer,
        index=False,
    )
    buffer.seek(0)

    s3 = get_s3_client()
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=buffer.getvalue(),
    )

    return f"s3://{bucket}/{key}"


def load_json(bucket: str, key: str) -> Any:
    s3 = get_s3_client()

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    return json.loads(
        response["Body"].read().decode("utf-8")
    )


def load_pickle(bucket: str, key: str) -> Any:
    s3 = get_s3_client()

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    return pickle.loads(
        response["Body"].read()
    )