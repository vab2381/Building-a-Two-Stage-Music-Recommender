"""Централизованная конфигурация batch-инференса через Airflow Variables"""

from dataclasses import dataclass

from airflow.models import Variable


@dataclass(frozen=True)
class Settings:
    """Неизменяемые настройки путей, окон данных и параметров моделей"""

    s3_bucket: str = Variable.get("s3_bucket_name", default_var="your-bucket-name")
    s3_access_key: str | None = Variable.get("s3_access_key", default_var=None)
    s3_secret_key: str | None = Variable.get("s3_secret_key", default_var=None)
    s3_endpoint_url: str | None = Variable.get("s3_endpoint_url", default_var=None)

    listens_path: str = Variable.get(
        "s3_listens_path", default_var="data/logs/listens.parquet"
    )
    likes_path: str = Variable.get(
        "s3_likes_path", default_var="data/logs/likes.parquet"
    )
    item_features_path: str = Variable.get(
        "s3_item_features_path", default_var="data/catalog/item_features.parquet"
    )
    work_dir: str = Variable.get(
        "s3_recsys_work_dir", default_var="data/recsys/batch"
    )
    model_path: str = Variable.get(
        "s3_model_key",
        default_var="data/recsys/ranker/catboost_best_model.pkl",
    )
    model_features_path: str = Variable.get(
        "s3_features_path",
        default_var="data/recsys/ranker/ranker_features.json",
    )
    published_recs_path: str = Variable.get(
        "s3_published_recs_path",
        default_var="data/recsys/ranker/recommendations.parquet",
    )

    history_start_days_ago: int = 75
    history_end_days_ago: int = 30
    min_item_interactions: int = 100
    top_k_candidates: int = 100
    top_k_final: int = 20
    popularity_window_days: int = 30
    random_state: int = 42
    model_type: str = Variable.get("recsys_model_type", default_var="ranker")
    use_embeddings: bool = False
    embedding_col: str = "item_embedding"

    @property
    def train_path(self) -> str:
        """Префикс обучающей части взаимодействий"""
        return f"{self.work_dir}/candgen_train"

    @property
    def candidates_path(self) -> str:
        """Путь объединённого пула кандидатов"""
        return f"{self.work_dir}/all_candidates.parquet"

    @property
    def ranker_table_path(self) -> str:
        """Путь таблицы признаков ранжировщика"""
        return f"{self.work_dir}/ranker_features.parquet"
