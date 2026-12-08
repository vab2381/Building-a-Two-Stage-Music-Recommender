"""DAG batch-инференса рекомендательной системы Muse.

Пайплайн раз в неделю:
1. Готовит train-датасет из событий прослушивания и каталога.
2. Строит несколько кандидатогенераторов.
3. Формирует признаки ранжирования.
4. Применяет обученную CatBoost-модель и публикует top-k рекомендаций.

Конфигурация хранится в Airflow Variables. Крупные таблицы передаются между
задачами через S3, а не через XCom.

Критерии ревью:
- DAG импортируется без побочных вычислений и имеет линейный порядок задач.
- Все пути и креденшелы берутся из Settings/Airflow Variables.
- Каждая задача возвращает URI созданного артефакта и пишет ключевые метрики.
- В итоговой таблице для пользователя не более top_k_final рекомендаций.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from recsys.tasks import (
    build_ranker_features,
    generate_candidates,
    preprocess_data,
    rerank_candidates,
)

DEFAULT_ARGS = {
    "owner": "practicum",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="recsys_batch_inference",
    default_args=DEFAULT_ARGS,
    description="Batch-инференс рекомендательной системы Muse",
    schedule_interval="0 20 * * 0",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["recsys", "ml", "batch-inference", "production"],
) as dag:
    preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )
    candidates = PythonOperator(
        task_id="generate_candidates",
        python_callable=generate_candidates,
    )
    features = PythonOperator(
        task_id="build_ranker_features",
        python_callable=build_ranker_features,
    )
    rerank = PythonOperator(
        task_id="rerank_candidates",
        python_callable=rerank_candidates,
    )

    # Задаём порядок выполнения задач пакетного расчёта.
    preprocess >> candidates >> features >> rerank
