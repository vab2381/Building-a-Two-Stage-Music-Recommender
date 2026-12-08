# Muse — Two-Stage Music Recommendations

[Русская версия](README_RU.md)

## Business problem

Help listeners discover music faster. The home-page recommendation block calls for a personalized top 20 refreshed by a batch pipeline.

## Machine learning formulation

Candidate retrieval is followed by a CatBoost ranking stage. Retrieval is assessed by recall and coverage, and rankers are compared using MAP@20 on the same held-out user group.

## Data and preparation

After deduplication, the listening log contained 46,241,587 events. A positive event is at least 50% playback of a track. The temporal split uses days 1–250, 251–275, and 276–301. The catalog frequency filter used the entire export and would need to be recomputed from history available at the prediction date for strict point-in-time evaluation.

The offline experiments excluded previously played tracks. The batch DAG writes Parquet to S3 for users with listening history. Database export, a separate cold-start route, and explicit dislike filtering are outside the implemented DAG.

## Experiments

Compared Popular, ALS, AlbumArtist, and ItemKNN on the training history. Merged candidate lists by user–track pair and enriched them with generator, popularity, and user-history features. Compared five CatBoost configurations, then exercised the batch pipeline in a separate Airflow run.

## Results

On the held-out user group within the validation period, **CatBoostRanker reached MAP@20 of 0.04882, versus 0.02188 for ALS**. A separate Airflow run generated **165,900 recommendations for 8,295 users**, with exactly 20 tracks per user.

| Model | Precision@20 | Recall@20 | MAP@20 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| CatBoostRanker (YetiRank) | 0.09490 | 0.03149 | **0.04882** | 2.06% |
| CatBoostRanker, alternative settings | 0.09269 | 0.03120 | 0.04705 | 1.98% |
| Same settings with embeddings | 0.09300 | 0.03107 | 0.04679 | 1.95% |
| CatBoostClassifier | 0.09234 | 0.02990 | 0.04592 | 2.16% |
| CatBoostClassifier with embeddings | 0.08942 | 0.02981 | 0.04521 | 2.18% |
| ALS | 0.05478 | 0.01921 | 0.02188 | 1.54% |
| ItemKNN | 0.04744 | 0.01503 | 0.01920 | 1.22% |
| Popular | 0.03395 | 0.01277 | 0.01473 | 0.06% |
| AlbumArtist | 0.02714 | 0.01111 | 0.01183 | 5.78% |

Rankers trained on 6,564 users in `val` and shared a held-out evaluation group of 1,642 users. Precision, recall, and MAP were averaged over the 1,579 users with relevant tracks. The later temporal test set and an online A/B test remain unevaluated.

## Practical conclusions

The ranker improved the order of the recommendation list, while 1,639 users had no positive item in the merged candidate pool. Improving retrieval is necessary for that group. For a later time window, recompute catalog eligibility using only then-available history and assess cold start separately. The next sections provide the reproduction steps.

## Reproduce the experiments

- Spark EDA ran on Python 3.8.20, Spark 3.3.2 on YARN, Java 8u472, and Hadoop 3.3.2. Python dependencies are pinned in [requirements-eda.txt](requirements-eda.txt).
- The experiment notebook ran on Python 3.13.14. Install [requirements.txt](requirements.txt) and launch it from the repository root, alongside [models.py](models.py). It reads the prepared Parquet splits from S3 using PyArrow.
- Configure a local `.muse_access.json` with S3 settings and a separate MLflow section. The repository ignores this file. Prepared splits are read from `data/prod/recsys/candgen` and experiment artifacts are written under `local/artifacts/`. The [Russian README](README_RU.md#воспроизведение-экспериментов) lists the configuration fields.

## Airflow batch pipeline

The [DAG](dags/recsys_batch_inference.py) prepares history, generates candidates, builds features, and reranks them. It reads Arrow IPC inputs, the trained CatBoost model, and an ordered list of 23 features. It writes `uid`, `item_id`, `rank`, and `ranker_score` to Parquet. See [DAG configuration](dags/recsys/config.py) for Airflow Variables. Reproduction requires your own storage access, source data, and model artifacts.

### Run the DAG

1. Install the dependencies in Airflow and place `dags/` in the scheduler's DAG directory. Prepare the three Arrow IPC inputs, the model, and its ordered feature list.
2. Set the Variables listed below in **Admin → Variables**. Replace `<bucket>` with your own bucket name.
3. Unpause `recsys_batch_inference` and use **Trigger DAG**. The DAG cron schedule is `0 20 * * 0`.
4. After all four tasks succeed, inspect the Parquet at `s3_published_recs_path`. Verify the rank sequence and uniqueness of user–track pairs. The recorded run produced 20 recommendations for each of 8,295 users.

| Airflow Variable | Example or purpose |
| --- | --- |
| `s3_bucket_name` | Your bucket name |
| `s3_access_key`, `s3_secret_key` | Credentials from your environment |
| `s3_endpoint_url` | `https://storage.yandexcloud.net` |
| `s3_listens_path` | `s3://<bucket>/data/recsys/airflow_inputs_v2/listens.arrow` |
| `s3_likes_path` | `s3://<bucket>/data/recsys/airflow_inputs_v2/likes.arrow` |
| `s3_item_features_path` | `s3://<bucket>/data/recsys/airflow_inputs_v2/item_features.arrow` |
| `s3_recsys_work_dir` | `data/recsys/batch` |
| `s3_model_key` | `data/recsys/ranker/catboost_best_model.pkl` |
| `s3_features_path` | `data/recsys/ranker/ranker_features.json` |
| `recsys_model_type` | `ranker` |
| `s3_published_recs_path` | `data/recsys/ranker/recommendations.parquet` |

On a Linux x86‑64 Python 3.12 worker without `implicit`, the DAG can load the wheel `implicit-0.7.3-cp312-cp312-manylinux2014_x86_64.whl` and `libgomp-bookworm-amd64.so.1` from the bucket prefix `data/recsys/dependencies/`. It verifies the files against its recorded checksums.

### Experiment artifacts

| Path under `local/artifacts/` | Contents |
| --- | --- |
| `candgen/all_candidates.parquet` | Merged candidates with sources, scores, and ranks |
| `ranker/train.parquet` | Labeled pairs used to train the rankers |
| `ranker/final_recommendations.parquet` | Top-20 recommendations for held-out users |
| `metrics.csv` | Generator and ranker comparison on a shared cohort |
| `ranker/best_model_metrics.csv` | Scores for the selected ranker |
| `ranker/catboost_best_model.pkl` | Trained CatBoostRanker |
| `ranker/ranker_features.json` | Ordered feature contract |
| `ranker/ranker_feature_importance.csv` | Feature importance on the held-out cohort |

Run the experiment notebook from top to bottom in the Python 3.13 kernel. Use a new MLflow experiment name to keep a rerun separate. The last section exports the model and compares its local predictions with those from the model reloaded from MLflow. Git ignores `local/`.

## Notebooks

| Stage | Russian notebook | English notebook |
| --- | --- | --- |
| Source audit | [Logs and track catalog](notebooks/01_data_overview_cloud.ipynb) | [Logs and track catalog](notebooks/01_data_overview_cloud_EN.ipynb) |
| Spark EDA | [Data quality, engagement labels, and temporal split](notebooks/ds_plus_final_EDA.ipynb) | [Data quality, engagement labels, and temporal split](notebooks/ds_plus_final_EDA_EN.ipynb) |
| Model experiments | [Candidate generation, ranking, and model export](notebooks/ds_plus_final_experiments.ipynb) | [Candidate generation, ranking, and model export](notebooks/ds_plus_final_experiments_EN.ipynb) |

The notebooks retain charts and results from the original runs. Individual event previews and environment-specific access details are omitted from the public copies.
