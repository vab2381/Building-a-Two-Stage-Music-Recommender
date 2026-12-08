# Muse — Two-Stage Music Recommendations

[Русская версия](README_RU.md)

Muse builds a personalized top 20 for the home-page recommendation block. Four generators retrieve tracks, and CatBoostRanker scores the merged candidate pool. The repository includes the data investigation, temporal split, model comparison, and weekly Airflow batch pipeline.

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

## Notebooks

| Stage | Full notebook in Russian | English overview |
| --- | --- | --- |
| Source audit | [Logs and track catalog](notebooks/two_stage_music_recommendations_01_RU.ipynb) | [Source audit overview](notebooks/two_stage_music_recommendations_01_EN.ipynb) |
| Spark EDA | [Data quality, engagement labels, and temporal split](notebooks/two_stage_music_recommendations_02_RU.ipynb) | [EDA overview](notebooks/two_stage_music_recommendations_02_EN.ipynb) |
| Model experiments | [Candidate generation, ranking, and model export](notebooks/two_stage_music_recommendations_03_RU.ipynb) | [Experiments overview](notebooks/two_stage_music_recommendations_03_EN.ipynb) |

The notebooks retain charts and results from the original runs. Individual event previews and environment-specific access details are omitted from the public copies.

## Data and scope

After deduplication, the listening log contained 46,241,587 events. A positive event is at least 50% playback of a track. The temporal split uses days 1–250, 251–275, and 276–301. The catalog frequency filter used the entire export and would need to be recomputed from history available at the prediction date for strict point-in-time evaluation.

The offline experiments excluded previously played tracks. The batch DAG writes Parquet to S3 for users with listening history. Database export, a separate cold-start route, and explicit dislike filtering are outside the implemented DAG.

## Reproduce the experiments

- Spark EDA ran on Python 3.8.20, Spark 3.3.2 on YARN, Java 8u472, and Hadoop 3.3.2. Python dependencies are pinned in [requirements-eda.txt](requirements-eda.txt).
- The experiment notebook ran on Python 3.13.14. Install [requirements.txt](requirements.txt) and launch it from the repository root, alongside [models.py](models.py). It reads the prepared Parquet splits from S3 using PyArrow.
- Configure a local `.muse_access.json` with S3 settings and a separate MLflow section. The repository ignores this file. Prepared splits are read from `data/prod/recsys/candgen` and experiment artifacts are written under `local/artifacts/`. The [Russian README](README_RU.md#воспроизведение-экспериментов) lists the configuration fields.

## Airflow batch pipeline

The [DAG](dags/recsys_batch_inference.py) prepares history, generates candidates, builds features, and reranks them. It reads Arrow IPC inputs, the trained CatBoost model, and an ordered list of 23 features. It writes `uid`, `item_id`, `rank`, and `ranker_score` to Parquet. See [DAG configuration](dags/recsys/config.py) for Airflow Variables. Reproduction requires your own storage access, source data, and model artifacts.
