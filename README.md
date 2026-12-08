# Two-Stage Music Recommendations

[Русская версия](README_RU.md) · [**Full analysis in Russian, part 1**](notebooks/two_stage_music_recommendations_01_RU.ipynb) · [**Full analysis in Russian, part 2**](notebooks/two_stage_music_recommendations_02_RU.ipynb) · [**Full analysis in Russian, part 3**](notebooks/two_stage_music_recommendations_03_RU.ipynb)

## Business objective

The project produces personalized track recommendations from a large catalog. Multiple methods generate candidates in the first stage, and a ranker orders the candidates for individual listeners in the second. The evaluation measures **MAP@20** improvement over standalone ALS.

## Held-out user comparison

**Basic CatBoostRanker reached MAP@20 of 0.04882 versus 0.02188 for ALS** on the same held-out user group from the validation period. The ranker achieved Precision@20 of **9.49%**, Recall@20 of **3.15%**, and catalog coverage of **2.06%**, compared with 1.54% coverage for ALS.

| Ranking configuration | MAP@20 |
| --- | ---: |
| Standalone ALS | 0.02188 |
| CatBoostRanker with alternative settings | 0.04705 |
| Same variant with embeddings | 0.04679 |
| Basic CatBoostRanker | **0.04882** |

The notebooks include saved aggregate results from the original runs. Source records and private environment details are omitted.

![Comparison of candidate generation methods](results.png)

## Data and evaluation design

After exact duplicate removal, the source contains **46,241,587 listening events**. Likes, dislikes, and track metadata are handled separately. Listening to at least half a track is a positive engagement label, distinct from an explicit like. The data are split by time, with fixed user groups for comparisons within validation. Merging candidate lists produces **2,493,566 unique user–track pairs for 8,206 users**.

## Experiments

1. **Candidate generation.** Popularity, ALS, album-and-artist content retrieval, and ItemKNN were compared. ALS ranked most effectively on its own. The content generator expanded the shared pool with pairs the other methods did not retrieve.
2. **Ranking features.** The candidate union preserves source indicators, ranks, and scores. Historical track and artist popularity, prior interactions, and user features supplement these signals.
3. **Second-stage ranking.** Five CatBoost configurations were compared on the same group. Adding embeddings reduced MAP@20 in the two tested comparisons. That result is specific to the feature set and evaluation protocol.

## Interpretation

**1,639 users** had no positive track in the candidate pool. Reranking alone cannot help those cases, so candidate recall is the first issue to investigate. The reported figures are offline results for the selected user group. A later time slice would support further assessment, and a product experiment would be needed to measure user impact. Source logs and access credentials are excluded.

**Tools.** PySpark, CatBoost, implicit, pandas, and MLflow.

## Airflow batch inference

Place `dags/` in the Airflow DAG directory in an environment with the Parquet and ranking dependencies. The [DAG settings](dags/recsys/config.py) specify the S3 locations for listens, likes, item features, the trained model, and the generated recommendations. Configure these through Airflow Variables and provide storage access in the runtime environment. Spark is used for source exploration. The batch DAG handles preprocessing, candidate generation, feature building, and reranking.

## Project materials

- [English overview — Source exploration](notebooks/two_stage_music_recommendations_01_EN.ipynb)
- [English overview — Dataset preparation](notebooks/two_stage_music_recommendations_02_EN.ipynb)
- [English overview — Retrieval and ranking experiments](notebooks/two_stage_music_recommendations_03_EN.ipynb)
- [models.py](models.py)
- [Batch inference DAG](dags/recsys_batch_inference.py) and [task modules](dags/recsys/tasks.py). The DAG uses Airflow Variables for S3 configuration, input and model paths, and recommendation export.
