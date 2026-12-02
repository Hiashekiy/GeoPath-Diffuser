# Stage final_paired_test

- samples: 420 (unique maps 15), seeds [0, 1, 2]
- groups: CPCG, SoftMin, UnionGauge, ExactEuclidean
- elapsed: 2721.6 s

## Aggregate (QP pre vs post)

| group | n | pre free | post free | pre coll | post coll | pre minclr (m) | pre length (m) | pre curv | QP corr max (m) | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| CPCG | 1260 | 0.565 | 1.000 | 0.1344 | 0.0000 | -1.127 | 111.0 | 0.0354 | 4.438 | 1.000 |
| SoftMin | 1260 | 0.649 | 1.000 | 0.1163 | 0.0000 | -0.928 | 111.1 | 0.0460 | 4.457 | 1.000 |
| UnionGauge | 1260 | 0.649 | 1.000 | 0.1164 | 0.0000 | -0.934 | 111.1 | 0.0456 | 4.457 | 1.000 |
| ExactEuclidean | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.893 | 110.9 | 0.0356 | 4.176 | 1.000 |
