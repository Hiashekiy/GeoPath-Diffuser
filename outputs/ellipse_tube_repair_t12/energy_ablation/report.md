# Stage energy_ablation

- samples: 24 (unique maps 15), seeds [0]
- groups: E0_CPCG, E1_SoftMin, E2_UnionGauge, E3_ExactEuclidean
- elapsed: 0.0 s

## Aggregate (QP pre vs post)

| group | n | pre free | post free | pre coll | post coll | pre minclr (m) | pre length (m) | pre curv | QP corr max (m) | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| E0_CPCG | 24 | 0.833 | 1.000 | 0.0558 | 0.0000 | 1.938 | 93.3 | 0.0189 | 0.984 | 1.000 |
| E1_SoftMin | 24 | 0.833 | 1.000 | 0.0572 | 0.0000 | 1.950 | 93.3 | 0.0193 | 1.002 | 1.000 |
| E2_UnionGauge | 24 | 0.833 | 1.000 | 0.0573 | 0.0000 | 1.949 | 93.3 | 0.0193 | 1.003 | 1.000 |
| E3_ExactEuclidean | 24 | 0.833 | 1.000 | 0.0569 | 0.0000 | 1.967 | 93.3 | 0.0191 | 0.981 | 1.000 |
