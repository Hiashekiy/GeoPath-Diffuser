# Stage delta_sweep

- samples: 24 (unique maps 15), seeds [0]
- groups: CPCG_delta_0.5, exact_euclidean_union_delta_0.5, CPCG_delta_1.0, exact_euclidean_union_delta_1.0, CPCG_delta_2.0, exact_euclidean_union_delta_2.0, CPCG_delta_4.0, exact_euclidean_union_delta_4.0, CPCG_delta_inf, exact_euclidean_union_delta_inf, softmin_delta_0.5, softmin_delta_inf
- elapsed: 0.0 s

## Aggregate (QP pre vs post)

| group | n | pre free | post free | pre coll | post coll | pre minclr (m) | pre length (m) | pre curv | QP corr max (m) | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| CPCG_delta_0.5 | 24 | 0.833 | 1.000 | 0.0558 | 0.0000 | 1.938 | 93.3 | 0.0189 | 0.984 | 1.000 |
| exact_euclidean_union_delta_0.5 | 24 | 0.833 | 1.000 | 0.0569 | 0.0000 | 1.967 | 93.3 | 0.0191 | 0.981 | 1.000 |
| CPCG_delta_1.0 | 24 | 0.833 | 1.000 | 0.0505 | 0.0000 | 2.003 | 93.3 | 0.0191 | 0.893 | 1.000 |
| exact_euclidean_union_delta_1.0 | 24 | 0.833 | 1.000 | 0.0498 | 0.0000 | 2.090 | 93.3 | 0.0198 | 0.865 | 1.000 |
| CPCG_delta_2.0 | 24 | 0.833 | 1.000 | 0.0427 | 0.0000 | 2.088 | 93.3 | 0.0193 | 0.813 | 1.000 |
| exact_euclidean_union_delta_2.0 | 24 | 0.875 | 1.000 | 0.0357 | 0.0000 | 2.286 | 93.3 | 0.0213 | 0.670 | 1.000 |
| CPCG_delta_4.0 | 24 | 0.833 | 1.000 | 0.0425 | 0.0000 | 2.166 | 93.2 | 0.0193 | 0.736 | 1.000 |
| exact_euclidean_union_delta_4.0 | 24 | 0.917 | 1.000 | 0.0336 | 0.0000 | 2.422 | 93.2 | 0.0218 | 0.521 | 1.000 |
| CPCG_delta_inf | 24 | 0.833 | 1.000 | 0.0261 | 0.0000 | 2.453 | 93.1 | 0.0203 | 0.454 | 1.000 |
| exact_euclidean_union_delta_inf | 24 | 0.917 | 1.000 | 0.0325 | 0.0000 | 2.651 | 93.1 | 0.0226 | 0.290 | 1.000 |
| softmin_delta_0.5 | 24 | 0.833 | 1.000 | 0.0572 | 0.0000 | 1.950 | 93.3 | 0.0193 | 1.002 | 1.000 |
| softmin_delta_inf | 24 | 0.833 | 1.000 | 0.0614 | 0.0000 | 1.742 | 94.4 | 0.0463 | 1.082 | 1.000 |
