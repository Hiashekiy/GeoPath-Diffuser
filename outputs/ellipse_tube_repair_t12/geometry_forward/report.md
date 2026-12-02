# Stage geometry_forward

- samples: 24 (unique maps 15), seeds [0]
- groups: exact_euclidean_union_forward2, exact_euclidean_union_forward4, exact_euclidean_union_forward6, CPCG_forward2
- elapsed: 0.0 s

## Aggregate (QP pre vs post)

| group | n | pre free | post free | pre coll | post coll | pre minclr (m) | pre length (m) | pre curv | QP corr max (m) | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| exact_euclidean_union_forward2 | 24 | 0.917 | 1.000 | 0.0336 | 0.0000 | 2.422 | 93.2 | 0.0218 | 0.521 | 1.000 |
| exact_euclidean_union_forward4 | 24 | 0.917 | 1.000 | 0.0334 | 0.0000 | 2.435 | 93.2 | 0.0218 | 0.526 | 1.000 |
| exact_euclidean_union_forward6 | 24 | 0.917 | 1.000 | 0.0341 | 0.0000 | 2.417 | 93.2 | 0.0213 | 0.526 | 1.000 |
| CPCG_forward2 | 24 | 0.833 | 1.000 | 0.0425 | 0.0000 | 2.166 | 93.2 | 0.0193 | 0.736 | 1.000 |
