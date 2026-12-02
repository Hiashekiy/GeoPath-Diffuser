# Parameter selection

Frozen triple: `energy = exact_euclidean_union`, `max_delta_m = 4.0`, `geometry_forward = 1` (human Forward 2)

Criteria: QP-pre safety first; energy value never used.

## Energy ranking (QP-pre)

| energy | pre-free | pre collision frac | pre min clearance (m) | coverage ok | pre length (m) | pre curvature | runtime (s) |
|---|---|---|---|---|---|---|---|
| E3_ExactEuclidean | 0.833 | 0.0569 | 1.967 | 1.000 | 93.3 | 0.0191 | 0.62 |
| E1_SoftMin | 0.833 | 0.0572 | 1.950 | 1.000 | 93.3 | 0.0193 | 0.41 |
| E2_UnionGauge | 0.833 | 0.0573 | 1.949 | 1.000 | 93.3 | 0.0193 | 0.40 |

## Displacement cap ranking

| row | cap (m) | pre-free | CPCG pre-free | pre collision frac | applied delta (m) | raw delta (m) | clip scale | pre length (m) | pre curvature |
|---|---|---|---|---|---|---|---|---|---|
| exact_euclidean_union_delta_0.5 | 0.5 | 0.833 | 0.833 | 0.0569 | 0.25 | 1.33 | 0.662 | 93.3 | 0.0191 |
| exact_euclidean_union_delta_1.0 | 1.0 | 0.833 | 0.833 | 0.0498 | 0.47 | 1.33 | 0.784 | 93.3 | 0.0198 |
| exact_euclidean_union_delta_2.0 | 2.0 | 0.875 | 0.833 | 0.0357 | 0.81 | 1.33 | 0.920 | 93.3 | 0.0213 |
| exact_euclidean_union_delta_4.0 | 4.0 | 0.917 | 0.833 | 0.0336 | 1.01 | 1.33 | 0.970 | 93.2 | 0.0218 |
| exact_euclidean_union_delta_inf | null | 0.917 | 0.833 | 0.0325 | 1.33 | 1.33 | 1.000 | 93.1 | 0.0226 |
