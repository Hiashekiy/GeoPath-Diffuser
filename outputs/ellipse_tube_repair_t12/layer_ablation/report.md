# Stage layer_ablation

- samples: 420 (unique maps 15), seeds [0, 1, 2]
- groups: F0_CPCG_convex_QP, F1_Ellipse_convexpack_QP, F2_Ellipse_noconvex_QP, F3_Ellipse_noconvex_noQP
- elapsed: 3037.0 s

## Aggregate (QP pre vs post)

| group | n | pre free | post free | pre coll | post coll | pre minclr (m) | pre length (m) | pre curv | QP corr max (m) | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| F0_CPCG_convex_QP | 1260 | 0.565 | 1.000 | 0.1344 | 0.0000 | -1.127 | 111.0 | 0.0354 | 4.438 | 1.000 |
| F1_Ellipse_convexpack_QP | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.893 | 110.9 | 0.0356 | 4.176 | 1.000 |
| F2_Ellipse_noconvex_QP | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.893 | 110.9 | 0.0356 | 4.176 | 1.000 |
| F3_Ellipse_noconvex_noQP | 1260 | 0.637 | 0.637 | 0.1124 | 0.1124 | -0.893 | 110.9 | 0.0356 | 0.000 | 1.000 |
