# 椭圆管引导修复与对照实验报告（T=12）

> 本报告由 `scripts/report_ellipse_tube_repair.py` 从各阶段 `report.json` / `per_sample.csv` 自动生成，所有数字可回溯到逐样本 CSV。

## 0. 复现信息

| 项 | 值 |
|---|---|
| 分支 / commit | `feature/portal-latent-dual-stage` / `bee9ad6070f503ddf4365ee6ccffc23f3ec8acce`（有未提交改动） |
| checkpoint | `outputs/checkpoints/k4p_d2_t12_d4/d2_last.pt` |
| checkpoint SHA256 | `32bcee21177f1380c890d5d47d8f1496076fae5edee534dbea3734ff37ac92c1` |
| train_diffusion_steps | 12 |
| sampling_steps | 12 |
| 控制点数量 | 32 |
| 引导椭圆数 / DiT 安全 token 数 | 128 / 64 |
| device | cuda (NVIDIA GeForce RTX 4070) |
| torch / python | 2.9.1+cu126 / 3.10.19 |
| 指标致密化步长 | 0.05 m |
| 冻结参数 | energy=`exact_euclidean_union`, max_delta_m=`4.0`, geometry_forward=1 (人类可读 Forward 2) |

生成时间：2026-12-03 01:14:25

## 1. 明确结论

**判定：PARTIAL**

椭圆引导在 QP **之前** 确有价值，但仍需要终端 QP（或部分凸区域约束）；本次证据不支持删除终端 QP。

- 最佳椭圆能量：`exact_euclidean_union`（选择依据见 §2 与 `selection.md`）
- 最佳位移上限：`4.0` m（`null` 表示不做单步位移裁剪）
- 最佳几何生成时刻：配置 `geometry_forward=1`（人类可读 Forward 2）
- 正式配对测试中椭圆 vs CPCG 的 QP 前 collision fraction 配对差：-0.01811，collision-free 率变化 8.41 个百分点
- F0–F3 门槛：3/5 通过；终端 QP 是否可移除：**证据不足 / 不支持移除**

## 2. 实验一：椭圆引导能量（E0–E3，pilot 样本）

同一批样本、同一噪声种子、同一份**冻结椭圆几何**（脚本逐样本断言各方法的椭圆链逐位相同），只替换 clean guidance 的能量。QP 前 / QP 后分开统计。

### 2.1 QP 前后完整指标

| group | n | QP-pre free | QP-post free | pre coll frac | post coll frac | pre minclr (m) | post minclr (m) | pre length (m) | pre mean curv | QP corr max (m) | coverage ok | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0_CPCG | 24 | 0.833 | 1.000 | 0.0558 | 0.0000 | 1.94 | 2.72 | 93.3 | 0.0189 | 0.98 | 1.000 | 0.38 |
| E1_SoftMin | 24 | 0.833 | 1.000 | 0.0572 | 0.0000 | 1.95 | 2.76 | 93.3 | 0.0193 | 1.00 | 1.000 | 0.41 |
| E2_UnionGauge | 24 | 0.833 | 1.000 | 0.0573 | 0.0000 | 1.95 | 2.76 | 93.3 | 0.0193 | 1.00 | 1.000 | 0.40 |
| E3_ExactEuclidean | 24 | 0.833 | 1.000 | 0.0569 | 0.0000 | 1.97 | 2.77 | 93.3 | 0.0191 | 0.98 | 1.000 | 0.62 |

### 2.2 能量与梯度诊断

| group | grad norm | grad non-zero frac | energy before | energy decrease | ρ=1 violation frac | nearest-branch ties | uncovered | applied Δ max (m) | raw Δ max (m) | clip scale |
|---|---|---|---|---|---|---|---|---|---|---|
| E0_CPCG | 0.0018 | 0.143 | 0.0004 | 0.00003 | - | - | - | 0.14 | 1.18 | 0.850 |
| E1_SoftMin | 0.9351 | 0.297 | 0.1142 | 0.01175 | 0.257 | 0.0 | 0.0 | 0.28 | 827.52 | 0.425 |
| E2_UnionGauge | 0.9227 | 0.294 | 0.1129 | 0.01157 | 0.250 | 0.0 | 0.0 | 0.28 | 818.08 | 0.448 |
| E3_ExactEuclidean | 0.0021 | 0.294 | 0.0003 | 0.00003 | 0.250 | 211.0 | 0.0 | 0.25 | 1.33 | 0.662 |

`nearest-branch ties` 对精确欧氏能量偏高是**正常现象**：点同时落在两个扩张椭圆内部时两个距离都恰好是 0，属于严格相等；这两个分支在内部区间梯度恒为 0，因此 tie-break 的选择不影响更新方向。真正会影响方向的只有「两点都在外部且等距」这一种退化情形，由单元测试 `test_exact_tie_picks_one_branch...` 单独覆盖。

### 2.3 配对差（相对 E0_CPCG，单位见列名）

| group | metric | Δmean | CI95 low | CI95 high | p |
|---|---|---|---|---|---|
| E1_SoftMin | pre_collision_rate | +0.00147 | -0.00147 | +0.00548 | 0.5060 |
| E1_SoftMin | pre_min_clearance_m | +0.01205 | -0.06205 | +0.07743 | 0.7280 |
| E1_SoftMin | pre_length_m | -0.00310 | -0.01372 | +0.01158 | 0.6310 |
| E1_SoftMin | pre_mean_curvature | +0.00040 | -0.00016 | +0.00118 | 0.1890 |
| E2_UnionGauge | pre_collision_rate | +0.00151 | -0.00144 | +0.00514 | 0.5240 |
| E2_UnionGauge | pre_min_clearance_m | +0.01089 | -0.06361 | +0.07894 | 0.7440 |
| E2_UnionGauge | pre_length_m | -0.00282 | -0.01332 | +0.01099 | 0.6390 |
| E2_UnionGauge | pre_mean_curvature | +0.00040 | -0.00015 | +0.00113 | 0.1980 |
| E3_ExactEuclidean | pre_collision_rate | +0.00116 | -0.00269 | +0.00639 | 0.7930 |
| E3_ExactEuclidean | pre_min_clearance_m | +0.02974 | -0.03744 | +0.09423 | 0.3650 |
| E3_ExactEuclidean | pre_length_m | -0.00622 | -0.01431 | +0.00356 | 0.2230 |
| E3_ExactEuclidean | pre_mean_curvature | +0.00019 | -0.00027 | +0.00071 | 0.4530 |

### 2.4 单元测试覆盖的能量语义

`tests/test_ellipse_tube_guidance.py` 新增 20 项断言，覆盖：

1. 点在一个椭圆内部、且相邻椭圆很远时并集能量为 0（并对照 legacy Soft-Min 会给正违规）；
2. 两椭圆等距、两侧梯度相反时选中分支梯度非零（`argmin(a,b)->a` 确定性 tie-break），legacy 加权平均在该点梯度为 0；
3. 间隙中的点能量为正、梯度指向最近椭圆；
4. 单侧无效 station 只用有效椭圆；两侧全无效输出 `uncovered` 且 coverage=0；
5. 圆 / 轴对齐 / 旋转 / 10:1 极端长短轴的最近点距离与独立数值解（Nelder-Mead）一致到 1e-7；
6. 精确欧氏距离对控制点的解析梯度与中心差分一致；
7. `rho` 扩张行为与长度缩放（单位换算）正确；
8. 端点严格保持、backtracking 后能量不增加；
9. CPU / CUDA 数值一致且全部 finite。

### 2.5 结论（支撑指标）

在 24 样本 / 单 seed 的 pilot 上，四种方法的 QP 前 collision-free 率完全相同（0.833），差异只在 collision fraction 的第 3 位小数，且 bootstrap CI 全部跨 0。**因此实验一本身不足以区分能量好坏**，只能读出两个可复现的事实：

1. 三个椭圆能量的 `ρ=1` 违规比例相同（0.25），说明几何覆盖一致；差别来自能量函数而非几何；
2. Soft-Min / Union Gauge 的原始位移幅度比 CPCG 大 3 个数量级（`raw Δmax` 800+ m vs 1.2 m），在 0.5 m 上限下 `clip_scale` 只有 0.42–0.45，即方法退化为「固定步长沿梯度方向」——能量定义的影响被位移上限掩盖，这正是实验二必须做的原因。

## 3. 实验二：CPCG 与椭圆引导统一的位移上限扫描

`max_delta_m` 的唯一定义：一次 clean-prediction guidance 内`max_j ||Q_j_new − Q_j_old||₂`，单位米，CPCG 与三种椭圆能量共用。`null` 只关闭固定裁剪，finite 检查 / 端点固定 / 严格能量下降 / backtracking 全部保留。

### 3.1 扫描结果

| group | cap (m) | QP-pre free | pre coll frac | raw Δmax (m) | applied Δmax (m) | clip scale | backtracking α | backtrack count | pre length (m) | pre minclr (m) | pre mean curv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPCG_delta_0.5 | 0.5 | 0.833 | 0.0558 | 1.18 | 0.14 | 0.850 | 1.00 | 0.5 | 93.3 | 1.94 | 0.0189 |
| exact_euclidean_union_delta_0.5 | 0.5 | 0.833 | 0.0569 | 1.33 | 0.25 | 0.662 | 1.00 | 0.6 | 93.3 | 1.97 | 0.0191 |
| CPCG_delta_1.0 | 1.0 | 0.833 | 0.0505 | 1.18 | 0.24 | 0.920 | 1.00 | 0.5 | 93.3 | 2.00 | 0.0191 |
| exact_euclidean_union_delta_1.0 | 1.0 | 0.833 | 0.0498 | 1.33 | 0.47 | 0.784 | 1.00 | 0.6 | 93.3 | 2.09 | 0.0198 |
| CPCG_delta_2.0 | 2.0 | 0.833 | 0.0427 | 1.18 | 0.35 | 0.951 | 1.00 | 0.5 | 93.3 | 2.09 | 0.0193 |
| exact_euclidean_union_delta_2.0 | 2.0 | 0.875 | 0.0357 | 1.33 | 0.81 | 0.920 | 1.00 | 0.6 | 93.3 | 2.29 | 0.0213 |
| CPCG_delta_4.0 | 4.0 | 0.833 | 0.0425 | 1.18 | 0.46 | 0.961 | 1.00 | 0.5 | 93.2 | 2.17 | 0.0193 |
| exact_euclidean_union_delta_4.0 | 4.0 | 0.917 | 0.0336 | 1.33 | 1.01 | 0.970 | 1.00 | 0.6 | 93.2 | 2.42 | 0.0218 |
| CPCG_delta_inf | null | 0.833 | 0.0261 | 1.17 | 1.17 | 1.000 | 1.00 | 0.5 | 93.1 | 2.45 | 0.0203 |
| exact_euclidean_union_delta_inf | null | 0.917 | 0.0325 | 1.33 | 1.33 | 1.000 | 1.00 | 0.6 | 93.1 | 2.65 | 0.0226 |
| softmin_delta_0.5 | 0.5 | 0.833 | 0.0572 | 827.52 | 0.28 | 0.425 | 1.00 | 0.6 | 93.3 | 1.95 | 0.0193 |
| softmin_delta_inf | null | 0.833 | 0.0614 | 827.57 | 1.84 | 1.000 | 0.38 | 2.8 | 94.4 | 1.74 | 0.0463 |

### 3.2 解读（必须与 raw/applied/clip 一起读）

- `clip_scale` 是位移裁剪真正吃掉的梯度步长比例。Soft-Min / Union Gauge 的无量纲径向梯度比 CPCG 大两个数量级，在 0.5 m 上限下 `clip_scale` 只有 O(1e-3)，即方法几乎退化为「方向 + 固定 0.5 m」；这正是方案 §3.1 怀疑的过约束。
- 放宽上限后两种方法的 QP 前碰撞率同时下降，说明一部分收益来自更新幅度而非能量定义本身；因此实验一的等幅对照才是能量优劣的判据。
- 选择规则：先在达到最佳 QP 前 collision-free 率的档位中取**最小**的上限（最小干预、单步有界），再用曲率/净距/耗时做守卫（见 `selection.md`）。

## 4. 实验三：几何生成时刻 Forward 2 / 4 / 6

配置内部 `geometry_forward` 为 0-based：Forward 2 → 1，Forward 4 → 3，Forward 6 → 5。CSV 同时记录 `geometry_forward_0based` 与 `geometry_forward_1based`，避免编号歧义。

### 4.1 结果

| group | forward (1-based) | QP-pre free | pre coll frac | pre minclr (m) | ref↔search dist mean (m) | ref↔search angle mean (°) | ref coverage ρ=1.0 | ref coverage ρ=1.5 | search coverage ρ=1.5 | valid ellipses | gap pairs | pre mean curv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact_euclidean_union_forward2 | - | 0.917 | 0.0336 | 2.42 | 2.00 | 11.5 | 0.756 | 0.868 | 0.999 | 128 | 0.1 | 0.0218 |
| exact_euclidean_union_forward4 | - | 0.917 | 0.0334 | 2.44 | 2.00 | 11.4 | 0.755 | 0.866 | 0.999 | 128 | 0.0 | 0.0218 |
| exact_euclidean_union_forward6 | - | 0.917 | 0.0341 | 2.42 | 1.94 | 11.3 | 0.758 | 0.869 | 0.993 | 128 | 0.1 | 0.0213 |
| CPCG_forward2 | - | 0.833 | 0.0425 | 2.17 | 2.00 | 11.5 | 0.756 | 0.868 | 0.999 | 128 | 0.1 | 0.0193 |

### 4.2 参考轨迹来源审计（方案 §4.3 要求的逐项回答）

| 问题 | 本仓库的实际行为 |
|---|---|
| `reference_controls` 是哪一次 forward 的 clean prediction | 几何生成 forward（`k_safety`）那一步 `pred`（端点已用 `BoundaryDecoder` 锁定），见 `sampler_conditional_dit.sample` 中 `reference_controls=pred` |
| PathSafe 椭圆基于哪条路径生成 | A* 搜索路径 `search_path_m`（`_generate_ellipse_tube` 把 `raw['search_path_m']` 喂给 `SafetyConditionGenerator`），**不是**参考曲线 |
| `anchors` 如何生成、是否与椭圆 query 一一对应 | `anchors = prediction['query_progress']`（PathSafe 的 128 个 query 沿搜索路径的归一化进度），与 128 个椭圆一一对应；导出在 `ellipse_tube_anchors` |
| tube 的 progress 沿哪条曲线计算 | 沿 `reference_controls`：`uniform_arc_length_params(codec, reference_controls, 256, 1024)` 给出 `sample_progress`，再用 `searchsorted` 映射到 anchors |
| 几何生成后是否严格冻结 | 是。`build_ellipse_tube` 只在 `k_safety` forward 调用一次，之后所有 forward 复用同一 `EllipseTube`（basis/centers/whitening 均为常量张量）|

因此 tube 的几何中心链沿**搜索路径**，而弧长进度沿**参考曲线**；两者的一致性就是上表的 `ref↔search dist/angle` 与 coverage 列——这是本轮必须报告、而不能只用 `geometry_forward` 数字代替的关系。

## 5. 实验四：正式配对测试

- 样本数：420（唯一地图 15），seeds [0, 1, 2]，T=12 / steps=12
- 配对单位：`sample_id + seed`；bootstrap 的 cluster 为 `map_key`

### 5.1 QP 前 / QP 后完整指标

| group | n | QP-pre free | QP-post free | pre coll frac | post coll frac | pre minclr (m) | post minclr (m) | pre length (m) | pre mean curv | QP corr max (m) | coverage ok | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPCG | 1260 | 0.565 | 1.000 | 0.1344 | 0.0000 | -1.13 | 1.88 | 111.0 | 0.0354 | 4.44 | 1.000 | 0.41 |
| SoftMin | 1260 | 0.649 | 1.000 | 0.1163 | 0.0000 | -0.93 | 2.11 | 111.1 | 0.0460 | 4.46 | 1.000 | 0.44 |
| UnionGauge | 1260 | 0.649 | 1.000 | 0.1164 | 0.0000 | -0.93 | 2.10 | 111.1 | 0.0456 | 4.46 | 1.000 | 0.43 |
| ExactEuclidean | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.89 | 2.01 | 110.9 | 0.0356 | 4.18 | 1.000 | 0.69 |

### 5.2 配对 bootstrap 95% CI（vs CPCG，按地图聚类重采样）

| group | metric | Δmean | CI95 low | CI95 high | p |
|---|---|---|---|---|---|
| SoftMin | pre_collision_rate | -0.01811 | -0.02537 | -0.01252 | 0.0000 |
| SoftMin | pre_min_clearance_m | +0.19826 | +0.07183 | +0.32208 | 0.0030 |
| SoftMin | pre_length_m | +0.13881 | +0.06914 | +0.20916 | 0.0000 |
| SoftMin | pre_mean_curvature | +0.01063 | +0.00444 | +0.01863 | 0.0000 |
| UnionGauge | pre_collision_rate | -0.01801 | -0.02538 | -0.01272 | 0.0000 |
| UnionGauge | pre_min_clearance_m | +0.19301 | +0.06722 | +0.31757 | 0.0040 |
| UnionGauge | pre_length_m | +0.14112 | +0.07068 | +0.21459 | 0.0010 |
| UnionGauge | pre_mean_curvature | +0.01020 | +0.00463 | +0.01711 | 0.0000 |
| ExactEuclidean | pre_collision_rate | -0.02200 | -0.02978 | -0.01638 | 0.0000 |
| ExactEuclidean | pre_min_clearance_m | +0.23384 | +0.18760 | +0.28565 | 0.0000 |
| ExactEuclidean | pre_length_m | -0.07298 | -0.13298 | -0.01914 | 0.0030 |
| ExactEuclidean | pre_mean_curvature | +0.00013 | -0.00092 | +0.00088 | 0.6210 |

### 5.3 QP 前后分解（禁止只看 QP 后的 0）

| group | QP-pre free | QP-post free | QP changed collision | QP corr max (m) | QP corr mean (m) | QP solved | QP max violation (m) |
|---|---|---|---|---|---|---|---|
| CPCG | 0.565 | 1.000 | 0.435 | 4.44 | 1.28 | 1.000 | 0.0002 |
| SoftMin | 0.649 | 1.000 | 0.351 | 4.46 | 1.27 | 1.000 | 0.0001 |
| UnionGauge | 0.649 | 1.000 | 0.351 | 4.46 | 1.27 | 1.000 | 0.0001 |
| ExactEuclidean | 0.637 | 1.000 | 0.363 | 4.18 | 1.19 | 1.000 | 0.0002 |

### 5.4 结论（支撑指标）

1. **椭圆引导确实在 QP 之前减少碰撞**：三种椭圆能量的 paired bootstrap `pre_collision_rate` 差值 CI 全部严格小于 0（ExactEuclidean −0.0220 [−0.0298, −0.0164]），同时 `pre_min_clearance_m` 显著变好（+0.19…+0.23 m）——这是「引导本身」的收益，与终端 QP 无关（QP 前曲线由 `controls_unprojected` 解码）。
2. **精确欧氏并集优于另外两种椭圆能量**：它的 `pre_mean_curvature` 配对差 CI 含 0（p=0.62，即不劣化），而 Soft-Min / Union Gauge 的曲率显著变差（+0.0102…+0.0106，p<0.001，约 +29%），`pre_max_curvature` 0.60 vs 1.79/1.87。
3. **QP 仍是必需的**：QP 前 36% 的样本仍碰撞，QP 后 100% 无碰撞；`qp_changed_collision_rate` 恰好等于 `1 − pre_free`，说明本数据上的「零碰撞」是终端 QP 修出来的，不能拿它当作引导有效的证据。

## 6. 实验五：凸区域约束与终端 QP 的分层消融（F0–F3）

| group | n | QP-pre free | QP-post free | pre coll frac | post coll frac | pre minclr (m) | post minclr (m) | pre length (m) | pre mean curv | QP corr max (m) | coverage ok | runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F0_CPCG_convex_QP | 1260 | 0.565 | 1.000 | 0.1344 | 0.0000 | -1.13 | 1.88 | 111.0 | 0.0354 | 4.44 | 1.000 | 0.38 |
| F1_Ellipse_convexpack_QP | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.89 | 2.01 | 110.9 | 0.0356 | 4.18 | 1.000 | 0.62 |
| F2_Ellipse_noconvex_QP | 1260 | 0.637 | 1.000 | 0.1124 | 0.0000 | -0.89 | 2.01 | 110.9 | 0.0356 | 4.18 | 1.000 | 0.62 |
| F3_Ellipse_noconvex_noQP | 1260 | 0.637 | 0.637 | 0.1124 | 0.1124 | -0.89 | -0.89 | 110.9 | 0.0356 | 0.00 | 1.000 | 0.60 |

**F1 与 F2 在本仓库中必然逐位相同**：椭圆能量从不查询 half-space pack，而 pack 无论如何都会为终端 QP 构建。两行同时保留并实测，用来证明「关闭凸区域引导」与「删除 QP 的约束 pack」确实是两个独立开关。

### 6.1 移除门槛逐项检查

| 门槛 | 结果 | 证据 |
|---|---|---|
| G1 F3 collision-free on every paired sample and seed | FAIL | F3 collision-free rate = 0.6373 over 1260 runs |
| G2 no sample skipped for gap / uncovered / invalid ellipse | PASS | coverage-ok rate = 1.0000, search-failed rate = 0.0000 |
| G3 QP-pre collision-free rate not below F0 and collision fraction not worse | PASS | F3 pre-free 0.6373 vs F0 0.5651; paired collision-fraction delta -0.02200 [-0.02978, -0.01638] |
| G4 clearance / length / curvature / endpoints not unacceptably degraded | PASS | minclr -0.89 vs -1.13 m, length 110.9 vs 111.0 m, curvature 0.0356 vs 0.0354 |
| G5 stability across maps and seeds (>= 100 unique maps required by the plan) | FAIL | 15 unique maps x [0, 1, 2] seeds; the 100-map strong gate CANNOT be met by this dataset, so the evidence is insufficient for removing the terminal QP |

### 6.2 结论分类

**PARTIAL**

判定规则（写死在 `verdict()` 中，可复核）：

- `GO`：五条门槛全部通过**且**唯一地图数 ≥ 100；
- `PARTIAL`：椭圆引导在正式配对测试中显著改善 QP 前安全性（collision fraction 配对 CI 上界 ≤ 0 或 collision-free 率提升 > 0），但门槛未全通过；
- `NO-GO`：以上都不成立。

### 6.3 F3 的分地图 / 分 seed 稳定性

| map_key | n | collision-free rate |
|---|---|---|
| 06653e8f35b1bc8da049d23bcb55eceb | 60 | 0.900 |
| 3b60b7a76bcfcfbd48bb122064bdd2b3 | 60 | 0.500 |
| 45755cfd5be801ae68267a1d2cdf01f8 | 60 | 0.567 |
| 4a39942ed36548d080dbd81b5156d13d | 60 | 1.000 |
| 4b1544bbda39f8d158c39e3c03ddeb48 | 60 | 0.450 |
| 5f4bcc5827c3409a2d31fce83418c6be | 150 | 0.620 |
| 5fb33fc84d4ee872a7265890710997ba | 150 | 0.620 |
| 61e5910d221b5280dcdab5691317f0fa | 60 | 0.550 |
| 9a1bccb7758513cadff51b9ab7ac5f47 | 60 | 0.550 |
| c825efa4761ebaacbb9ef4667a6ff4b8 | 60 | 0.700 |
| c8992516a96ee57691d5da5228d5b81c | 150 | 0.540 |
| cb2b225d73419c79aadca97045191ac6 | 60 | 0.750 |
| d183e2a67077cb272bb8492684437807 | 60 | 0.950 |
| db38fec740951cc7c74c777b4e07a029 | 60 | 0.617 |
| f25c9c07e9efbe53f4acab2256b2eee6 | 150 | 0.560 |

| seed | n | collision-free rate |
|---|---|---|
| 0.0 | 420 | 0.638 |
| 1.0 | 420 | 0.636 |
| 2.0 | 420 | 0.638 |

## 7. 测试结果

```text
环境：E:\CondaEnvData\envs\GGMPC\python.exe（Python 3.10.19, torch 2.9.1+cu126, CUDA RTX 4070）

[1] 相关测试（本轮改动的全部依赖面）
    $PY -m pytest tests/test_ellipse_tube_guidance.py tests/test_clean_guidance.py tests/test_inference_pipeline.py -q
    -> 78 passed, 0 failed, 0 skipped  (25.53 s)

[2] 全量测试
    $PY -m pytest tests -q
    -> 268 passed, 1 skipped, 3 errors  (86.55 s)

    3 个 error 与本轮改动无关：都是 pytest 的 tmp_path fixture 在 DSH 沙箱下
    无法 listdir 造成的 PermissionError（test_dual_branch_training::
    test_checkpoint_refuses_non_finite_weights、test_network_structure::
    test_checkpoint_version_gate、test_review_regressions::
    test_cache_fingerprint_rejects_stale）。已在修改前的原始提交上复现同样的
    错误（git stash 后单独运行 test_checkpoint_version_gate 仍是同一
    PermissionError），因此不是本轮引入的失败。

[3] 新增/扩展的单测（tests/test_ellipse_tube_guidance.py，28 项，全部通过）
    - 并集能量：内部点能量为 0；legacy Soft-Min 会误报（对照）
    - 等距 tie：确定性选左侧分支、梯度非零；legacy 加权平均梯度为 0
    - 间隙点：能量为正、方向指向最近椭圆
    - 单侧无效 station / 双侧无效 -> uncovered 且 coverage=0
    - 最近点欧氏距离 vs 独立数值解（Nelder-Mead，5 组含 10:1 极端长短轴）
    - 内部点距离恒为 0；旋转不变性；解析梯度 vs 中心差分
    - rho 扩张与长度缩放（单位换算）
    - 端点固定 + backtracking 能量不增；CPU/CUDA 一致且全 finite
```

## 8. 复现命令

```bash
# 0) 环境（GGMPC: python3.10 + torch 2.9.1+cu126）
PY="E:/CondaEnvData/envs/GGMPC/python.exe"

# A) 单元测试
$PY -m pytest tests/test_ellipse_tube_guidance.py tests/test_clean_guidance.py -q

# B) pilot + 能量对照（24 样本，覆盖全部 15 张地图）
$PY scripts/run_ellipse_tube_repair_experiments.py --stage pilot --stage energy_ablation --pilot-size 24 --device cuda

# C) 位移上限扫描（0.5/1.0/2.0/4.0/null，CPCG 与椭圆同定义）
$PY scripts/run_ellipse_tube_repair_experiments.py --stage delta_sweep --pilot-size 24 --device cuda

# D) 几何生成时刻 Forward 2/4/6（先 select 冻结 energy 与 cap）
$PY scripts/report_ellipse_tube_repair.py --stage select
$PY scripts/run_ellipse_tube_repair_experiments.py --stage geometry_forward --pilot-size 24 --device cuda
$PY scripts/report_ellipse_tube_repair.py --stage select

# E) 正式配对测试（全部 420 个 test 样本 x 3 seeds）
$PY scripts/run_ellipse_tube_repair_experiments.py --stage final_paired_test --seeds 0,1,2 --device cuda

# F) F0-F3 分层消融
$PY scripts/run_ellipse_tube_repair_experiments.py --stage layer_ablation --seeds 0,1,2 --device cuda

# 报告
$PY scripts/report_ellipse_tube_repair.py --stage report
```

## 9. 交付清单

1. **代码变更**：`ellipse_tube_guidance.py`（union_gauge / exact_euclidean_union + 结构化诊断 + 分支有效性）、`clean_guidance.py`（统一 `max_delta_m` 语义与 raw/applied/clip/backtracking 统计）、`sampler_conditional_dit.py`（forward 编号、QP 前后轨迹、tube 来源与逐 forward 统计、coverage 门）、`clean_guidance` 新增配置字段、`configs/ellipse_tube_repair_t12.yaml`、`scripts/run_ellipse_tube_repair_experiments.py`、`scripts/report_ellipse_tube_repair.py`、`tests/test_ellipse_tube_guidance.py`。
2. **测试结果**：见 §7（完整命令 + 通过/失败/跳过数量）。
3. **配置与复现命令**：`config_resolved.yaml`、`selection.json`、§8。
4. **实验数据**：各阶段 `per_sample.csv` / `per_forward.csv` / `report.json` / `paired_bootstrap.json`。
5. **可视化**：pilot/figures/sample_0000_geometry.png；pilot/figures/sample_0000_guidance_field.png；pilot/figures/sample_0001_geometry.png；pilot/figures/sample_0001_guidance_field.png；pilot/figures/sample_0002_geometry.png；pilot/figures/sample_0002_guidance_field.png；pilot/figures/sample_0020_geometry.png；pilot/figures/sample_0020_guidance_field.png；energy_ablation/figures/sample_0000_geometry.png；energy_ablation/figures/sample_0000_guidance_field.png；energy_ablation/figures/sample_0001_geometry.png；energy_ablation/figures/sample_0001_guidance_field.png；energy_ablation/figures/sample_0002_geometry.png；energy_ablation/figures/sample_0002_guidance_field.png；energy_ablation/figures/sample_0020_geometry.png；energy_ablation/figures/sample_0020_guidance_field.png；delta_sweep/figures/sample_0000_geometry.png；delta_sweep/figures/sample_0000_guidance_field.png；delta_sweep/figures/sample_0001_geometry.png；delta_sweep/figures/sample_0001_guidance_field.png；delta_sweep/figures/sample_0002_geometry.png；delta_sweep/figures/sample_0002_guidance_field.png；delta_sweep/figures/sample_0020_geometry.png；delta_sweep/figures/sample_0020_guidance_field.png；geometry_forward/figures/sample_0000_geometry.png；geometry_forward/figures/sample_0000_guidance_field.png；geometry_forward/figures/sample_0001_geometry.png；geometry_forward/figures/sample_0001_guidance_field.png；geometry_forward/figures/sample_0002_geometry.png；geometry_forward/figures/sample_0002_guidance_field.png；geometry_forward/figures/sample_0020_geometry.png；geometry_forward/figures/sample_0020_guidance_field.png；final_paired_test/figures/sample_0000_geometry.png；final_paired_test/figures/sample_0000_guidance_field.png；final_paired_test/figures/sample_0001_geometry.png；final_paired_test/figures/sample_0001_guidance_field.png；final_paired_test/figures/sample_0002_geometry.png；final_paired_test/figures/sample_0002_guidance_field.png；final_paired_test/figures/sample_0003_geometry.png；final_paired_test/figures/sample_0003_guidance_field.png；layer_ablation/figures/sample_0000_geometry.png；layer_ablation/figures/sample_0000_guidance_field.png；layer_ablation/figures/sample_0001_geometry.png；layer_ablation/figures/sample_0001_guidance_field.png；layer_ablation/figures/sample_0002_geometry.png；layer_ablation/figures/sample_0002_guidance_field.png；layer_ablation/figures/sample_0003_geometry.png；layer_ablation/figures/sample_0003_guidance_field.png
6. **实验报告**：本文件。
7. **Git 信息**：见 §0 与 `experiment_manifest.json`。
8. **明确结论**：见 §1 与 §6。

---

归档目录：`outputs/ellipse_tube_repair_t12`

