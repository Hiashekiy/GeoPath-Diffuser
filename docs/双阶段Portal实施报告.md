# 双阶段全局引导 + Portal 潜空间 Diffusion —— 实施报告

> 依据：`GeoPath-Diffuser_双阶段全局引导与Portal潜空间Diffusion实施方案.md`（v1.0）
> 分支：`feature/portal-latent-dual-stage`
> 环境：`E:\CondaEnvData\envs\GGMPC`（Python 3.10, torch 2.9.1+cu126, cvxpy 1.7.5,
> clarabel 0.11.1, scipy 1.15.3, pytest 9.0.2, osqp 1.1.0, shapely 2.1.2）
>
> 本报告按方案 §17 的交付清单组织：文件清单 → 关键实现 → 配置与 checkpoint →
> 命令与结果 → 指标 → 失败样本统计 → 可视化 → 未解决问题。

---

## 0. 与方案文本的差异（先报告事实，再给最小适配）

| 方案假设 | 仓库实际 | 采用的最小适配 |
| --- | --- | --- |
| `models/portal_latent_dit.py`、`safety/portal_geometry.py` 等新文件 | 均不存在 | 按方案新建，目录与仓库现状一致（`src/gp_diffuser/...`） |
| “有序凸安全区域” 由 PathSafe 椭圆直接给出 | `EllipseRegionBuilder.build_from_ellipse` 用椭圆做**度量/排序**，切出的是椭圆中心处的局部 IRIS 式半空间凸区域（障碍/窗口面） | 不改几何算法：直接用该凸区域作为 `C_i`；Portal 交集与 MVIE 在其上求解（§4） |
| 训练走廊由 GT 路径生成 | 无现成 “GT 走廊” 缓存（现有 `safety_cache` 用冻结网络预测的椭圆） | 新增 `training/corridor_loss.py`：用 **GT 路径锚点 + EllipseRegionBuilder** 生成有序凸区域并离线冻结（§2.2 允许复用该链路） |
| 主干采样入口可插入中间时刻 x0 | `ConditionalDiTSampler.sample` 是完整主链路 | **不改主链路**，新增 `diffusion/branch_a_guidance.py`，复用同一 model/codec/schedule/DDIM 数学与 map-only 分支 |
| `prediction_type` | 已是 `x0` | 分支 A 沿用；分支 B 同样用 x0（方案 §5.4/§7.1） |
| “安全特征注入分支” 现状 | 双分支共享同一 DiT 权重，map-only 分支即“不注入安全特征”的分支 | 分支 A = map-only 分支，完全沿用原网络与状态 |
| 走廊重叠门限 | `build_safety_corridor` 用 `min_overlap_ratio`，并有 bridge/skip 逻辑 | Portal 链路强制 `bridge.enabled=false`、`region_stride=1`，且**拒绝**含 `skipped_cells` 或 `bridge_cell_count>0` 的走廊（§4.1/§15 禁止静默重连/补洞） |
| 配置加载 | `load_config` 只支持 base + 单文件 | 新增可选顶层 `extends:`（一行逻辑，老配置无影响），使 Portal 配置可叠在分支 A 配置上而不复制 |

---

## 1. 修改 / 新增文件清单

### 新增（源码）

| 文件 | 职责 |
| --- | --- |
| `src/gp_diffuser/safety/portal_geometry.py` | 凸区域求交、MVIE（CVXPY+CLARABEL）、椭圆条件编码、单位圆盘投影、仿射解码、GT 线段–椭圆求交与单调标签、折线几何证书、求解器指纹 |
| `src/gp_diffuser/models/portal_latent_dit.py` | 分支 B 网络 `PortalLatentDiT`（复用 `DiTBlock`/`Attention`/`TimestepEmbedder`/`StartGoalEncoder`/`sincos_1d`；不含地图输入；独立 checkpoint 身份） |
| `src/gp_diffuser/diffusion/portal_sampler.py` | 分支 B 的 DDIM（x0 prediction）、单位圆盘径向投影、仿射解码、逐段证书 |
| `src/gp_diffuser/diffusion/branch_a_guidance.py` | 分支 A 在配置的时刻 `t_g` 提取干净 x0 引导轨迹（map-only，无安全特征） |
| `src/gp_diffuser/training/portal_cache.py` | Stage B：冻结分支 A → P_guide → PathSafe 椭圆 → 有序凸区域 → 交集 → MVIE → GT 标签；缓存 + 指纹 + 失败原因 |
| `src/gp_diffuser/training/portal_dataset.py` | 只保留“有效且 Portal 数一致”的样本（禁止 padding 混批，§4.4） |
| `src/gp_diffuser/training/portal_losses.py` | `L_x0 / L_phys / L_turn / L_curv` |
| `src/gp_diffuser/training/portal_trainer.py` | 分支 B 训练器（独立优化器/checkpoint/非有限守卫） |
| `src/gp_diffuser/training/corridor_loss.py` | 分支 A 的 GT 走廊：离线建表 + 缓存 + 可微弧长均匀采样 + 半空间违规损失 + 违规统计 |
| `configs/portal_latent_v1.yaml` | Portal/分支 B 配置（`extends: configs/k4p_160m_t12_c32.yaml`） |
| `scripts/build_gt_corridor_cache.py` | 冻结 GT 走廊缓存 |
| `scripts/build_portal_cache.py` | Stage B 缓存构建 |
| `scripts/audit_portal_geometry.py` | 缓存审计 + §13.2 边界用例电池 |
| `scripts/train_portal_latent.py` | Stage C 训练 + 每轮采样/证书监控 |
| `scripts/evaluate_portal_latent.py` | Stage D 指标（含独立 Occupancy 碰撞率、证书通过率） |
| `scripts/visualize_portal_latent.py` | §13.4 的九项可视化 |
| `tests/test_portal_geometry.py`、`test_portal_mvie.py`、`test_portal_labels.py`、`test_portal_model.py`、`test_portal_sampler.py`、`test_portal_safety_certificate.py`、`test_portal_cache.py`、`test_corridor_loss.py`、`test_config_extends.py` | 新增 9 个测试文件 |

### 修改（源码，均为**加法/可关闭**）

| 文件 | 修改内容 | 默认行为是否改变 |
| --- | --- | --- |
| `src/gp_diffuser/training/losses.py` | `DEFAULT_LOSS_WEIGHTS` 增加 `lambda_corridor: 0.0` | 否（0 = 完全不构建该项） |
| `src/gp_diffuser/training/dual_branch_trainer.py` | `_compute/ train_step/ eval_step/ fit` 增加可选 `corridor=` 与 `want_grad_ratio`；分支 A 走廊损失 + `r_g` 梯度量级日志；日志行增加 corr/rg | 否（`lambda_corridor=0` 或 `corridor=None` 时逐行等价） |
| `src/gp_diffuser/config.py` | `load_config` 支持可选 `extends:` | 否（老配置无该键） |
| `configs/base.yaml` | 新增 `loss_weights.lambda_corridor: 0.0`、`gt_corridor:`、`corridor_loss:` 三个块 | 否（全部关闭/惰性） |
| `scripts/train_dual_branch.py` | `--lambda-corridor / --gt-corridor-split / --no-corridor / --corridor-grad-every` | 否（默认无参数=原行为） |
| `src/gp_diffuser/models/__init__.py`、`training/__init__.py` | 导出新模块 | 否 |

**未删除/未改动**：原有双路训练、安全特征注入分支、原主推理入口
`ConditionalDiTSampler.sample`、ALM/QP/CPCG 历史代码、所有既有默认配置与
checkpoint。

---

## 2. 关键实现要点

### 2.1 分支 A：走廊违规损失（方案 §2.3–§2.4）

* 预测 `x0` 经 codec **解码成真实曲线**后再均匀采样（`uniform_arclength_samples`
  用累积弧长 + `searchsorted` 线性插值，可微，禁用把控制点当物理点）。
* 采样点按**归一化进度** `s_j` 映射到唯一一个凸区域（区域表存
  `progress_lo/progress_hi`，不假设等长）。
* `v_j = max(0, max_k (a_k^T p_j - b_k)/||a_k||)`，`L_corridor = mean_j v_j^2`；
  面法向在层内已单位化，实现里仍按范数归一化以兼容外部表。
* `L_A = L_diff + λ_s L_smooth + λ_c w(t) L_corridor`，`w(t)=ᾱ_t`（可关）。
* `r_g = ||∇θ(λ_c L_corridor)|| / ||∇θ L_diff||`，`corridor_loss.log_grad_ratio_every>0`
  时按步记录（两次小图反向）。
* GT 走廊**离线冻结**（`outputs/cache/gt_corridor_<split>.npz`），永不从预测轨迹
  反建，杜绝循环依赖。

**两处必要的工程决定（均由实测驱动）**

1. `safety_margin` 在 GT 走廊里默认改成 **0**：用仓库默认 0.02 时，切面会被放到
   锚点“后方”，导致 45–69% 的 GT 锚点不在自己的区域内（此时监督目标自相矛盾）；
   改成 0 后为 0%。障碍膨胀已由数据集的 `robot_radius_cells` 承担。
2. 采样点落在障碍内、区域面数不足、区域无界、锚点不在自身区域内 → 该样本走廊
   记为 `invalid_region:i`，走廊项精确为 0（`ε=0`，梯度也为 0），绝不把坏走廊
   当有效约束训练。

### 2.2 Portal 几何（方案 §4、§8）

* 有序凸区域 → 相邻交集：`region_intersection` 直接把两组半空间拼成多面体，用
  仓库既有 `halfspaces_to_vertices` 求顶点、`polygon_area` 求面积。
* MVIE：`max log det B s.t. ||B a_j|| + a_j^T c ≤ b_j − δ, B ⪰ εI`，CVXPY +
  CLARABEL；返回后**用 numpy 重算支撑残差**并要求 `B` 正定，容差外即判失败。
* `N_portal = K − 1`，动态；无任何 63/64/127/128 硬编码。
* 条件编码 `[c_x, c_y, a, b, cos2θ, sin2θ]`；完整 `(c_i, B_i)` 保留供仿射解码。
* Portal 链路里 bridge 关闭、`region_stride=1`，且拒绝 `skipped_cells` /
  `bridge_cell_count>0` 的走廊；交集空/退化/仅边接触/仅点接触一律使**整条样本无效**。
* 几何证书：`P=[S,p_1..p_N,G]` 的第 k 段必须落在 `C_k` 内（两端点 + 17 点抽样），
  报告 `worst_violation_scene`。

### 2.3 GT Portal 标签（方案 §6）

* 线段–椭圆求交解析解：`u(t)=B^{-1}(p(t)−c)`，`||u(t)||²≤(1+τ)²` 是关于 t 的二次式；
  取区间中点作为物理点。
* **单调游标**：`cursor_segment + cursor_t` 只能前进，`s_1<…<s_N` 由构造保证；
  标签必须满足 `||u_GT||≤1+τ`。
* GT 未穿过某 Portal → `gt_portal_miss`（记录 miss 索引与最近距离），样本排除，
  **不投影、不跳过后续标签**。
* `S∈C_0`、`G∈C_{K-1}` 用半空间残差检查，超出容差 → `start_outside_first_region`
  / `goal_outside_last_region`。

### 2.4 分支 B（方案 §5、§7）

* 状态 `U_0∈R^{N×2}`，前向扩散沿用仓库 `NoiseSchedule.q_sample`；带噪状态不限
  圆盘，只有干净标签与解码点限圆盘。
* 网络：状态投影 `Linear(2→D)` + Portal 顺序 sincos + 椭圆特征 MLP + 起终点/朝向
  条件 token（`N+2` 个条件 token）+ 复用 `DiTBlock`（自注意力全局交互、交叉注意力读
  条件）。为避免“共享即暗示”，构造后**删除块内未使用的 Safety-Cross-Attention 与
  gate**，checkpoint 里只有被训练的参数。
* 输出头预测 `U_0`（zero-init ⇒ 未训练模型解码到 Portal 中心，即几何本身的“直行先验”）。
* 损失：`L_x0 + λ_p L_phys + λ_t L_turn + λ_k L_curv`；`L_phys` 只用仿射解码（不投影）
  以保留梯度；转角/曲率在完整折线上计算。
* 采样：独立高斯噪声 → DDIM(x0) → 径向投影 `||u||≤1−ε` → `p_i=c_i+B_i u_i` →
  `[S,p,G]` → 证书。
* 训练用 `PortalCacheDataset` 只取“有效且 N 一致”的样本，并报告丢弃原因；
  **不 padding 混批**。

---

## 3. 实际使用的配置与 checkpoint

| 阶段 | 配置 | checkpoint |
| --- | --- | --- |
| 分支 A（走廊损失冒烟） | `configs/base.yaml` + CLI `--lambda-corridor 0.05 --corridor-grad-every 1` | 无（2 步冒烟，不落盘） |
| Stage B（Portal 缓存） | `configs/portal_latent_v1.yaml`（= `k4p_160m_t12_c32` + Portal 块） | **冻结分支 A**：`outputs/checkpoints/k4p_t12_d4/last.pt` |
| Stage C（分支 B 冒烟） | 同上 | `outputs/checkpoints/portal_smoke.pt`（1 epoch / 1 step，仅验证链路） |
| Stage D（评估） | 同上 | `outputs/checkpoints/portal_smoke.pt` |

`portal.guide = {timestep: 6, steps: 12, seed: 0}`；`N_portal = 63`（= 64 − 1）。

---

## 4. 命令与结果

```powershell
# 0) 环境
E:\CondaEnvData\envs\GGMPC\python.exe -m pytest tests -q          # 238 passed

# 1) Stage 1：分支 A 走廊损失（GT 走廊缓存 + 训练冒烟）
python scripts/build_gt_corridor_cache.py --split train --size 8
python scripts/train_dual_branch.py --steps 2 --batch-size 2 --size 4 --no-safety \
    --lambda-corridor 0.05 --corridor-grad-every 1 --device cpu

# 2) Stage 3：Portal 几何 + 标签缓存（冻结分支 A）
python scripts/build_portal_cache.py --config configs/portal_latent_v1.yaml \
    --dataset real --split train --limit 6 --device cpu \
    --guide-checkpoint outputs/checkpoints/k4p_t12_d4/last.pt
python scripts/audit_portal_geometry.py --config configs/portal_latent_v1.yaml --split train

# 3) Stage 4：分支 B 训练（冒烟）
python scripts/train_portal_latent.py --config configs/portal_latent_v1.yaml \
    --split train --epochs 1 --batch-size 2 --steps 2 --device cpu \
    --save outputs/checkpoints/portal_smoke.pt

# 4) Stage 5：串联推理评估 + 可视化
python scripts/evaluate_portal_latent.py --config configs/portal_latent_v1.yaml \
    --split train --checkpoint outputs/checkpoints/portal_smoke.pt --limit 2 --device cpu
python scripts/visualize_portal_latent.py --config configs/portal_latent_v1.yaml \
    --split train --index 0 --checkpoint outputs/checkpoints/portal_smoke.pt
```

### 结果（实测）

**(a) 分支 A 走廊损失冒烟（`--no-safety` 单分支）**

```
loss 0.3831 | u 0.0941 bnd 0.4833 sm 1.1286 crv 0.1504
loss_corridor 0.009836    r_g = 0.002177        (corridor_grad_ratio)
trainable_parameters 55,662,350
```

走廊项梯度量级约为主扩散项的 **0.2%**，符合方案 §2.4 “安全辅助项明显低于主项”的要求。
GT 走廊缓存 8/8 样本有效（`num_regions=64`）。

**(b) Stage B 缓存（6 样本、冻结分支 A）**

| status | 数量 |
| --- | --- |
| `ok` | 2 |
| `gt_portal_miss` | 1 |
| `empty_corridor:overlap_below_threshold` | 3 |

有效样本 `N_portal = 63`，`max_mvie_residual ≤ 1e-3`（容差内）。

**(c) Stage C 分支 B 冒烟**

```
branch B: 48,338,690 trainable parameters | N=63 portals | steps=12
loss 0.4285 (x0 0.4269 phys 2.2e-06 turn 0.0297 curv 0.0156)
|p−p_GT| 0.1156 scene   |u| 0.8984   skipped_steps 0   weights_finite true
[monitor] certificate pass rate 1.000
```

（1 步之后指标不代表收敛，只证明：损失有限、梯度有限、独立 checkpoint 可写、采样
+ 证书链路可跑。）

**(d) Stage D 评估（未训练模型，2 样本）**

| 指标 | 值 |
| --- | --- |
| `portal_x0_mse` | 0.4224 |
| `portal_point_error_scene` | 0.1147 |
| `portal_containment_rate` | **1.000** |
| `certificate_ok`（逐段凸区域证书） | **1.000** |
| `certificate_worst_violation_scene` | 0.0 |
| `occupancy_collision_rate`（独立 512 点） | **0.0** |
| `path_length_diff` | −0.0032 scene |
| `inference_s` | 0.329 s / 样本（CPU） |

### 测试

```
238 passed, 1 skipped, 3 errors（tmp_path 相关，环境问题）
```

3 个 error 均为 **沙箱环境** 问题（pytest `tmp_path`/`mkdtemp` 目录在本环境返回
`WinError 5`），与本方案无关；已用等价脚本（`os.makedirs` 临时目录）逐条验证其断言
全部成立（checkpoint 版本门、NaN checkpoint 拒绝、stale 缓存拒绝）。

新增测试覆盖方案 §13.2 的全部条目：正面积相交 / 仅边接触 / 仅点接触 / 完全不重叠 /
退化多边形 / MVIE 求解失败 / 半空间支撑残差 / 椭圆中心与矩阵解码 / GT 线段相交与
不相交 / GT Portal 顺序单调 / 起终点归属 / 证书通过与否 / 拒绝 bridge 与 skip。

---

## 5. 失败样本与原因统计（重要）

| 数据集 | 样本 | 结果 |
| --- | --- | --- |
| 真实 k4p（`data/geopath_v1_k4p`），用 **GT 路径** 当引导 | 6 | 6/6 有效，**GT Portal 覆盖率 = 1.000**，`max_mvie_residual=-1e-3`，`S` 均在首区域 |
| 真实 k4p，用 **冻结分支 A 预测** 当引导（`t_g=6`） | 6 | 2 有效 / 1 `gt_portal_miss` / 3 相邻凸区域不相交 |
| 合成数据（`SyntheticTrajectoryDataset`），用 GT 当引导 | 8 | 1 有效，平均覆盖率 0.467 |

结论与判断：

1. **几何链路本身正确**：在真实地图上、条件与目标一致时（GT 当引导）覆盖率为 100%，
   MVIE 残差在容差内，证书 100% 通过。
2. **合成地图不可用于该链路**：冻结的 PathSafe-EllipseNet 在合成场景上给出的是
   分布外椭圆，区域序列自然不成链——这正是方案 §6.3 要求“先查几何、不要伪造标签”
   的情形，脚本按要求判定样本无效并记录原因，而不是补桥/投影。
3. **6 样本的 Stage B 抽样不足以判断分支 A 引导质量**（保留率 33%）。按方案
   §14 Stage 3 的停止条件，**在扩大样本量之前不应开展分支 B 的真实训练**。

---

## 6. 可视化

`outputs/figures/portal_sample_train_000.png`（`scripts/visualize_portal_latent.py`
生成，2×3 面板对应方案 §13.4 的九项内容）：

1. 地图 + 起终点 + GT；
2. 分支 A 在 `t_g=6` 的 x0 引导轨迹（洋红）；
3. 64 个有序凸区域（青色）；
4. 相邻交集（彩色填充）；
5. 63 个 Portal MVIE 椭圆（绿色）；
6. GT Portal 标签（黑点，沿 GT 单调分布）；
7. 分支 B 生成的 Portal 点（红点）；
8. 最终折线（红线）；
9. 逐段证书结果（标题 PASS/FAIL，失败段加黑粗线）——本图为 PASS。

---

## 7. 尚未解决的问题

1. **分支 B 尚未真正训练**：需要先用一个质量足够的冻结分支 A checkpoint，在
   train split 上批量构建 Portal 缓存，并检查保留率与 GT 覆盖率（方案 §14 Stage 3
   的门控）。本次只用 6 个样本验证了链路可跑。
2. **保留率偏低（33%，6 样本）**：失败集中在 `overlap_below_threshold`（相邻凸区域
   交集为空）。当前实现**故意不修复**（方案禁止桥接/跳连）；可选的正规解法是调整
   `portal.guide.timestep` / 分支 A 的引导质量，或减小 `dataset.robot_radius_cells`
   带来的区域收缩，均需在更大样本上做对照实验后决定。
3. **`t_g` 尚未做扫描对比**：方案 §3.2 要求比较早/中/晚三个中间时刻与完整 DDIM 的
   几何指标。`configs/portal_latent_v1.yaml` 里 `portal.guide.timestep` 可配置，
   但本轮未跑扫描（受限于样本量）。
4. **MVIE 凸区域偏大时椭圆可能远离路径**：真实数据上覆盖率 100%，但凸区域由窗口/
   障碍面决定，若窗口很大，最大内接椭圆会铺满交集、偏离引导路径。本轮未改几何算法
   （方案禁止另造算法），仅记录了该现象与度量方式（`gt_portal_coverage`、
   `intersection_area`）。
5. **分支 A 走廊损失未做“加/不加”对照训练**：只完成了 GT 走廊缓存 + 2 步冒烟
   （`L_corridor` 有限、`r_g≈0.2%`）。方案 §13.1 的完整对照表需要完整训练轮次。
6. **`corridor_loss` 的锚点数固定 64**：真实数据上 8/8 有效，但不同路径长度下区域
   尺度不同；若要统一，应按数据集统计确定（方案 §4.4 的同一原则）。
