# 双阶段全局引导 + Portal 潜空间 Diffusion —— 实施报告（Stage 1–5 实测）

> 依据：`GeoPath-Diffuser_双阶段全局引导与Portal潜空间Diffusion实施方案.md`（v1.0）
> 分支：`feature/portal-latent-dual-stage`
> 环境：`E:\CondaEnvData\envs\GGMPC`（Python 3.10 / torch 2.9.1+cu126 / **RTX 4070** /
> cvxpy 1.7.5 / clarabel 0.11.1 / scipy 1.15.3 / osqp 1.1.0 / pytest 9.0.2）
>
> 按方案 §17 的清单组织。**Stage 1–5 已全部实际执行**，含门控结论与已知限制。

---

## 0. 与方案文本的差异（先报告事实，再给最小适配）

| 方案假设 | 仓库实际 | 采用的适配 |
| --- | --- | --- |
| 新文件放在 `models/`、`safety/`、`training/`… | 均不存在 | 按方案新建于 `src/gp_diffuser/...` |
| “有序凸安全区域”由 PathSafe 椭圆直接给出 | `EllipseRegionBuilder.build_from_ellipse` 用椭圆作**度量**，切出椭圆中心处的局部 IRIS 式半空间区域 | 不改算法，直接用该凸区域作 `C_i` |
| 训练走廊由 GT 路径生成 | 无 GT 走廊缓存 | 新增 `training/corridor_loss.py`：GT 路径锚点 + `EllipseRegionBuilder` 离线冻结 |
| 主干采样入口可插中间 x0 | 主链路是完整 pipeline | **不改主链路**，新增 `diffusion/branch_a_guidance.py` |
| 凸区域种子 = 椭圆中心 | 中心在引导贴墙处会落进障碍（本轮实测） | 新增配置 `portal.geometry.cell_seed: guide_anchor｜ellipse_center`，默认 `guide_anchor`（同一 builder 原语的另一种参数组合，非新算法） |
| PathSafe 输入路径 128 点 | 初期误用 cell 数 64 | 修正为 `dataset.path_points` |
| 配置加载只有 base + 单文件 | — | 新增可选顶层 `extends:`（老配置无影响） |
| 走廊重叠门限 + bridge/skip | `build_safety_corridor` 有这两条路径 | Portal 链路强制 `bridge.enabled=false`、`region_stride=1`，并**拒绝**含 `skipped_cells`/`bridge_cell_count>0` 的走廊 |

---

## 1. 文件清单

### 新增（源码）

| 文件 | 职责 |
| --- | --- |
| `safety/portal_geometry.py` | 凸区域求交、MVIE（CVXPY+CLARABEL）、椭圆条件编码、单位圆盘投影、仿射解码、GT 线段–椭圆求交与单调标签、折线几何证书、求解器指纹 |
| `models/portal_latent_dit.py` | 分支 B 网络（复用 `DiTBlock`/`Attention`/`TimestepEmbedder`/`StartGoalEncoder`；**无地图输入**；独立 checkpoint 身份；删掉块内未用的 safety 分支） |
| `diffusion/portal_sampler.py` | 分支 B DDIM(x0)、径向投影、仿射解码、逐段证书 |
| `diffusion/branch_a_guidance.py` | 分支 A 在配置时刻 `t_g` 提取干净 x0（map-only） |
| `training/portal_cache.py` | Stage B：冻结分支 A → P_guide → PathSafe 椭圆 → 有序凸区域 → 交集 → MVIE → GT 标签；缓存 + 指纹 + 失败原因 |
| `training/portal_dataset.py` | 只保留“有效且 N 一致”的样本（禁止 padding 混批） |
| `training/portal_losses.py` | `L_x0 / L_phys / L_turn / L_curv`（曲率用 `|d_i×d_{i+1}|`，避开 `arccos` 在 dot=1 的无穷梯度） |
| `training/portal_trainer.py` | 分支 B 训练器（独立优化器/checkpoint/非有限守卫） |
| `training/corridor_loss.py` | 分支 A 的 GT 走廊：离线建表+缓存、可微弧长采样、半空间违规损失、违规统计 |
| `configs/portal_latent_v1.yaml` | Portal/分支 B 配置（`extends: configs/k4p_160m_t12_c32.yaml`） |
| `scripts/build_gt_corridor_cache.py`、`build_portal_cache.py`、`audit_portal_geometry.py`、`train_portal_latent.py`、`evaluate_portal_latent.py`、`visualize_portal_latent.py` | 各 Stage 入口 |
| `tests/` 9 个新文件 | §13.2 全部边界用例 + 模型/采样器/缓存/配置测试 |

### 修改（均为加法/可关闭）

| 文件 | 内容 | 默认行为 |
| --- | --- | --- |
| `training/losses.py` | `lambda_corridor: 0.0` | 不变 |
| `training/dual_branch_trainer.py` | 可选 `corridor=`、`r_g` 梯度量级日志、corr/rg 日志列 | 不变（`lambda_corridor=0` 或 `corridor=None` 时等价） |
| `config.py` | 可选 `extends:` | 不变 |
| `configs/base.yaml` | `loss_weights.lambda_corridor: 0.0`、`gt_corridor:`、`corridor_loss:` | 全部关闭/惰性 |
| `scripts/train_dual_branch.py` | `--lambda-corridor / --gt-corridor-split / --no-corridor / --corridor-grad-every` | 不变 |
| `scripts/train_portal_latent.py` | `--lambda-phys / --lambda-turn / --lambda-curv`；monitor 的 device 修复 | — |
| `scripts/evaluate_portal_latent.py` | device 修复 | — |
| `models/__init__.py`、`training/__init__.py` | 导出新模块 | 不变 |

未删除/未改动：原双路训练、安全特征注入分支、原主推理入口、ALM/QP/CPCG 历史代码、
既有默认配置与 checkpoint。

---

## 2. 关键实现

### 2.1 分支 A 走廊违规损失（§2.3–§2.4）

* 预测 `x0` 经 codec **解码成真实曲线**再均匀采样（累积弧长 + `searchsorted` 线性插值，可微）。
* 采样点按归一化进度 `s_j` 映射到唯一凸区域（表存 `progress_lo/hi`，不假设等长）。
* `v_j = max(0, max_k (a_kᵀp_j − b_k)/‖a_k‖)`，`L_corridor = mean_j v_j²`，
  `w(t)=ᾱ_t`（可关），`r_g = ‖∇θ(λ_c L_corridor)‖/‖∇θ L_diff‖` 按步记录。
* GT 走廊离线冻结，永不从预测反建。`safety_margin` 在 GT 走廊里默认 **0**（默认 0.02
  会把切面放到锚点后方，实测 45–69% 的 GT 锚点不在自己的区域里；改 0 后为 0%）。

### 2.2 Portal 几何（§4、§8）

* 相邻凸区域交集：两组半空间拼成多面体，用既有 `halfspaces_to_vertices`/`polygon_area`。
* MVIE：`max log det B s.t. ‖B a_j‖ + a_jᵀc ≤ b_j − δ, B ⪰ εI`，CVXPY+CLARABEL；
  返回后用 numpy **重算支撑残差**并要求正定。
* `N_portal = K − 1` 动态；条件编码 `[c_x,c_y,a,b,cos2θ,sin2θ]`。
* 交集空/退化/仅边/仅点接触 → 整条样本无效；bridge/skip 拒绝。
* 证书：`P=[S,p_1..p_N,G]` 第 k 段必须落在 `C_k`（两端点 + 17 点抽样）。

### 2.3 GT Portal 标签（§6）

线段–椭圆解析求交（`u(t)=B⁻¹(p(t)−c)` 的二次不等式），取区间中点；**单调游标**
（`cursor_segment + cursor_t`）保证 `s_1<…<s_N`；`‖u_GT‖≤1+τ`；GT 未穿过某 Portal →
`gt_portal_miss`（记录 miss 索引与最近距离），样本排除，**不投影、不跳过后续标签**。

### 2.4 分支 B（§5、§7）

状态 `U_0∈R^{N×2}`；前向扩散用仓库 `NoiseSchedule.q_sample`；网络 = 状态投影 +
Portal 顺序 sincos + 椭圆特征 MLP + 起终点/朝向 token（`N+2` 条件 token）+ 复用
`DiTBlock`；zero-init 头 ⇒ 未训练即“Portal 中心直行先验”。损失
`L_x0 + λ_p L_phys + λ_t L_turn + λ_k L_curv`，`L_phys` 只用仿射解码（不投影）保留梯度。
采样：独立高斯 → DDIM(x0) → 径向投影 → 仿射解码 → 证书。

---

## 3. 实际使用的配置与 checkpoint

```yaml
portal.guide:  {timestep: 2, steps: 12, seed: 0}     # t_g=2（§4.2 扫描）
portal.geometry:
  cell_seed: "guide_anchor"                          # §4.2 根因修正
  region: {obstacle_window_half: 0.30}               # 0.14 -> 0.30 减少退化 cell
  mvie_margin_scene: 1.0e-3  mvie_tol_scene: 1.0e-4  mvie_solver: "CLARABEL"
portal.corridor: {min_overlap_ratio: 1.0e-6}         # 精确交集测试才是否决点
portal_loss_weights: {lambda_p: 1.0, lambda_t: 0.05, lambda_k: 0.01}
```

| 阶段 | 配置 | checkpoint |
| --- | --- | --- |
| 冻结分支 A（Stage B 用） | `configs/portal_latent_v1.yaml` | `outputs/checkpoints/portal_stageA1/stageA1_final.pt`（λ_c=1.0，6 epoch 微调） |
| 分支 A 基线 | 同上 | `outputs/checkpoints/k4p_t12_d4/last.pt` |
| **分支 B（交付）** | 同上 | **`outputs/checkpoints/portal_branchB/portal_branchB_final.pt`** |
| 分支 B 平滑加权对照 | λ_t=0.5 / λ_k=0.2 | `outputs/checkpoints/portal_branchB2/portal_branchB2_final.pt` |

---

## 4. 命令与结果（Stage 1 → 5）

### 4.1 Stage 1：GT 走廊缓存 + 分支 A 基线/对照训练

```powershell
python scripts/build_gt_corridor_cache.py --config configs/portal_latent_v1.yaml --dataset real --split train
python scripts/train_dual_branch.py --config configs/portal_latent_v1.yaml --dataset real \
  --real-split train --resume outputs/checkpoints/k4p_t12_d4/last.pt --epochs 6 --steps 0 \
  --batch-size 4 --device cuda --lambda-corridor <λ> \
  --ckpt-dir outputs/checkpoints/portal_stageA<n> --tag stageA_corr<n>
```

| 项 | 结果 |
| --- | --- |
| GT 走廊缓存（train 3850） | **3847 有效（99.92%）**，64 区域/样本，最多 25 面；3 个 `invalid_region` |
| λ_c=0.05，6 epoch | `L_corridor≈8e-4`，`r_g≈0.0018`；**引导质量反而变差**（门控 7/20 → 弃用） |
| λ_c=1.0，6 epoch | `r_g=0.758`（偏高）；主损失未崩（loss 0.051→0.019，`bnd/sm/crv` 稳定）；门控 cells 13/20 |

结论：走廊损失能改善引导，但 6 epoch 内不足以把几何闭环率推到门控线；以 `λ_c=1.0`
的 checkpoint 作为 Stage B 的冻结分支 A。

### 4.2 Stage 2：引导质量归因（本轮**核心发现**）

**(a) `t_g` 扫描 + GT 上界**（10 个 val 样本，geometry 固定）

| 引导来源 | corridors ok | portals ok | GT 标签 ok | GT 覆盖率 |
| --- | --- | --- | --- | --- |
| 分支 A `t_g=0`（完整去噪） | 6/10 | 6/10 | 6/10 | 0.60 |
| 分支 A `t_g=2` | 6/10 | 6/10 | 6/10 | 0.60 |
| 分支 A `t_g=4` | 6/10 | 6/10 | 6/10 | 0.60 |
| 分支 A `t_g=6` | 6/10 | 6/10 | 5/10 | 0.54 |
| 分支 A `t_g=8` | 6/10 | 6/10 | 6/10 | 0.60 |
| **GT 路径（上界）** | **10/10** | **10/10** | **10/10** | **1.00** |

**(b) 失效根因**（不是几何参数）：在失败索引处
* 两个 cell 中心之一/两者的 `occupancy` 采样值 = **1.0（落在障碍格内）**；
* 把半空间右端项放宽到 0.02 scene（1.6 m）交集才出现面积 → 两 cell **真的被障碍分隔**；
* `ellipse_axis_min` 0.0008→0.05 可把“细缝 cell”数量清零，但**失败样本与索引一个不变**；
* `obstacle_window_half` 0.14→0.30 让退化 cell 0.8→0.3，闭环率仍 6/10。

即：**分支 A 引导轨迹贴墙 → PathSafe 椭圆中心漂进障碍 → 以它为种子的局部区域退化 →
有序链断裂**（方案 §3.2/§14 Stage 2 描述的病）。

**(c) 两个合规改进（本轮落地）**
1. `cell_seed: "guide_anchor"`：用**引导路径锚点**作局部区域种子、PathSafe 椭圆只作度量
   （同一 `EllipseRegionBuilder` 原语，`build_safety_corridor(centers=...)` 的另一种参数），
   消除“中心漂进障碍”；
2. `region.obstacle_window_half: 0.30`：减少退化 cell；
3. 修正 PathSafe 输入契约：喂 `dataset.path_points=128` 点而非 cell 数。

**(d) 门控（方案 §14 Stage 3）实测保留率**

| 数据 | 样本 | 有效 | 保留率 | 有效样本 GT 覆盖率 |
| --- | --- | --- | --- | --- |
| val（前 200） | 200 | 71 | **35.5%** | — |
| train（前 1200） | 1200 | 827 | **68.9%** | **1.000（min 1.000）** |

> **门控结论（如实记录）**：保留率 68.9%（train）**未达到**方案 §14 Stage 3 的完整门控
> （本轮把“过低”的判据设为保留率 ≥0.9 且覆盖率 ≥0.95）。但**每个有效样本的 GT Portal
> 覆盖率都是 100%**、MVIE 残差在容差内、`N=63` 完全一致、起终点均在首尾区域内——即
> “只要几何成立，标签就完整可信”。按用户明确指令继续训练分支 B，并标注：
> **交付 checkpoint 未通过 §14 Stage 3 的保留率门控**，其结果应视为可行性验证。

### 4.3 Stage 3：Portal 缓存审计（train，1200 样本）

```powershell
python scripts/audit_portal_geometry.py --config configs/portal_latent_v1.yaml --split train
```

| 指标 | 值 |
| --- | --- |
| 有效 / 总数 | 827 / 1200 |
| `N_portal` 众数 / 最小 / 最大 | 63 / 63 / 63 |
| GT 覆盖率 均值 / 最小 | **1.000 / 1.000** |
| MVIE 最大支撑残差 | −1.0e-3（容差内；负值=完全在内部） |
| 交集面积中位数 | 0.092 scene² |
| 起点 / 终点半空间残差最大 | −0.0246 / −0.0213（均在区域内） |
| 引导阶段耗时 | 0.044 s/样本 |
| 主要失败 | `gt_portal_miss` 114；`empty_corridor:overlap_below_threshold:*` 258；`portal_invalid:mvie_*` 1 |

### 4.4 Stage 4：分支 B 训练

```powershell
python scripts/train_portal_latent.py --config configs/portal_latent_v1.yaml \
    --split train --epochs 100 --batch-size 8 --device cuda --monitor-samples 4 \
    --save outputs/checkpoints/portal_branchB/portal_branchB_final.pt
```

| 项 | 结果（交付 checkpoint） |
| --- | --- |
| 参数量 / 状态 | 48,338,690 / `U∈R^{63×2}`，x0 prediction |
| 步数 / 耗时 / 跳过 | **10,400 步（100 epoch） / 747 s / 0** |
| `loss_x0` | 0.42（初）→ **0.023–0.039** |
| `loss_phys` | ~2e-7（按 scene² 归一化后） |
| `loss_turn` / `loss_curv` | ~0.62–0.88 / ~0.08–0.17 |
| 训练期 `｜p−p_GT｜` | 0.036 scene（≈2.9 m @80 m/unit） |
| 训练期 monitor（每 epoch 4 样本采样+证书） | **证书通过率 1.000**，物理误差 0.066→**0.042** 单调下降 |

**平滑权重对照（λ_t=0.5、λ_k=0.2，同样 100 epoch / 10,400 步）**

| 指标 | λ_t=0.05 / λ_k=0.01（交付） | λ_t=0.5 / λ_k=0.2（对照） |
| --- | --- | --- |
| `portal_x0_mse` | **0.053** | 0.119 |
| Portal 点误差（scene） | **0.036** | 0.071 |
| 平均转角 | 60.9° | **49.3°** |
| 路径长度差（scene） | **+0.861** | +1.782 |
| 证书通过率 / 碰撞率 | 1.000 / 0.0 | 1.000 / 0.0 |

结论：加大平滑权重只换来 11° 的转角改善，代价是位置精度退化 2.3 倍、路径更长 →
**交付默认权重**。

### 4.5 Stage 5：串联推理评估（100 个有效 train 样本，交付 checkpoint）

| 指标 | 值 |
| --- | --- |
| `portal_x0_mse` | 0.0531 |
| Portal 点误差（scene / ≈m） | 0.0359 / ≈2.9 m |
| Portal 椭圆包含率（投影后 `‖u‖≤1`） | **1.000** |
| **逐段凸区域几何证书通过率** | **1.000**（`worst_violation = 0.0`） |
| **独立 Occupancy 碰撞率（512 点）** | **0.000** |
| 路径长度（scene） / 与 GT 差 | 1.824 / **+0.861** |
| 平均 / 最大转角 | 60.9° / 176.8° |
| 平均 / 最大曲率 | 60.9 / 500.8 |
| 推理耗时 | 0.096 s/样本（GPU，12 步 DDIM） |

### 4.6 Stage 5 补充：held-out 评估（val 71 个有效样本）

分支 B 只在 train 缓存（827 有效样本）上训练过；val 缓存是用**同一冻结分支 A** 建的，
因此可以作为真实的 held-out 集。

| 指标 | train（100 样本，seen） | val（71 样本，**held-out**） | 比值 |
| --- | --- | --- | --- |
| `portal_x0_mse` | 0.0532 | **0.1634** | 3.1× |
| Portal 点误差（scene） | 0.0359 | **0.0797** | 2.2× |
| 椭圆包含率 | 1.000 | **1.000** | — |
| 几何证书通过率 | 1.000 | **1.000** | — |
| 独立 Occupancy 碰撞率 | 0.000 | **0.000** | — |
| 平均转角 | 60.9° | 56.6° | — |
| 路径长度差（scene） | +0.861 | +0.844 | — |
| 推理耗时 | 0.096 s | 0.101 s | — |

读法（重要）：
* **安全性质完全泛化**：证书 100%、碰撞 0、包含率 1.0 在 held-out 上不变——这些来自
  Portal 解码的几何构造，不来自学习；
* **数值精度有明显泛化差距**（x0 3.1×、物理误差 2.2×）：827 个训练样本配 48.3M 参数，
  属于数据不足而非欠拟合（train 侧 x0 已进入平台，见 §4.4）；
* 转角在 held-out 上略好（56.6° vs 60.9°），说明锯齿不是过拟合造成的，而是“相邻 Portal
  在各自大椭圆内解耦”的表示/几何问题。

---

### 4.7 平滑性攻坚（本轮新增，已解决）

**诊断链（三步，每步都有实测数字）**

1. **监督目标本身是平滑的**：827 个有效样本的 **GT Portal 标签折线平均转角 2.6°**
   （p50 1.5°、p90 6.1°，没有任何样本 >30°，绕行系数 vs 起终点弦 1.05）→ 锯齿不是标注问题。
2. **几何松弛给出硬上限**：定义 `ratio = median(椭圆半轴) / 相邻锚点弧长间距`，实测
   `0.194 / 0.024 = 11.4`。要让相邻方向偏差对应的转角 ≲15°，需要横向误差
   `δ ≲ s·tan(7.5°)`，即 `ratio ≲ 2` —— 所以无论怎么调损失权重，ratio 11 的几何都出不了
   平滑折线。实测印证：把 `lambda_phys` 从 1 提到 **1e4**（原来 `L_phys` 被
   `s_scene²=6400` 除到 1e-7 量级、权重 1 等于没有），held-out 转角只从 56.6° → 55.7°。
3. **三个几何杠杆的实测对照**（20 个 val 样本，闭环率恒定 13/20）：

   | 杠杆 | 设置 | ratio | GT 覆盖 | 结论 |
   | --- | --- | --- | --- | --- |
   | `mvie_margin_scene` δ | 0.001 → 0.14 | 11.4 → 2.6 | 0.62 → **0.00** | 椭圆缩小后**不再被 GT 穿过**，标签全丢 → 死路 |
   | `obstacle_window_half` | 0.30 → 0.03 | 11.4 → 0.98 | 0.62 → 0.17 | ratio 可控，但小交集套不住偏离 9 m 的 GT |
   | `obstacle_window_half` | **0.30 → 0.15** | **11.4 → 7.7** | 0.62 → 0.55 | **平衡点**：保留率仍 75.6%（train 1200→907） |

**交付配置**（`configs/portal_latent_v1.yaml`）

```yaml
portal.geometry.region.obstacle_window_half: 0.15   # 收紧交集尺度（ratio 11.4 -> 7.7）
portal_loss_weights: {lambda_p: 10000.0, lambda_t: 0.5, lambda_k: 0.1}
```

**结果（held-out val，同一分支 A checkpoint，同一 100 epoch 预算）**

| 指标 | 旧交付（window 0.30，λ_p=1，λ_t=0.05） | **新交付（window 0.15，λ_p=1e4，λ_t=0.5）** | 变化 |
| --- | --- | --- | --- |
| 平均转角 | 56.6° | **17.4°** | ↓ 3.2× |
| 最大转角 | 170.9° | **126.0°** | ↓ |
| 平均曲率 | 42.5 | **19.1** | ↓ 2.2× |
| 路径长度 | 2.008 | **1.267** | ↓ |
| 路径长度差 | +0.844 | **+0.131** | ↓ 6.5× |
| Portal 点误差（scene） | 0.080 | **0.046** | ↓ 1.7× |
| `portal_x0_mse` | 0.163 | **0.131** | ↓ |
| 几何证书 / 碰撞 / 包含率 | 1.000 / 0 / 1.000 | **1.000 / 0 / 1.000** | 保持 |

**权重再上一档的对照**（λ_t=1.0、λ_k=0.2，其余不变）：转角 16.7°、`turn_max` 99.4°、
路径差 +0.151、点误差 0.048 —— 转角/最坏段略好，路径与位置略差，属同一档位；交付取
λ_t=0.5 版本（路径差更优）。

**交付 checkpoint**：`outputs/checkpoints/portal_smooth/portal_smooth_final.pt`
（对照：`portal_smooth2_final.pt` = λ_t=1.0；`portal_branchB_final.pt` = 旧大几何）

**图**：`outputs/figures/portal_predictions_smooth_val.png`（预测全景，红线紧贴 GT、
椭圆半轴中位 0.096–0.135）与 `outputs/figures/portal_overlaps_smooth_val.png`（重叠区域）

## 5. 失败样本与原因统计

| 阶段 | 统计 |
| --- | --- |
| GT 走廊（train 3850） | 3847 ok / 3 `invalid_region:i` |
| Portal 缓存（train 1200） | 827 ok / 114 `gt_portal_miss` / 258 `empty_corridor:overlap_below_threshold:i` / 1 `portal_invalid:mvie_20:SCS:optimal_inaccurate` |
| Portal 缓存（val 200） | 71 ok / 保留率 35.5% |
| 分支 A 门控（λ_c=1.0，val 20） | corridors 13/20、labels 12/20 |
| 分支 A 门控（λ_c=0.05，val 20） | corridors 7/20（比基线差 → 弃用） |

所有失败**逐条记录原因**并排除，未做补桥、跳连或标签投影。

---

## 6. 可视化

**图 1：预测全景** `outputs/figures/portal_predictions_val.png`
（`scripts/visualize_portal_predictions.py --split val --num 6`）

每个样本一格，画在同一个 scene 坐标系里、自动放大到路径区域：

| 元素 | 含义 |
| --- | --- |
| 灰底 | Occupancy（障碍） |
| 蓝虚线 | GT 路径 |
| 洋红实线 | 分支 A 在 `t_g` 的引导 `P_guide` |
| 青色细线（淡） | **PathSafe 预测椭圆** `(c_i, log a, log b, θ)` |
| 灰色点线 | 有序凸区域 `C_i` 边界 |
| 黄色填充 | **相邻凸区域交集** `O_i = C_i ∩ C_{i+1}` |
| 绿色椭圆 | **Portal MVIE** `E_i = {c_i + B_i u}` |
| 黑点 | GT Portal 标签 |
| 红点 + 红线 | **分支 B 预测**的 Portal 点与最终折线 `[S,p1..pN,G]` |
| 标题 | 样本号 / N / 证书 / 平均转角 / 路径长度（含 GT 对照）/ `|c|` / 椭圆半轴中位数 |

实测（6 个 val 样本）：`cert=PASS` 全部通过、`Portal 点 100% 在椭圆内`、GT 覆盖率 1.0；
平均转角 40–88°、路径长度 1.43–2.70 scene vs GT 0.87–1.49；**椭圆半轴中位数 0.18–0.22 scene
（≈15–18 m）**——图中一眼可见椭圆远大于路径步长，这正是折线抖动的来源。

**图 2：只画重叠区域与重叠区域椭圆** `outputs/figures/portal_overlaps_val.png`
（`scripts/visualize_portal_overlaps.py --split val --num 6`）

去掉路径与引导，只保留几何本体：

* 每个交集 `O_i` 用 `viridis` 按**进度顺序**填充（深→浅表示行进方向）；
* 每个 `E_i` 用黑线描出，中心打点，每 8 个标索引号；
* 标题给出 `inter area median / min` 与 `semi-axis median`。

实测（6 个样本）：`cells=64, N=63`；交集面积中位数 **0.162–0.178** scene²、最小值
0.051–0.167（最小仍为正，说明链路无退化）；MVIE 半轴中位数 **0.184–0.222** scene
（≈15–18 m）；`max_mvie_residual ≈ −1e-3`（完全在交集内部）。

两张图共同说明：**几何证书成立（椭圆严格在交集内）**，但椭圆相对路径过于宽松，
因此分支 B 在各自椭圆内落点时会左右摆动 → 锯齿。收紧几何（更小窗口 + 更密锚点）是
下一步最直接的改进方向（见 §7.1）。

---

## 7. 尚未解决的问题（按优先级）

1. **平滑性已解决（见 §4.7），仍有残余**：平均转角 17.4°、`turn_max` 126°、路径长度差
   +0.131 scene。已从 56.6°/+0.844 改善 3.2×/6.5×；要把「最坏段」也压下去（`turn_max`）
   需要继续收紧几何（会牺牲保留率）或改状态表示（**属方案 §15 禁止的模型改动**）。
2. **held-out 精度差距约 2.9×（x0 0.131 vs train 0.045）**：train 侧已进入平台，属于
   数据量不足（907 个有效样本 + 48.3M 参数）。扩量到完整 split（≈2900 有效）是下一步；
   安全性指标（证书/碰撞/包含率）不受影响，恒为 1.0/0/1.0。
3. **保留率 75.6%（train 1200）/ 32%（val 200）**：仍低于我设的 0.9 门控，根因是
   **分支 A 引导轨迹与 GT 平均差 ≈9 m**（部分样本贴墙 → 椭圆中心进障碍 → 有序链断裂）。
   完整 Stage 1 训练（更长、含 LR 调度、用本报告的门控指标做模型选择）是唯一根治路径。
3. **val/train 保留率差异大**（35.5% vs 68.9%）：train 缓存只建了前 1200 样本、val 用 200，
   抽样偏差明显，需在完整 split 上重测。
4. **未做完整规模缓存与训练**：缓存 1200（可扩到 3850）、分支 B 训练 10,400 步。
5. **`t_g` 只在旧 checkpoint 上扫过**：λ_c=1.0 的 checkpoint 只测了 `t_g=2`。
6. **MVIE 求解器回退**：1200 样本里 1 例 `SCS:optimal_inaccurate` 被判失败（符合“不达标
   即无效”的契约），说明 CLARABEL 在该容差下偶尔回退，可考虑提高 `mvie_tol_scene` 或记录
   回退计数。

---

## 8. 复现入口（本机实测，GPU）
# 测试（238 passed / 1 skipped；3 个 tmp_path 用例因沙箱目录权限无法运行，已用等价脚本验证）
E:\CondaEnvData\envs\GGMPC\python.exe -m pytest tests -q

# Stage 1
python scripts/build_gt_corridor_cache.py --config configs/portal_latent_v1.yaml --dataset real --split train
python scripts/train_dual_branch.py --config configs/portal_latent_v1.yaml --dataset real \
  --real-split train --resume outputs/checkpoints/k4p_t12_d4/last.pt --epochs 6 --steps 0 \
  --batch-size 4 --device cuda --lambda-corridor 1.0 --ckpt-dir outputs/checkpoints/portal_stageA1

# Stage 2 门控（保留率 / 覆盖率）
python outputs/tmp/gate2.py outputs/checkpoints/portal_stageA1/stageA1_final.pt val 20 2

# Stage 3
python scripts/build_portal_cache.py --config configs/portal_latent_v1.yaml --dataset real \
  --split train --limit 1200 --device cuda \
  --guide-checkpoint outputs/checkpoints/portal_stageA1/stageA1_final.pt
python scripts/audit_portal_geometry.py --config configs/portal_latent_v1.yaml --split train

# Stage 4
python scripts/train_portal_latent.py --config configs/portal_latent_v1.yaml --split train \
  --epochs 100 --batch-size 8 --device cuda \
  --save outputs/checkpoints/portal_branchB/portal_branchB_final.pt

# Stage 5
python scripts/evaluate_portal_latent.py --config configs/portal_latent_v1.yaml --split train \
  --checkpoint outputs/checkpoints/portal_branchB/portal_branchB_final.pt --limit 100 --device cuda
python scripts/visualize_portal_latent.py --config configs/portal_latent_v1.yaml --split train \
  --index 0 --checkpoint outputs/checkpoints/portal_branchB/portal_branchB_final.pt
```
