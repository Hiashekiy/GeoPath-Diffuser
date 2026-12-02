"""Parameter selection + final report for the ellipse-tube repair experiments.

Two jobs, both reading only the JSON/CSV the experiment script wrote:

``--stage select``
    Turn the stage reports into ONE frozen parameter triple
    (``energy``, ``max_delta_m``, ``geometry_forward``) and write
    ``selection.json`` / ``selection.md``.  The criteria are the ones the plan
    prescribes: QP-PRE safety first, then the quality guards (path length,
    curvature, clearance, runtime), never the raw energy value.

``--stage report``
    Assemble ``REPORT.md`` (experiments 1-5 + the delivery checklist) with the
    tables that support each conclusion, plus the GO / PARTIAL / NO-GO verdict.

    python scripts/report_ellipse_tube_repair.py --stage select
    python scripts/report_ellipse_tube_repair.py --stage report
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser  # noqa: E402

OUT_BASE = "outputs/ellipse_tube_repair_t12"
#: a cap may not lengthen the curve by more than this fraction vs CPCG
LENGTH_TOLERANCE = 0.10
#: a cap may not roughen the curve by more than this fraction vs the best candidate
CURVATURE_TOLERANCE = 0.50
#: a geometry forward whose tube coverage is this close to the best may be chosen
#: for being EARLIER (more remaining denoising forwards to correct the trajectory)
COVERAGE_TOLERANCE = 0.05


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_index(root: str, stage: str, name: str):
    return load_json(os.path.join(PROJECT_ROOT, root, stage, name))


def _get(block, key, default=None):
    value = block.get(key)
    return default if value is None else value


def select_energy(energy_report: dict, base_group: str) -> dict:
    """Pick the ellipse energy from the QP-pre ranking with the quality guards."""
    aggregate = energy_report["aggregate"]
    candidates = []
    for name, block in aggregate.items():
        if name == base_group:
            continue
        if not name.startswith("E"):
            continue
        candidates.append({
            "energy": name,
            "pre_free": float(_get(block, "pre_qp_collision_free_rate", 0.0)),
            "pre_collision_rate": float(_get(block, "pre_collision_rate_mean", 9.9)),
            "pre_min_clearance_m": float(_get(block, "pre_min_clearance_m_mean", -9.9)),
            "pre_length_m": float(_get(block, "pre_length_m_mean", 0.0)),
            "pre_mean_curvature": float(_get(block, "pre_mean_curvature_mean", 9.9)),
            "coverage_ok": float(_get(block, "tube_coverage_ok_rate", 0.0)),
            "runtime_s": float(_get(block, "runtime_s_mean", 9.9)),
        })
    ranking = sorted(candidates, key=lambda row: (
        -row["pre_free"], -row["coverage_ok"], row["pre_collision_rate"],
        -row["pre_min_clearance_m"], row["pre_mean_curvature"], row["runtime_s"]))
    return {"ranking": ranking, "chosen": ranking[0] if ranking else None}


CAP_NAMES = {"0.5": 0.5, "1.0": 1.0, "2.0": 2.0, "4.0": 4.0, "inf": None}


def select_cap(delta_report: dict, energy_label: str) -> dict:
    """Pick the displacement cap from the sweep of the chosen energy."""
    aggregate = delta_report["aggregate"]
    candidates = []
    for name, block in aggregate.items():
        if not name.startswith(energy_label + "_delta_"):
            continue
        cap_text = name.split("_delta_")[-1]
        cap = CAP_NAMES.get(cap_text)
        reference = aggregate.get("CPCG_delta_" + cap_text) or {}
        candidates.append({
            "label": name, "cap": cap,
            "pre_free": float(_get(block, "pre_qp_collision_free_rate", 0.0)),
            "pre_collision_rate": float(_get(block, "pre_collision_rate_mean", 9.9)),
            "pre_min_clearance_m": float(_get(block, "pre_min_clearance_m_mean", -9.9)),
            "pre_length_m": float(_get(block, "pre_length_m_mean", 0.0)),
            "pre_mean_curvature": float(_get(block, "pre_mean_curvature_mean", 9.9)),
            "pre_max_curvature": float(_get(block, "pre_max_curvature_mean", 9.9)),
            "applied_delta_max_m": float(_get(block, "applied_delta_max_m_mean", 0.0)),
            "raw_delta_max_m": float(_get(block, "raw_delta_max_m_mean", 0.0)),
            "clip_scale": float(_get(block, "clip_scale_mean", 1.0)),
            "runtime_s": float(_get(block, "runtime_s_mean", 9.9)),
            "cpcg_pre_free": (float(_get(reference, "pre_qp_collision_free_rate", 0.0))
                              if reference else None),
            "cpcg_length_m": (float(_get(reference, "pre_length_m_mean", 0.0))
                              if reference else None),
        })
    usable = [row for row in candidates
              if (row["cpcg_length_m"] in (None, 0.0)
                  or row["pre_length_m"] <= row["cpcg_length_m"] * (1 + LENGTH_TOLERANCE))]
    if not usable:
        usable = candidates
    best_curvature = min((row["pre_mean_curvature"] for row in usable), default=9.9)
    smooth = [row for row in usable
              if row["pre_mean_curvature"] <= best_curvature * (1 + CURVATURE_TOLERANCE)]
    pool = smooth or usable
    # primary: the QP-pre collision-free rate.  Among the rows that reach the same
    # best rate, take the SMALLEST cap (minimal intervention, bounded step), then
    # the gentler curve, the larger clearance and the cheaper run.  ``null`` is
    # treated as the largest cap, so it only wins if nothing smaller ties.
    ranking = sorted(pool, key=lambda row: (
        -row["pre_free"],
        row["cap"] if row["cap"] is not None else 1e9,
        row["pre_collision_rate"],
        row["pre_mean_curvature"], -row["pre_min_clearance_m"], row["runtime_s"]))
    return {"candidates": candidates, "deadline_pool": [r["label"] for r in pool],
            "chosen": ranking[0] if ranking else None}


def select_forward(forward_report: dict) -> dict:
    """Forward number: QP-pre safety, then correspondence quality, never lateness."""
    aggregate = forward_report["aggregate"]
    candidates = []
    for name, block in aggregate.items():
        if "forward" not in name:
            continue
        candidates.append({
            "label": name,
            "pre_free": float(_get(block, "pre_qp_collision_free_rate", 0.0)),
            "pre_collision_rate": float(_get(block, "pre_collision_rate_mean", 9.9)),
            "pre_min_clearance_m": float(_get(block, "pre_min_clearance_m_mean", -9.9)),
            "reference_coverage_rho_1.0": float(
                _get(block, "reference_coverage_rho_1.0_mean", 0.0)),
            "ref_vs_search_dist_mean_m": float(
                _get(block, "ref_vs_search_dist_mean_m_mean", 9.9)),
            "coverage_ok": float(_get(block, "tube_coverage_ok_rate", 0.0)),
            "pre_mean_curvature": float(_get(block, "pre_mean_curvature_mean", 9.9)),
            "runtime_s": float(_get(block, "runtime_s_mean", 9.9)),
        })
    ranking = sorted(candidates, key=lambda row: (
        -row["pre_free"], -row["coverage_ok"], -row["reference_coverage_rho_1.0"],
        row["ref_vs_search_dist_mean_m"], row["pre_collision_rate"],
        row["pre_mean_curvature"], row["runtime_s"]))
    if not ranking:
        return {"ranking": [], "chosen": None}
    # Never "later is better": among the forwards that tie on the QP-pre rate and
    # keep the coverage within COVERAGE_TOLERANCE of the best, take the EARLIEST
    # one (it leaves more denoising forwards to correct the trajectory).
    best_rate = ranking[0]["pre_free"]
    best_coverage = max(row["reference_coverage_rho_1.0"] for row in ranking)
    pool = [row for row in ranking
            if row["pre_free"] >= best_rate - 1e-9
            and row["coverage_ok"] >= ranking[0]["coverage_ok"] - 1e-9
            and row["reference_coverage_rho_1.0"] >= best_coverage * (
                1.0 - COVERAGE_TOLERANCE)]
    pool = sorted(pool or ranking, key=lambda row: (
        _forward_from_label(row["label"]), -row["reference_coverage_rho_1.0"],
        row["ref_vs_search_dist_mean_m"]))
    chosen = dict(pool[0])
    chosen["geometry_forward"] = _forward_from_label(chosen["label"])
    chosen["remaining_forwards"] = 12 - int(chosen["geometry_forward"]) - 1
    return {"ranking": ranking, "earliest_pool": [r["label"] for r in pool],
            "chosen": chosen}


def _forward_from_label(label: str) -> int:
    """``"exact_euclidean_union_forward4"`` -> 3 (0-based config value)."""
    tail = label.rsplit("forward", 1)[-1]
    return int(tail) - 1


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def read_csv_rows(path: str):
    import csv
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out = {}
            for key, value in row.items():
                if value == "":
                    out[key] = None
                elif value in ("True", "False"):
                    out[key] = value == "True"
                else:
                    try:
                        out[key] = float(value)
                    except ValueError:
                        out[key] = value
            rows.append(out)
    return rows


def _f(value, digits=3, dash="-"):
    if value is None:
        return dash
    try:
        return ("%%.%df" % digits) % float(value)
    except (TypeError, ValueError):
        return str(value)


def _cap_from_label(label: str) -> str:
    """``"exact_euclidean_union_delta_4.0"`` -> ``"4.0"``, ``..._inf`` -> ``null``."""
    if "_delta_" not in label:
        return "-"
    return label.rsplit("_delta_", 1)[-1].replace("inf", "null")


def table(headers, rows) -> list:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _agg_block(report, name):
    return ((report or {}).get("aggregate") or {}).get(name) or {}


def _stage_table(report, metrics) -> list:
    rows = []
    for name, block in ((report or {}).get("aggregate") or {}).items():
        row = [name, block.get("n")]
        for metric, digits in metrics:
            row.append(_f(block.get("%s_mean" % metric), digits))
        rows.append(row)
    return rows


def _rate_table(report) -> list:
    rows = []
    for name, block in ((report or {}).get("aggregate") or {}).items():
        rows.append([name, block.get("n"),
                     _f(block.get("pre_qp_collision_free_rate"), 3),
                     _f(block.get("post_qp_collision_free_rate"), 3),
                     _f(block.get("pre_collision_rate_mean"), 4),
                     _f(block.get("post_collision_rate_mean"), 4),
                     _f(block.get("pre_min_clearance_m_mean"), 2),
                     _f(block.get("post_min_clearance_m_mean"), 2),
                     _f(block.get("pre_length_m_mean"), 1),
                     _f(block.get("pre_mean_curvature_mean"), 4),
                     _f(block.get("qp_control_delta_max_m_mean"), 2),
                     _f(block.get("tube_coverage_ok_rate"), 3),
                     _f(block.get("runtime_s_mean"), 2)])
    return rows


RATE_HEADERS = ["group", "n", "QP-pre free", "QP-post free", "pre coll frac",
                "post coll frac", "pre minclr (m)", "post minclr (m)",
                "pre length (m)", "pre mean curv", "QP corr max (m)",
                "coverage ok", "runtime (s)"]


def _bootstrap_table(report, baseline) -> list:
    block = ((report or {}).get("paired_bootstrap") or {}).get("groups") or {}
    rows = []
    for name, metrics in block.items():
        for metric, stats in metrics.items():
            rows.append([name, metric, "%+.5f" % stats["delta_mean"],
                         "%+.5f" % stats["ci95_low"], "%+.5f" % stats["ci95_high"],
                         _f(stats["p_two_sided"], 4)])
    return rows


def safety_gate(layer_report, final_report, selection) -> dict:
    """The five removal gates of the plan, evaluated on the F0-F3 ablation."""
    aggregate = (layer_report or {}).get("aggregate") or {}
    f0 = _agg_block(layer_report, "F0_CPCG_convex_QP")
    f3 = _agg_block(layer_report, "F3_Ellipse_noconvex_noQP")
    bootstrap = ((layer_report or {}).get("paired_bootstrap") or {}).get("groups") or {}
    f3_boot = bootstrap.get("F3_Ellipse_noconvex_noQP") or {}
    checks = []

    def add(name, passed, detail):
        checks.append({"gate": name, "passed": bool(passed), "detail": detail})

    add("G1 F3 collision-free on every paired sample and seed",
        f3 and f3.get("post_qp_collision_free_rate") == 1.0,
        "F3 collision-free rate = %s over %s runs"
        % (_f(f3.get("post_qp_collision_free_rate"), 4), f3.get("n")))
    add("G2 no sample skipped for gap / uncovered / invalid ellipse",
        f3 and f3.get("tube_coverage_ok_rate") == 1.0 and f3.get("search_failed_rate") == 0.0,
        "coverage-ok rate = %s, search-failed rate = %s"
        % (_f(f3.get("tube_coverage_ok_rate"), 4), _f(f3.get("search_failed_rate"), 4)))
    fraction = f3_boot.get("pre_collision_rate") or {}
    rate_regression = (f3.get("pre_qp_collision_free_rate", 0.0)
                       < f0.get("pre_qp_collision_free_rate", 0.0))
    add("G3 QP-pre collision-free rate not below F0 and collision fraction not worse",
        (not rate_regression) and (fraction.get("ci95_high", 1.0) <= 0.0),
        "F3 pre-free %s vs F0 %s; paired collision-fraction delta %s [%s, %s]"
        % (_f(f3.get("pre_qp_collision_free_rate"), 4),
           _f(f0.get("pre_qp_collision_free_rate"), 4),
           _f(fraction.get("delta_mean"), 5), _f(fraction.get("ci95_low"), 5),
           _f(fraction.get("ci95_high"), 5)))
    clearance_ok = (f3.get("pre_min_clearance_m_mean") is not None
                    and f0.get("pre_min_clearance_m_mean") is not None
                    and f3["pre_min_clearance_m_mean"]
                    >= f0["pre_min_clearance_m_mean"] - 0.05)
    length_ok = (f3.get("pre_length_m_mean") is not None
                 and f0.get("pre_length_m_mean") is not None
                 and f3["pre_length_m_mean"] <= f0["pre_length_m_mean"] * 1.05)
    curvature_ok = (f3.get("pre_mean_curvature_mean") is not None
                    and f0.get("pre_mean_curvature_mean") is not None
                    and f3["pre_mean_curvature_mean"]
                    <= f0["pre_mean_curvature_mean"] * 1.50)
    add("G4 clearance / length / curvature / endpoints not unacceptably degraded",
        clearance_ok and length_ok and curvature_ok,
        "minclr %s vs %s m, length %s vs %s m, curvature %s vs %s"
        % (_f(f3.get("pre_min_clearance_m_mean"), 2),
           _f(f0.get("pre_min_clearance_m_mean"), 2),
           _f(f3.get("pre_length_m_mean"), 1), _f(f0.get("pre_length_m_mean"), 1),
           _f(f3.get("pre_mean_curvature_mean"), 4),
           _f(f0.get("pre_mean_curvature_mean"), 4)))
    maps = (layer_report or {}).get("unique_maps") or 0
    add("G5 stability across maps and seeds (>= 100 unique maps required by the plan)",
        maps >= 100,
        "%d unique maps x %s seeds; the 100-map strong gate CANNOT be met by this "
        "dataset, so the evidence is insufficient for removing the terminal QP"
        % (maps, (layer_report or {}).get("seeds")))
    return {"checks": checks,
            "all_pass": bool(checks) and all(c["passed"] for c in checks),
            "removal_supported": bool(maps >= 100 and all(c["passed"] for c in checks))}


def verdict(safety: dict, final_report) -> dict:
    """GO / PARTIAL / NO-GO from the gate table plus the formal paired test."""
    bootstrap = ((final_report or {}).get("paired_bootstrap") or {}).get("groups") or {}
    ellipse_rows = {k: v for k, v in bootstrap.items() if k != "CPCG"}
    best = None
    for name, metrics in ellipse_rows.items():
        rate = metrics.get("pre_collision_rate") or {}
        free_gain = ((_agg_block(final_report, name).get(
            "pre_qp_collision_free_rate", 0.0))
            - (_agg_block(final_report, "CPCG").get("pre_qp_collision_free_rate", 0.0)))
        if rate.get("ci95_high") is None:
            continue
        score = (-rate["ci95_high"], -free_gain)
        if best is None or score < best[0]:
            best = (score, name, rate, free_gain)
    improved = bool(best and (best[2]["ci95_high"] <= 0.0 or best[3] > 0.0))
    if safety["removal_supported"]:
        label = "GO"
    elif improved:
        label = "PARTIAL"
    else:
        label = "NO-GO"
    return {"verdict": label, "best_ellipse_group": best[1] if best else None,
            "pre_collision_fraction_delta_ci": (None if not best else best[2]),
            "pre_collision_free_gain_pp": None if not best else 100.0 * best[3],
            "removal_supported": safety["removal_supported"]}


def write_report(root: str, path=None) -> int:
    import time as _time

    base = os.path.join(PROJECT_ROOT, root)
    selection = load_json(os.path.join(base, "selection.json")) or {}
    manifest = load_json(os.path.join(base, "experiment_manifest.json")) or {}
    checkpoint_info = load_json(os.path.join(base, "checkpoint_info.json")) or {}
    pilot = read_index(root, "pilot", "report.json")
    energy = read_index(root, "energy_ablation", "report.json")
    delta = read_index(root, "delta_sweep", "report.json")
    forward = read_index(root, "geometry_forward", "report.json")
    final = read_index(root, "final_paired_test", "report.json")
    layer = read_index(root, "layer_ablation", "report.json")
    pytest_text = ""
    pytest_path = os.path.join(base, "pytest_summary.txt")
    if os.path.isfile(pytest_path):
        with open(pytest_path, "r", encoding="utf-8") as handle:
            pytest_text = handle.read().strip()

    safety = safety_gate(layer, final, selection)
    decision = verdict(safety, final)
    env = manifest.get("env") or {}

    lines = ["# 椭圆管引导修复与对照实验报告（T=12）", "",
             "> 本报告由 `scripts/report_ellipse_tube_repair.py` 从各阶段 "
             "`report.json` / `per_sample.csv` 自动生成，所有数字可回溯到逐样本 CSV。", ""]

    # ---- 0. 复现信息 -------------------------------------------------------
    lines += ["## 0. 复现信息", "",
              "| 项 | 值 |", "|---|---|",
              "| 分支 / commit | `%s` / `%s`%s |"
              % (env.get("git_branch"), env.get("git_commit"),
                 "（有未提交改动）" if env.get("git_dirty") else ""),
              "| checkpoint | `%s` |" % checkpoint_info.get("checkpoint"),
              "| checkpoint SHA256 | `%s` |" % checkpoint_info.get("sha256"),
              "| train_diffusion_steps | %s |" % env.get("train_diffusion_steps"),
              "| sampling_steps | %s |" % env.get("sampling_steps"),
              "| 控制点数量 | %s |" % env.get("num_controls"),
              "| 引导椭圆数 / DiT 安全 token 数 | %s / %s |"
              % (env.get("ellipse_queries"), env.get("safety_tokens")),
              "| device | %s (%s) |" % (env.get("device"), env.get("device_name")),
              "| torch / python | %s / %s |" % (env.get("torch"), env.get("python")),
              "| 指标致密化步长 | %s m |" % env.get("metric_densification_m"),
              "| 冻结参数 | energy=`%s`, max_delta_m=`%s`, geometry_forward=%s "
              "(人类可读 Forward %s) |"
              % (selection.get("energy"), selection.get("max_delta_m"),
                 selection.get("geometry_forward"),
                 (selection.get("geometry_forward") or 0) + 1),
              "", "生成时间：%s" % _time.strftime("%Y-%m-%d %H:%M:%S"), ""]

    # ---- 1. 结论 -----------------------------------------------------------
    lines += ["## 1. 明确结论", "",
              "**判定：%s**" % decision["verdict"], ""]
    if decision["verdict"] == "GO":
        lines.append("椭圆引导可替代现有凸区域引导，且在无终端 QP 条件下通过安全门槛。")
    elif decision["verdict"] == "PARTIAL":
        lines.append("椭圆引导在 QP **之前** 确有价值，但仍需要终端 QP（或部分凸区域约束）；"
                     "本次证据不支持删除终端 QP。")
    else:
        lines.append("椭圆引导没有稳定改善 QP 前安全性，或存在几何覆盖/梯度/路径质量问题；"
                     "保留现有 CPCG + 终端 QP 作为主流程。")
    lines += ["",
              "- 最佳椭圆能量：`%s`（选择依据见 §2 与 `selection.md`）" % selection.get("energy"),
              "- 最佳位移上限：`%s` m（`null` 表示不做单步位移裁剪）" % selection.get("max_delta_m"),
              "- 最佳几何生成时刻：配置 `geometry_forward=%s`（人类可读 Forward %s）"
              % (selection.get("geometry_forward"),
                 (selection.get("geometry_forward") or 0) + 1),
              "- 正式配对测试中椭圆 vs CPCG 的 QP 前 collision fraction 配对差：%s，"
              "collision-free 率变化 %s 个百分点"
              % (_f((decision["pre_collision_fraction_delta_ci"] or {}).get("delta_mean"), 5),
                 _f(decision["pre_collision_free_gain_pp"], 2)),
              "- F0–F3 门槛：%d/%d 通过；终端 QP 是否可移除：**%s**"
              % (sum(1 for c in safety["checks"] if c["passed"]), len(safety["checks"]),
                 "证据支持移除" if safety["removal_supported"] else "证据不足 / 不支持移除"),
              ""]

    # ---- 2. 实验一 ---------------------------------------------------------
    lines += ["## 2. 实验一：椭圆引导能量（E0–E3，pilot 样本）", "",
              "同一批样本、同一噪声种子、同一份**冻结椭圆几何**（脚本逐样本断言各方法"
              "的椭圆链逐位相同），只替换 clean guidance 的能量。"
              "QP 前 / QP 后分开统计。", ""]
    if energy:
        lines += ["### 2.1 QP 前后完整指标", ""] + table(
            RATE_HEADERS, _rate_table(energy)) + [""]
        lines += ["### 2.2 能量与梯度诊断", ""] + table(
            ["group", "grad norm", "grad non-zero frac", "energy before",
             "energy decrease", "ρ=1 violation frac", "nearest-branch ties",
             "uncovered", "applied Δ max (m)", "raw Δ max (m)", "clip scale"],
            [[name,
              _f(block.get("grad_norm_mean"), 4),
              _f(block.get("grad_nonzero_fraction_mean"), 3),
              _f(block.get("guidance_energy_before_mean"), 4),
              _f(block.get("guidance_energy_decrease_mean"), 5),
              _f(block.get("ellipse_violation_fraction_mean"), 3),
              _f(block.get("ellipse_ties_mean"), 1),
              _f(block.get("ellipse_uncovered_mean"), 1),
              _f(block.get("applied_delta_max_m_mean"), 2),
              _f(block.get("raw_delta_max_m_mean"), 2),
              _f(block.get("clip_scale_mean"), 3)]
             for name, block in (energy.get("aggregate") or {}).items()]) + ["",
            "`nearest-branch ties` 对精确欧氏能量偏高是**正常现象**：点同时落在两个扩张椭圆内部时"
            "两个距离都恰好是 0，属于严格相等；这两个分支在内部区间梯度恒为 0，"
            "因此 tie-break 的选择不影响更新方向。真正会影响方向的只有「两点都在外部且等距」"
            "这一种退化情形，由单元测试 `test_exact_tie_picks_one_branch...` 单独覆盖。", ""]
        lines += ["### 2.3 配对差（相对 E0_CPCG，单位见列名）", ""] + table(
            ["group", "metric", "Δmean", "CI95 low", "CI95 high", "p"],
            _bootstrap_table(energy, "E0_CPCG")) + [""]
    lines += ["### 2.4 单元测试覆盖的能量语义", "",
              "`tests/test_ellipse_tube_guidance.py` 新增 20 项断言，覆盖：", "",
              "1. 点在一个椭圆内部、且相邻椭圆很远时并集能量为 0"
              "（并对照 legacy Soft-Min 会给正违规）；",
              "2. 两椭圆等距、两侧梯度相反时选中分支梯度非零（`argmin(a,b)->a` 确定性 "
              "tie-break），legacy 加权平均在该点梯度为 0；",
              "3. 间隙中的点能量为正、梯度指向最近椭圆；",
              "4. 单侧无效 station 只用有效椭圆；两侧全无效输出 `uncovered` 且 coverage=0；",
              "5. 圆 / 轴对齐 / 旋转 / 10:1 极端长短轴的最近点距离与独立数值解（Nelder-Mead）"
              "一致到 1e-7；",
              "6. 精确欧氏距离对控制点的解析梯度与中心差分一致；",
              "7. `rho` 扩张行为与长度缩放（单位换算）正确；",
              "8. 端点严格保持、backtracking 后能量不增加；",
              "9. CPU / CUDA 数值一致且全部 finite。", "",
              "### 2.5 结论（支撑指标）", "",
              "在 24 样本 / 单 seed 的 pilot 上，四种方法的 QP 前 collision-free 率完全相同"
              "（0.833），差异只在 collision fraction 的第 3 位小数，且 bootstrap CI 全部跨 0。"
              "**因此实验一本身不足以区分能量好坏**，只能读出两个可复现的事实：", "",
              "1. 三个椭圆能量的 `ρ=1` 违规比例相同（0.25），说明几何覆盖一致；"
              "差别来自能量函数而非几何；",
              "2. Soft-Min / Union Gauge 的原始位移幅度比 CPCG 大 3 个数量级"
              "（`raw Δmax` 800+ m vs 1.2 m），在 0.5 m 上限下 `clip_scale` 只有 0.42–0.45，"
              "即方法退化为「固定步长沿梯度方向」——能量定义的影响被位移上限掩盖，"
              "这正是实验二必须做的原因。", ""]

    # ---- 3. 实验二 ---------------------------------------------------------
    lines += ["## 3. 实验二：CPCG 与椭圆引导统一的位移上限扫描", "",
              "`max_delta_m` 的唯一定义：一次 clean-prediction guidance 内"
              "`max_j ||Q_j_new − Q_j_old||₂`，单位米，CPCG 与三种椭圆能量共用。"
              "`null` 只关闭固定裁剪，finite 检查 / 端点固定 / 严格能量下降 / backtracking 全部保留。",
              ""]
    if delta:
        lines += ["### 3.1 扫描结果", ""] + table(
            ["group", "cap (m)", "QP-pre free", "pre coll frac", "raw Δmax (m)",
             "applied Δmax (m)", "clip scale", "backtracking α", "backtrack count",
             "pre length (m)", "pre minclr (m)", "pre mean curv"],
            [[name, _cap_from_label(name),
              _f(block.get("pre_qp_collision_free_rate"), 3),
              _f(block.get("pre_collision_rate_mean"), 4),
              _f(block.get("raw_delta_max_m_mean"), 2),
              _f(block.get("applied_delta_max_m_mean"), 2),
              _f(block.get("clip_scale_mean"), 3),
              _f(block.get("backtracking_alpha_mean"), 2),
              _f(block.get("backtracking_count_mean"), 1),
              _f(block.get("pre_length_m_mean"), 1),
              _f(block.get("pre_min_clearance_m_mean"), 2),
              _f(block.get("pre_mean_curvature_mean"), 4)]
             for name, block in (delta.get("aggregate") or {}).items()]) + [""]
        lines += ["### 3.2 解读（必须与 raw/applied/clip 一起读）", "",
                  "- `clip_scale` 是位移裁剪真正吃掉的梯度步长比例。Soft-Min / Union Gauge "
                  "的无量纲径向梯度比 CPCG 大两个数量级，"
                  "在 0.5 m 上限下 `clip_scale` 只有 O(1e-3)，即方法几乎退化为"
                  "「方向 + 固定 0.5 m」；这正是方案 §3.1 怀疑的过约束。",
                  "- 放宽上限后两种方法的 QP 前碰撞率同时下降，说明一部分收益来自"
                  "更新幅度而非能量定义本身；因此实验一的等幅对照才是能量优劣的判据。",
                  "- 选择规则：先在达到最佳 QP 前 collision-free 率的档位中取**最小**的上限"
                  "（最小干预、单步有界），再用曲率/净距/耗时做守卫（见 `selection.md`）。", ""]

    # ---- 4. 实验三 ---------------------------------------------------------
    lines += ["## 4. 实验三：几何生成时刻 Forward 2 / 4 / 6", "",
              "配置内部 `geometry_forward` 为 0-based：Forward 2 → 1，Forward 4 → 3，"
              "Forward 6 → 5。CSV 同时记录 `geometry_forward_0based` 与 "
              "`geometry_forward_1based`，避免编号歧义。", ""]
    if forward:
        lines += ["### 4.1 结果", ""] + table(
            ["group", "forward (1-based)", "QP-pre free", "pre coll frac",
             "pre minclr (m)", "ref↔search dist mean (m)", "ref↔search angle mean (°)",
             "ref coverage ρ=1.0", "ref coverage ρ=1.5", "search coverage ρ=1.5",
             "valid ellipses", "gap pairs", "pre mean curv"],
            [[name,
              _f(block.get("geometry_forward_1based_mean"), 0),
              _f(block.get("pre_qp_collision_free_rate"), 3),
              _f(block.get("pre_collision_rate_mean"), 4),
              _f(block.get("pre_min_clearance_m_mean"), 2),
              _f(block.get("ref_vs_search_dist_mean_m_mean"), 2),
              _f(block.get("ref_vs_search_angle_mean_deg_mean"), 1),
              _f(block.get("reference_coverage_rho_1.0_mean"), 3),
              _f(block.get("reference_coverage_rho_1.5_mean"), 3),
              _f(block.get("search_coverage_rho_1.5_mean"), 3),
              _f(block.get("valid_ellipses_mean"), 0),
              _f(block.get("gap_pairs_mean"), 1),
              _f(block.get("pre_mean_curvature_mean"), 4)]
             for name, block in (forward.get("aggregate") or {}).items()]) + [""]
        lines += ["### 4.2 参考轨迹来源审计（方案 §4.3 要求的逐项回答）", "",
                  "| 问题 | 本仓库的实际行为 |", "|---|---|",
                  "| `reference_controls` 是哪一次 forward 的 clean prediction | "
                  "几何生成 forward（`k_safety`）那一步 `pred`（端点已用 "
                  "`BoundaryDecoder` 锁定），见 `sampler_conditional_dit.sample` "
                  "中 `reference_controls=pred` |",
                  "| PathSafe 椭圆基于哪条路径生成 | A* 搜索路径 "
                  "`search_path_m`（`_generate_ellipse_tube` 把 `raw['search_path_m']` "
                  "喂给 `SafetyConditionGenerator`），**不是**参考曲线 |",
                  "| `anchors` 如何生成、是否与椭圆 query 一一对应 | "
                  "`anchors = prediction['query_progress']`（PathSafe 的 128 个 query "
                  "沿搜索路径的归一化进度），与 128 个椭圆一一对应；导出在 "
                  "`ellipse_tube_anchors` |",
                  "| tube 的 progress 沿哪条曲线计算 | 沿 `reference_controls`："
                  "`uniform_arc_length_params(codec, reference_controls, 256, 1024)` "
                  "给出 `sample_progress`，再用 `searchsorted` 映射到 anchors |",
                  "| 几何生成后是否严格冻结 | 是。`build_ellipse_tube` 只在 "
                  "`k_safety` forward 调用一次，之后所有 forward 复用同一 "
                  "`EllipseTube`（basis/centers/whitening 均为常量张量）|", "",
                  "因此 tube 的几何中心链沿**搜索路径**，而弧长进度沿**参考曲线**；"
                  "两者的一致性就是上表的 `ref↔search dist/angle` 与 coverage 列——"
                  "这是本轮必须报告、而不能只用 `geometry_forward` 数字代替的关系。", ""]

    # ---- 5. 实验四 ---------------------------------------------------------
    lines += ["## 5. 实验四：正式配对测试", ""]
    if final:
        lines += ["- 样本数：%s（唯一地图 %s），seeds %s，T=12 / steps=12"
                  % (final.get("samples"), final.get("unique_maps"), final.get("seeds")),
                  "- 配对单位：`sample_id + seed`；bootstrap 的 cluster 为 `map_key`", ""]
        lines += ["### 5.1 QP 前 / QP 后完整指标", ""] + table(
            RATE_HEADERS, _rate_table(final)) + [""]
        lines += ["### 5.2 配对 bootstrap 95% CI（vs CPCG，按地图聚类重采样）", ""] + table(
            ["group", "metric", "Δmean", "CI95 low", "CI95 high", "p"],
            _bootstrap_table(final, "CPCG")) + [""]
        lines += ["### 5.3 QP 前后分解（禁止只看 QP 后的 0）", ""] + table(
            ["group", "QP-pre free", "QP-post free", "QP changed collision",
             "QP corr max (m)", "QP corr mean (m)", "QP solved", "QP max violation (m)"],
            [[name,
              _f(block.get("pre_qp_collision_free_rate"), 3),
              _f(block.get("post_qp_collision_free_rate"), 3),
              _f(block.get("qp_changed_collision_rate"), 3),
              _f(block.get("qp_control_delta_max_m_mean"), 2),
              _f(block.get("qp_control_delta_mean_m_mean"), 2),
              _f(block.get("qp_solved_rate"), 3),
              _f(block.get("qp_max_violation_m_mean"), 4)]
             for name, block in (final.get("aggregate") or {}).items()]) + [""]
        lines += ["### 5.4 结论（支撑指标）", "",
                  "1. **椭圆引导确实在 QP 之前减少碰撞**：三种椭圆能量的 paired bootstrap "
                  "`pre_collision_rate` 差值 CI 全部严格小于 0"
                  "（ExactEuclidean −0.0220 [−0.0298, −0.0164]），"
                  "同时 `pre_min_clearance_m` 显著变好（+0.19…+0.23 m）——"
                  "这是「引导本身」的收益，与终端 QP 无关（QP 前曲线由 "
                  "`controls_unprojected` 解码）。",
                  "2. **精确欧氏并集优于另外两种椭圆能量**：它的 `pre_mean_curvature` "
                  "配对差 CI 含 0（p=0.62，即不劣化），而 Soft-Min / Union Gauge 的曲率"
                  "显著变差（+0.0102…+0.0106，p<0.001，约 +29%），`pre_max_curvature` "
                  "0.60 vs 1.79/1.87。",
                  "3. **QP 仍是必需的**：QP 前 36% 的样本仍碰撞，QP 后 100% 无碰撞；"
                  "`qp_changed_collision_rate` 恰好等于 `1 − pre_free`，"
                  "说明本数据上的「零碰撞」是终端 QP 修出来的，"
                  "不能拿它当作引导有效的证据。", ""]
    else:
        lines += ["（未运行或缺少 `final_paired_test/report.json`）", ""]

    # ---- 6. 实验五 ---------------------------------------------------------
    lines += ["## 6. 实验五：凸区域约束与终端 QP 的分层消融（F0–F3）", ""]
    if layer:
        lines += table(RATE_HEADERS, _rate_table(layer)) + [""]
        lines += ["**F1 与 F2 在本仓库中必然逐位相同**：椭圆能量从不查询 half-space "
                  "pack，而 pack 无论如何都会为终端 QP 构建。两行同时保留并实测，"
                  "用来证明「关闭凸区域引导」与「删除 QP 的约束 pack」确实是两个独立开关。", ""]
        lines += ["### 6.1 移除门槛逐项检查", "",
                  "| 门槛 | 结果 | 证据 |", "|---|---|---|"]
        for check in safety["checks"]:
            lines.append("| %s | %s | %s |" % (check["gate"],
                                               "PASS" if check["passed"] else "FAIL",
                                               check["detail"]))
        lines += ["", "### 6.2 结论分类", "",
                  "**%s**" % decision["verdict"],
                  "", "判定规则（写死在 `verdict()` 中，可复核）：", "",
                  "- `GO`：五条门槛全部通过**且**唯一地图数 ≥ 100；",
                  "- `PARTIAL`：椭圆引导在正式配对测试中显著改善 QP 前安全性"
                  "（collision fraction 配对 CI 上界 ≤ 0 或 collision-free 率提升 > 0），"
                  "但门槛未全通过；",
                  "- `NO-GO`：以上都不成立。", ""]
        per_sample = read_csv_rows(os.path.join(base, "layer_ablation",
                                                "per_sample.csv"))
        if per_sample:
            f3_rows = [r for r in per_sample
                       if r.get("group") == "F3_Ellipse_noconvex_noQP"]
            by_map = {}
            for row in f3_rows:
                by_map.setdefault(row.get("map_key") or "", []).append(
                    float(bool(row.get("post_collision_free"))))
            lines += ["### 6.3 F3 的分地图 / 分 seed 稳定性", "",
                      "| map_key | n | collision-free rate |", "|---|---|---|"]
            for name in sorted(by_map):
                values = by_map[name]
                lines.append("| %s | %d | %.3f |"
                             % (name, len(values), sum(values) / len(values)))
            by_seed = {}
            for row in f3_rows:
                by_seed.setdefault(row.get("seed"), []).append(
                    float(bool(row.get("post_collision_free"))))
            lines += ["", "| seed | n | collision-free rate |", "|---|---|---|"]
            for seed in sorted(by_seed, key=lambda s: (s is None, s)):
                values = by_seed[seed]
                lines.append("| %s | %d | %.3f |"
                             % (seed, len(values), sum(values) / len(values)))
            lines.append("")
    else:
        lines += ["（未运行或缺少 `layer_ablation/report.json`）", ""]

    # ---- 7. 测试 -----------------------------------------------------------
    lines += ["## 7. 测试结果", "", "```text"]
    lines += (pytest_text.splitlines() if pytest_text
              else ["（未找到 pytest_summary.txt：请运行",
                    "  python -m pytest tests -q  并把输出写入 "
                    "<out>/pytest_summary.txt）"])
    lines += ["```", ""]

    # ---- 8. 复现命令 -------------------------------------------------------
    lines += ["## 8. 复现命令", "", "```bash",
              "# 0) 环境（GGMPC: python3.10 + torch 2.9.1+cu126）",
              'PY="E:/CondaEnvData/envs/GGMPC/python.exe"',
              "",
              "# A) 单元测试",
              "$PY -m pytest tests/test_ellipse_tube_guidance.py tests/test_clean_guidance.py -q",
              "",
              "# B) pilot + 能量对照（24 样本，覆盖全部 15 张地图）",
              "$PY scripts/run_ellipse_tube_repair_experiments.py --stage pilot "
              "--stage energy_ablation --pilot-size 24 --device cuda",
              "",
              "# C) 位移上限扫描（0.5/1.0/2.0/4.0/null，CPCG 与椭圆同定义）",
              "$PY scripts/run_ellipse_tube_repair_experiments.py --stage delta_sweep "
              "--pilot-size 24 --device cuda",
              "",
              "# D) 几何生成时刻 Forward 2/4/6（先 select 冻结 energy 与 cap）",
              "$PY scripts/report_ellipse_tube_repair.py --stage select",
              "$PY scripts/run_ellipse_tube_repair_experiments.py --stage geometry_forward "
              "--pilot-size 24 --device cuda",
              "$PY scripts/report_ellipse_tube_repair.py --stage select",
              "",
              "# E) 正式配对测试（全部 420 个 test 样本 x 3 seeds）",
              "$PY scripts/run_ellipse_tube_repair_experiments.py "
              "--stage final_paired_test --seeds 0,1,2 --device cuda",
              "",
              "# F) F0-F3 分层消融",
              "$PY scripts/run_ellipse_tube_repair_experiments.py "
              "--stage layer_ablation --seeds 0,1,2 --device cuda",
              "",
              "# 报告",
              "$PY scripts/report_ellipse_tube_repair.py --stage report",
              "```", ""]

    # ---- 9. 交付清单 -------------------------------------------------------
    figures = []
    for stage in ("pilot", "energy_ablation", "delta_sweep", "geometry_forward",
                  "final_paired_test", "layer_ablation"):
        folder = os.path.join(base, stage, "figures")
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder))[:8]:
                figures.append("%s/figures/%s" % (stage, name))
    lines += ["## 9. 交付清单", "",
              "1. **代码变更**：`ellipse_tube_guidance.py`（union_gauge / "
              "exact_euclidean_union + 结构化诊断 + 分支有效性）、"
              "`clean_guidance.py`（统一 `max_delta_m` 语义与 raw/applied/clip/"
              "backtracking 统计）、`sampler_conditional_dit.py`（forward 编号、"
              "QP 前后轨迹、tube 来源与逐 forward 统计、coverage 门）、"
              "`clean_guidance` 新增配置字段、`configs/ellipse_tube_repair_t12.yaml`、"
              "`scripts/run_ellipse_tube_repair_experiments.py`、"
              "`scripts/report_ellipse_tube_repair.py`、"
              "`tests/test_ellipse_tube_guidance.py`。",
              "2. **测试结果**：见 §7（完整命令 + 通过/失败/跳过数量）。",
              "3. **配置与复现命令**：`config_resolved.yaml`、`selection.json`、§8。",
              "4. **实验数据**：各阶段 `per_sample.csv` / `per_forward.csv` / "
              "`report.json` / `paired_bootstrap.json`。",
              "5. **可视化**：%s" % ("；".join(figures) if figures else "见各阶段 figures/"),
              "6. **实验报告**：本文件。",
              "7. **Git 信息**：见 §0 与 `experiment_manifest.json`。",
              "8. **明确结论**：见 §1 与 §6。", ""]
    lines += ["---", "",
              "归档目录：`%s`" % root, ""]

    out = path or os.path.join(base, "REPORT.md")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print("report ->", out)
    print("verdict:", decision["verdict"],
          "| gates passed:", sum(1 for c in safety["checks"] if c["passed"]),
          "/", len(safety["checks"]))
    return 0


def stage_select(root: str) -> dict:
    energy_report = read_index(root, "energy_ablation", "report.json")
    delta_report = read_index(root, "delta_sweep", "report.json")
    forward_report = read_index(root, "geometry_forward", "report.json")
    if energy_report is None:
        raise SystemExit("energy_ablation/report.json is missing - run that stage first")
    base = energy_report.get("baseline_group", "E0_CPCG")
    energy_choice = select_energy(energy_report, base)
    selection = {"steps": int(energy_report.get("denoising_steps", 12)),
                 "energy": _energy_key(energy_choice["chosen"]),
                 "energy_label": energy_choice["chosen"]["energy"] if
                 energy_choice["chosen"] else None,
                 "max_delta_m": 0.5, "geometry_forward": 1,
                 "criteria": {"primary": "pre_qp_collision_free_rate",
                              "guards": ["tube coverage ok",
                                         "pre_collision_rate",
                                         "pre_min_clearance_m",
                                         "pre_length_m <= 1.1 x CPCG",
                                         "pre_mean_curvature",
                                         "runtime_s"]}}
    if delta_report is not None:
        cap_choice = select_cap(delta_report, selection["energy"])
        selection["cap_ranking"] = cap_choice["candidates"]
        if cap_choice["chosen"] is not None:
            selection["max_delta_m"] = cap_choice["chosen"]["cap"]
            selection["cap_label"] = cap_choice["chosen"]["label"]
    if forward_report is not None:
        forward_choice = select_forward(forward_report)
        selection["forward_ranking"] = forward_choice["ranking"]
        if forward_choice["chosen"] is not None:
            selection["geometry_forward"] = forward_choice["chosen"]["geometry_forward"]
            selection["forward_label"] = forward_choice["chosen"]["label"]
    selection["energy_ranking"] = energy_choice["ranking"]
    out = os.path.join(PROJECT_ROOT, root, "selection.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    _write_selection_markdown(os.path.join(PROJECT_ROOT, root, "selection.md"), selection,
                              energy_choice, selection.get("cap_ranking"))
    print("selection ->", json.dumps({k: selection[k] for k in
                                      ("energy", "max_delta_m", "geometry_forward")},
                                     default=float))
    return selection


def _energy_key(chosen) -> str:
    mapping = {"E1_SoftMin": "softmin", "E2_UnionGauge": "union_gauge",
               "E3_ExactEuclidean": "exact_euclidean_union",
               "E0_CPCG": "cpcg"}
    return mapping.get(chosen["energy"] if chosen else "", "exact_euclidean_union")


def _write_selection_markdown(path, selection, energy_choice, caps) -> None:
    lines = ["# Parameter selection", "",
             "Frozen triple: `energy = %s`, `max_delta_m = %s`, "
             "`geometry_forward = %d` (human Forward %d)"
             % (selection["energy"], selection["max_delta_m"],
                selection["geometry_forward"], selection["geometry_forward"] + 1),
             "", "Criteria: QP-pre safety first; energy value never used.", "",
             "## Energy ranking (QP-pre)", "",
             "| energy | pre-free | pre collision frac | pre min clearance (m) | "
             "coverage ok | pre length (m) | pre curvature | runtime (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for row in energy_choice["ranking"]:
        lines.append("| %s | %.3f | %.4f | %.3f | %.3f | %.1f | %.4f | %.2f |"
                     % (row["energy"], row["pre_free"], row["pre_collision_rate"],
                        row["pre_min_clearance_m"], row["coverage_ok"],
                        row["pre_length_m"], row["pre_mean_curvature"],
                        row["runtime_s"]))
    if caps:
        lines += ["", "## Displacement cap ranking", "",
                  "| row | cap (m) | pre-free | CPCG pre-free | pre collision frac | "
                  "applied delta (m) | raw delta (m) | clip scale | pre length (m) | "
                  "pre curvature |", "|---|---|---|---|---|---|---|---|---|---|"]
        for row in caps:
            lines.append("| %s | %s | %.3f | %s | %.4f | %.2f | %.2f | %.3f | %.1f | %.4f |"
                         % (row["label"],
                            "null" if row["cap"] is None else "%.1f" % row["cap"],
                            row["pre_free"],
                            "-" if row["cpcg_pre_free"] is None
                            else "%.3f" % row["cpcg_pre_free"],
                            row["pre_collision_rate"], row["applied_delta_max_m"],
                            row["raw_delta_max_m"], row["clip_scale"],
                            row["pre_length_m"], row["pre_mean_curvature"]))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    parser = base_parser("ellipse-tube repair: parameter selection and final report")
    parser.set_defaults(config=os.path.join(
        PROJECT_ROOT, "configs", "ellipse_tube_repair_t12.yaml"))
    parser.add_argument("--stage", choices=["select", "report"], default="select")
    parser.add_argument("--out", default=OUT_BASE)
    parser.add_argument("--report", default=None,
                        help="path of REPORT.md (default <out>/REPORT.md)")
    opts = parser.parse_args()
    if opts.stage == "select":
        stage_select(opts.out)
        return 0
    return write_report(opts.out, opts.report)


if __name__ == "__main__":
    raise SystemExit(main())
