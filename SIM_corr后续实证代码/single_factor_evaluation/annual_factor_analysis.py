# -*- coding: utf-8 -*-
"""
SIM_corr 年度绩效分析
--------------------
读取 evaluate_sim_corr.py 已完成的周频单因子回测结果，
按自然年度统计指定分组（默认 G10）的年度收益、年化波动率、
夏普比率、最大回撤、沪深300指数收益和超额收益。

默认输入：
  results/latest_successful_run.txt
  <run_dir>/W/02_groups/group_returns_net.csv
  <run_dir>/W/00_audit/sample_and_schedule.csv
  index_000300_daily.csv

用法（在 single_factor_evaluation 目录运行）：
  python annual_factor_analysis.py
  python annual_factor_analysis.py --group G10
  python annual_factor_analysis.py --index-file "D:\\path\\index_000300_daily.csv"
  python annual_factor_analysis.py --run-dir "D:\\path\\results\\run_xxx"

说明：
1. 策略收益使用费用后周收益（net）。
2. G10按本项目定义为 SIM_corr 最高的十分组。
3. 指数收益用沪深300日收盘价，按每期 signal close 到 end close 匹配。
4. 年度收益为该自然年周收益复利；2015、2024等不完整年度会标记。
5. 超额收益 = 策略年度收益 - 沪深300年度收益，单位为百分点。
6. 夏普比率无风险利率按0，年化因子按52周。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_dates(values: pd.Series) -> pd.Series:
    """兼容 20240930、2024-09-30 等日期格式。"""
    s = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    compact = s.str.fullmatch(r"\d{8}", na=False)
    out.loc[compact] = pd.to_datetime(s.loc[compact], format="%Y%m%d", errors="coerce")
    out.loc[~compact] = pd.to_datetime(s.loc[~compact], errors="coerce")
    if out.isna().any():
        bad = values[out.isna()].head(5).tolist()
        raise ValueError(f"日期字段存在无法识别的值，例如：{bad}")
    return out


def locate_run_dir(root: Path, specified: str | None) -> Path:
    if specified:
        p = Path(specified)
        if not p.is_absolute():
            p = (root / p).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"回测结果目录不存在：{p}")
        return p

    latest = root / "results" / "latest_successful_run.txt"
    if not latest.is_file():
        raise FileNotFoundError(
            f"未找到 {latest}。请先运行 evaluate_sim_corr.py，"
            "或通过 --run-dir 指定结果目录。"
        )
    raw = latest.read_text(encoding="utf-8-sig").strip().strip('"')
    p = Path(raw)
    if not p.is_absolute():
        p = (root / p).resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"latest_successful_run.txt 指向的目录不存在：{p}")
    return p


def locate_index_file(root: Path, specified: str | None) -> Path:
    if specified:
        p = Path(specified)
        if not p.is_absolute():
            p = (root / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"沪深300指数文件不存在：{p}")
        return p

    candidates = [
        root / "index_000300_daily.csv",
        root.parent / "index_000300_daily.csv",
        root.parent / "multifactor_model" / "index_000300_daily.csv",
        root.parent / "multifactor_model" / "data" / "index_000300_daily.csv",
        root.parent / "tushare_Ashare_data" / "raw_data" / "index_000300_daily.csv",
    ]
    existing = [p.resolve() for p in candidates if p.is_file()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise FileExistsError(
            "发现多个 index_000300_daily.csv，请用 --index-file 明确指定：\n"
            + "\n".join(str(p) for p in existing)
        )

    # 常见目录均未找到时，再在项目目录内按文件名搜索。
    matches = [
        p.resolve()
        for p in root.parent.rglob("index_000300_daily.csv")
        if "single_factor_evaluation" not in p.parts
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            "未自动找到 index_000300_daily.csv。请使用 --index-file "
            "指定该文件的完整路径。"
        )
    raise FileExistsError(
        "找到多个 index_000300_daily.csv，请用 --index-file 明确指定：\n"
        + "\n".join(str(p) for p in matches[:20])
    )


def read_strategy_returns(run_dir: Path, group: str):
    ret_path = run_dir / "W" / "02_groups" / "group_returns_net.csv"
    schedule_path = run_dir / "W" / "00_audit" / "sample_and_schedule.csv"

    if not ret_path.is_file():
        raise FileNotFoundError(f"缺少策略周收益文件：{ret_path}")
    if not schedule_path.is_file():
        raise FileNotFoundError(f"缺少调仓日期文件：{schedule_path}")

    raw = pd.read_csv(ret_path, encoding="utf-8-sig")
    if raw.empty or len(raw.columns) < 2:
        raise ValueError(f"策略收益文件为空或格式不正确：{ret_path}")

    date_col = raw.columns[0]
    raw[date_col] = parse_dates(raw[date_col])
    raw = raw.set_index(date_col).sort_index()
    raw.index.name = "end"
    if raw.index.duplicated().any():
        raise ValueError("group_returns_net.csv 存在重复结束日期")

    if group not in raw.columns:
        raise ValueError(
            f"收益文件中找不到分组 {group}。可用列为：{list(raw.columns)}"
        )
    for c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    sched = pd.read_csv(schedule_path, encoding="utf-8-sig")
    required = {"signal", "entry", "end"}
    if not required.issubset(sched.columns):
        raise ValueError(f"调仓日期文件缺少字段：{sorted(required - set(sched.columns))}")
    for c in ["signal", "entry", "end"]:
        sched[c] = parse_dates(sched[c])
    if sched["end"].duplicated().any():
        raise ValueError("sample_and_schedule.csv 存在重复 end 日期")

    detail = raw[[group]].rename(columns={group: "strategy_return"}).reset_index()
    detail = detail.merge(
        sched[["signal", "entry", "end"]],
        on="end",
        how="left",
        validate="one_to_one",
    )
    if detail["signal"].isna().any():
        missing = detail.loc[detail["signal"].isna(), "end"].dt.strftime("%Y-%m-%d").head(10)
        raise ValueError(
            "部分策略收益日期无法匹配调仓计划，示例：" + ", ".join(missing.tolist())
        )
    if detail["strategy_return"].isna().any():
        raise ValueError("策略周收益存在缺失值，不能直接计算年度绩效")
    detail = detail.sort_values("end").reset_index(drop=True)
    return detail, raw


def read_index(index_path: Path) -> pd.Series:
    idx = pd.read_csv(index_path, encoding="utf-8-sig", dtype={"trade_date": str})
    if "trade_date" not in idx.columns:
        if "date" in idx.columns:
            date_col = "date"
        else:
            raise ValueError("指数文件必须包含 trade_date 或 date 字段")
    else:
        date_col = "trade_date"

    if "close" not in idx.columns:
        raise ValueError("指数文件缺少 close 收盘价字段")

    if "ts_code" in idx.columns:
        codes = idx["ts_code"].astype(str).str.upper()
        if codes.eq("000300.SH").any():
            idx = idx.loc[codes.eq("000300.SH")].copy()
        elif codes.nunique() > 1:
            raise ValueError(
                "指数文件包含多个 ts_code，但没有找到 000300.SH，请检查文件"
            )

    idx["date"] = parse_dates(idx[date_col])
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    idx = idx.dropna(subset=["date", "close"]).sort_values("date")
    if idx["date"].duplicated().any():
        raise ValueError("沪深300指数文件存在重复交易日期")
    if (idx["close"] <= 0).any():
        raise ValueError("沪深300指数 close 存在非正数")

    # 排序后建立日期到收盘价的映射；原始文件即使倒序也不会影响结果。
    return idx.set_index("date")["close"].sort_index()


def read_open_calendar(root: Path) -> pd.DatetimeIndex | None:
    calendar_path = (
        root.parent / "tushare_Ashare_data" / "raw_data" / "trade_calendar.csv"
    )
    if not calendar_path.is_file():
        return None

    cal = pd.read_csv(calendar_path, encoding="utf-8-sig", dtype=str)
    if not {"cal_date", "is_open"}.issubset(cal.columns):
        return None
    if "exchange" in cal.columns and cal["exchange"].nunique() > 1:
        sse = cal.loc[cal["exchange"].eq("SSE")]
        if not sse.empty:
            cal = sse
    cal["date"] = parse_dates(cal["cal_date"])
    is_open = pd.to_numeric(cal["is_open"], errors="coerce")
    return pd.DatetimeIndex(cal.loc[is_open.eq(1), "date"].sort_values())


def annual_metrics(
    frame: pd.DataFrame,
    return_col: str,
    index_col: str,
    year: int,
    open_days: pd.DatetimeIndex | None,
    periods_per_year: int = 52,
    risk_free_rate: float = 0.0,
) -> dict:
    x = frame.loc[frame["end"].dt.year.eq(year)].copy()
    r = x[return_col].to_numpy(dtype=float)
    b = x[index_col].to_numpy(dtype=float)

    if len(r) == 0:
        return {}

    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError(f"{year}年策略收益含无效值或收益率小于等于-100%")
    if not np.isfinite(b).all() or (b <= -1).any():
        raise ValueError(f"{year}年指数收益含无效值或收益率小于等于-100%")

    annual_return = float(np.prod(1.0 + r) - 1.0)
    index_return = float(np.prod(1.0 + b) - 1.0)

    sd = float(np.std(r, ddof=1)) if len(r) > 1 else np.nan
    annual_vol = sd * np.sqrt(periods_per_year) if np.isfinite(sd) else np.nan
    sharpe = (
        (float(np.mean(r)) - risk_free_rate / periods_per_year)
        / sd
        * np.sqrt(periods_per_year)
        if np.isfinite(sd) and sd > 0
        else np.nan
    )

    nav = np.r_[1.0, np.cumprod(1.0 + r)]
    peak = np.maximum.accumulate(nav)
    drawdown = nav / peak - 1.0
    max_drawdown = float(-np.min(drawdown))  # 输出正数，便于与原表一致

    if open_days is not None:
        ydays = open_days[open_days.year == year]
        if len(ydays):
            full_year = (
                x["signal"].min() <= ydays.min()
                and x["end"].max() >= ydays.max()
            )
        else:
            full_year = False
    else:
        # 没有交易日历时按自然日期粗略判断，并在备注中提示。
        full_year = (
            x["signal"].min() <= pd.Timestamp(year=year, month=1, day=1)
            and x["end"].max() >= pd.Timestamp(year=year, month=12, day=31)
        )

    return {
        "年份": year,
        "年度覆盖": "完整年度" if full_year else "部分年度",
        "周数": len(r),
        "收益率(%)": annual_return * 100,
        "年化波动率(%)": annual_vol * 100 if np.isfinite(annual_vol) else np.nan,
        "夏普比": sharpe,
        "最大回撤(%)": max_drawdown * 100,
        "指数收益(%)": index_return * 100,
        "超额收益(百分点)": (annual_return - index_return) * 100,
        "起始信号日": x["signal"].min().strftime("%Y-%m-%d"),
        "结束日期": x["end"].max().strftime("%Y-%m-%d"),
    }


def main():
    parser = argparse.ArgumentParser(description="SIM_corr 分年度绩效分析")
    parser.add_argument("--run-dir", default=None, help="指定单因子回测结果目录；默认读取 latest_successful_run.txt")
    parser.add_argument("--index-file", default=None, help="沪深300日行情 CSV 完整路径")
    parser.add_argument("--group", default="G10", help="分析分组，默认 G10（SIM_corr 最高组）")
    parser.add_argument("--periods-per-year", type=int, default=52)
    parser.add_argument("--risk-free-rate", type=float, default=0.0, help="年化无风险利率，默认0")
    parser.add_argument("--output-dir", default=None, help="结果输出目录；默认在本次 run 目录下创建 annual_analysis")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    run_dir = locate_run_dir(root, args.run_dir)
    index_path = locate_index_file(root, args.index_file)

    print(f"回测结果目录：{run_dir}")
    print(f"沪深300指数文件：{index_path}")
    print(f"分析分组：{args.group}")

    detail, all_returns = read_strategy_returns(run_dir, args.group)
    index_close = read_index(index_path)

    detail["signal_close"] = detail["signal"].map(index_close)
    detail["end_close"] = detail["end"].map(index_close)
    missing = detail.loc[
        detail["signal_close"].isna() | detail["end_close"].isna(),
        ["signal", "end"],
    ]
    if not missing.empty:
        raise ValueError(
            "指数文件缺少与策略调仓日期对应的收盘价，示例：\n"
            + missing.head(10).to_string(index=False)
        )

    detail["index_return"] = detail["end_close"] / detail["signal_close"] - 1.0
    if (detail["index_return"] <= -1).any():
        raise ValueError("指数收益出现小于等于-100%的异常值")

    open_days = read_open_calendar(root)
    if open_days is None:
        print("提示：未找到交易日历，年度完整性将按自然日期近似判断。")
    else:
        print("已读取交易日历，用于识别完整年度和部分年度。")

    years = sorted(detail["end"].dt.year.unique().tolist())
    selected_rows = []
    for year in years:
        row = annual_metrics(
            detail,
            "strategy_return",
            "index_return",
            int(year),
            open_days,
            periods_per_year=args.periods_per_year,
            risk_free_rate=args.risk_free_rate,
        )
        if row:
            selected_rows.append(row)

    selected = pd.DataFrame(selected_rows)

    # 对全部十分组同时生成年度表，便于后续检查各组年度收益梯度。
    all_group_rows = []
    for group in [c for c in all_returns.columns if str(c).upper().startswith("G")]:
        group_detail = detail[["signal", "entry", "end", "index_return"]].copy()
        group_detail["strategy_return"] = pd.to_numeric(all_returns[group].to_numpy(), errors="coerce")
        if group_detail["strategy_return"].isna().any():
            raise ValueError(f"{group} 周收益存在缺失值")
        for year in years:
            row = annual_metrics(
                group_detail,
                "strategy_return",
                "index_return",
                int(year),
                open_days,
                periods_per_year=args.periods_per_year,
                risk_free_rate=args.risk_free_rate,
            )
            if row:
                row["分组"] = group
                all_group_rows.append(row)
    all_groups = pd.DataFrame(all_group_rows)

    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = (root / output_dir).resolve()
    else:
        output_dir = run_dir / "annual_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    selected.to_csv(
        output_dir / f"annual_performance_{args.group}.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )
    all_groups.to_csv(
        output_dir / "annual_performance_all_groups.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    detail_out = detail[
        [
            "signal", "entry", "end", "strategy_return",
            "signal_close", "end_close", "index_return",
        ]
    ].copy()
    detail_out.to_csv(
        output_dir / f"annual_weekly_detail_{args.group}.csv",
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8f",
    )

    # 生成与原表结构相近的年度收益对比图。
    plot = selected.copy()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(plot))
    width = 0.36
    ax.bar(x - width / 2, plot["收益率(%)"], width, label=f"{args.group} net")
    ax.bar(x + width / 2, plot["指数收益(%)"], width, label="CSI300")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{int(y)}*" if coverage == "部分年度" else str(int(y))
            for y, coverage in zip(plot["年份"], plot["年度覆盖"])
        ]
    )
    ax.set_ylabel("Annual return (%)")
    ax.set_title(f"Annual Return: {args.group} vs CSI300 (* partial year)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"annual_performance_{args.group}.png", dpi=200)
    plt.close(fig)

    notes = f"""SIM_corr年度绩效分析说明

回测结果目录：{run_dir}
沪深300指数文件：{index_path}
分析分组：{args.group}
策略收益：group_returns_net.csv（费用后周收益）
基准收益：沪深300日收盘价，按每期 signal 收盘至 end 收盘计算
年化波动率：当年周收益样本标准差 × sqrt({args.periods_per_year})
夏普比率：当年平均周收益 / 当年周收益样本标准差 × sqrt({args.periods_per_year})
无风险利率：年化 {args.risk_free_rate:.4%}
最大回撤：每个自然年度单独将净值重置为1后计算，结果以正数百分比表示
超额收益：策略年度复利收益 - 沪深300年度复利收益（百分点）
注意：2015和2024可能是不完整年度，需结合“年度覆盖”列解释。
注意：输入的 index_000300_daily.csv 为 000300.SH 的 close 时，使用的是沪深300价格指数收益，不包含分红再投资。
"""
    (output_dir / "README_年度指标口径.txt").write_text(notes, encoding="utf-8")

    print("\n===== 年度绩效结果 =====")
    show_cols = [
        "年份", "年度覆盖", "周数", "收益率(%)", "年化波动率(%)",
        "夏普比", "最大回撤(%)", "指数收益(%)", "超额收益(百分点)",
    ]
    print(selected[show_cols].round(2).to_string(index=False))
    print(f"\n结果已保存至：{output_dir}")
    print("输出文件：")
    print(f"  annual_performance_{args.group}.csv")
    print("  annual_performance_all_groups.csv")
    print(f"  annual_weekly_detail_{args.group}.csv")
    print(f"  annual_performance_{args.group}.png")
    print("  README_年度指标口径.txt")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n年度分析失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
