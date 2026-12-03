
# -*- coding: utf-8 -*-
"""
Tushare Pro：全部A股历史数据批量下载

样本范围：20150101 - 20261125

最终输出：
每个指标单独保存CSV
行 = 交易日期
列 = 股票代码
值 = 指标数值

交易所：
SH = 上海证券交易所
SZ = 深圳证券交易所
BJ = 北京证券交易所

数据接口：
1. stock_basic
2. trade_cal
3. daily_basic
4. income_vip
5. cashflow_vip
6. balancesheet_vip
7. fina_indicator_vip

财务数据按照公告日期进行历史匹配，避免未来数据泄露。
"""

import os
import time
import logging
from pathlib import Path

import tushare as ts
import pandas as pd
import numpy as np
from tqdm import tqdm


# ============================================================
# 1. 参数设置
# ============================================================

TOKEN = os.getenv("TUSHARE_TOKEN", "")

START_DATE = "20150101"
END_DATE = "20261125"

# 分页参数
PAGE_SIZE = 5000

# 接口请求间隔
REQUEST_INTERVAL = 0.15

# 最大重试次数
MAX_RETRIES = 5

# 合并报表
REPORT_TYPE = "1"

# 是否下载北交所
INCLUDE_BJ = True

# 输出目录
BASE_DIR = Path(
    r"D:\研一\案例实务课\大作业\daima\tushare_Ashare_data"
)

RAW_DIR = BASE_DIR / "raw_data"

# 最终宽表保存位置
OUTPUT_DIR = Path(
    r"D:\研一\案例实务课\大作业\shiyanshuju"
)

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 日志
logging.basicConfig(
    filename=BASE_DIR / "download.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8"
)

if not TOKEN:
    raise ValueError(
        "未找到TUSHARE_TOKEN，请先设置环境变量。"
    )

pro = ts.pro_api(TOKEN)


# ============================================================
# 2. 通用接口请求函数
# ============================================================

def request_api(api_name, **kwargs):

    for attempt in range(MAX_RETRIES):

        try:
            df = pro.query(
                api_name,
                **kwargs
            )

            if df is None:
                return pd.DataFrame()

            return df

        except Exception as e:

            logging.warning(
                f"{api_name} 请求失败：{e}"
            )

            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep(2 ** attempt)

    return pd.DataFrame()


def get_paged_data(api_name, fields, **kwargs):
    """
    分页下载接口数据，避免单次返回数据不完整。
    """

    data_list = []
    offset = 0

    while True:

        df = request_api(
            api_name,
            fields=fields,
            limit=PAGE_SIZE,
            offset=offset,
            **kwargs
        )

        if df.empty:
            break

        data_list.append(df)

        if len(df) < PAGE_SIZE:
            break

        offset += PAGE_SIZE

        time.sleep(REQUEST_INTERVAL)

    if not data_list:
        return pd.DataFrame()

    result = pd.concat(
        data_list,
        ignore_index=True
    )

    return result.drop_duplicates()


# ============================================================
# 3. 获取全部A股股票列表
# ============================================================

def get_stock_list():

    cache_file = RAW_DIR / "stock_basic.csv"

    if cache_file.exists():

        print("读取股票列表缓存")

        stocks = pd.read_csv(
            cache_file,
            dtype=str
        )

    else:

        frames = []

        for status in ["L", "D", "P"]:

            df = request_api(
                "stock_basic",
                exchange="",
                list_status=status,
                fields=(
                    "ts_code,symbol,name,area,industry,"
                    "market,list_date,delist_date,"
                    "list_status,exchange"
                )
            )

            if not df.empty:
                frames.append(df)

            time.sleep(REQUEST_INTERVAL)

        stocks = pd.concat(
            frames,
            ignore_index=True
        ).drop_duplicates("ts_code")

        stocks = stocks[
            stocks["exchange"].isin(
                ["SSE", "SZSE", "BSE"]
            )
        ]

        stocks.to_csv(
            cache_file,
            index=False,
            encoding="utf-8-sig"
        )

    print("全部股票数量：", len(stocks))

    return stocks


# ============================================================
# 4. 获取交易日历
# ============================================================

def get_trade_dates():

    cache_file = RAW_DIR / "trade_calendar.csv"

    def fetch_calendar():

        cal = get_paged_data(
            "trade_cal",
            "exchange,cal_date,is_open,pretrade_date",
            exchange="SSE",
            start_date=START_DATE,
            end_date=END_DATE
        )

        cal.to_csv(
            cache_file,
            index=False,
            encoding="utf-8-sig"
        )

        return cal

    need_refresh = not cache_file.exists()

    if not need_refresh:

        cached = pd.read_csv(
            cache_file,
            dtype=str
        )

        # 缓存未覆盖当前起始日期时，必须重新下载，
        # 否则改 START_DATE 后仍只会用到旧缓存的日期范围
        cached_min = cached["cal_date"].min()

        if pd.isna(cached_min) or str(cached_min) > START_DATE:
            need_refresh = True

    if need_refresh:

        print("交易日历缓存缺失或范围不足，重新下载")

        calendar = fetch_calendar()

    else:

        calendar = pd.read_csv(
            cache_file,
            dtype=str
        )

    calendar["is_open"] = pd.to_numeric(
        calendar["is_open"],
        errors="coerce"
    )

    dates = calendar.loc[
        calendar["is_open"] == 1,
        "cal_date"
    ].astype(str).tolist()

    return sorted(dates)


# ============================================================
# 5. 下载每日指标
# ============================================================

def download_daily_basic(trade_dates):

    daily_dir = RAW_DIR / "daily_basic"
    daily_dir.mkdir(exist_ok=True)

    fields = (
        "ts_code,trade_date,close,total_mv,circ_mv,"
        "pe_ttm,pb,ps_ttm,dv_ttm"
    )

    data_list = []

    for date in tqdm(
        trade_dates,
        desc="下载每日指标"
    ):

        cache_file = daily_dir / f"{date}.csv"

        if cache_file.exists():

            df = pd.read_csv(
                cache_file,
                dtype=str
            )

        else:

            df = get_paged_data(
                "daily_basic",
                fields,
                trade_date=date
            )

            df.to_csv(
                cache_file,
                index=False,
                encoding="utf-8-sig"
            )

            time.sleep(REQUEST_INTERVAL)

        if not df.empty:
            data_list.append(df)

    if not data_list:
        return pd.DataFrame()

    daily = pd.concat(
        data_list,
        ignore_index=True
    )

    daily = daily.drop_duplicates(
        ["ts_code", "trade_date"]
    )

    print("每日指标记录数：", len(daily))

    return daily


# ============================================================
# 6. 获取财务报告期
# ============================================================

def get_report_periods():

    # 提前一年，保证样本起始年份也能匹配到最近一期已公告财报
    start_year = int(START_DATE[:4]) - 1

    periods = pd.date_range(
        start=f"{start_year}-06-30",
        end="2026-09-30",
        freq="QE"
    )

    return [
        d.strftime("%Y%m%d")
        for d in periods
    ]


# ============================================================
# 7. 下载财务数据
# ============================================================

def download_financial(api_name, fields, periods):

    api_dir = RAW_DIR / api_name
    api_dir.mkdir(exist_ok=True)

    data_list = []

    for period in tqdm(
        periods,
        desc=f"下载{api_name}"
    ):

        cache_file = api_dir / f"{period}.csv"

        if cache_file.exists():

            df = pd.read_csv(
                cache_file,
                dtype=str,
                low_memory=False
            )

        else:

            params = {
                "period": period
            }

            if api_name in [
                "income_vip",
                "cashflow_vip",
                "balancesheet_vip"
            ]:
                params["report_type"] = REPORT_TYPE

            df = get_paged_data(
                api_name,
                fields,
                **params
            )

            df.to_csv(
                cache_file,
                index=False,
                encoding="utf-8-sig"
            )

            time.sleep(REQUEST_INTERVAL)

        if not df.empty:
            data_list.append(df)

    if not data_list:
        return pd.DataFrame()

    result = pd.concat(
        data_list,
        ignore_index=True
    )

    return result.drop_duplicates()


# ============================================================
# 8. 下载全部财务报表
# ============================================================

def download_all_financial(periods):

    # 利润表
    income_fields = (
        "ts_code,ann_date,f_ann_date,end_date,"
        "report_type,revenue,total_revenue,"
        "n_income_attr_p,n_income,operate_profit"
    )

    income = download_financial(
        "income_vip",
        income_fields,
        periods
    )

    # 现金流量表
    cashflow_fields = (
        "ts_code,ann_date,f_ann_date,end_date,"
        "report_type,n_cashflow_act"
    )

    cashflow = download_financial(
        "cashflow_vip",
        cashflow_fields,
        periods
    )

    # 资产负债表
    balance_fields = (
        "ts_code,ann_date,f_ann_date,end_date,"
        "report_type,total_assets,total_liab,"
        "total_hldr_eqy_exc_min_int,fix_assets"
    )

    balance = download_financial(
        "balancesheet_vip",
        balance_fields,
        periods
    )

    # 财务指标
    indicator_fields = (
        "ts_code,ann_date,end_date,invest_capital"
    )

    indicator = download_financial(
        "fina_indicator_vip",
        indicator_fields,
        periods
    )

    print("\n财务数据下载完成：")
    print("利润表：", len(income))
    print("现金流量表：", len(cashflow))
    print("资产负债表：", len(balance))
    print("财务指标：", len(indicator))

    return income, cashflow, balance, indicator


# ============================================================
# 9. 财务数据预处理
# ============================================================

def prepare_financial(df, prefix):

    if df.empty:
        return df

    df = df.copy()

    # 统一日期格式
    for col in [
        "ann_date",
        "f_ann_date",
        "end_date"
    ]:

        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # 优先采用实际公告日期
    if "f_ann_date" in df.columns:

        df["available_date"] = (
            df["f_ann_date"].replace("", np.nan)
        )

        if "ann_date" in df.columns:

            df["available_date"] = (
                df["available_date"].fillna(
                    df["ann_date"].replace("", np.nan)
                )
            )

    else:

        df["available_date"] = df["ann_date"]

    # 删除没有公告日期的记录
    df = df[
        df["available_date"].notna()
        & (df["available_date"] != "")
    ]

    # 日期转换
    df["available_date"] = pd.to_datetime(
        df["available_date"],
        format="%Y%m%d",
        errors="coerce"
    )

    df["end_date"] = pd.to_datetime(
        df["end_date"],
        format="%Y%m%d",
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "available_date",
            "end_date"
        ]
    )

    # 只保留样本结束日前已公告的数据
    df = df[
        df["available_date"]
        <= pd.to_datetime(END_DATE)
    ]

    # 所有非键字段添加前缀
    rename_dict = {}

    for col in df.columns:

        if col not in [
            "ts_code",
            "available_date",
            "end_date"
        ]:

            rename_dict[col] = f"{prefix}_{col}"

    df = df.rename(
        columns=rename_dict
    )

    df = df.rename(
        columns={
            "available_date": f"{prefix}_available_date",
            "end_date": f"{prefix}_end_date"
        }
    )

    available_col = f"{prefix}_available_date"
    end_col = f"{prefix}_end_date"

    # 去重
    df = df.sort_values(
        [
            "ts_code",
            available_col,
            end_col
        ]
    )

    df = df.drop_duplicates(
        [
            "ts_code",
            available_col,
            end_col
        ],
        keep="last"
    )

    return df


# ============================================================
# 10. 按公告日期合并财务数据
# ============================================================

def merge_financial_asof(daily, financial, prefix):

    if financial.empty:
        return daily

    left = daily.copy()

    right = prepare_financial(
        financial,
        prefix
    )

    if right.empty:
        return left

    available_col = f"{prefix}_available_date"

    # 交易日期统一为datetime
    left["trade_date"] = pd.to_datetime(
        left["trade_date"],
        format="%Y%m%d",
        errors="coerce"
    )

    left = left.dropna(
        subset=["trade_date"]
    )

    # merge_asof要求按照匹配日期排序
    left = left.sort_values(
        ["trade_date", "ts_code"]
    )

    right = right.sort_values(
        [available_col, "ts_code"]
    )

    merged = pd.merge_asof(
        left,
        right,
        left_on="trade_date",
        right_on=available_col,
        by="ts_code",
        direction="backward",
        allow_exact_matches=True
    )

    # 不在这里转换日期格式
    # 等所有财务数据合并完成后统一转换

    return merged


# ============================================================
# 11. 构建完整股票数据面板
# ============================================================

def build_panel(
    daily,
    stocks,
    income,
    cashflow,
    balance,
    indicator
):

    print("\n开始合并财务数据...")

    if daily.empty:
        raise RuntimeError(
            "每日指标为空，请检查Tushare接口权限。"
        )

    panel = daily.copy()

    # 股票基本信息
    stock_info = stocks[
        [
            "ts_code",
            "name",
            "industry",
            "market",
            "list_date",
            "delist_date"
        ]
    ].drop_duplicates("ts_code")

    panel = panel.merge(
        stock_info,
        on="ts_code",
        how="left"
    )

    # 逐个合并财务报表
    panel = merge_financial_asof(
        panel,
        income,
        "income"
    )

    print("利润表合并完成")

    panel = merge_financial_asof(
        panel,
        cashflow,
        "cashflow"
    )

    print("现金流量表合并完成")

    panel = merge_financial_asof(
        panel,
        balance,
        "balance"
    )

    print("资产负债表合并完成")

    panel = merge_financial_asof(
        panel,
        indicator,
        "indicator"
    )

    print("财务指标合并完成")

    # 只保留股票实际上市期间的记录，
    # 过滤上市前/退市后的异常行情（如北交所股票上市前的零星历史记录）
    list_dt = pd.to_datetime(
        panel["list_date"], format="%Y%m%d", errors="coerce"
    )
    delist_dt = pd.to_datetime(
        panel["delist_date"], format="%Y%m%d", errors="coerce"
    )
    trade_dt = pd.to_datetime(panel["trade_date"])

    in_window = (
        (list_dt.isna() | (trade_dt >= list_dt))
        & (delist_dt.isna() | (trade_dt <= delist_dt))
    )

    panel = panel.loc[in_window].copy()

    # 交易日期转换
    panel["trade_date"] = pd.to_datetime(
        panel["trade_date"]
    ).dt.strftime("%Y%m%d")

    # 去重和排序
    panel = panel.drop_duplicates(
        ["ts_code", "trade_date"]
    )

    panel = panel.sort_values(
        ["trade_date", "ts_code"]
    )

    print("最终面板记录数：", len(panel))
    print("股票数量：", panel["ts_code"].nunique())
    print("交易日期数量：", panel["trade_date"].nunique())

    return panel


# ============================================================
# 12. 生成各指标宽表
# ============================================================

def save_wide_data(panel):

    print("\n开始生成指标宽表...")

    # 原始指标名称与合并后字段名称对应关系
    field_mapping = {

        # 利润表
        "revenue": "income_revenue",
        "total_revenue": "income_total_revenue",
        "n_income_attr_p": "income_n_income_attr_p",
        "n_income": "income_n_income",
        "operate_profit": "income_operate_profit",

        # 现金流量表
        "n_cashflow_act": "cashflow_n_cashflow_act",

        # 资产负债表
        "total_assets": "balance_total_assets",
        "total_liab": "balance_total_liab",
        "total_hldr_eqy_exc_min_int":
            "balance_total_hldr_eqy_exc_min_int",
        "fix_assets": "balance_fix_assets",

        # 财务指标
        "invest_capital": "indicator_invest_capital",

        # 每日指标
        "total_mv": "total_mv",
        "circ_mv": "circ_mv",
        "pe_ttm": "pe_ttm",
        "pb": "pb",
        "ps_ttm": "ps_ttm",
        "dv_ttm": "dv_ttm",
        "close": "close"
    }

    # 交易所代码
    exchange_mapping = {
        "sh": ".SH",
        "sz": ".SZ"
    }

    if INCLUDE_BJ:
        exchange_mapping["bj"] = ".BJ"

    # 日期格式
    panel = panel.copy()

    panel["trade_date"] = pd.to_datetime(
        panel["trade_date"],
        format="%Y%m%d"
    ).dt.strftime("%Y-%m-%d")

    # 逐个指标生成CSV
    for field_name, source_col in field_mapping.items():

        if source_col not in panel.columns:

            print(
                f"跳过 {field_name}："
                f"未找到字段 {source_col}"
            )

            continue

        print(f"\n正在处理指标：{field_name}")

        for exchange, suffix in exchange_mapping.items():

            # 筛选交易所
            sub = panel[
                panel["ts_code"].astype(str).str.endswith(
                    suffix
                )
            ][
                ["trade_date", "ts_code", source_col]
            ].copy()

            if sub.empty:
                print(f"{field_name}_{exchange}: 无数据")
                continue

            # 数值转换
            sub[source_col] = pd.to_numeric(
                sub[source_col],
                errors="coerce"
            )

            # 日期为行，股票代码为列
            wide = sub.pivot_table(
                index="trade_date",
                columns="ts_code",
                values=source_col,
                aggfunc="last"
            )

            # 日期升序
            wide = wide.sort_index()

            # 股票代码排序
            wide = wide.reindex(
                sorted(wide.columns),
                axis=1
            )

            # 保存CSV
            output_file = OUTPUT_DIR / (
                f"{field_name}_{exchange}.csv"
            )

            wide.to_csv(
                output_file,
                encoding="utf-8-sig",
                index_label="trade_date",
                float_format="%.6f"
            )

            print(
                f"已保存：{output_file.name} | "
                f"日期数：{len(wide)} | "
                f"股票数：{len(wide.columns)}"
            )

    print("\n全部指标宽表生成完成！")
    print("保存路径：", OUTPUT_DIR.resolve())


# ============================================================
# 13. 数据质量检查
# ============================================================

def check_data(panel):

    print("\n" + "=" * 60)
    print("数据质量检查")
    print("=" * 60)

    print("总记录数：", len(panel))

    print(
        "股票数量：",
        panel["ts_code"].nunique()
    )

    print(
        "交易日期数量：",
        panel["trade_date"].nunique()
    )

    print("\n字段缺失率：")

    missing_rate = (
        panel.isna()
        .mean()
        .sort_values(ascending=False)
        .round(4)
    )

    print(missing_rate)

    # 检查重复记录
    duplicate_count = panel.duplicated(
        ["ts_code", "trade_date"]
    ).sum()

    print("\n重复的股票-交易日记录：", duplicate_count)

    # 检查交易日期范围
    print(
        "最早交易日：",
        panel["trade_date"].min()
    )

    print(
        "最晚交易日：",
        panel["trade_date"].max()
    )


# ============================================================
# 14. 主程序
# ============================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("Tushare 全部A股数据下载程序")
    print("=" * 60)

    print("开始日期：", START_DATE)
    print("结束日期：", END_DATE)
    print("输出目录：", OUTPUT_DIR)

    # 1. 股票列表
    stocks = get_stock_list()

    # 2. 交易日历
    trade_dates = get_trade_dates()

    print("\n交易日数量：", len(trade_dates))

    # 3. 每日指标
    daily = download_daily_basic(
        trade_dates
    )

    # 4. 财务报告期
    periods = get_report_periods()

    print("\n财务报告期数量：", len(periods))

    # 5. 下载财务数据
    (
        income,
        cashflow,
        balance,
        indicator
    ) = download_all_financial(periods)

    # 6. 构建完整面板
    panel = build_panel(
        daily,
        stocks,
        income,
        cashflow,
        balance,
        indicator
    )

    # 7. 数据检查
    check_data(panel)

    # 8. 生成宽表
    save_wide_data(panel)

    # 9. 记录运行时间
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("全部任务完成！")
    print(f"总耗时：{elapsed / 60:.2f} 分钟")
    print("最终数据保存位置：")
    print(OUTPUT_DIR.resolve())
    print("=" * 60)


if __name__ == "__main__":
    main()
