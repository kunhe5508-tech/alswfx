"""用报告期季度财报计算研报前五个财务指标（TTM），输出 5 个宽表 CSV。

输入：tushare_Ashare_data/raw_data/{income_vip,cashflow_vip,balancesheet_vip}
输出：factor_data/ttm/{operate_rt,profit,cashflow,roa1_ttm,roe_ttm}.csv
要点：
- 季度利润表/现金流为年初至报告期累计值，先还原单季，再滚动四季求 TTM。
- 财务值按公告日（f_ann_date，缺失时用 ann_date）对齐到交易日，避免使用未来信息。
- 沪深北全市场合并为一张表：行为交易日、列为 ts_code，便于与相似度特征对齐。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / 'tushare_Ashare_data' / 'raw_data'
OUT = HERE / 'factor_data' / 'ttm'
SOURCE = HERE.parent / 'shiyanshuju'

FOLDERS = {
    'income': ('income_vip', ['revenue', 'n_income_attr_p', 'n_income']),
    'cashflow': ('cashflow_vip', ['n_cashflow_act']),
    'balance': ('balancesheet_vip', ['total_assets', 'total_hldr_eqy_exc_min_int']),
}


def read_folder(raw, folder, fields):
    """读取一个目录下所有报告期文件，按 (ts_code, end_date) 去重并返回公告日。"""
    frames = []
    for path in sorted((raw / folder).glob('*.csv')):
        header = pd.read_csv(path, encoding='utf-8-sig', nrows=0).columns
        required = ['ts_code', 'ann_date', 'f_ann_date', 'end_date', 'report_type'] + fields
        usecols = [col for col in required if col in header]
        d = pd.read_csv(path, encoding='utf-8-sig', usecols=usecols)
        if 'f_ann_date' not in d:
            d['f_ann_date'] = d['ann_date']
        if 'report_type' not in d:
            d['report_type'] = '1'
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f'{raw / folder} 没有财报文件')
    d = pd.concat(frames, ignore_index=True)
    for col in ('ann_date', 'f_ann_date', 'end_date'):
        d[col] = pd.to_datetime(d[col].astype('string'), format='%Y%m%d', errors='coerce')
    # 实际披露日优先，缺失时回退到计划公告日。
    d['available'] = d['f_ann_date'].fillna(d['ann_date'])
    # 合并报表(report_type=='1')优先；同一报告期取最晚实际披露的一条。
    d['_rt'] = (d['report_type'].astype('string').str.strip() != '1').astype(int)
    d = d.sort_values(['ts_code', 'end_date', '_rt', 'available'],
                      ascending=[True, True, True, False])
    d = d.drop_duplicates(['ts_code', 'end_date'], keep='first')
    d = d.loc[d['end_date'].notna() & d['available'].notna()]
    for col in fields:
        d[col] = pd.to_numeric(d[col], errors='coerce')
    return d[['ts_code', 'end_date', 'available'] + fields]


def wide(d, col):
    return d.pivot(index='end_date', columns='ts_code', values=col).sort_index()


def to_single(quarter):
    """累计值 → 单季值；同一年内用本期减上期，否则（Q1）保持原值。"""
    quarter = quarter.sort_index()
    prev = quarter.shift(1)
    prev_year = pd.Series(quarter.index.year, index=quarter.index).shift(1)
    same = pd.Series((prev_year.to_numpy() == quarter.index.year)
                     & prev_year.notna().to_numpy(), index=quarter.index)
    single = quarter.copy()
    single[same] = quarter[same] - prev[same]
    return single


def ttm(quarter):
    return to_single(quarter).rolling(4, min_periods=4).sum()


def safe_div(a, b):
    return a.div(b.where(b.abs() > 1e-9)).replace([np.inf, -np.inf], np.nan)


def map_to_trades(factor, available, trade_dates, columns, limit):
    """把每个报告期值落到其公告后的首个交易日，并按交易日向前填充。"""
    value = factor.stack()
    ann = available.reindex(index=factor.index, columns=factor.columns).stack().reindex(value.index)
    ok = value.notna() & ann.notna()
    value, ann = value[ok], ann[ok]
    tdates = trade_dates.to_numpy()
    pos = np.searchsorted(tdates, ann.to_numpy(), side='left')
    valid = pos < len(tdates)
    if not valid.any():
        return pd.DataFrame(index=trade_dates, columns=columns)
    eff = tdates[pos[valid]]
    codes = value.index.get_level_values(1)[valid]
    s = pd.Series(value.to_numpy()[valid], index=pd.MultiIndex.from_arrays([eff, codes]))
    s = s.groupby(level=[0, 1]).last()
    panel = s.unstack()
    panel = panel.reindex(trade_dates).ffill(limit=limit)
    return panel.reindex(columns=columns)


def compute(raw, trade_dates, columns, limit):
    income = read_folder(raw, *FOLDERS['income'])
    cashflow = read_folder(raw, *FOLDERS['cashflow'])
    balance = read_folder(raw, *FOLDERS['balance'])
    merged = income.merge(cashflow[['ts_code', 'end_date', 'n_cashflow_act']],
                          on=['ts_code', 'end_date'], how='outer')
    merged = merged.merge(
        balance[['ts_code', 'end_date', 'total_assets', 'total_hldr_eqy_exc_min_int']],
        on=['ts_code', 'end_date'], how='outer')
    merged['available'] = merged.groupby(['ts_code', 'end_date'])['available'].transform('max')

    rev, ni_attr, ni = wide(merged, 'revenue'), wide(merged, 'n_income_attr_p'), wide(merged, 'n_income')
    cfo = wide(merged, 'n_cashflow_act')
    assets = wide(merged, 'total_assets')
    equity = wide(merged, 'total_hldr_eqy_exc_min_int')
    available = wide(merged.dropna(subset=['available']), 'available')

    ttm_rev, ttm_profit, ttm_cfo = ttm(rev), ttm(ni_attr), ttm(cfo)
    ttm_ni, ttm_ni_attr = ttm(ni), ttm(ni_attr)
    avg_assets = (assets + assets.shift(4)) / 2
    avg_equity = (equity + equity.shift(4)) / 2

    factors = {
        'operate_rt': ttm_rev,
        'profit': ttm_profit,
        'cashflow': ttm_cfo,
        # 全部资产对应净利润；归母权益对应归母净利润，避免分子分母口径错配。
        'roa1_ttm': safe_div(ttm_ni, avg_assets) * 100,
        'roe_ttm': safe_div(ttm_ni_attr, avg_equity) * 100,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    for name, factor in factors.items():
        panel = map_to_trades(factor, available, trade_dates, columns, limit)
        panel.index.name = 'trade_date'
        panel.to_csv(OUT / f'{name}.csv', encoding='utf-8-sig', float_format='%.10g')
        coverage = panel.notna().sum(axis=1)
        print(f'{name}: 覆盖交易日 {int((coverage > 0).sum())}/{len(panel)}，'
              f'平均截面 {coverage[coverage > 0].mean():.0f} 只', flush=True)
    print(f'已写出 5 个 TTM 因子：{OUT}')


def load_grid(panel):
    """从三市场原始 close 宽表建立日期和股票全集，或使用指定的合并面板。"""
    paths = ([panel / f'close_{exchange}.csv' for exchange in ('sh', 'sz', 'bj')]
             if panel.is_dir() else [panel])
    trade_dates = None
    columns = []
    for path in paths:
        header = pd.read_csv(path, nrows=0)
        dates = pd.DatetimeIndex(pd.to_datetime(
            pd.read_csv(path, usecols=[0]).iloc[:, 0], errors='raise'))
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError(f'{path} 的交易日重复或未升序排列')
        if trade_dates is None:
            trade_dates = dates
        else:
            # 北交所宽表可能晚于沪深两市开始；仅合并已有交易日，不回填早期股票。
            trade_dates = trade_dates.union(dates)
        columns.extend(header.columns[1:])
    if len(columns) != len(set(columns)):
        raise ValueError('交易所宽表含重复股票代码')
    return trade_dates, pd.Index(columns)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, default=RAW)
    cli.add_argument('--panel', type=Path, default=SOURCE,
                     help='默认从 shiyanshuju/close_sh、close_sz、close_bj 获取完整交易日及代码；也可指定合并面板文件')
    cli.add_argument('--ffill', type=int, default=250, help='财务值最多向前填充的交易日数')
    args = cli.parse_args()

    trade_dates, columns = load_grid(args.panel)
    print(f'输出网格：{trade_dates.min().date()}—{trade_dates.max().date()}，'
          f'{len(trade_dates)} 个交易日、{len(columns)} 只股票', flush=True)
    compute(args.raw, trade_dates, columns, args.ffill)


if __name__ == '__main__':
    main()
