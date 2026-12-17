"""十九个基础指标的逐期截面相关性（不混合不同交易日的观测）。

每个月最后一个交易日：使用回测相同的历史可选股票池，对每个指标
先 MAD 截尾、再 Z-Score；在两个指标都有值的股票上计算 Pearson 相关。
输出逐月相关性、共同样本数、平均相关矩阵及热力图。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import factor_backtest as bt


def signal_dates(freq):
    calendar = pd.read_csv(bt.RAW / 'trade_calendar.csv', dtype=str)
    open_days = pd.DatetimeIndex(pd.to_datetime(
        calendar.loc[calendar.is_open.eq('1'), 'cal_date'], errors='raise'))
    open_days = open_days.sort_values().unique()
    open_days = open_days[(open_days >= bt.START) & (open_days <= bt.END)]
    if open_days.empty or open_days[-1] != bt.END:
        raise ValueError('交易日历未覆盖至 2024-09-30；请先核对原始交易日历')
    periods = open_days.to_period('M' if freq == 'M' else 'W-FRI')
    return open_days[~periods.duplicated(keep='last')]


def history():
    stocks = pd.read_csv(bt.RAW / 'stock_basic.csv', dtype=str).set_index('ts_code').sort_index()
    if not stocks.index.is_unique:
        raise ValueError('stock_basic.csv 存在重复股票代码')
    for col in ('list_date', 'delist_date'):
        stocks[col] = pd.to_datetime(stocks[col], format='%Y%m%d', errors='coerce')
    names = bt.cached('namechange', 'history', 'ts_code,name,start_date,end_date')
    names = names[names.name.str.contains('ST', case=False, na=False)].copy()
    for col in ('start_date', 'end_date'):
        names[col] = pd.to_datetime(names[col], format='%Y%m%d', errors='coerce')
    return stocks, names


def stock_masks(dates, stocks, names):
    codes = stocks.index
    result = {}
    for i, date in enumerate(dates, 1):
        listed = stocks.list_date.notna() & stocks.list_date.le(date)
        live = listed & (stocks.delist_date.isna() | stocks.delist_date.gt(date))
        age = live & stocks.list_date.le(date - pd.DateOffset(years=1))
        st_codes = names.loc[(names.start_date <= date) &
                             (names.end_date.isna() | names.end_date.ge(date)), 'ts_code']
        _, tradable = bt.snapshot(date, codes)
        result[date] = age.to_numpy() & ~codes.isin(st_codes) & tradable
        if i == 1 or i % 20 == 0 or i == len(dates):
            print(f'筛选股票 {i}/{len(dates)} {date.date()}，可选 {result[date].sum()} 只', flush=True)
    return result


def analyze(root, freq, out, min_pairs):
    factors = sorted(path.stem for path in root.glob('*.csv'))
    if len(factors) != 19:
        raise ValueError(f'预期 19 张因子 CSV，实际在 {root} 找到 {len(factors)} 张')
    dates = signal_dates(freq)
    stocks, names = history()
    masks = stock_masks(dates, stocks, names)
    codes = stocks.index
    panels = {}
    for i, factor in enumerate(factors, 1):
        print(f'读取因子 {i}/19 {factor}', flush=True)
        panels[factor] = bt.load_prepared_factor(root, factor, dates).reindex(columns=codes)

    records = []
    counts = []
    upper_i, upper_j = np.triu_indices(len(factors), 1)
    for date in dates:
        selected = codes[masks[date]]
        clean = {}
        for name in factors:
            z, _, clipped = bt.preprocess_factor(panels[name].loc[date, selected])
            clean[name] = z
            counts.append(dict(date=date, factor=name, eligible=len(selected),
                               valid=len(z), mad_clipped=clipped))
        frame = pd.DataFrame(clean, index=selected)
        corr = frame.corr(method='pearson', min_periods=min_pairs).to_numpy()
        finite = frame.notna().to_numpy(dtype=np.int32)
        overlap = finite.T @ finite
        for a, b in zip(upper_i, upper_j):
            records.append((date, factors[a], factors[b], int(overlap[a, b]), corr[a, b]))

    monthly = pd.DataFrame(records, columns=['date', 'factor_a', 'factor_b', 'pair_n', 'correlation'])
    valid = monthly.dropna(subset=['correlation'])
    stats = (valid.groupby(['factor_a', 'factor_b'], sort=False)
             .agg(valid_months=('correlation', 'size'),
                  mean_correlation=('correlation', 'mean'),
                  median_correlation=('correlation', 'median'),
                  mean_common_stocks=('pair_n', 'mean')).reset_index())
    pair_index = pd.MultiIndex.from_arrays(
        [np.array(factors)[upper_i], np.array(factors)[upper_j]],
        names=['factor_a', 'factor_b'])
    stats = stats.set_index(['factor_a', 'factor_b']).reindex(pair_index).reset_index()
    stats['valid_months'] = stats['valid_months'].fillna(0).astype(int)

    matrix = pd.DataFrame(np.nan, index=factors, columns=factors)
    for name in factors:
        matrix.loc[name, name] = 1.0 if any(x['factor'] == name and x['valid'] >= min_pairs
                                             for x in counts) else np.nan
    for row in stats.itertuples(index=False):
        matrix.loc[row.factor_a, row.factor_b] = row.mean_correlation
        matrix.loc[row.factor_b, row.factor_a] = row.mean_correlation
    matrix.index.name = 'factor'

    out.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out / 'monthly_pair_correlations.csv', index=False, encoding='utf-8-sig')
    stats.to_csv(out / 'pair_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(counts).to_csv(out / 'factor_coverage.csv', index=False, encoding='utf-8-sig')
    matrix.to_csv(out / 'correlation_matrix.csv', encoding='utf-8-sig')

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(13, 11))
        im = ax.imshow(matrix.to_numpy(dtype=float), cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(factors)), factors, rotation=65, ha='right', fontsize=8)
        ax.set_yticks(np.arange(len(factors)), factors, fontsize=8)
        ax.set_title(f'Mean cross-sectional Pearson correlation ({freq}, {dates[0].year}–{dates[-1].year})')
        fig.colorbar(im, ax=ax, label='Mean monthly correlation', shrink=.8)
        fig.tight_layout()
        fig.savefig(out / 'correlation_heatmap.png', dpi=180)
        plt.close(fig)
    except ImportError:
        print('未安装 matplotlib，已输出 CSV，跳过热力图', flush=True)
    print(f'共 {len(dates)} 个信号日、{len(stats)} 个因子对；输出目录：{out}', flush=True)
    print(stats.loc[(stats.factor_a.eq('operate_rt') & stats.factor_b.eq('profit')) |
                    (stats.factor_a.eq('profit') & stats.factor_b.eq('operate_rt'))].to_string(index=False))
    return matrix, stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=bt.HOME / 'factor_data' / '19个因子')
    cli.add_argument('--freq', choices=('M', 'W'), default='M')
    cli.add_argument('--out', type=Path)
    cli.add_argument('--min-pairs', type=int, default=30,
                     help='某月相关系数所需的最小共同股票数；默认 30')
    args = cli.parse_args()
    if args.min_pairs < 3:
        cli.error('--min-pairs 必须不少于 3')
    analyze(args.data, args.freq, args.out or bt.HOME / 'backtest_results' /
            'correlation' / args.freq, args.min_pairs)


if __name__ == '__main__':
    main()
