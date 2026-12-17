"""补齐周度行情缓存并对复权版 SIM_corr 做月/周频、中性化与非中性化检验。

先运行 fetch（需要有权限的 TUSHARE_TOKEN），再运行 similarity_factors.py
--return-prices adjusted，最后运行 run。行业中性化必须使用历史成分进出日期；
缺数据时明确失败，不使用今日行业、未复权收益或收盘价冒充次日均价。
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import factor_backtest as bt
from factor_correlation import history, signal_dates

FACTOR_ROOT = bt.HOME / 'similarity_results' / 'factors_adjusted'
OUT = bt.HOME / 'backtest_results' / 'similarity'
MARKET_APIS = ('daily', 'adj_factor', 'stk_limit')


def required_days():
    days = {bt.END}
    for freq in ('W', 'M'):
        signal, entry = bt.schedule(freq)
        days.update(signal)
        days.update(entry)
    days.update(signal_dates('W'))
    return sorted(days)


def missing_market(days):
    return [(api, date) for date in days for api in MARKET_APIS
            if not (bt.CACHE / api / f'{date:%Y%m%d}.csv').is_file()]


def fetch_market(pause=0.5):
    days = required_days()
    missing = missing_market(days)
    print(f'已缓存 {len(days) * len(MARKET_APIS) - len(missing)} 份，'
          f'本次还需 {len(missing)} 份；已有文件直接跳过。', flush=True)
    if missing and not os.getenv('TUSHARE_TOKEN'):
        api, date = missing[0]
        raise RuntimeError(f'缺少 {len(missing)} 份所需行情缓存（首先是 '
                           f'{api}/{date:%Y%m%d}.csv）。请在当前终端设置有接口权限的 '
                           'TUSHARE_TOKEN 后重试；未下载前不生成严格回测结果。')
    for i, (api, date) in enumerate(missing, 1):
        fields = {'daily': 'ts_code,close,vol,amount',
                  'adj_factor': 'ts_code,adj_factor',
                  'stk_limit': 'ts_code,up_limit,down_limit'}[api]
        try:
            bt.cached(api, f'{date:%Y%m%d}', fields, trade_date=f'{date:%Y%m%d}')
        except RuntimeError:
            remaining = len(missing_market(days))
            print(f'下载中断；当前仍缺 {remaining} 份，已写入的缓存不会重下。'
                  '检查本地代理后重运行相同命令。', flush=True)
            raise
        if i == 1 or i % 50 == 0 or i == len(missing):
            print(f'本次已补齐 {i}/{len(missing)}：{api} {date.date()}', flush=True)
        if pause > 0 and i < len(missing):
            time.sleep(pause)
    print(f'所需行情日期共 {len(days)} 个；缺口现为 '
          f'{len(missing_market(days))} 份。', flush=True)


def load_industry(path):
    """历史申万一级成分：ts_code、l1_code、in_date、out_date。"""
    if path:
        d = pd.read_csv(path, dtype=str)
    else:
        parts = []
        for status in ('Y', 'N'):
            key = f'history_{status}'
            cache = bt.CACHE / 'index_member_all' / f'{key}.csv'
            if not cache.is_file() and not os.getenv('TUSHARE_TOKEN'):
                raise FileNotFoundError(f'缺少历史行业数据 {cache}；不能用当前行业代替')
            parts.append(bt.cached('index_member_all', key,
                                   'ts_code,l1_code,in_date,out_date,is_new',
                                   is_new=status))
        d = pd.concat(parts, ignore_index=True)
    required = {'ts_code', 'l1_code', 'in_date', 'out_date'}
    if not required.issubset(d.columns):
        raise ValueError(f'历史行业表缺少字段：{required.difference(d.columns)}')
    d = d.drop_duplicates(['ts_code', 'l1_code', 'in_date', 'out_date']).copy()
    d['in_date'] = pd.to_datetime(d.in_date.astype('string').str.replace('-', '', regex=False),
                                  format='%Y%m%d', errors='coerce')
    d['out_date'] = pd.to_datetime(d.out_date.astype('string').str.replace('-', '', regex=False),
                                   format='%Y%m%d', errors='coerce')
    d = d.dropna(subset=['ts_code', 'l1_code', 'in_date'])
    if d.empty:
        raise ValueError('历史行业数据为空，不能中性化')
    return d


def sectors_on(date, industry):
    active = industry.loc[industry.in_date.le(date) &
                          (industry.out_date.isna() | industry.out_date.gt(date))]
    return active.sort_values('in_date').drop_duplicates('ts_code', keep='last').set_index('ts_code').l1_code


def neutralize(scores, size, sector):
    """行业固定效应 + log(流通市值) 的截面 OLS 残差。"""
    x = pd.DataFrame({'y': scores, 'size': np.log(size.where(size > 0)),
                      'sector': sector}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 30 or x.sector.nunique() < 2:
        return pd.Series(dtype=float)
    centered_y = x.y - x.groupby('sector').y.transform('mean')
    centered_size = x['size'] - x.groupby('sector')['size'].transform('mean')
    denom = centered_size.pow(2).sum()
    beta = (centered_size * centered_y).sum() / denom if denom > 0 else 0.
    residual = centered_y - beta * centered_size
    if residual.std(ddof=0) <= 1e-10 * max(1., x.y.std(ddof=0)):
        return pd.Series(dtype=float)
    return bt.preprocess_factor(residual)[0]


def monthly_asof(weekly, signals):
    dates = pd.DatetimeIndex(signals)
    positions = weekly.index.searchsorted(dates, side='right') - 1
    valid = positions >= 0
    fresh = np.zeros(len(dates), dtype=bool)
    fresh[valid] = ((dates[valid] - weekly.index[positions[valid]]) <=
                    pd.Timedelta(days=14))
    result = pd.DataFrame(np.nan, index=dates, columns=weekly.columns)
    if fresh.any():
        result.loc[dates[fresh]] = weekly.iloc[positions[fresh]].to_numpy()
    return result


def read_weekly_factor():
    settings = FACTOR_ROOT / 'settings.json'
    if not settings.is_file():
        raise FileNotFoundError(f'缺少复权因子设置文件 {settings}；先补齐行情并重新生成因子')
    import json
    record = json.loads(settings.read_text(encoding='utf-8'))
    if record.get('return_prices') != 'adjusted' or not record.get('limits_screened'):
        raise ValueError('必须使用复权且已筛涨跌停的 SIM_corr；拒绝未复权探索版')
    file = FACTOR_ROOT / 'SIM_corr.csv'
    weekly = pd.read_csv(file, index_col=0, parse_dates=True)
    if weekly.index.has_duplicates or not weekly.index.is_monotonic_increasing:
        raise ValueError('SIM_corr.csv 的信号日重复或未升序')
    expected = signal_dates('W')
    if weekly.index.min() > expected[0] or weekly.index.max() < expected[-1]:
        raise ValueError('复权因子信号日未覆盖所需周末区间')
    return weekly


def evaluate(freq, weekly, stocks, names, industry, root):
    signals, entries = bt.schedule(freq)
    factor = weekly.reindex(signals) if freq == 'W' else monthly_asof(weekly, signals)
    if freq == 'W' and not factor.index.equals(signals):
        raise ValueError('周末因子与回测信号日不匹配')
    if factor.notna().sum().sum() == 0:
        raise ValueError(f'{freq} 因子在回测日期没有数值')
    positions = weekly.index.searchsorted(signals, side='right') - 1
    source_dates = pd.DatetimeIndex(weekly.index[positions])
    exits = pd.DatetimeIndex(list(entries[1:]) + [bt.END])
    alignment = pd.DataFrame({'signal': signals, 'source_date': source_dates,
                              'entry': entries, 'exit': exits})
    alignment = alignment.loc[alignment.entry.lt(bt.END)].copy()
    alignment['source_lag_days'] = (alignment.signal - alignment.source_date).dt.days
    if not (alignment.source_date.le(alignment.signal) &
            alignment.signal.lt(alignment.entry) &
            alignment.entry.lt(alignment.exit) &
            alignment.exit.le(bt.END) &
            alignment.source_lag_days.le(14)).all():
        raise ValueError('发现未来信号、超期月末因子或非正持有期，已停止回测')
    days = sorted(set(signals) | set(entries) | {bt.END})
    missing = missing_market(days)
    if missing:
        api, date = missing[0]
        raise FileNotFoundError(f'{freq} 回测缺少 {len(missing)} 份行情；首先为 '
                                f'{api}/{date:%Y%m%d}.csv，请先执行 fetch')
    snaps = {date: bt.snapshot(date, stocks.index) for date in days}
    outputs = {'SIM_corr': factor}
    if industry is not None:
        mv = bt.load_prepared_factor(root, 'mv', signals).reindex(columns=stocks.index)
        adjusted = pd.DataFrame(np.nan, index=signals, columns=stocks.index)
        for date in signals:
            score = factor.loc[date].reindex(stocks.index)
            sector = sectors_on(date, industry).reindex(stocks.index)
            available = score.notna().sum()
            covered = (score.notna() & sector.notna()).sum()
            if available > 0 and covered / available < .8:
                raise ValueError(f'{date.date()} 历史行业覆盖不足80%：{covered}/{available}')
            neutral = neutralize(score, mv.loc[date], sector)
            adjusted.loc[date, neutral.index] = neutral
        outputs['SIM_corr_neutral'] = adjusted
    out = OUT / freq
    out.mkdir(parents=True, exist_ok=True)
    alignment.to_csv(out / 'signal_alignment.csv', index=False, encoding='utf-8-sig')
    summary = []
    for name, panel in outputs.items():
        detail, groups, stats = bt.run(name, panel, signals, entries, stocks, names,
                                       snaps, freq)
        if detail.empty or groups.empty:
            raise ValueError(f'{name} 没有有效信号；检查因子样本和交易日历')
        detail.to_csv(out / f'{name}_ic.csv', index=False, encoding='utf-8-sig')
        groups.to_csv(out / f'{name}_groups.csv', index=False, encoding='utf-8-sig')
        stats['ic_win_ratio'] = (detail.RankIC.dropna() > 0).mean()
        low = groups.loc[groups.group.eq(1)].reset_index(drop=True)
        high = groups.loc[groups.group.eq(10)].reset_index(drop=True)
        high_returns = high.net_return.to_numpy()
        spread = high_returns - low.net_return.to_numpy()
        periods_per_year = 12 if freq == 'M' else 52
        years = (high.end.iloc[-1] - high.entry.iloc[0]).days / 365.25
        nav_with_initial = np.r_[1., high.nav.to_numpy()]
        stats.update(long_annual_return=(high.nav.iloc[-1] ** (1 / years) - 1),
                     long_annual_vol=np.std(high_returns, ddof=1) * np.sqrt(periods_per_year),
                     long_sharpe_rf0=(np.mean(high_returns) /
                         np.std(high_returns, ddof=1) * np.sqrt(periods_per_year))
                         if np.std(high_returns, ddof=1) > 0 else np.nan,
                     long_max_drawdown=(nav_with_initial /
                         np.maximum.accumulate(nav_with_initial) - 1).min(),
                     long_short_annual_spread=spread.mean() * periods_per_year,
                     long_short_win_ratio=(spread > 0).mean(),
                     long_short_sharpe_rf0=(spread.mean() / spread.std(ddof=1) *
                         np.sqrt(periods_per_year)) if spread.std(ddof=1) > 0 else np.nan)
        summary.append(stats)
        print(f'{freq} {name}: RankIC={stats["mean_RankIC"]:.4f}，'
              f'有效期数={stats["periods"]}', flush=True)
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False, encoding='utf-8-sig')
    print(f'结果已写入 {out}', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('fetch', 'fetch-industry', 'evaluate'))
    cli.add_argument('--industry-history', type=Path,
                     help='历史行业表；不提供时仅运行未中性化版，绝不回填当前行业')
    cli.add_argument('--data', type=Path, default=bt.HOME / 'factor_data' / '19个因子')
    cli.add_argument('--pause', type=float, default=0.5,
                     help='fetch 每份行情缓存之间额外等待秒数，默认 0.5')
    args = cli.parse_args()
    if args.pause < 0:
        cli.error('--pause 不能为负数')
    if args.stage == 'fetch':
        fetch_market(args.pause)
        return
    if args.stage == 'fetch-industry':
        industry = load_industry(None)
        target = bt.HOME / 'backtest_cache' / 'industry_history.csv'
        industry.to_csv(target, index=False, encoding='utf-8-sig')
        print(f'历史行业记录 {len(industry)} 条，已写入 {target}', flush=True)
        return
    if args.industry_history and not args.industry_history.exists():
        raise FileNotFoundError(args.industry_history)
    industry = load_industry(args.industry_history) if args.industry_history else None
    weekly = read_weekly_factor()
    missing = missing_market(required_days())
    if missing:
        raise FileNotFoundError(f'仍缺 {len(missing)} 份必要行情缓存，请先执行 fetch')
    stocks, names = history()
    for freq in ('W', 'M'):
        evaluate(freq, weekly, stocks, names, industry, args.data)


if __name__ == '__main__':
    main()
