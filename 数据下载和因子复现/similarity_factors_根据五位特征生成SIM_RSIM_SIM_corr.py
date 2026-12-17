"""以五维特征计算近邻收益 SIM、相对收益 RSIM 和历史相关性 SIM_corr。

约定（公开研报未披露精确公式）：K=20、L=12 周，距离权重 1/(1+d)；
SIM 是邻居最近一周收益的加权平均，RSIM=SIM-自身最近一周收益；
SIM_corr 是截至信号日 12 周自身收益与邻居加权收益序列的 Pearson 相关。
只使用当日及此前的信息，三项均不含未来收益。原始周收盘收益不含分红/拆股
复权，仅作为可核查的近似因子；未具备完整周末复权/涨跌停数据时不能声称
已经完成含涨跌停交易约束和总收益的严格复刻。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import factor_backtest as bt
from factor_correlation import history, signal_dates

FEATURES = ('price', 'mv', 'pb_lf', 'roa1_ttm', 'fixast')
OUT = bt.HOME / 'similarity_results' / 'factors'


def standardized(series):
    series = series.replace([np.inf, -np.inf], np.nan)
    median = series.median()
    mad = (series - median).abs().median()
    clipped = series.clip(median - 3 * 1.4826 * mad,
                          median + 3 * 1.4826 * mad) if mad > 0 else series
    sigma = clipped.std(ddof=0)
    if not np.isfinite(sigma) or sigma <= 0:
        return series * np.nan
    return (clipped - clipped.mean()) / sigma


def peer_scores(z, window_returns, k):
    """z 的行与收益窗口的列同序；邻居不得是自身，三因子共用同一批股票。"""
    x = z.to_numpy(dtype=float)
    r = window_returns.to_numpy(dtype=float).T
    if len(x) <= k or r.shape[0] != len(x) or not np.isfinite(r).all():
        raise ValueError('近邻/收益窗口股票数不足或含缺失')
    distances, indices = cKDTree(x).query(x, k=k + 1)
    neighbors = np.empty((len(x), k), dtype=int)
    distances_kept = np.empty((len(x), k), dtype=float)
    for i in range(len(x)):
        different = indices[i] != i
        neighbors[i] = indices[i, different][:k]
        distances_kept[i] = distances[i, different][:k]
    weights = 1 / (1 + distances_kept)
    weights /= weights.sum(axis=1, keepdims=True)
    peer_history = np.einsum('ij,ijt->it', weights, r[neighbors])
    sim = peer_history[:, -1]
    rsim = sim - r[:, -1]
    own_centered = r - r.mean(axis=1, keepdims=True)
    peer_centered = peer_history - peer_history.mean(axis=1, keepdims=True)
    denominator = (np.linalg.norm(own_centered, axis=1) *
                   np.linalg.norm(peer_centered, axis=1))
    corr = np.divide((own_centered * peer_centered).sum(axis=1), denominator,
                     out=np.full(len(x), np.nan), where=denominator > 0)
    return (pd.Series(sim, index=z.index), pd.Series(rsim, index=z.index),
            pd.Series(corr, index=z.index))


def build(root, out, k, window, return_prices):
    dates = signal_dates('W')
    if return_prices == 'adjusted':
        missing = [(api, date) for date in dates
                   for api in ('adj_factor', 'daily', 'stk_limit')
                   if not (bt.CACHE / api / f'{date:%Y%m%d}.csv').is_file()]
        if missing:
            api, date = missing[0]
            raise FileNotFoundError(f'缺少 {len(missing)} 份周末行情缓存，首个为 '
                                    f'{api}/{date:%Y%m%d}.csv；请先补齐，不能混用'
                                    '原价与复权价或跳过涨跌停筛选。')
    stocks, names = history()
    print('载入五维特征 price', flush=True)
    price_panel = bt.load_prepared_factor(root, 'price', dates)
    codes = stocks.index.intersection(price_panel.columns, sort=False)
    stocks = stocks.loc[codes]
    source = {'price': price_panel.reindex(columns=codes)}
    for name in FEATURES[1:]:
        print(f'载入五维特征 {name}', flush=True)
        source[name] = bt.load_prepared_factor(root, name, dates).reindex(columns=codes)
    close = source['price'].where(source['price'] > 0)
    tradeable = {}
    if return_prices == 'adjusted':
        for date in dates:
            adj = bt.cached('adj_factor', f'{date:%Y%m%d}', 'ts_code,adj_factor',
                            trade_date=f'{date:%Y%m%d}').set_index('ts_code').adj_factor
            valid_adj = adj.reindex(codes).where(adj.reindex(codes) > 0)
            close.loc[date] = close.loc[date] * valid_adj
            _, tradeable[date] = bt.snapshot(date, codes)
    else:
        print('警告：周收益使用未复权周收盘价；分红、送转等可能造成跳变，'
              '此结果仅为近似因子，不可作为严格收益回测。', flush=True)
    weekly_returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    panels = {name: source[name] for name in FEATURES}
    panels['price'] = np.log(source['price'].where(source['price'] > 0))
    panels['mv'] = np.log(source['mv'].where(source['mv'] > 0))
    panels['pb_lf'] = 1 / source['pb_lf'].where(source['pb_lf'] > 0)
    result = {name: pd.DataFrame(np.nan, index=dates, columns=codes, dtype=float)
              for name in ('SIM', 'RSIM', 'SIM_corr')}
    audit = []
    for i in range(window, len(dates)):
        date = dates[i]
        listed = stocks.list_date.notna() & stocks.list_date.le(date)
        live = listed & (stocks.delist_date.isna() | stocks.delist_date.gt(date))
        aged = live & stocks.list_date.le(date - pd.DateOffset(years=1))
        st_codes = names.loc[(names.start_date <= date) &
                             (names.end_date.isna() | names.end_date.ge(date)), 'ts_code']
        eligible = aged & ~codes.isin(st_codes) & source['price'].loc[date].gt(0)
        if return_prices == 'adjusted':
            eligible = eligible & tradeable[date]
        x = pd.DataFrame({name: panel.loc[date, eligible] for name, panel in panels.items()})
        z = x.apply(standardized).dropna()
        history_returns = weekly_returns.iloc[i-window+1:i+1]
        complete = history_returns[z.index].notna().all(axis=0)
        z = z.loc[complete.index[complete]]
        if len(z) > k:
            scores = peer_scores(z, history_returns[z.index], k)
            for name, values in zip(result, scores):
                result[name].loc[date, values.index] = values
            nonconstant = int(scores[2].notna().sum())
        else:
            nonconstant = 0
        audit.append(dict(date=date, eligible=int(eligible.sum()),
                          complete_features=len(x.dropna()), complete_history=len(z),
                          valid_corr=nonconstant))
        if i == window or (i + 1) % 25 == 0 or i + 1 == len(dates):
            print(f'{i+1}/{len(dates)} {date.date()}：'
                  f'五维/历史完整 {len(z)} 只，相关系数有效 {nonconstant} 只', flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for name, values in result.items():
        values.index.name = 'trade_date'
        path = out / f'{name}.csv'
        temp = path.with_suffix('.csv.tmp')
        values.to_csv(temp, encoding='utf-8-sig', float_format='%.10g')
        temp.replace(path)
        active = values.notna().any(axis=1)
        print(f'{name}：有效周 {int(active.sum())}；'
              f'首个有效信号 {values.index[active].min().date() if active.any() else "无"}', flush=True)
    pd.DataFrame(audit).to_csv(out / 'coverage.csv', index=False, encoding='utf-8-sig')
    (out / 'settings.json').write_text(json.dumps({
        'factors': list(FEATURES), 'feature_transform': ['log(price)', 'log(mv)',
            '1/pb_lf for positive pb_lf', 'roa1_ttm', 'fixast'],
        'frequency': 'week last trading day', 'signal_start': str(dates[0].date()),
        'signal_end': str(dates[-1].date()), 'neighbors': k, 'history_weeks': window,
        'neighbor_weights': 'normalize 1/(1+euclidean_distance)',
        'RSIM': 'SIM - own_latest_week_return',
        'SIM_corr': 'Pearson(own_week_returns, fixed_neighbors_weighted_week_returns)',
        'return_prices': return_prices,
        'limits_screened': return_prices == 'adjusted',
        'note': 'The public report did not disclose exact formulas; this is a documented approximation.'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'输出：{out}', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=bt.HOME / 'factor_data' / '19个因子')
    cli.add_argument('--out', type=Path,
                     help='默认 raw 写入 factors、adjusted 写入 factors_adjusted，避免覆盖旧版本')
    cli.add_argument('--k', type=int, default=20)
    cli.add_argument('--window', type=int, default=12)
    cli.add_argument('--return-prices', choices=('raw', 'adjusted'), default='raw',
                     help='raw 未复权周收盘价；adjusted 需要所有周末 adj_factor 缓存')
    args = cli.parse_args()
    if args.k < 1 or args.window < 3:
        cli.error('k 至少 1，window 至少 3')
    out = args.out or (OUT if args.return_prices == 'raw' else OUT.parent / 'factors_adjusted')
    build(args.data, out, args.k, args.window, args.return_prices)


if __name__ == '__main__':
    main()
