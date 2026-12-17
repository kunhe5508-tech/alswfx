"""对 factor_data/19个因子 的每个单因子分别做月/周频十档检验。
信号日收盘形成组合，下一交易日均价换仓；缺少行情缓存时需 TUSHARE_TOKEN。
示例：python factor_backtest.py --freq M --factors pe_ttm pb_lf
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
RAW = HOME / 'tushare_Ashare_data' / 'raw_data'
CACHE = HOME / 'backtest_cache'
FEE = 0.003
START, END = pd.Timestamp('2015-01-01'), pd.Timestamp('2024-09-30')


def cached(api, key, fields, **args):
    path = CACHE / api / (key + '.csv')
    if path.exists():
        return pd.read_csv(path, dtype={'ts_code': str, 'start_date': str, 'end_date': str})
    import tushare as ts
    token = os.getenv('TUSHARE_TOKEN')
    if not token:
        raise RuntimeError(f'缺少 {path}；请先设置环境变量 TUSHARE_TOKEN，以补取 {api}。')
    from requests.exceptions import ConnectionError as NetworkConnectionError, Timeout
    pro = ts.pro_api(token)
    parts, offset = [], 0
    while True:
        for attempt in range(1, 6):
            try:
                page = pro.query(api, fields=fields, limit=1000, offset=offset, **args)
                break
            except (NetworkConnectionError, Timeout) as exc:
                if attempt == 5:
                    raise RuntimeError(
                        f'{api} {key} 第 {offset} 条起的网络请求连续失败 5 次；'
                        '已完成日期的缓存仍在，网络/本地代理恢复后重运行 fetch 即可续传。'
                    ) from exc
                wait = min(2 ** attempt, 30)
                print(f'{api} {key} 网络/代理暂时不可用，{wait} 秒后重试'
                      f'（{attempt}/5）', flush=True)
                time.sleep(wait)
        if page is None or page.empty:
            break
        if parts and page.equals(parts[-1]):
            raise ValueError(f'{api} 分页未前进，请检查权限或接口限制')
        parts.append(page)
        offset += len(page)
        time.sleep(.35)
        if len(page) < 1000:
            break
    if not parts:
        raise ValueError(f'{api} {key} 无数据，不能用收盘价或当前状态替代')
    result = pd.concat(parts, ignore_index=True).drop_duplicates()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    result.to_csv(tmp, index=False)
    tmp.replace(path)
    return result


def factor_panel(root, factor, dates):
    source = 'pb' if factor == 'bp' else factor
    parts = []
    for ex in ('sh', 'sz', 'bj'):
        path = root / f'{source}_{ex}.csv'
        rows = []
        for chunk in pd.read_csv(path, index_col='trade_date', chunksize=128):
            chunk.index = pd.to_datetime(chunk.index.astype(str))
            rows.append(chunk.loc[chunk.index.isin(dates)])
        parts.append(pd.concat(rows).reindex(dates))
    panel = pd.concat(parts, axis=1, verify_integrity=True)
    if factor == 'bp':
        panel = 1 / panel.where(panel > 0)
    return panel.replace([np.inf, -np.inf], np.nan)


def load_prepared_factor(root, factor, dates):
    """只读取已计算的十九个因子在调仓信号日的截面，不用未来日期填补。"""
    path = root / f'{factor}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'缺少因子宽表：{path}')
    requested = pd.DatetimeIndex(dates)
    rows = []
    for chunk in pd.read_csv(path, index_col=0, chunksize=128):
        chunk.index = pd.to_datetime(chunk.index, errors='raise')
        selected = chunk.loc[chunk.index.isin(requested)]
        if not selected.empty:
            rows.append(selected)
    if not rows:
        raise ValueError(f'{path} 在设定回测区间没有任何日期')
    panel = pd.concat(rows).sort_index()
    if panel.index.has_duplicates or panel.columns.has_duplicates:
        raise ValueError(f'{path} 含重复交易日或股票代码')
    return panel.reindex(requested).replace([np.inf, -np.inf], np.nan)


def schedule(freq):
    c = pd.read_csv(RAW / 'trade_calendar.csv', dtype=str)
    dates = pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open == '1', 'cal_date'])).sort_values().unique()
    dates = dates[(dates >= START) & (dates <= END)]
    if dates.empty or dates[0] != pd.Timestamp('2015-01-05') or dates[-1] != END:
        # 下载脚本可能复用了一个较短的旧日历，按年补取以避免单次返回上限。
        years = [cached('trade_cal', str(y), 'cal_date,is_open', exchange='SSE',
                        start_date=f'{y}0101', end_date=min(f'{y}1231', '20240930'))
                 for y in range(START.year, END.year+1)]
        full = pd.concat(years, ignore_index=True)
        dates = pd.DatetimeIndex(pd.to_datetime(full.loc[full.is_open.astype(int)==1, 'cal_date'].astype(str))).sort_values().unique()
        if dates.empty or dates[0] != pd.Timestamp('2015-01-05') or dates[-1] != END:
            raise ValueError('补取后的交易日历仍不完整，请检查接口返回值')
    period = dates.to_period('W-FRI' if freq == 'W' else 'M')
    ix = np.flatnonzero(period[:-1] != period[1:])
    return dates[ix], dates[ix + 1]


def snapshot(day, codes):
    key = day.strftime('%Y%m%d')
    def get(api, cols):
        return cached(api, key, 'ts_code,' + cols, trade_date=key).set_index('ts_code').reindex(codes)
    q = get('daily', 'close,vol,amount')
    adj = get('adj_factor', 'adj_factor').adj_factor
    lim = get('stk_limit', 'up_limit,down_limit')
    price = (10 * q.amount / q.vol.where(q.vol > 0) * adj).where(adj > 0)
    # 收盘封板作为日级不可交易代理；无涨跌幅价格记录时保守地不成交。
    ok = (q.close < lim.up_limit) & (q.close > lim.down_limit) & (price > 0)
    return price.where(np.isfinite(price) & (price > 0)).to_numpy(), ok.to_numpy()


def preprocess_factor(x):
    """当期可选股票截面：剔除缺失/无穷值、MAD 截尾、Z-Score、十等分。"""
    x = x.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if len(x) < 10 or x.nunique() < 2:
        return x.iloc[:0], pd.Series(dtype=int), 0
    m = x.median()
    band = 3 * 1.4826 * (x - m).abs().median()
    y = x.clip(m-band, m+band) if band > 0 else x
    sigma = y.std(ddof=0)
    if not np.isfinite(sigma) or sigma == 0:
        return x.iloc[:0], pd.Series(dtype=int), 0
    z = (y - y.mean()) / sigma
    # 截尾造成的并列以未截尾值和股票代码稳定排序；相关系数使用平均秩。
    order = pd.DataFrame({'z': z, 'raw': x}).sort_values(['z', 'raw'], kind='stable').index
    buckets = pd.Series(np.arange(len(z)) * 10 // len(z) + 1, index=order)
    return z, buckets, int((x != y).sum())


def rank_groups(x):
    z, buckets, _ = preprocess_factor(x)
    return z, buckets


def rebalance(value, cash, allowed, members):
    # value 为调仓前各证券市值。冻结不可卖的老仓；买不到的新仓份额留现金。
    locked = ~allowed
    budget = value.sum() + cash - value[locked].sum()
    target = np.zeros_like(value)
    if members.any():
        target[members & allowed] = budget / members.sum()
    target[locked] = value[locked]
    # 等权按扣费后可用资金求解，避免卖出费导致现金为负。
    ideal = target[allowed].copy()
    fee = 0.
    for _ in range(8):
        target[allowed] = ideal * (1-fee/budget) if budget > 0 else 0.
        sold = np.maximum(value-target, 0).sum()
        fee = sold * FEE
    return target, max(0., cash + value.sum()-target.sum()-fee), sold, fee


def run(factor, panel, signals, trades, stocks, names, snaps, freq, end=END):
    codes = stocks.index
    n = len(codes)
    value, cash = np.zeros((10, n)), np.ones(10)
    last = np.full(n, np.nan)
    rows, groups = [], []
    started = False
    for i, (s, t) in enumerate(zip(signals, trades)):
        if t >= end:
            break
        u = trades[i+1] if i+1 < len(trades) else end
        listed = stocks.list_date.notna() & stocks.list_date.le(s)
        live = listed & (stocks.delist_date.isna() | stocks.delist_date.gt(s))
        aged = live & stocks.list_date.le(s - pd.DateOffset(years=1))
        st = names.loc[(names.start_date <= s) &
                       (names.end_date.isna() | names.end_date.ge(s)), 'ts_code']
        not_st = aged & ~codes.isin(st)
        eligible = not_st.to_numpy() & snaps[s][1]
        factor_values = panel.loc[s].reindex(codes)
        x = factor_values.where(eligible)
        z, bucket, clipped = preprocess_factor(x)
        if not started and len(z) < 10:
            continue
        started = True
        labels = bucket.reindex(codes).fillna(0).to_numpy(dtype=int)
        p, trade_ok = snaps[t]
        future, _ = snaps[u]
        dead = stocks.delist_date.le(u).to_numpy()
        # 停牌延用最近一次估值；无清算报价的摘牌股票按零回收，详见结果口径。
        last = np.where(np.isfinite(p), p, last)
        mark = np.where(dead, 0., np.where(np.isfinite(future), future, last))
        growth = np.divide(mark, last, out=np.ones(n), where=np.isfinite(last) & (last > 0))
        forward = np.divide(future, p, out=np.full(n, np.nan),
                            where=np.isfinite(future) & np.isfinite(p) & (p > 0)) - 1
        fwd = pd.Series(np.where(dead, -1., forward), index=codes).where(trade_ok)
        pair = pd.concat([z.rename('z'), fwd.rename('r')], axis=1).dropna()
        ic = (pair.z.rank().corr(pair.r.rank())
              if len(pair) >= 3 and min(pair.nunique()) > 1 else np.nan)
        rows.append(dict(signal=s, entry=t, end=u, listed=int(live.sum()),
                         over_one_year=int(aged.sum()), non_st=int(not_st.sum()),
                         eligible=int(eligible.sum()), valid=int(x.notna().sum()),
                         mad_clipped=clipped, n_ic=len(pair), RankIC=ic))
        for g in range(10):
            old = value[g].sum() + cash[g]
            if len(z) >= 10:
                v, cash[g], sold, fee = rebalance(
                    value[g], cash[g], trade_ok, labels == g + 1)
            else:
                v, sold, fee = value[g], 0., 0.
            value[g] = v * growth
            nav = cash[g] + value[g].sum()
            groups.append(dict(signal=s, entry=t, end=u, group=g + 1,
                               target_n=int((labels == g + 1).sum()),
                               held_n=int((v > 0).sum()),
                               sell_amount=sold, fee=fee,
                               net_return=nav / old - 1 if old else np.nan,
                               nav=nav, no_signal=len(z) < 10))
        last = mark
    ic_table = pd.DataFrame(rows)
    group_table = pd.DataFrame(groups)
    ic = ic_table.RankIC.dropna() if not ic_table.empty else pd.Series(dtype=float)
    sd = ic.std(ddof=1)
    ir = ic.mean() / sd if pd.notna(sd) and sd > 0 else np.nan
    summary = dict(factor=factor, freq=freq,
                   first_signal=ic_table.signal.min() if not ic_table.empty else pd.NaT,
                   last_end=ic_table.end.max() if not ic_table.empty else pd.NaT,
                   signals=len(ic_table), periods=len(ic), mean_RankIC=ic.mean(),
                   std_RankIC=sd, positive_RankIC_ratio=(ic > 0).mean() if len(ic) else np.nan,
                   ICIR=ir,
                   annualized_ICIR=ir * np.sqrt(12 if freq == 'M' else 52))
    return ic_table, group_table, summary


def run_frequency(freq, data, factors, stocks, names):
    signals, trades = schedule(freq)
    days = sorted(set(signals) | set(trades) | {END})
    if not os.getenv('TUSHARE_TOKEN'):
        missing = [(api, day.date()) for day in days
                   for api in ('daily', 'adj_factor', 'stk_limit')
                   if not (CACHE / api / f'{day:%Y%m%d}.csv').is_file()]
        if missing:
            api, day = missing[0]
            raise RuntimeError(f'{freq} 频缺 {len(missing)} 个行情缓存；首个是 {api} {day}。'
                               '设置 TUSHARE_TOKEN 后重试，不能用收盘价替代次日均价。')
    snaps = {}
    for i, day in enumerate(days, 1):
        if i == 1 or i % 25 == 0 or i == len(days):
            print(f'{freq} 频行情 {i}/{len(days)} {day.date()}', flush=True)
        snaps[day] = snapshot(day, stocks.index)
    out = HOME / 'backtest_results' / freq
    out.mkdir(parents=True, exist_ok=True)
    summaries, group_summaries = [], []
    for i, factor in enumerate(factors, 1):
        print(f'{freq} 频因子 {i}/{len(factors)} {factor}', flush=True)
        panel = load_prepared_factor(data, factor, signals)
        detail, groups, summary = run(
            factor, panel, signals, trades, stocks, names, snaps, freq)
        detail.to_csv(out / f'{factor}_ic.csv', index=False, encoding='utf-8-sig')
        groups.to_csv(out / f'{factor}_groups.csv', index=False, encoding='utf-8-sig')
        summaries.append(summary)
        for group, sub in groups.groupby('group'):
            years = (sub.end.iloc[-1] - sub.entry.iloc[0]).days / 365.25
            group_summaries.append(dict(
                factor=factor, freq=freq, group=group, periods=len(sub),
                final_nav=sub.nav.iloc[-1],
                annualized_return=(sub.nav.iloc[-1] ** (1 / years) - 1)
                if years > 0 and sub.nav.iloc[-1] > 0 else np.nan,
                sell_fee_total=sub.fee.sum()))
    result = pd.DataFrame(summaries)
    result.to_csv(out / 'summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(group_summaries).to_csv(
        out / 'group_summary.csv', index=False, encoding='utf-8-sig')
    print(result.to_string(index=False), '\n输出目录：', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HOME / 'factor_data' / '19个因子')
    parser.add_argument('--factors', nargs='+',
                        help='默认检验该目录中的全部 19 个 CSV 因子')
    parser.add_argument('--freq', choices=['M', 'W', 'both'], default='M',
                        help='M 月频、W 周频、both 两种频率；默认先跑月频')
    args = parser.parse_args()
    factors = args.factors or sorted(path.stem for path in args.data.glob('*.csv'))
    if not factors:
        parser.error(f'{args.data} 没有因子 CSV')
    for factor in factors:
        if not (args.data / f'{factor}.csv').is_file():
            parser.error(f'找不到因子 CSV：{factor}')
    stocks = pd.read_csv(RAW / 'stock_basic.csv', dtype=str).set_index('ts_code').sort_index()
    if not stocks.index.is_unique:
        raise ValueError('stock_basic.csv 含重复 ts_code')
    for col in ('list_date', 'delist_date'):
        stocks[col] = pd.to_datetime(stocks[col], format='%Y%m%d', errors='coerce')
    names = cached('namechange', 'history', 'ts_code,name,start_date,end_date')
    names = names[names.name.str.contains('ST', case=False, na=False)].copy()
    for col in ('start_date', 'end_date'):
        names[col] = pd.to_datetime(names[col].astype('string'), format='%Y%m%d', errors='coerce')
    for freq in ('M', 'W') if args.freq == 'both' else (args.freq,):
        run_frequency(freq, args.data, factors, stocks, names)


if __name__ == '__main__':
    main()
