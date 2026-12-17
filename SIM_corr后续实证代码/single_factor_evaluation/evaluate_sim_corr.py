"""SIM_corr 单因子检验：IC、十分组、多空账户分开计算。Python 3.10+。

用法：python evaluate_sim_corr.py check
      python evaluate_sim_corr.py run
仅使用本地历史行情，不会联网、重算因子或覆盖已有回测。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

WINDOWS_ROOT = Path(r'D:\swfx\bigwork\backtest_cache_results_similarity_results_tushare_Ashare\single_factor_evaluation')
DEFAULTS = {
    'start': '2015-01-01', 'reference_end': '2024-10-31',
    'data_end': '2024-09-30', 'frequency': 'W', 'min_stocks': 10,
    'sell_fee': 0.003, 'buy_fee': 0.0, 'annual_borrow_rate': 0.0,
    'long_fraction': 0.5, 'short_fraction': 0.5, 'nw_lags': 4,
    'factor_file': None, 'raw_dir': '../tushare_Ashare_data/raw_data',
    'cache_dir': '../backtest_cache', 'make_plots': True,
}


def save_csv(frame, path, index=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    frame.to_csv(temp, index=index, encoding='utf-8-sig'); temp.replace(path)


def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, Path)): return str(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    return value


def save_json(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def dates(values, allow_empty=False):
    x = pd.Series(values, dtype='string').str.strip().str.replace(r'\.0$', '', regex=True)
    missing = x.isna() | x.isin(['', 'nan', 'NaT', 'None'])
    out = pd.Series(pd.NaT, index=x.index, dtype='datetime64[ns]')
    compact = x.str.fullmatch(r'\d{8}', na=False) & ~missing
    out.loc[compact] = pd.to_datetime(x[compact], format='%Y%m%d', errors='raise')
    out.loc[~compact & ~missing] = pd.to_datetime(x[~compact & ~missing], errors='raise')
    if not allow_empty and out.isna().any(): raise ValueError('日期含空值')
    return pd.DatetimeIndex(out)


def code(value):
    s = str(value).strip().upper()
    if re.fullmatch(r'(SH|SZ|BJ)\d{6}', s): s = s[2:] + '.' + s[:2]
    if re.fullmatch(r'\d{1,6}', s):
        s = s.zfill(6)
        suffix = 'SH' if s[0] == '6' else 'SZ' if s[0] in '03' else 'BJ' if s[0] in '489' else None
        if suffix: s += '.' + suffix
    if not re.fullmatch(r'(?:[036]\d{5}\.(?:SH|SZ)|[489]\d{5}\.BJ)', s):
        raise ValueError(f'无法识别A股代码 {value!r}；请先统一历史证券代码')
    return s


def factor_path(root, configured):
    if configured:
        p = Path(configured); p = p if p.is_absolute() else root / p
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    folder = root / 'factor'
    found = [p for p in folder.glob('*.csv') if p.stem.lower() in ('sim_corr', 'sim_corr_k_20')]
    if len(found) != 1:
        raise ValueError(f'{folder} 应有唯一的 sim_corr.csv（大小写不限）；发现{len(found)}份。可在配置的factor_file指定。')
    return found[0]


def read_factor(path):
    with open(path, encoding='utf-8-sig', newline='') as f: header = next(csv.reader(f))
    normalized = [code(x) for x in header[1:]]
    if len(normalized) != len(set(normalized)): raise ValueError('因子宽表存在重复股票列')
    x = pd.read_csv(path, index_col=0, encoding='utf-8-sig')
    x.index = dates(x.index); x.columns = normalized
    if x.index.duplicated().any(): raise ValueError('因子宽表日期重复')
    x = x.sort_index().apply(pd.to_numeric, errors='raise')
    a = x.to_numpy(dtype=float)
    if np.isinf(a).any(): raise ValueError('SIM_corr含无穷值，请检查上游因子')
    finite = a[np.isfinite(a)]
    if not finite.size or np.abs(finite).max() > 1 + 1e-8:
        raise ValueError('需要原始SIM_corr相关系数宽表，有限值必须在[-1,1]内')
    return x


def read_calendar(path, start, end):
    c = pd.read_csv(path, dtype=str)
    if not {'cal_date', 'is_open'}.issubset(c): raise ValueError('日历缺cal_date或is_open')
    c['date'] = dates(c.cal_date)
    # 同时含多个交易所时明确使用SSE日历，不能把交易所重复行当重复日期。
    if 'exchange' in c and c.exchange.nunique() > 1: c = c[c.exchange.eq('SSE')]
    if c.date.duplicated().any(): raise ValueError('日历日期重复')
    required = pd.date_range(start, end)
    if len(required.difference(c.date)):
        raise ValueError(f'日历未完整覆盖{start.date()}至{end.date()}，需要含休市日在内的cal_date/is_open')
    opened = pd.to_numeric(c.is_open, errors='raise')
    if not opened.isin([0, 1]).all(): raise ValueError('is_open必须为0/1')
    return pd.DatetimeIndex(c.loc[opened.eq(1) & c.date.between(start, end), 'date']).sort_values()


def make_schedule(days, frequency):
    ends = days[~days.to_period('W-FRI' if frequency == 'W' else 'M').duplicated(keep='last')]
    rows = [(s, days[days.searchsorted(s, side='right')], e) for s, e in zip(ends[:-1], ends[1:])]
    return pd.DataFrame(rows, columns=['signal', 'entry', 'end'])


def load_history(raw, cache, factor_codes):
    stocks = pd.read_csv(raw / 'stock_basic.csv', dtype=str)
    if not {'ts_code', 'list_date', 'delist_date'}.issubset(stocks): raise ValueError('stock_basic缺上市/退市字段')
    mapped = []
    for v in stocks.ts_code:
        try: mapped.append(code(v))
        except ValueError: mapped.append(None)
    stocks['ts_code'] = mapped
    stocks = stocks[stocks.ts_code.notna()]
    if stocks.ts_code.duplicated().any(): raise ValueError('stock_basic存在重复股票代码')
    stocks = stocks.set_index('ts_code').sort_index()
    absent = pd.Index(factor_codes).difference(stocks.index)
    if len(absent): raise ValueError(f'历史股票列表遗漏因子股票（含退市股）：{list(absent[:8])}')
    for c in ['list_date', 'delist_date']: stocks[c] = dates(stocks[c], allow_empty=c == 'delist_date')
    names = pd.read_csv(cache / 'namechange/history.csv', dtype=str)
    if not {'ts_code', 'name', 'start_date', 'end_date'}.issubset(names): raise ValueError('历史名称表缺字段')
    names = names[names.name.str.contains('ST', case=False, na=False)].copy()
    names = names[names.ts_code.isin(stocks.index)].copy()
    names['start_date'] = dates(names.start_date)
    names['end_date'] = dates(names.end_date, allow_empty=True)
    return stocks, names


def preprocess(x, minimum):
    x = x.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if len(x) < minimum or x.nunique() < 2: return pd.Series(dtype=float), pd.Series(dtype=int), 0
    m = x.median(); band = 3 * 1.4826 * (x - m).abs().median()
    y = x.clip(m - band, m + band) if band > 0 else x.copy()
    sd = y.std(ddof=0)
    if sd < 1e-12: return pd.Series(dtype=float), pd.Series(dtype=int), 0
    z = (y - y.mean()) / sd
    # 相同截尾值按原始因子值，再按股票代码排序；不使用未来收益破除并列。
    order = pd.DataFrame({'z': z, 'raw': x, 'code': x.index}).sort_values(['z', 'raw', 'code']).index
    labels = pd.Series(np.arange(len(z)) * 10 // len(z) + 1, index=order)
    return z, labels, int((x != y).sum())


class Snapshots:
    """仅缓存最近6个时点，避免把全A股十年行情全部装入内存。"""
    def __init__(self, cache, stocks):
        self.cache, self.stocks, self.memory = cache, stocks, OrderedDict()

    def get(self, day):
        if day in self.memory:
            self.memory.move_to_end(day); return self.memory[day]
        codes = self.stocks.index
        def read(api, fields):
            path = self.cache / api / f'{day:%Y%m%d}.csv'
            a = pd.read_csv(path, dtype={'ts_code': str, 'trade_date': str})
            if not {'ts_code', *fields}.issubset(a): raise ValueError(f'{path}缺必要字段')
            if a.ts_code.duplicated().any(): raise ValueError(f'{path}有重复股票')
            if 'trade_date' in a and not (dates(a.trade_date) == day).all(): raise ValueError(f'{path}日期与文件名不同')
            return a.set_index('ts_code').reindex(codes)[fields].apply(pd.to_numeric, errors='raise')
        q = read('daily', ['close', 'amount', 'vol'])
        adj = read('adj_factor', ['adj_factor']).adj_factor
        limits = read('stk_limit', ['up_limit', 'down_limit'])
        active = self.stocks.list_date.le(day) & (self.stocks.delist_date.isna() | self.stocks.delist_date.gt(day))
        q.loc[~active, :] = np.nan; adj.loc[~active] = np.nan; limits.loc[~active, :] = np.nan
        quoted = q.close.notna()
        if (quoted & (~np.isfinite(adj) | adj.le(0) | ~np.isfinite(q.close) | q.close.le(0))).any():
            raise ValueError(f'{day.date()}：有效上市期间有行情但复权因子或收盘价非法')
        vwap = (10 * q.amount / q.vol.where(q.vol.gt(0))) * adj
        vwap = vwap.where(np.isfinite(vwap) & vwap.gt(0))
        ok = q.close.lt(limits.up_limit) & q.close.gt(limits.down_limit) & q.vol.gt(0) & vwap.notna()
        out = {'close': (q.close * adj).to_numpy(), 'vwap': vwap.to_numpy(),
               'ok': ok.to_numpy(), 'quote': quoted.to_numpy()}
        self.memory[day] = out
        while len(self.memory) > 6: self.memory.popitem(last=False)
        return out


def mark(price, previous, dead):
    return np.where(dead, 0.0, np.where(np.isfinite(price) & (price > 0), price, previous))


def growth(new, old):
    return np.divide(new, old, out=np.ones(len(old)), where=np.isfinite(old) & (old > 0))


def rebalance(values, cash, allowed, long_members, short_members, long_fraction,
              short_fraction, sell_fee, buy_fee):
    """按调仓后权益分配多空名义金额；现金含卖空所得，卖空负债为负市值。

    卖出费扣在所有delta<0交易（含卖空开仓），买入费扣在delta>0交易。
    以二分法同时满足目标资金比例及费用会计；冻结不可交易的已有仓位。
    """
    nav = float(values.sum() + cash)
    if nav <= 0: raise ValueError('账户权益非正，停止计算常规净值绩效')
    if (long_members & short_members).any(): raise ValueError('多空目标集合重叠')
    locked = ~allowed
    frozen_long = np.maximum(values[locked], 0).sum()
    frozen_short = -np.minimum(values[locked], 0).sum()

    def desired(equity):
        target = np.zeros_like(values)
        # 不能成交的目标预算留在现金，不改选其他股票。
        long_ok, short_ok = long_members & allowed, short_members & allowed
        if long_ok.any():
            target[long_ok] = min(equity * long_fraction / long_members.sum(),
                                  max(equity * long_fraction - frozen_long, 0) / long_ok.sum())
        if short_ok.any():
            target[short_ok] = -min(equity * short_fraction / short_members.sum(),
                                    max(equity * short_fraction - frozen_short, 0) / short_ok.sum())
        target[locked] = values[locked]
        return target

    def account(equity):
        target = desired(equity); delta = target - values
        sold = np.maximum(-delta, 0).sum(); bought = np.maximum(delta, 0).sum()
        return target, sold, bought, sell_fee * sold + buy_fee * bought

    if account(0)[3] > nav: raise ValueError('权益不足以支付调仓费用')
    lo, hi = 0.0, nav
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid + account(mid)[3] > nav: hi = mid
        else: lo = mid
    target, sold, bought, fee = account(lo)
    new_cash = cash - (target - values).sum() - fee
    if new_cash < -1e-9: raise ValueError('出现现金融资需求，当前模型不提供现金借款')
    new_cash = max(new_cash, 0.0)
    assert np.isclose(target.sum() + new_cash, nav - fee, atol=1e-9)
    return target, new_cash, sold, bought, fee


def advance(state, entry_growth, end_growth, allowed, long_members, short_members,
            rebalance_now, cfg, gross, long_fraction, short_fraction,
            overnight_days, holding_days):
    old = float(state['v'].sum() + state['cash'])
    if old <= 0: raise ValueError('账户已破产，终止回测')
    rate = 0.0 if gross else cfg['annual_borrow_rate']
    # 年借券费按两个估值区间起始空头市值乘实际日数/365.25近似计提。
    borrow1 = -np.minimum(state['v'], 0).sum() * rate * overnight_days / 365.25
    value = state['v'] * entry_growth; cash = state['cash'] - borrow1
    if value.sum() + cash <= 0: raise ValueError('调仓前权益已非正')
    sold = bought = fee = 0.0
    if rebalance_now:
        value, cash, sold, bought, fee = rebalance(
            value, cash, allowed, long_members, short_members, long_fraction, short_fraction,
            0.0 if gross else cfg['sell_fee'], 0.0 if gross else cfg['buy_fee'])
    borrow2 = -np.minimum(value, 0).sum() * rate * holding_days / 365.25
    value = value * end_growth; cash -= borrow2
    nav = float(value.sum() + cash)
    if nav <= 0 or cash < -1e-9: raise ValueError('期末权益非正或出现未经建模的现金融资需求')
    state.update(v=value, cash=cash)
    return {'return': nav / old - 1, 'nav': nav, 'sell_turnover': sold / old,
            'buy_turnover': bought / old, 'transaction_cost_fraction': fee / old,
            'borrow_cost_fraction': (borrow1 + borrow2) / old,
            'cash_weight': cash / nav, 'long_exposure': np.maximum(value, 0).sum() / nav,
            'short_exposure': -np.minimum(value, 0).sum() / nav,
            'held_long_n': int((value > 0).sum()), 'held_short_n': int((value < 0).sum())}


def nw_mean(values, lags=4):
    x = np.asarray(values, dtype=float); good = np.isfinite(x); n = int(good.sum())
    # 缺失期保留在原时间轴上，不能dropna后把隔期观测当成相邻周/月。
    avg = float(x[good].mean()) if n else np.nan
    L = min(lags, max(len(x) - 1, 0))
    result = {'n': n, 'mean': avg, 'nw_lags_used': L, 'nw_t': np.nan, 'nw_p': np.nan}
    if n < 3: return result
    e = np.where(good, x - avg, 0.0); v = e @ e
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k])
    se = np.sqrt(max(v, 0)) / n
    if se > 0: result.update(nw_t=avg / se, nw_p=2 * norm.sf(abs(avg / se)))
    return result


def performance(returns, periods_per_year, start, end):
    r = np.asarray(returns, dtype=float)
    if not len(r) or not np.isfinite(r).all() or (r <= -1).any(): raise ValueError('组合收益不完整或净值归零')
    nav = np.r_[1.0, np.cumprod(1 + r)]; sd = r.std(ddof=1) if len(r) > 1 else np.nan
    years = (end - start).days / 365.25
    return {'periods': len(r), 'final_nav': nav[-1], 'total_return': nav[-1] - 1,
            'annual_return_periods': nav[-1] ** (periods_per_year / len(r)) - 1,
            'annual_return_calendar': nav[-1] ** (1 / years) - 1 if years > 0 else np.nan,
            'annual_vol': sd * np.sqrt(periods_per_year),
            'sharpe_rf0': r.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan,
            'max_drawdown': (nav / np.maximum.accumulate(nav) - 1).min(), 'positive_return_ratio': (r > 0).mean()}


def align_factor(panel, schedule, freq):
    rows = []
    for row in schedule.itertuples():
        if freq == 'W': source = row.signal if row.signal in panel.index else pd.NaT
        else:
            loc = panel.index.searchsorted(row.signal, side='right') - 1
            source = panel.index[loc] if loc >= 0 else pd.NaT
            if pd.notna(source) and (row.signal - source).days > 14: source = pd.NaT
        n = int(panel.loc[source].notna().sum()) if pd.notna(source) else 0
        rows.append({'signal': row.signal, 'entry': row.entry, 'end': row.end,
                     'factor_source_date': source, 'raw_valid_factor_n': n})
    return pd.DataFrame(rows)


def evaluate(panel, alignment, stocks, names, snaps, cfg, freq, out):
    codes = stocks.index; n = len(codes); ppy = 52 if freq == 'W' else 12
    state = {f'G{g:02d}_{kind}': {'v': np.zeros(n), 'cash': 1.0}
             for g in range(1, 11) for kind in ['gross', 'net']}
    state.update({f'LS_{k}': {'v': np.zeros(n), 'cash': 1.0} for k in ['gross', 'net']})
    audit, ic_rows, group_rows, ls_rows = [], [], [], []
    started = False; last = np.full(n, np.nan); first_signal = None
    for k, a in enumerate(alignment.itertuples(), 1):
        s, t, e, source = a.signal, a.entry, a.end, a.factor_source_date
        if pd.isna(source):
            if started: raise ValueError(f'{s.date()}缺少可用因子日期，不跨缺口前填；请补因子或缩短区间')
            audit.append({'signal': s, 'entry': t, 'end': e, 'status': 'warmup_no_factor_date'}); continue
        raw = panel.loc[source].reindex(codes)
        if not started and raw.notna().sum() < cfg['min_stocks']:
            audit.append({'signal': s, 'entry': t, 'end': e, 'status': 'warmup_insufficient_factor', 'raw_n': raw.notna().sum()}); continue
        ss = snaps.get(s); se = snaps.get(t); ee = snaps.get(e)
        is_st = codes.isin(names.loc[names.start_date.le(s) & (names.end_date.isna() | names.end_date.ge(s)), 'ts_code'])
        eligible = (stocks.list_date.le(s - pd.DateOffset(years=1)) &
                    (stocks.delist_date.isna() | stocks.delist_date.gt(s))).to_numpy() & ~is_st & ss['ok']
        z, buckets, clipped = preprocess(raw.where(eligible), cfg['min_stocks'])
        valid = len(z) >= cfg['min_stocks']
        detail = {'signal': s, 'entry': t, 'end': e, 'factor_source_date': source,
                  'raw_n': int(raw.notna().sum()), 'eligible_n': int(eligible.sum()),
                  'signal_n': len(z), 'clipped_n': clipped, 'rebalance': valid}
        if not started and not valid:
            audit.append({**detail, 'status': 'warmup_insufficient_eligible'}); continue
        if not started: last = ss['close'].copy(); first_signal = s; started = True
        dead_entry = stocks.delist_date.le(t).to_numpy(); dead_end = stocks.delist_date.le(e).to_numpy()
        ep = mark(se['vwap'], last, dead_entry); endp = mark(ee['close'], ep, dead_end)
        ge, gh = growth(ep, last), growth(endp, ep)
        allowed = se['ok'] & ~dead_entry
        labels = buckets.reindex(codes).fillna(0).to_numpy(dtype=int)
        # IC从实际入场时点开始，不扣组合成本；期末缺报价延用入场估值并披露数量。
        forward = np.divide(endp, se['vwap'], out=np.full(n, np.nan),
                            where=np.isfinite(se['vwap']) & (se['vwap'] > 0)) - 1
        pair = pd.DataFrame({'score': z, 'forward': pd.Series(forward, index=codes).where(allowed)}).dropna()
        usable = len(pair) >= 3 and pair.score.nunique() > 1 and pair.forward.nunique() > 1
        ic_rows.append({**{j: detail[j] for j in ['signal', 'entry', 'end', 'factor_source_date']},
                        'n_signal': len(z), 'n_ic': len(pair),
                        'IC': pair.score.corr(pair.forward) if usable else np.nan,
                        'RankIC': pair.score.rank().corr(pair.forward.rank()) if usable else np.nan,
                        'ic_end_unquoted_n': int((pair.index.isin(codes[~ee['quote']])).sum())})
        for g in range(1, 11):
            for kind in ['gross', 'net']:
                st = state[f'G{g:02d}_{kind}']
                stats = advance(st, ge, gh, allowed, labels == g, np.zeros(n, dtype=bool), valid,
                                cfg, kind == 'gross', 1.0, 0.0, (t-s).days, (e-t).days)
                group_rows.append({'signal': s, 'entry': t, 'end': e, 'group': f'G{g:02d}', 'cost_basis': kind,
                                   'target_n': int((labels == g).sum()), 'rebalance': valid,
                                   'unquoted_held_n': int(((st['v'] != 0) & ~ee['quote']).sum()), **stats})
        for kind in ['gross', 'net']:
            st = state[f'LS_{kind}']
            stats = advance(st, ge, gh, allowed, labels == 10, labels == 1, valid, cfg, kind == 'gross',
                            cfg['long_fraction'], cfg['short_fraction'], (t-s).days, (e-t).days)
            ls_rows.append({'signal': s, 'entry': t, 'end': e, 'cost_basis': kind, 'rebalance': valid,
                            'shortable_assumption': 'all_selected_stocks_assumed_borrowable',
                            'locked_gross_exposure': np.abs(st['v'][~allowed]).sum() / stats['nav'], **stats})
        audit.append({**detail, 'status': 'rebalance' if valid else 'hold_previous_no_signal'})
        last = endp
        if k == 1 or k % 25 == 0: print(f'{freq}: 已处理{k}/{len(alignment)}期，{s.date()}，SIM_corr样本{len(z)}只', flush=True)
    save_csv(pd.DataFrame(audit), out / '00_audit/sample_and_schedule.csv')
    if not started: raise ValueError('筛选后没有可回测期；没有生成任何实证收益')
    ic = pd.DataFrame(ic_rows); groups = pd.DataFrame(group_rows); ls = pd.DataFrame(ls_rows)
    end = groups.end.max()
    save_csv(ic, out / '01_ic/ic_series.csv')
    ic_summary = []
    for col in ['IC', 'RankIC']:
        a = ic[col].dropna(); sd = a.std(ddof=1); ir = a.mean() / sd if sd > 0 else np.nan
        ic_summary.append({'metric': col, 'periods_total': len(ic), **nw_mean(ic[col], cfg['nw_lags']),
                           'std': sd, 'positive_ratio': (a > 0).mean() if len(a) else np.nan,
                           'ICIR': ir, 'annual_ICIR': ir * np.sqrt(ppy)})
    save_csv(pd.DataFrame(ic_summary), out / '01_ic/ic_summary.csv')
    save_csv(groups, out / '02_groups/group_account_details.csv')
    summaries = []; pivots = {}
    for kind in ['gross', 'net']:
        sub = groups[groups.cost_basis.eq(kind)]
        ret = sub.pivot(index='end', columns='group', values='return'); pivots[kind] = ret
        nav = (1 + ret).cumprod(); nav = pd.concat([pd.DataFrame(1., index=[first_signal], columns=ret.columns), nav])
        nav.index.name = 'date'
        save_csv(ret, out / f'02_groups/group_returns_{kind}.csv', True)
        save_csv(nav, out / f'02_groups/group_nav_{kind}.csv', True)
        for col in ret:
            a = sub[sub.group.eq(col)]
            summaries.append({'group': col, 'cost_basis': kind, **performance(ret[col], ppy, first_signal, end),
                              'mean_return': ret[col].mean(), 'mean_sell_turnover': a.sell_turnover.mean(),
                              'mean_transaction_cost_fraction': a.transaction_cost_fraction.mean(),
                              'mean_cash_weight': a.cash_weight.mean()})
    summary = pd.DataFrame(summaries); save_csv(summary, out / '02_groups/group_summary.csv')
    # 排序检验的收益差：仅用费用前两端收益；不把两端费用相减。
    spread = pivots['gross'].G10 - pivots['gross'].G01
    spread_frame = pd.DataFrame({'G10_gross': pivots['gross'].G10, 'G01_gross': pivots['gross'].G01,
                                'high_minus_low_gross_spread': spread, 'cumulative_arithmetic_spread': spread.cumsum()})
    save_csv(spread_frame, out / '03_long_short/gross_spread_diagnostic.csv', True)
    sd = spread.std(ddof=1)
    sp = {**nw_mean(spread, cfg['nw_lags']), 'annual_arithmetic_spread': spread.mean() * ppy,
          'annual_spread_vol': sd * np.sqrt(ppy),
          'spread_sharpe_rf0': spread.mean()/sd*np.sqrt(ppy) if sd > 0 else np.nan,
          'positive_spread_ratio': (spread > 0).mean()}
    save_csv(pd.DataFrame([sp]), out / '03_long_short/gross_spread_summary.csv')
    save_csv(ls, out / '03_long_short/ls_account_details.csv')
    lr = ls.pivot(index='end', columns='cost_basis', values='return')
    ln = (1+lr).cumprod(); ln = pd.concat([pd.DataFrame(1.,index=[first_signal],columns=lr.columns),ln]); ln.index.name='date'
    save_csv(lr, out / '03_long_short/ls_returns.csv', True)
    save_csv(ln, out / '03_long_short/ls_nav.csv', True)
    ls_summary = []
    for kind in ['gross', 'net']:
        a = ls[ls.cost_basis.eq(kind)]
        ls_summary.append({'portfolio': 'theoretical_funded_long_short', 'cost_basis': kind,
                           'long_fraction': cfg['long_fraction'], 'short_fraction': cfg['short_fraction'],
                           **performance(lr[kind], ppy, first_signal, end), **nw_mean(lr[kind], cfg['nw_lags']),
                           'mean_transaction_cost_fraction': a.transaction_cost_fraction.mean(),
                           'mean_borrow_cost_fraction': a.borrow_cost_fraction.mean()})
    save_csv(pd.DataFrame(ls_summary), out / '03_long_short/ls_summary.csv')
    mono = []
    for kind in ['gross','net']:
        a=summary[summary.cost_basis.eq(kind)].sort_values('group')
        rank=pd.Series(np.arange(1,11),index=a.index)
        mono.append({'cost_basis':kind,'group_number_vs_mean_return_spearman':rank.corr(a.mean_return,method='spearman'),
                     'group_number_vs_annual_return_spearman':rank.corr(a.annual_return_periods,method='spearman'),
                     'strictly_increasing_annual_return':bool((np.diff(a.annual_return_periods)>0).all())})
    save_csv(pd.DataFrame(mono),out/'02_groups/group_monotonicity_descriptive.csv')
    if cfg['make_plots']: plot_outputs(ic, pivots, lr, first_signal, out)
    comparison = reference_comparison(pd.DataFrame(ic_summary), summary, pd.DataFrame(ls_summary), sp, freq)
    save_csv(comparison, out/'00_audit/original_report_comparison.csv')
    return {'frequency':freq,'first_signal':first_signal,'first_entry':groups.entry.min(),'last_end':end,
            'portfolio_periods':len(lr),'ic_valid_periods':ic.IC.notna().sum(),'rankic_valid_periods':ic.RankIC.notna().sum(),
            'mean_signal_stock_n':pd.DataFrame(audit).get('signal_n',pd.Series(dtype=float)).mean()}


def reference_comparison(ic, groups, ls, spread, freq):
    # 原报告表11：未中性化版本。只读参照值，不用于选择方向、窗口或参数。
    ref={'W':{'RankIC':.068,'ICIR':.60,'positive':.768,'long_ann':.179,'ls_ann':.473,'ls_sharpe':3.24},
         'M':{'RankIC':.076,'ICIR':.65,'positive':.748,'long_ann':.140,'ls_ann':.250,'ls_sharpe':1.96}}[freq]
    a=ic.set_index('metric').loc['RankIC'];g=groups[(groups.group=='G10')&(groups.cost_basis=='net')].iloc[0]
    l=ls[ls.cost_basis=='net'].iloc[0]
    rows=[('RankIC_mean',ref['RankIC'],a['mean'],'same_metric_different_sample'),
          ('RankICIR_unannualized',ref['ICIR'],a.ICIR,'same_metric_different_sample'),
          ('positive_RankIC_ratio',ref['positive'],a.positive_ratio,'original_label_IC_win_ratio'),
          ('G10_net_annual_return',ref['long_ann'],g.annual_return_periods,'execution_sample_and_annualization_may_differ'),
          ('funded_LS_net_annual_return',ref['ls_ann'],l.annual_return_periods,'NOT_DIRECTLY_COMPARABLE_original_funding_unspecified'),
          ('funded_LS_net_sharpe',ref['ls_sharpe'],l.sharpe_rf0,'NOT_DIRECTLY_COMPARABLE_costs_and_funding'),
          ('gross_spread_annual_arithmetic',ref['ls_ann'],spread['annual_arithmetic_spread'],'NOT_DIRECTLY_COMPARABLE_arithmetic_vs_unspecified')]
    return pd.DataFrame(rows,columns=['metric','original_report','this_run','comparability'])


def plot_outputs(ic, pivots, ls, first_signal, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 英文图例规避Windows未安装中文字体；表格字段及README给出中文释义。
    def finish(fig,path):
        fig.tight_layout();fig.savefig(path,dpi=200);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for c in ['IC','RankIC']:
        axs[0].plot(ic.signal,ic[c],lw=.7,label=c)
        axs[1].plot(ic.signal,ic[c].fillna(0).cumsum(),label=c+' cumulative sum')
    axs[0].axhline(0,color='gray',lw=.6);axs[0].set_ylabel('Cross-sectional correlation')
    axs[1].set_ylabel('Cumulative sum (not return)')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    finish(fig,out/'01_ic/ic_and_rankic.png')
    for kind,r in pivots.items():
        nav=pd.concat([pd.DataFrame(1.,index=[first_signal],columns=r.columns),(1+r).cumprod()])
        ax=nav.plot(figsize=(10,5),title=f'SIM_corr decile long-only NAV: {kind}',lw=1)
        ax.set_ylabel('NAV, initial = 1');ax.grid(alpha=.2)
        finish(ax.figure,out/f'02_groups/group_nav_{kind}.png')
    nav=pd.concat([pd.DataFrame(1.,index=[first_signal],columns=ls.columns),(1+ls).cumprod()])
    fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
    nav.plot(ax=axs[0],title='Independent theoretical funded long-short account')
    (nav/nav.cummax()-1).plot(ax=axs[1]);axs[0].set_ylabel('NAV, initial = 1');axs[1].set_ylabel('Drawdown')
    for ax in axs:ax.grid(alpha=.2)
    finish(fig,out/'03_long_short/ls_nav_and_drawdown.png')


def load_config(root, cli):
    cfg=DEFAULTS.copy();p=root/'evaluation_config.json'
    if p.exists():
        supplied=json.loads(p.read_text(encoding='utf-8-sig'))
        unknown=set(supplied)-set(cfg)
        if unknown:raise ValueError(f'配置含未知字段：{sorted(unknown)}')
        cfg.update(supplied)
    for name in ['start','reference_end','data_end','frequency','factor_file']:
        value=getattr(cli,name,None)
        if value is not None:cfg[name]=value
    start,end=pd.Timestamp(cfg['start']),min(pd.Timestamp(cfg['reference_end']),pd.Timestamp(cfg['data_end']))
    if start>=end:raise ValueError('起始日必须早于实际结束日')
    if cfg['frequency'] not in ['W','M','both'] or cfg['min_stocks']<10:raise ValueError('频率或最小样本数非法')
    for k in ['sell_fee','buy_fee','annual_borrow_rate']:
        if not 0<=cfg[k]<1:raise ValueError(f'{k}应在[0,1)')
    if cfg['long_fraction']!=cfg['short_fraction'] or not 0<cfg['long_fraction']<=.5:
        raise ValueError('当前理论多空要求多空等名义金额、总目标毛敞口不超过1；默认0.5/0.5')
    if not isinstance(cfg['nw_lags'],int) or cfg['nw_lags']<0:raise ValueError('nw_lags必须为非负整数')
    for k in ['raw_dir','cache_dir']:
        p=Path(cfg[k]);cfg[k]=str(p if p.is_absolute() else (root/p).resolve())
    return cfg,start,end


def prepare(root, cfg, start, end, audit_dir):
    raw,cache=Path(cfg['raw_dir']),Path(cfg['cache_dir'])
    fp=factor_path(root,cfg['factor_file']);panel=read_factor(fp)
    base=[raw/'trade_calendar.csv',raw/'stock_basic.csv',cache/'namechange/history.csv']
    missing=[{'kind':'metadata','path':str(p)} for p in base if not p.is_file()]
    if missing:
        save_csv(pd.DataFrame(missing),audit_dir/'missing_inputs.csv')
        raise FileNotFoundError('缺少历史元数据；见missing_inputs.csv。程序默认复用上一级项目的缓存。')
    days=read_calendar(raw/'trade_calendar.csv',start,end)
    stocks,names=load_history(raw,cache,panel.columns)
    alignments={};required=set()
    for freq in ['W','M'] if cfg['frequency']=='both' else [cfg['frequency']]:
        schedule=make_schedule(days,freq)
        if schedule.empty:raise ValueError('所选日期范围不足一个持有期')
        a=align_factor(panel,schedule,freq);alignments[freq]=a
        save_csv(a,audit_dir/f'planned_schedule_{freq}.csv')
        # 只请求可能开始交易之后的行情，因子尚未形成的预热期不需要行情。
        potential=np.flatnonzero(a.raw_valid_factor_n.ge(cfg['min_stocks']))
        if not len(potential):raise ValueError(f'{freq}没有达到最小样本数的因子截面')
        for c in ['signal','entry','end']:required.update(a.iloc[potential[0]:][c])
    for d in sorted(required):
        for api in ['daily','adj_factor','stk_limit']:
            p=cache/api/f'{d:%Y%m%d}.csv'
            if not p.is_file():missing.append({'kind':api,'date':d.strftime('%Y-%m-%d'),'path':str(p)})
    save_csv(pd.DataFrame(missing,columns=['kind','date','path']),audit_dir/'missing_inputs.csv')
    coverage=pd.DataFrame({'date':panel.index,'valid_sim_corr_n':panel.notna().sum(axis=1).to_numpy()})
    save_csv(coverage,audit_dir/'factor_coverage.csv')
    if missing:raise FileNotFoundError(f'缺少{len(missing)}份行情缓存；先补齐missing_inputs.csv列出的文件，不能只凭三个因子表计算收益。')
    provenance={'factor_path':str(fp.resolve()),'factor_sha256':sha256(fp),'factor_dates':len(panel),'factor_stocks':len(panel.columns),
                'metadata_sha256':{p.name:sha256(p) for p in base},'factor_first_valid_date':coverage.loc[coverage.valid_sim_corr_n.gt(0),'date'].min(),
                'mv_used':False,'pb_lf_used':False,'neutralized':False,'benchmark_index_used':False,
                'upstream_factor_point_in_time_and_adjustment_verified':False,
                'requested_start':start,'reference_end':cfg['reference_end'],'effective_requested_end':end,
                'reference_end_fully_covered':pd.Timestamp(cfg['reference_end'])<=pd.Timestamp(cfg['data_end'])}
    save_json(provenance,audit_dir/'input_provenance.json')
    return panel,stocks,names,alignments,provenance


def execute(root, cfg, start, end, stage):
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    out=root/'results'/('check_' + stamp if stage=='check' else 'run_' + stamp)
    audit=out/'00_audit';audit.mkdir(parents=True)
    status={'status':'RUNNING','stage':stage,'config':cfg,'output':str(out)}
    save_json(status,out/'run_status.json')
    try:
        panel,stocks,names,alignments,provenance=prepare(root,cfg,start,end,audit)
        status['provenance']=provenance
        if stage=='check':
            status['status']='CHECK_PASSED';print(f'输入路径与日期检查通过。尚未计算收益。\n{out}')
        else:
            summaries=[];snaps=Snapshots(Path(cfg['cache_dir']),stocks)
            for freq,a in alignments.items():
                target=out/freq
                for name in ['00_audit','01_ic','02_groups','03_long_short']:(target/name).mkdir(parents=True)
                summaries.append(evaluate(panel,a,stocks,names,snaps,cfg,freq,target))
            save_json(summaries,out/'actual_sample.json')
            status.update(status='COMPLETED',actual_sample=summaries)
            print(json.dumps(clean_json(summaries),ensure_ascii=False,indent=2))
        save_json(status,out/'run_status.json')
        if status['status']=='COMPLETED':
            p=root/'results/latest_successful_run.txt';tmp=p.with_suffix('.tmp')
            tmp.write_text(str(out.resolve()),encoding='utf-8');tmp.replace(p)
            print(f'三个检验已分别输出：\n{out}')
        return out
    except Exception as exc:
        status.update(status='FAILED',error_type=type(exc).__name__,error=str(exc));save_json(status,out/'run_status.json')
        print(f'本次任务未完成，不能把该目录中的中间文件当正式结果：{out}',file=sys.stderr)
        raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',nargs='?',choices=['check','run'],default='run')
    cli.add_argument('--root',type=Path,default=WINDOWS_ROOT if os.name=='nt' else Path(__file__).resolve().parent)
    cli.add_argument('--start');cli.add_argument('--reference-end');cli.add_argument('--data-end')
    cli.add_argument('--frequency',choices=['W','M','both']);cli.add_argument('--factor-file')
    args=cli.parse_args();root=args.root.resolve()
    if not root.is_dir():cli.error(f'目录不存在：{root}')
    try:
        cfg,start,end=load_config(root,args)
        print(f'SIM_corr独立样本；频率={cfg["frequency"]}；计划运行{start.date()}至{end.date()}。')
        print(f'原报告参考结束日={cfg["reference_end"]}；实际起点和期数由有效因子与筛选结果确定。')
        execute(root,cfg,start,end,args.stage)
    except (ValueError,FileNotFoundError,KeyError,pd.errors.ParserError) as exc:
        print(f'错误：{exc}',file=sys.stderr);sys.exit(2)


if __name__=='__main__':main()
