"""生成五个指标；五年指标使用已公告的连续五年年报。
profittomv_5 = 五个已公告年度归母净利润均值/当日总市值（同为元）。
ROA 使用净利润，ROE 使用归母净利润；比率为百分数。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from factor_ttm import HERE, RAW, SOURCE, load_grid, read_folder


def panel(path):
    x = pd.read_csv(path, index_col=0)
    x.index = pd.to_datetime(x.index)
    return x.replace([np.inf, -np.inf], np.nan)


def source_panel(source, field, dates, codes):
    frames = []
    for exchange in ('sh', 'sz', 'bj'):
        path = source / f'{field}_{exchange}.csv'
        frames.append(panel(path))
    return pd.concat(frames, axis=1, verify_integrity=True).reindex(index=dates, columns=codes)


def input_panel(data, name, field, source, dates, codes):
    path = data / 'values' / f'{name}.csv'
    if path.exists():
        values = panel(path)
        if values.index.min() <= dates.min() and values.index.max() >= dates.max():
            return values.reindex(index=dates, columns=codes)
        print(f'{path} 未覆盖 {dates.min().date()} 起始日，改从 {source} 读取 {field}', flush=True)
    return source_panel(source, field, dates, codes)


def annual_events(raw):
    inc = read_folder(raw, 'income_vip', ['n_income', 'n_income_attr_p'])
    bal = read_folder(raw, 'balancesheet_vip', ['total_assets', 'total_hldr_eqy_exc_min_int'])
    inc = inc.loc[inc.end_date.dt.month.eq(12)].rename(columns={'available':'income_ann'})
    bal = bal.loc[bal.end_date.dt.month.eq(12)].rename(columns={'available':'balance_ann'})
    d = inc.merge(bal, on=['ts_code','end_date'], how='inner')
    d['available'] = d[['income_ann','balance_ann']].max(axis=1)
    events = []
    for code, g in d.groupby('ts_code'):
        g = g.sort_values('end_date').set_index('end_date')
        # 显式补齐年份，防止缺一年却把五个非连续年报当成五年。
        g = g.reindex(pd.date_range(g.index.min(),g.index.max(),freq='YE'))
        assets = g.total_assets; eq = g.total_hldr_eqy_exc_min_int
        roa = g.n_income*200/(assets+assets.shift(1)).where((assets+assets.shift(1))>0)
        roe = g.n_income_attr_p*200/(eq+eq.shift(1)).where((eq+eq.shift(1))>0)
        # 因子生效日不早于窗口里任一财报的披露日。
        ann = pd.to_datetime(g.available)
        effective = ann.copy()
        for lag in range(1,6):
            effective = pd.concat([effective,ann.shift(lag)],axis=1).max(axis=1)
        r = pd.DataFrame({'profit_mean':g.n_income_attr_p.rolling(5,min_periods=5).mean(),
                          'roa_ttm_5':roa.rolling(5,min_periods=5).mean(),
                          'roe_ttm_5':roe.rolling(5,min_periods=5).mean(),
                          'available':effective})
        r['ts_code'] = code
        r['report_year'] = r.index.year
        events.append(r.reset_index(drop=True))
    return pd.concat(events,ignore_index=True)


def map_events(events, name, dates, codes):
    result = pd.DataFrame(np.nan,index=dates,columns=codes)
    for code,g in events.groupby('ts_code'):
        if code not in result: continue
        g = g.dropna(subset=['available',name]).sort_values(['available','report_year'])
        g = g.drop_duplicates('available',keep='last')
        if g.empty: continue
        union = g.set_index('available')[name]
        union = union.reindex(union.index.union(dates)).sort_index().ffill().reindex(dates)
        result[code] = union
    return result


def build(data, raw, out, source):
    dates, codes = load_grid(source)
    print(f'输出网格：{dates.min().date()}—{dates.max().date()}，'
          f'{len(dates)} 个交易日、{len(codes)} 只股票', flush=True)
    events = annual_events(raw)
    out.mkdir(parents=True,exist_ok=True)
    # 不用流通市值替代总市值；万元转换为元后才与归母净利润相除。
    mv = input_panel(data, 'total_mv', 'total_mv', source, dates, codes)
    avg_profit = map_events(events,'profit_mean',dates,codes)
    factors = {'profittomv_5':avg_profit/(mv.where(mv>0)*10000),
               'roa_ttm_5':map_events(events,'roa_ttm_5',dates,codes),
               'roe_ttm_5':map_events(events,'roe_ttm_5',dates,codes)}
    quoted = input_panel(data, 'price', 'close', source, dates, codes).gt(0)
    factors['pd_ttm'] = input_panel(data, 'pd_ttm', 'dv_ttm', source, dates, codes).where(quoted)
    factors['pd_ttm'] = factors['pd_ttm'].where(factors['pd_ttm'] >= 0)
    factors['ps_ttm'] = input_panel(data, 'ps_ttm', 'ps_ttm', source, dates, codes).where(quoted)
    for name,x in factors.items():
        x = x.replace([np.inf,-np.inf],np.nan)
        x.index.name = 'trade_date'
        x.to_csv(out/f'{name}.csv',encoding='utf-8-sig',float_format='%.10g')
        ok = x.notna().any(axis=1)
        print(name, 'shape=',x.shape,'first_valid=',x.index[ok].min(),'valid=',int(x.notna().sum().sum()),flush=True)
    print('输出目录：',out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=HERE/'factor_data')
    cli.add_argument('--raw',type=Path,default=RAW)
    cli.add_argument('--source',type=Path,default=SOURCE,
                     help='含沪深北三市场完整历史的日频宽表目录')
    cli.add_argument('--out',type=Path,default=HERE/'factor_data'/'five')
    a = cli.parse_args()
    build(a.data,a.raw,a.out,a.source)
