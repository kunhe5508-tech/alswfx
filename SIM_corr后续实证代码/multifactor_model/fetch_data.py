"""仅补齐多因子回测实际需要的数据；优先复用原项目缓存。

TUSHARE_TOKEN 只从本机环境读取。此文件不重新生成SIM_corr，也不修改其配置。
"""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd


def atomic_csv(frame, path, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=index, encoding='utf-8-sig')
    temp.replace(path)


class Downloader:
    def __init__(self, pause=.5):
        self.pause = pause
        self.pro = None

    def query(self, api, fields, allow_empty=False, **params):
        if self.pro is None:
            token = os.getenv('TUSHARE_TOKEN')
            if not token:
                raise RuntimeError('仍缺行情缓存，未设置TUSHARE_TOKEN。请在本机设置后重试fetch；已有缓存保留。')
            try:
                import tushare as ts
            except ImportError as exc:
                raise RuntimeError('补数据需要安装tushare：python -m pip install tushare') from exc
            self.pro = ts.pro_api(token)
        parts, offset, previous = [], 0, None
        while True:
            for attempt in range(4):
                try:
                    page = self.pro.query(api, fields=fields, limit=1000, offset=offset, **params)
                    break
                except Exception as exc:
                    if attempt == 3:
                        # 不把可能含认证信息的底层URL/异常打印到输出。
                        raise RuntimeError(f'{api}请求失败（{type(exc).__name__}）。检查权限、网络或频率后续传。') from None
                    time.sleep(min(2 ** (attempt + 1), 8))
            time.sleep(self.pause)
            if page is None or page.empty:
                break
            if not set(fields.split(',')).issubset(page.columns):
                raise ValueError(f'{api}返回字段不全，未写缓存')
            if previous is not None and page.equals(previous):
                raise ValueError(f'{api}分页未前进，不能把截断数据当完整数据')
            parts.append(page)
            offset += len(page)
            previous = page
            # 即使不足1000条，也继续请求一次，避免服务端更小的分页上限造成截断。
        if not parts:
            if allow_empty:
                return pd.DataFrame(columns=fields.split(','))
            raise ValueError(f'{api}返回空数据，未写缓存')
        return pd.concat(parts, ignore_index=True).drop_duplicates()

    def cached(self, path, api, fields, **params):
        path = Path(path)
        if path.is_file():
            d = pd.read_csv(path, dtype={'ts_code': str, 'trade_date': str})
            # 原项目缓存有些只以文件名保存日期，不要求补写trade_date。
            required = set(fields.split(',')) - {'trade_date'}
            if d.empty or not required.issubset(d.columns):
                raise ValueError(f'{path}为空或缺字段，请检查该缓存；不静默覆盖')
            if 'trade_date' in d and 'trade_date' in params:
                if not pd.to_datetime(d.trade_date).eq(pd.Timestamp(params['trade_date'])).all():
                    raise ValueError(f'{path}中的日期与文件名不一致')
            return d
        d = self.query(api, fields, **params)
        atomic_csv(d, path)
        return d


def fetch(args):
    from multifactor_backtest import get_paths, calendar_days, make_schedule, read_panel, read_signal_panel
    p = get_paths(args)
    dl = Downloader(args.pause)
    calpath = p['raw'] / 'trade_calendar.csv'
    try:
        days = calendar_days(calpath, args.start, args.end)
    except (FileNotFoundError, ValueError):
        start = pd.Timestamp(args.start)
        end = pd.Timestamp(args.end) + pd.Timedelta(days=10)
        # 若补已有日历，保留已有区间。
        if calpath.is_file():
            old = pd.read_csv(calpath, dtype=str)
            if 'cal_date' in old:
                old_dates = pd.to_datetime(old.cal_date, errors='coerce').dropna()
                if len(old_dates):
                    start = min(start, old_dates.min())
                    end = max(end, old_dates.max())
        chunks = [dl.query('trade_cal', 'cal_date,is_open', exchange='SSE',
                           start_date=max(start, pd.Timestamp(y,1,1)).strftime('%Y%m%d'),
                           end_date=min(end, pd.Timestamp(y,12,31)).strftime('%Y%m%d'))
                  for y in range(start.year, end.year + 1)]
        cal = pd.concat(chunks).drop_duplicates('cal_date').sort_values('cal_date')
        temp = calpath.with_suffix('.validation.csv')
        atomic_csv(cal, temp)
        days = calendar_days(temp, args.start, args.end)
        temp.replace(calpath)
    schedule = make_schedule(days)
    if schedule.empty:
        raise ValueError('没有可回测周区间')
    needed = sorted(set(schedule.signal) | set(schedule.entry) | set(schedule.end))
    codes = read_panel(args.factor).columns
    for name in ('mv','pb'):
        if p[name].is_file():
            try:
                read_signal_panel(p[name],schedule.signal)
            except ValueError as exc:
                raise ValueError(f'{p[name]}的日期覆盖不合格。可用--{name}指定新的输出路径，'
                                 '让fetch生成完整信号日宽表，避免覆盖旧数据。') from exc

    basicpath = p['raw'] / 'stock_basic.csv'
    if not basicpath.is_file():
        parts = [dl.query('stock_basic', 'ts_code,list_date,delist_date,list_status,exchange',
                          allow_empty=True, exchange='', list_status=s) for s in ('L','D','P')]
        stocks = pd.concat(parts, ignore_index=True).drop_duplicates('ts_code')
        stocks = stocks.loc[stocks.ts_code.str.match(r'^(?:[036]\d{5}\.(?:SH|SZ)|[489]\d{5}\.BJ)$')]
        if len(codes.difference(stocks.ts_code)):
            raise ValueError('股票列表未覆盖因子股票。可能涉及代码变更，须先统一历史代码后再回测。')
        atomic_csv(stocks, basicpath)
    else:
        stocks = pd.read_csv(basicpath, dtype=str)
        if not {'ts_code','list_date','delist_date'}.issubset(stocks):
            raise ValueError(f'{basicpath}缺上市/退市日期字段')
        if len(codes.difference(stocks.ts_code)):
            raise ValueError(f'{basicpath}遗漏因子股票，需含历史退市股，不能仅用今天在市股票')

    namepath = p['cache'] / 'namechange/history.csv'
    dl.cached(namepath, 'namechange', 'ts_code,name,start_date,end_date')

    if not p['mv'].is_file() or not p['pb'].is_file():
        panels = {'mv': [], 'pb': []}
        for i,s in enumerate(schedule.signal, 1):
            key = s.strftime('%Y%m%d')
            old = p['raw'] / 'daily_basic' / f'{key}.csv'
            file = old if old.is_file() else p['cache'] / 'daily_basic' / f'{key}.csv'
            d = dl.cached(file, 'daily_basic', 'ts_code,trade_date,circ_mv,pb', trade_date=key)
            if d.ts_code.duplicated().any(): raise ValueError(f'{file}股票代码重复')
            d = d.set_index('ts_code')
            for name,col in [('mv','circ_mv'),('pb','pb')]:
                v = pd.to_numeric(d[col], errors='raise').reindex(codes)
                v.name = s
                panels[name].append(v)
            if i == 1 or i % 50 == 0: print(f'市值/PB截面 {i}/{len(schedule)}',flush=True)
        for name in ('mv','pb'):
            if not p[name].is_file():
                panel = pd.DataFrame(panels[name])
                panel.index.name = 'trade_date'
                atomic_csv(panel, p[name], index=True)

    fields = {'daily': 'ts_code,trade_date,close,vol,amount',
              'adj_factor': 'ts_code,trade_date,adj_factor',
              'stk_limit': 'ts_code,trade_date,up_limit,down_limit'}
    for i,date in enumerate(needed,1):
        key = date.strftime('%Y%m%d')
        for api,cols in fields.items():
            path = p['cache'] / api / f'{key}.csv'
            dl.cached(path, api, cols, trade_date=key)
        if i == 1 or i % 25 == 0 or i == len(needed):
            print(f'行情日期 {i}/{len(needed)}：{date.date()}，已有缓存自动复用',flush=True)

    if not p['index'].is_file():
        frames = [dl.query('index_daily','ts_code,trade_date,close',ts_code='000300.SH',
                           start_date=max(pd.Timestamp(args.start),pd.Timestamp(y,1,1)).strftime('%Y%m%d'),
                           end_date=min(pd.Timestamp(args.end),pd.Timestamp(y,12,31)).strftime('%Y%m%d'))
                  for y in range(pd.Timestamp(args.start).year,pd.Timestamp(args.end).year+1)]
        atomic_csv(pd.concat(frames).drop_duplicates(['ts_code','trade_date']),p['index'])
    print('补齐完成；接下来执行 check 和 run。已有SIM_corr保持不变。')
