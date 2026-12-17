"""SIM_corr课程实验后续：真实数据审计、周度单因子及多因子回测。

不重新构建SIM_corr。默认周末信号、下一交易日均价成交、周末收盘估值。
所有收益结果必须有真实行情；缺文件会停止，绝不用模拟数据补充实证结果。
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm

HERE = Path(__file__).resolve().parent


def save_csv(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding='utf-8-sig')


def read_panel(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f))
    if len(set(header[1:])) != len(header[1:]):
        raise ValueError(f'{path}: 重复股票列')
    d = pd.read_csv(path, index_col=0)
    d.index = pd.to_datetime(d.index.astype(str), errors='raise')
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        raise ValueError(f'{path}: 日期重复或未升序')
    d = d.apply(pd.to_numeric, errors='raise')
    if np.isinf(d.to_numpy()).any():
        raise ValueError(f'{path}: 存在无穷值')
    return d


def read_signal_panel(path, dates, allow_missing_dates=False):
    """按块只读信号日，避免同时载入全A股十年日频宽表。"""
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f))
    if len(set(header[1:])) != len(header[1:]):
        raise ValueError(f'{path}: 重复股票列')
    rows = []
    for chunk in pd.read_csv(path, index_col=0, chunksize=64):
        chunk.index = pd.to_datetime(chunk.index.astype(str), errors='raise')
        selected = chunk.loc[chunk.index.isin(dates)]
        if not selected.empty:
            rows.append(selected)
    if not rows:
        if allow_missing_dates:
            return pd.DataFrame(np.nan,index=pd.DatetimeIndex(dates),columns=header[1:])
        raise ValueError(f'{path}: 没有所需信号日')
    result = pd.concat(rows).sort_index().apply(pd.to_numeric, errors='raise')
    if result.index.has_duplicates:
        raise ValueError(f'{path}: 重复日期')
    missing = pd.DatetimeIndex(dates).difference(result.index)
    if len(missing) and not allow_missing_dates:
        raise ValueError(f'{path}: 缺信号日 {missing[0].date()}，不自动前填')
    return result.reindex(dates).replace([np.inf, -np.inf], np.nan)


def standardize(x):
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty:
        return x
    m = x.median()
    band = 3 * 1.4826 * (x-m).abs().median()
    y = x.clip(m-band, m+band) if band > 0 else x
    sd = y.std(ddof=0)
    return (y-y.mean())/sd if np.isfinite(sd) and sd > 1e-12 else y*0


def audit(factor, settings, out):
    x = read_panel(factor)
    metadata = json.loads(Path(settings).read_text(encoding='utf-8-sig'))
    v = x.to_numpy()
    z = v[np.isfinite(v)]
    if len(z) == 0 or (np.abs(z)>1+1e-8).any():
        raise ValueError('SIM_corr为空或超出[-1,1]')
    n = x.count(axis=1)
    rank = x.rank(axis=1)
    lag = rank.corrwith(rank.shift(), axis=1)
    coverage = pd.DataFrame({'date':x.index,'n_valid':n.to_numpy(),
                            'mean':x.mean(axis=1).to_numpy(),
                            'median':x.median(axis=1).to_numpy(),
                            'q10':x.quantile(.1,axis=1).to_numpy(),
                            'q90':x.quantile(.9,axis=1).to_numpy(),
                            'lag1_rank_autocorr':lag.to_numpy()})
    byyear = coverage.assign(year=coverage.date.dt.year).groupby('year').agg(
        dates=('n_valid','size'), valid_dates=('n_valid',lambda s:int((s>0).sum())),
        min_coverage=('n_valid','min'), mean_coverage=('n_valid','mean'),
        max_coverage=('n_valid','max'),mean_factor=('mean','mean'),
        mean_lag1_rank_autocorr=('lag1_rank_autocorr','mean')).reset_index()
    a = {'file_sha256': hashlib.sha256(Path(factor).read_bytes()).hexdigest(),
         'n_dates':len(x),'n_stocks':x.shape[1],'start':str(x.index.min().date()),
         'end':str(x.index.max().date()),'valid_dates':int((n>0).sum()),
         'empty_dates':int((n==0).sum()),'first_valid':str(n[n>0].index.min().date()),
         'first_at_least_500':str(n[n>=500].index.min().date()) if (n>=500).any() else None,
         'valid_values':len(z),'missing_fraction':float(x.isna().mean().mean()),
         'all_missing_stocks':int(x.isna().all().sum()),'stocks_ever_valid':int(x.notna().any().sum()),
         'mean':float(z.mean()),'std_population':float(z.std()),'min':float(z.min()),
         'max':float(z.max()),'median':float(np.median(z)),
         'positive_fraction':float((z>0).mean()),'mean_lag1_rank_autocorr':float(lag.mean()),
         'mean_valid_coverage':float(n[n>0].mean()),'min_valid_coverage':int(n[n>0].min()),
         'max_coverage':int(n.max()),'settings_claims':metadata,
         'return_results_status':'NOT_COMPUTED_REQUIRES_MARKET_AND_SIZE_BP'}
    out.mkdir(parents=True,exist_ok=True)
    (out/'tables').mkdir(exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    (out/'tables/audit_summary.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(coverage,out/'tables/factor_coverage.csv')
    save_csv(byyear,out/'tables/factor_yearly.csv')
    save_csv(pd.DataFrame({'ts_code':x.columns,'n_valid':x.count().values}),out/'tables/stock_coverage.csv')
    fig,ax=plt.subplots(2,1,figsize=(10,6.6),sharex=True)
    ax[0].plot(x.index,n,color='#245f87',lw=1.4)
    ax[0].axhline(500,color='#d17631',ls='--',lw=1,label='500-stock threshold')
    ax[0].set(ylabel='Valid stocks',title='SIM_corr: observed coverage and cross-sectional distribution')
    ax[0].legend()
    ax[1].fill_between(x.index,coverage.q10,coverage.q90,color='#adcbdc',alpha=.7,label='10%-90%')
    ax[1].plot(x.index,coverage['median'],color='#245f87',lw=1,label='Median')
    ax[1].set(ylabel='Factor value',ylim=(-1,1));ax[1].legend()
    for axis in ax: axis.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/factor_audit.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.8))
    ax.hist(z,bins=70,color='#245f87',edgecolor='white',linewidth=.3)
    ax.set(xlabel='SIM_corr',ylabel='Stock-date observations',title='Factor distribution (not predictive IC)')
    fig.tight_layout();fig.savefig(out/'figures/factor_distribution.png',dpi=180);plt.close(fig)
    print(json.dumps(a,ensure_ascii=False,indent=2))
    return a


def get_paths(args):
    project = Path(args.project)
    return {'raw':Path(args.raw) if args.raw else project/'tushare_Ashare_data/raw_data',
            'cache':Path(args.cache) if args.cache else project/'backtest_cache',
            'mv':Path(args.mv) if args.mv else project/'factor_data/19个因子/mv.csv',
            'pb':Path(args.pb) if args.pb else project/'factor_data/19个因子/pb_lf.csv',
            'index':Path(args.index) if args.index else HERE/'data/index_000300_daily.csv'}


def calendar_days(path,start,end):
    c=pd.read_csv(path,dtype=str)
    for col in ('cal_date','is_open'):
        if col not in c: raise ValueError(f'日历缺少{col}')
    c['cal_date'] = pd.to_datetime(c.cal_date, errors='raise')
    if c.cal_date.duplicated().any(): raise ValueError('交易日历日期重复')
    required = pd.date_range(start, end, freq='D')
    if len(required.difference(c.cal_date)):
        raise ValueError('交易日历必须含区间内每个自然日及is_open，不能截短或缺行')
    days=pd.DatetimeIndex(c.loc[pd.to_numeric(c.is_open).eq(1),'cal_date']).sort_values().unique()
    days=days[(days>=pd.Timestamp(start)) & (days<=pd.Timestamp(end))]
    if len(days)<2 or days[0] != pd.Timestamp(start) or days[-1] != pd.Timestamp(end):
        raise ValueError('start/end须为有记录的交易日，且至少包含两个交易日')
    return days


def make_schedule(days):
    ends=days[~days.to_period('W-FRI').duplicated(keep='last')]
    rows=[]
    for s,e in zip(ends[:-1],ends[1:]):
        t=days[days.searchsorted(s,side='right')]
        if not s<t<=e: raise ValueError('时间对齐不合法')
        rows.append((s,t,e))
    return pd.DataFrame(rows,columns=['signal','entry','end'])


def check_inputs(args):
    p=get_paths(args)
    rows=[]
    for label,path in [('SIM_corr',Path(args.factor)),('settings',Path(args.settings)),
                       ('mv',p['mv']),('pb_lf',p['pb']),
                       ('stock_basic',p['raw']/'stock_basic.csv'),
                       ('trade_calendar',p['raw']/'trade_calendar.csv'),
                       ('namechange',p['cache']/'namechange/history.csv'),('CSI300',p['index'])]:
        rows.append({'item':label,'path':str(path.resolve()),'exists':path.is_file()})
    if (p['raw']/'trade_calendar.csv').is_file():
        days=calendar_days(p['raw']/'trade_calendar.csv',args.start,args.end)
        schedule=make_schedule(days)
        save_csv(schedule,Path(args.out)/'tables/planned_schedule.csv')
        required=sorted(set(schedule.signal)|set(schedule.entry)|set(schedule.end))
        for d in required:
            for api in ('daily','adj_factor','stk_limit'):
                path=p['cache']/api/f'{d:%Y%m%d}.csv'
                rows.append({'item':api,'path':str(path.resolve()),'exists':path.is_file()})
    frame=pd.DataFrame(rows)
    save_csv(frame,Path(args.out)/'tables/input_inventory.csv')
    missing=frame.loc[~frame.exists]
    print(f'输入文件检查：已有{len(frame)-len(missing)}，缺少{len(missing)}。')
    if len(missing): print(missing[['item','path']].head(12).to_string(index=False))
    return missing.empty



def read_snapshot(cache, date, codes, active_mask):
    """
    读取指定日期的行情。
    active_mask表示该日期已经上市且尚未退市的股票。
    对于非有效上市期间的历史行情，直接屏蔽。
    """

    active_mask = np.asarray(active_mask, dtype=bool)

    if len(active_mask) != len(codes):
        raise ValueError("active_mask与股票代码数量不一致")

    def read(api, cols):
        f = cache / api / f'{date:%Y%m%d}.csv'

        d = pd.read_csv(f, dtype={'ts_code': str})

        if not {'ts_code', *cols}.issubset(d):
            raise ValueError(f'{f}:缺少必要字段')

        if d.ts_code.duplicated().any():
            raise ValueError(f'{f}:重复ts_code')

        if 'trade_date' in d:
            got = pd.to_datetime(
                d.trade_date.astype(str),
                errors='raise'
            )

            if not got.eq(date).all():
                raise ValueError(f'{f}:文件名与trade_date不一致')

        return (
            d.set_index('ts_code')
            .reindex(codes)[cols]
            .apply(pd.to_numeric, errors='raise')
        )

    q = read('daily', ['close', 'amount', 'vol'])

    a = read('adj_factor', ['adj_factor']).adj_factor

    lim = read('stk_limit', ['up_limit', 'down_limit'])

    # 屏蔽尚未上市或已经退市期间的历史行情
    inactive = ~active_mask

    inactive_quote_count = (
        inactive & q.close.notna().to_numpy()
    ).sum()

    if inactive_quote_count:
        print(
            f'{date.date()}:忽略{inactive_quote_count}条'
            '非有效上市期间的行情记录',
            flush=True
        )

    q.loc[inactive, :] = np.nan
    a.loc[inactive] = np.nan
    lim.loc[inactive, :] = np.nan

    quoted = q.close.notna()

    # 只对有效上市期间的股票检查复权因子
    if (
        quoted
        & (~np.isfinite(a) | a.le(0))
    ).any():
        raise ValueError(
            f'{date.date()}:有有效行情却无有效复权因子'
        )

    if (
        quoted
        & (q.close.le(0) | ~np.isfinite(q.close))
    ).any():
        raise ValueError(
            f'{date.date()}:有行情却有非法收盘价'
        )

    close = q.close * a

    vwap = (
        10 * q.amount /
        q.vol.where(q.vol > 0)
    ) * a

    vwap = vwap.where(
        np.isfinite(vwap) & vwap.gt(0)
    )

    ok = (
        (q.close < lim.up_limit)
        & (q.close > lim.down_limit)
        & q.vol.gt(0)
        & vwap.gt(0)
        & np.isfinite(vwap)
    )

    return {
        'close': close.to_numpy(),
        'vwap': vwap.to_numpy(),
        'ok': ok.to_numpy(),
        'quote': quoted.to_numpy()
    }


def marked_prices(raw,last,dead):
    valid=np.isfinite(raw)&(raw>0)
    mark=np.where(valid,raw,last)
    return np.where(dead,0.,mark)


def rebalance(values,cash,allowed,members,fee_rate):
    """冻结不可交易老仓。未成交目标的预算留现金。费用仅扣实际卖出额。"""
    total=values.sum()+cash
    locked=~allowed
    budget=total-values[locked].sum()
    if budget < -1e-10: raise ValueError('冻结仓位超过资产')
    budget=max(budget,0.)
    ideal=np.zeros_like(values)
    if members.any(): ideal[members&allowed]=budget/members.sum()
    # 解：可用预算B=budget-fee*sum(max(old-target(B),0))。
    lo,hi=0.,budget
    for _ in range(70):
        b=(lo+hi)/2
        target=ideal*(b/budget) if budget else ideal.copy()
        target[locked]=values[locked]
        sold=np.maximum(values-target,0.).sum()
        if b+fee_rate*sold>budget: hi=b
        else: lo=b
    target=ideal*(lo/budget) if budget else ideal.copy()
    target[locked]=values[locked]
    sold=np.maximum(values-target,0.).sum();fee=fee_rate*sold
    new_cash=total-target.sum()-fee
    if new_cash < -1e-9: raise ValueError('调仓后现金为负')
    return target,max(0.,new_cash),sold,fee


def ordered_members(score,codes,k):
    # 仅当期值与固定代码排序；不按未来收益打破并列。
    order=pd.DataFrame({'score':score,'code':score.index}).sort_values(['score','code'],ascending=[False,True])
    return codes.isin(order.index[:k])


def nw_mean(values,lags=4):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)];n=len(a)
    if n<3: return {'mean':float(np.mean(a)) if n else np.nan,'nw_t':np.nan,'nw_p':np.nan,'n':n}
    lags=min(lags,n-1)
    e=a-a.mean();longvar=np.dot(e,e)/n
    for j in range(1,lags+1):
        longvar+=2*(1-j/(lags+1))*np.dot(e[j:],e[:-j])/n
    se=np.sqrt(max(longvar,0)/n)
    t=a.mean()/se if se>0 else np.nan
    return {'mean':float(a.mean()),'nw_t':float(t),'nw_p':float(2*norm.sf(abs(t))),'n':n}


def performance(r,rf=0.):
    r=np.asarray(r,dtype=float)
    if not np.isfinite(r).all() or np.any(r<=-1): raise ValueError('收益缺失或净值归零，不能计算通常绩效指标')
    nav=np.r_[1.,np.cumprod(1+r)]
    sd=np.std(r,ddof=1) if len(r)>1 else np.nan
    return {'weeks':len(r),'total_return':nav[-1]-1,
            'annual_return_52':nav[-1]**(52/len(r))-1,
            'annual_vol_52':sd*np.sqrt(52),
            'sharpe_rf0':(r.mean()-rf)/sd*np.sqrt(52) if sd>0 else np.nan,
            'max_drawdown':(nav/np.maximum.accumulate(nav)-1).min(),
            'weekly_win_rate':float((r>0).mean())}


def build_scores(mv, pb, sim, eligible):
    """共同样本内做3*MAD截尾和Z-score；方向/权重事前固定。"""
    raw = pd.DataFrame({'log_mv': np.log(mv.where(mv > 0)),
                        'bp': 1 / pb.where(pb > 0), 'sim': sim})
    raw = raw.loc[eligible].replace([np.inf, -np.inf], np.nan).dropna()
    z = raw.apply(standardize)
    scores = pd.DataFrame({'Size_BP': (-z.log_mv + z.bp) / 2,
                           'Size_BP_SIM_corr': (-z.log_mv + z.bp + z.sim) / 3})
    return raw, z, scores


def run(args):
    out=Path(args.out)
    if not check_inputs(args): raise FileNotFoundError('缺少真实数据。详见tables/input_inventory.csv；未生成回测收益。')
    p=get_paths(args)
    meta=json.loads(Path(args.settings).read_text(encoding='utf-8-sig'))
    if meta.get('return_prices')!='adjusted' or meta.get('limits_screened') is not True:
        raise ValueError('输入因子的配置必须声明复权及涨跌停筛选')
    days=calendar_days(p['raw']/'trade_calendar.csv',args.start,args.end)
    schedule=make_schedule(days)
    if schedule.empty or schedule.signal.iloc[0] != pd.Timestamp(args.start):
        raise ValueError('start必须为周末信号交易日；默认2015-07-31')
    sim=read_signal_panel(args.factor,schedule.signal)
    mv=read_signal_panel(p['mv'],schedule.signal);pb=read_signal_panel(p['pb'],schedule.signal)
    if (np.abs(sim.to_numpy()[np.isfinite(sim.to_numpy())])>1+1e-8).any(): raise ValueError('非法SIM_corr')
    for name,panel in [('SIM_corr',sim),('mv',mv),('pb',pb)]:
        absent=schedule.signal[~schedule.signal.isin(panel.index)]
        if len(absent): raise ValueError(f'{name}缺少信号日：{absent.iloc[0]}；不自动前填')
    stocks=pd.read_csv(p['raw']/'stock_basic.csv',dtype=str)
    if stocks.ts_code.duplicated().any(): raise ValueError('stock_basic股票重复')
    # 排除已确认的非A股历史证券
    # T600018.SH：上港集箱(退)，2006年已退市，
    # 且不在本次三个因子数据面板中。
    exclude_codes = ['T600018.SH']
    
    stocks = stocks.loc[
        ~stocks['ts_code'].isin(exclude_codes)
    ].copy()
    
    print(
        f"排除非A股历史证券：{exclude_codes}"
    )
    stocks=stocks.set_index('ts_code').sort_index()
    for c in ['list_date','delist_date']: stocks[c]=pd.to_datetime(stocks[c],errors='coerce')
    codes=stocks.index
    if not codes.str.match(r'^(?:[036]\d{5}\.(?:SH|SZ)|[489]\d{5}\.BJ)$').all():
        raise ValueError('stock_basic含非A股代码，请按沪/深/北A股筛选')
    absent=sim.columns.difference(codes)
    if len(absent): raise ValueError(f'股票基础表遗漏{len(absent)}只因子股票，需含退市股')
    names=pd.read_csv(p['cache']/'namechange/history.csv',dtype=str)
    for c in ['start_date','end_date']: names[c]=pd.to_datetime(names[c],errors='coerce')
    names=names[names.name.str.contains('ST',case=False,na=False)]
    if names.start_date.isna().any(): raise ValueError('ST历史缺少开始日期')
    idx=pd.read_csv(p['index'],dtype={'trade_date':str})
    if 'ts_code' in idx and set(idx.ts_code.dropna())!={'000300.SH'}: raise ValueError('基准文件必须是000300.SH')
    idx.index=pd.to_datetime(idx.trade_date);idx=idx.sort_index()
    if idx.index.has_duplicates: raise ValueError('沪深300日期重复')
    idx=pd.to_numeric(idx['close'],errors='raise')
    required_index=pd.DatetimeIndex(sorted(set(schedule.signal)|set(schedule.end)))
    checked_index=idx.reindex(required_index)
    if (checked_index.isna()|~np.isfinite(checked_index)|checked_index.le(0)).any():
        raise ValueError('沪深300在所需周末缺少有效收盘价')
    # 每一策略均独立维护仓位和现金；索引顺序从此固定。
    models=['Size_BP','Size_BP_SIM_corr']+[f'G{i:02d}' for i in range(1,11)]
    state={m:{'value':np.zeros(len(codes)),'cash':1.} for m in models}
    last=np.full(len(codes),np.nan)
    returns=[];diagnostics=[];ics=[];holdings=[];align=[]
    started=False
    for row in schedule.itertuples(index=False):
        s,t,e=row.signal,row.entry,row.end
      # 判断股票在三个日期是否处于有效上市期间
        def active_on(date):
            return (
                stocks.list_date.notna()
                & stocks.list_date.le(date)
                & (
                    stocks.delist_date.isna()
                    | stocks.delist_date.ge(date)
                )
            ).to_numpy()
        
        active_s = active_on(s)
        active_t = active_on(t)
        active_e = active_on(e)
        
        # 只检查有效上市期间的行情及复权因子
        ss = read_snapshot(
            p['cache'], s, codes, active_s
        )
        
        se = read_snapshot(
            p['cache'], t, codes, active_t
        )
        
        ee = read_snapshot(
            p['cache'], e, codes, active_e
        )
        is_st=codes.isin(names.loc[names.start_date.le(s)&(names.end_date.isna()|names.end_date.ge(s)),'ts_code'])
        eligible=(stocks.list_date.le(s-pd.DateOffset(years=1)) &
                 (stocks.delist_date.isna()|stocks.delist_date.gt(s))).to_numpy() & ~is_st & ss['ok']
        raw,z,scores=build_scores(mv.loc[s].reindex(codes),pb.loc[s].reindex(codes),
                                 sim.loc[s].reindex(codes),eligible)
        n=len(raw);valid=n>=args.min_stocks
        diagnostics.append({'signal':s,'eligible':int(eligible.sum()),'common_n':n,'rebalance':valid})
        if not started and not valid:
            raise ValueError(f'首日共同样本只有{n}只，不能在不告知的情况下改变起始日')
        if s not in idx.index or e not in idx.index or idx.loc[s]<=0 or idx.loc[e]<=0:
            raise ValueError(f'沪深300缺少有效周收盘：{s}/{e}')
        if not started:
            last=ss['close'].copy();started=True
        # 在交易时点估值，捕捉周末至次交易日的隔夜变动。
        entry_price=marked_prices(se['vwap'],last,stocks.delist_date.le(t).to_numpy())
        end_price=marked_prices(ee['close'],entry_price,stocks.delist_date.le(e).to_numpy())
        entry_growth=np.divide(entry_price,last,out=np.ones(len(codes)),where=np.isfinite(last)&(last>0))
        end_growth=np.divide(end_price,entry_price,out=np.ones(len(codes)),where=np.isfinite(entry_price)&(entry_price>0))
        groups={}
        if valid:
            top_n=max(1,math.ceil(n*args.top_fraction))
            for m,score in scores.items():groups[m]=ordered_members(score,codes,top_n)
            order=z.sim.sort_index().sort_values(kind='stable').index
            bucket=pd.Series(np.arange(n)*10//n+1,index=order)
            for g in range(1,11):groups[f'G{g:02d}']=codes.isin(bucket[bucket==g].index)
            forward=np.divide(end_price,se['vwap'],out=np.full(len(codes),np.nan),
                              where=np.isfinite(se['vwap'])&(se['vwap']>0))-1
            # 只在实际可成交股票上测IC；未来停牌延用估值，退市-100%。
            forward = pd.Series(forward,index=codes).where(se['ok'])
            for model,score in [('SIM_corr',z.sim),*list(scores.items())]:
                pair=pd.DataFrame({'factor':score,'forward':forward}).dropna()
                if len(pair)>=3 and min(pair.nunique())>1:
                    ic=pair.factor.corr(pair.forward);ric=pair.factor.rank().corr(pair.forward.rank())
                else: ic=ric=np.nan
                ics.append({'signal':s,'entry':t,'end':e,'model':model,'n':len(pair),'IC':ic,'RankIC':ric})
        for m in models:
            st=state[m];old=st['value'].sum()+st['cash']
            if old<=0: raise ValueError(f'{m}已破产，停止计算常规净值指标')
            val=st['value']*entry_growth
            # 退市零回收、不再交易；无报价股票冻结持仓。
            allowed=se['ok'] & ~(stocks.delist_date.le(t).to_numpy())
            if valid:
                val,st['cash'],sold,fee=rebalance(val,st['cash'],allowed,groups[m],args.fee)
            else:sold=fee=0.
            if m in models[:2] and valid:
                target_n=int(groups[m].sum())
                for j in np.flatnonzero((val>0)|groups[m]):
                    holdings.append({'signal':s,'entry':t,'model':m,'ts_code':codes[j],
                                     'target':bool(groups[m][j]),'entry_weight':val[j]/(val.sum()+st['cash']),
                                     'score':scores[m].get(codes[j],np.nan),
                                     'trade_allowed':bool(allowed[j])})
            else:target_n=int(groups[m].sum()) if valid else 0
            st['value']=val*end_growth
            nav=st['value'].sum()+st['cash']
            returns.append({'signal':s,'entry':t,'end':e,'model':m,'net_return':nav/old-1,'nav':nav,
                            'sell_turnover':sold/old,'fee_fraction':fee/old,'cash_weight':st['cash']/nav,
                            'target_n':target_n,'held_n':int((st['value']>0).sum()),
                            'unquoted_held_n':int(((st['value']>0)&~ee['quote']).sum()),'rebalance':valid})
        align.append({'signal':s,'entry':t,'end':e,'CSI300_return':idx.loc[e]/idx.loc[s]-1})
        last=end_price
        if len(align)==1 or len(align)%50==0:
            print(f'已回测{len(align)}/{len(schedule)}期，{s.date()}共同样本{n}只',flush=True)
    if not returns:raise ValueError('没有共同有效回测期')
    detail=pd.DataFrame(returns);alignment=pd.DataFrame(align);icdf=pd.DataFrame(ics)
    ret=detail.pivot(index='end',columns='model',values='net_return').sort_index()
    ret['CSI300']=alignment.set_index('end').CSI300_return
    nav=(1+ret).cumprod()
    # 起始1必须进入曲线和最大回撤计算。
    nav=pd.concat([pd.DataFrame(1.,index=[alignment.signal.iloc[0]],columns=nav.columns),nav])
    summary=[]
    for m in ['CSI300','Size_BP','Size_BP_SIM_corr']:
        stats=performance(ret[m]);stats['model']=m;summary.append(stats)
    excess=[]; weekly_excess=pd.DataFrame(index=ret.index)
    for model,bench in [('Size_BP','CSI300'),('Size_BP_SIM_corr','CSI300'),('Size_BP_SIM_corr','Size_BP')]:
        spread=ret[model]-ret[bench]
        weekly_excess[f'{model}_minus_{bench}']=spread
        stats=nw_mean(spread);stats.update(model=model,benchmark=bench,annual_arithmetic_excess=52*spread.mean(),
            annual_return_difference=performance(ret[model])['annual_return_52']-performance(ret[bench])['annual_return_52'],
            tracking_error=spread.std(ddof=1)*np.sqrt(52),
            information_ratio=spread.mean()/spread.std(ddof=1)*np.sqrt(52) if spread.std(ddof=1)>0 else np.nan,
            positive_excess_ratio=(spread>0).mean(),
            relative_nav_annual=(np.prod(1+ret[model])/np.prod(1+ret[bench]))**(52/len(ret))-1)
        excess.append(stats)
    ic_summary=[]
    for model,frame in icdf.groupby('model'):
        for col in ['IC','RankIC']:
            a=frame[col].dropna();stats=nw_mean(a)
            ir=a.mean()/a.std(ddof=1) if a.std(ddof=1)>0 else np.nan
            stats.update(model=model,metric=col,std=a.std(ddof=1),positive_ratio=(a>0).mean(),
                         ICIR=ir,annual_ICIR=ir*np.sqrt(52))
            ic_summary.append(stats)
    # 多空只报告高减低的收益差，不假装可融券交易的可投资净值。
    ls=ret['G10']-ret['G01'];ls_summary=nw_mean(ls)
    ls_summary.update(annual_arithmetic_spread=52*ls.mean(),annual_vol=ls.std(ddof=1)*np.sqrt(52),
                      sharpe_rf0=ls.mean()/ls.std(ddof=1)*np.sqrt(52) if ls.std(ddof=1)>0 else np.nan)
    yearly=[]
    for year,frame in ret.groupby(ret.index.year):
        for m in ['CSI300','Size_BP','Size_BP_SIM_corr']:
            yearly.append({'year':year,'model':m,'weeks':len(frame),'return':(1+frame[m]).prod()-1})
    out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    for name,frame,index_flag in [
        ('weekly_returns',ret,True),('weekly_nav',nav,True),('weekly_excess',weekly_excess,True),('metrics',pd.DataFrame(summary),False),
        ('excess_metrics',pd.DataFrame(excess),False),('ic_summary',pd.DataFrame(ic_summary),False),
        ('ic_series',icdf,False),('groups_and_portfolios',detail,False),
        ('signal_alignment',alignment,False),('sample_selection',pd.DataFrame(diagnostics),False),
        ('holdings',pd.DataFrame(holdings),False),('yearly_returns',pd.DataFrame(yearly),False),
        ('long_short_reference',pd.DataFrame([ls_summary]),False)]:save_csv(frame,out/'tables'/f'{name}.csv',index_flag)
    for cols,filename,title in [(['CSI300','Size_BP','Size_BP_SIM_corr'],'three_nav','Weekly NAV after sell fees'),
                               ([f'G{i:02d}' for i in range(1,11)],'group_nav','SIM_corr decile NAV')]:
        ax=nav[cols].plot(figsize=(10,5),title=title,grid=True)
        ax.set_ylabel('NAV');ax.figure.tight_layout();ax.figure.savefig(out/'figures'/f'{filename}.png',dpi=180);plt.close(ax.figure)
    fig,ax=plt.subplots(figsize=(10,4.5))
    icdf.pivot(index='signal',columns='model',values='RankIC').cumsum().plot(ax=ax)
    ax.set(title='Cumulative IC (not portfolio return)',ylabel='Cumulative sum');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/cumulative_ic.png',dpi=180);plt.close(fig)
    main_nav=nav[['CSI300','Size_BP','Size_BP_SIM_corr']]
    ax=(main_nav/main_nav.cummax()-1).plot(figsize=(10,4.5),title='Weekly drawdowns',grid=True)
    ax.figure.tight_layout();ax.figure.savefig(out/'figures/drawdown.png',dpi=180);plt.close(ax.figure)
    relative=pd.DataFrame({'Research / CSI300':main_nav.Size_BP_SIM_corr/main_nav.CSI300,
                           'Research / Size_BP':main_nav.Size_BP_SIM_corr/main_nav.Size_BP})
    ax=relative.plot(figsize=(10,4.5),title='Relative NAV (ratio, not compounded return differences)',grid=True)
    ax.figure.tight_layout();ax.figure.savefig(out/'figures/relative_nav.png',dpi=180);plt.close(ax.figure)
    config={'args':vars(args),'factor_settings':meta,'first_signal':str(alignment.signal.iloc[0].date()),
            'last_end':str(alignment.end.iloc[-1].date()),'observations':len(ret),
            'execution':'next trading day amount/volume average, conservative close-limit proxy',
            'valuation':'week-end adjusted close; missing individual quotes carry last observed valuation',
            'index':'CSI300 price index close; no dividends',
            'factor_sha256':hashlib.sha256(Path(args.factor).read_bytes()).hexdigest(),
            'input_paths':{k:str(v.resolve()) for k,v in p.items()},
            'annualization':'52 observations per year; final endpoint may be a shortened week',
            'liquidation':'No forced liquidation at final close; final portfolio is marked to market',
            'fixed_model':'Size=-Z(log(circ_mv)); BP=Z(1/pb) with pb>0; Alpha=Z(SIM_corr); equal factor weights',
            'note':'Research approximation; index price return and adjusted stock returns differ in dividend treatment.'}
    (out/'tables/run_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print('真实数据回测输出完成。')


def main():
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('stage',choices=['audit','check','fetch','run'])
    c.add_argument('--project',default='.',help='原项目根目录，含factor_data、backtest_cache、tushare_Ashare_data')
    c.add_argument('--factor',default=str(HERE/'data/factors/SIM_corr_K_20.csv'))
    c.add_argument('--settings',default=str(HERE/'data/factors/settings.json'))
    c.add_argument('--mv');c.add_argument('--pb');c.add_argument('--index')
    c.add_argument('--raw',help='可覆盖原始数据目录');c.add_argument('--cache',help='可覆盖行情缓存目录')
    c.add_argument('--out',default=str(HERE/'results'))
    c.add_argument('--start',default='2015-07-31');c.add_argument('--end',default='2024-09-30')
    c.add_argument('--min-stocks',type=int,default=10)
    c.add_argument('--top-fraction',type=float,default=.10);c.add_argument('--fee',type=float,default=.003)
    c.add_argument('--pause',type=float,default=.5,help='补数据请求间隔秒数')
    a=c.parse_args()
    if a.min_stocks<10 or not 0<a.top_fraction<=1 or not 0<=a.fee<.1 or a.pause<0:
        c.error('样本数/分位数/费率/请求间隔不合法')
    if a.stage=='audit': audit(a.factor,a.settings,Path(a.out))
    elif a.stage=='check':
        if not check_inputs(a): raise SystemExit(2)
    elif a.stage=='fetch':
        from fetch_data import fetch
        fetch(a)
    else:run(a)

if __name__=='__main__':main()
