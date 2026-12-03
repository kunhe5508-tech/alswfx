"""仅用本地 CSV 清洗并构造研报表1基础指标，不下载行情、不执行回测。
财务宽表缺少报告期和公告日期时，不伪造 TTM、同比或五年年报指标。
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DIRECT = {
    'capital': ('invest_capital', '全部投入资本，按现有公告日宽表；未验证 MRQ'),
    'fixast': ('fix_assets', '固定资产，按现有公告日宽表；未验证 MRQ'),
    'pd_ttm': ('dv_ttm', '以现有 dv_ttm 股息率（百分数）映射；表中符号疑似笔误'),
    'ps_ttm': ('ps_ttm', '直接读取原始滚动市销率'),
    'pe_ttm': ('pe_ttm', '直接读取原始滚动市盈率，有限负值保留'),
    'pb_lf': ('pb', '市净率；图片含义栏疑似复制了 PE 描述'),
    'price': ('close', '最新收盘价，仅清洗特征副本，不用于计算收益'),
    'mv': ('circ_mv', '按图片使用流通市值，Tushare 原单位万元'),
    'total_mv': ('total_mv', '总市值，Tushare 原单位万元；用于 profittomv_5'),
    'assets': ('total_assets', '总资产 MRQ；用于 roa_ttm_5'),
    'equity': ('total_hldr_eqy_exc_min_int', '归母股东权益 MRQ；用于 roe_ttm_5'),
}
UNAVAILABLE = {
    'operate_rt': '需要营业收入累计值及报告期、公告日期，以 YTD+上年全年-上年同期计算 TTM',
    'profit': '需要归母净利润累计值及报告期、公告日期，不能把 n_income_attr_p 日频值直接当 TTM',
    'cashflow': '需要现金净流量字段及报告期、公告日期；n_cashflow_act 为经营现金流，非现金净增额',
    'roa1_ttm': '需要净利润 TTM 和对应期初期末总资产；不是归母利润/最新资产',
    'roe_ttm': '需要归母净利润 TTM 及对应期初期末归母权益；具体平均权益口径需注明',
    'opgrow': '需要营业利润 TTM 及上一年同报告期营业利润 TTM；图片定义不是营收增长率',
    'profitgrownet': '需要归母净利润 TTM 及上一年同报告期 TTM',
    'profittomv_5': '需要连续五年可得盈利信息和总市值；不能用流通市值代替总市值',
    'roa_ttm_5': '需要五个年报及每年上一年资产，按年报实际公告时间更新',
    'roe_ttm_5': '需要五个年报及每年上一年权益，按年报实际公告时间更新',
}


def mad_clip(frame, threshold=3.0):
    median = frame.median(axis=1)
    band = threshold * 1.4826 * frame.sub(median, axis=0).abs().median(axis=1)
    # 零 MAD 不把整个截面强行压成常数；保留并在统计表标记。
    clipped = frame.clip(lower=(median-band).where(band.gt(0)),
                         upper=(median+band).where(band.gt(0)), axis=0)
    return clipped, ((frame != clipped) & frame.notna()).sum(axis=1), band.eq(0)


def load_field(root, field):
    frames = []
    for exchange in ('sh', 'sz', 'bj'):
        path = root / f'{field}_{exchange}.csv'
        frame = pd.read_csv(path, index_col=0)
        frame.index = pd.to_datetime(frame.index.astype(str), errors='coerce')
        if frame.index.isna().any() or frame.index.duplicated().any():
            raise ValueError(f'{path} 有非法或重复日期，需核实原数据')
        frame = frame.apply(pd.to_numeric, errors='coerce')
        frames.append(frame)
    frame = pd.concat(frames, axis=1, verify_integrity=True).sort_index()
    frame.index.name = 'trade_date'
    return frame.replace([np.inf, -np.inf], np.nan)


def safe_ratio(a, b):
    return (a / b.where(b > 0)).replace([np.inf, -np.inf], np.nan)


def process(root, out, missing):
    out.mkdir(parents=True, exist_ok=True)
    for stage in ('values', 'winsorized', 'zscore'):
        (out/stage).mkdir(exist_ok=True)
    audit, definitions = [], []
    price = load_field(root, 'close')
    universe = price.gt(0)
    dates, codes = price.index, price.columns
    def align(field):
        return load_field(root, field).reindex(index=dates, columns=codes)
    def save(name, frame, note, positive=False, nonnegative=False):
        frame = frame.reindex(index=dates, columns=codes)
        invalid = pd.DataFrame(False, index=dates, columns=codes)
        if positive:
            invalid = frame.le(0)
        if nonnegative:
            invalid = frame.lt(0)
        frame = frame.mask(invalid).where(universe)
        # 原始经济数值保留缺失，MAD 仅作用于构造后的截面特征。
        clipped, changed, zero_mad = mad_clip(frame)
        std = clipped.std(axis=1, ddof=0).replace(0, np.nan)
        z = clipped.sub(clipped.mean(axis=1), axis=0).div(std, axis=0)
        filled = pd.Series(0, index=dates)
        if missing == 'median':
            before = clipped.isna() & universe
            clipped = clipped.T.fillna(clipped.median(axis=1)).T.where(universe)
            filled = (before & clipped.notna()).sum(axis=1)
            std = clipped.std(axis=1, ddof=0).replace(0, np.nan)
            z = clipped.sub(clipped.mean(axis=1), axis=0).div(std, axis=0)
        for stage, panel in [('values', frame), ('winsorized', clipped), ('zscore', z)]:
            panel.to_csv(out/stage/f'{name}.csv', encoding='utf-8-sig', float_format='%.10g')
        audit.append(pd.DataFrame(dict(date=dates, factor=name,
            quoted_n=universe.sum(axis=1).to_numpy(), missing_before=(frame.isna() & universe).sum(axis=1).to_numpy(),
            invalid_n=(invalid & universe).sum(axis=1).to_numpy(), mad_clipped=changed.to_numpy(),
            median_filled=filled.to_numpy(), valid_after=clipped.notna().sum(axis=1).to_numpy(), zero_mad=zero_mad.to_numpy())))
        definitions.append(dict(factor=name,status='已生成',definition=note))
        print(f'{name}: {frame.notna().sum().sum()} 个有效原始观测', flush=True)
    for name, (field, note) in DIRECT.items():
        save(name, price if field=='close' else align(field), note,
             positive=name in ('price','mv'), nonnegative=name in ('fixast','pd_ttm'))
    assets = align('total_assets'); liab = align('total_liab')
    debt = safe_ratio(liab.where(liab >= 0), assets)*100
    save('debttoasset', debt, '总负债/总资产×100，百分数；保留高于100%的资不抵债观测，未验证 MRQ')
    for name, note in UNAVAILABLE.items():
        definitions.append(dict(factor=name,status='待补报告期原始数据，未生成',definition=note))
    pd.concat(audit, ignore_index=True).to_csv(out/'quality_report.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(definitions).to_csv(out/'factor_definitions.csv', index=False, encoding='utf-8-sig')
    print(f'日期：{dates.min().date()}—{dates.max().date()}；清洗输出：{out}', flush=True)
    print('未生成的财务指标及缺失原因见 factor_definitions.csv。原始 CSV 未修改。')


def refresh_market_factors(root, out):
    """仅重建图片中的四项行情/估值指标，保留其他十五个因子。"""
    price = load_field(root, 'close')
    universe = price.gt(0)
    dates, codes = price.index, price.columns
    selected = {'pe_ttm': 'pe_ttm', 'pb_lf': 'pb',
                'price': 'close', 'mv': 'circ_mv'}
    for stage in ('values', 'winsorized', 'zscore', '19个因子'):
        (out / stage).mkdir(parents=True, exist_ok=True)
    audits = []
    for name, field in selected.items():
        frame = (price if field == 'close' else load_field(root, field)
                 .reindex(index=dates, columns=codes))
        invalid = (frame.le(0) if name in ('price', 'mv') else
                   pd.DataFrame(False, index=dates, columns=codes))
        clean = frame.mask(invalid).where(universe)
        clipped, changed, zero_mad = mad_clip(clean)
        std = clipped.std(axis=1, ddof=0).replace(0, np.nan)
        z = clipped.sub(clipped.mean(axis=1), axis=0).div(std, axis=0)
        for stage, values in (('values', clean), ('winsorized', clipped), ('zscore', z)):
            path = out / stage / f'{name}.csv'
            tmp = path.with_suffix('.csv.tmp')
            values.to_csv(tmp, encoding='utf-8-sig', float_format='%.10g')
            tmp.replace(path)
        source = out / 'values' / f'{name}.csv'
        target = out / '19个因子' / f'{name}.csv'
        tmp = target.with_suffix('.csv.tmp')
        shutil.copyfile(source, tmp)
        tmp.replace(target)
        audits.append(pd.DataFrame({
            'date': dates, 'factor': name,
            'quoted_n': universe.sum(axis=1).to_numpy(),
            'missing_before': (clean.isna() & universe).sum(axis=1).to_numpy(),
            'invalid_n': (invalid & universe).sum(axis=1).to_numpy(),
            'mad_clipped': changed.to_numpy(),
            'median_filled': 0,
            'valid_after': clipped.notna().sum(axis=1).to_numpy(),
            'zero_mad': zero_mad.to_numpy(),
        }))
        print(f'{name}: {len(dates)} 个交易日，首日有效股票数 '
              f'{int(clean.iloc[0].count())}', flush=True)
    quality_path = out / 'quality_report.csv'
    updated = pd.concat(audits, ignore_index=True)
    if quality_path.exists():
        old = pd.read_csv(quality_path)
        updated = pd.concat([old.loc[~old.factor.isin(selected)], updated],
                            ignore_index=True)
    tmp = quality_path.with_suffix('.csv.tmp')
    updated.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(quality_path)
    print(f'四张因子表已更新到 {out / "19个因子"}；其余因子未修改。')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=HERE.parent/'shiyanshuju')
    cli.add_argument('--out', type=Path, default=HERE/'factor_data')
    cli.add_argument('--missing', choices=['keep','median'], default='keep',
                     help='keep: 当期缺失样本不参与该指标；median: 对有价格的股票用当日截面中位数填特征')
    cli.add_argument('--only-market', action='store_true',
                     help='只重建 pe_ttm、pb_lf、price、mv 及其三个预处理版本')
    args = cli.parse_args()
    if args.only_market:
        refresh_market_factors(args.data, args.out)
    else:
        process(args.data, args.out, args.missing)
