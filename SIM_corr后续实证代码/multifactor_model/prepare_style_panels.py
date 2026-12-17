"""把datadownload.py按交易所输出的原始市值/PB宽表整理为信号日宽表。

python prepare_style_panels.py --source "D:\原始宽表目录"
不做插值，不做前填，不覆盖SIM_corr。
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from multifactor_backtest import HERE, read_signal_panel, save_csv


def prepare(source, factor, out):
    dates=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(factor,usecols=[0]).iloc[:,0].astype(str)))
    if dates.has_duplicates: raise ValueError('SIM_corr信号日期重复')
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,prefix in [('mv','circ_mv'),('pb_lf','pb')]:
        frames=[]
        for exchange in ('sh','sz','bj'):
            path=source/f'{prefix}_{exchange}.csv'
            frame=read_signal_panel(path,dates,allow_missing_dates=True)
            frames.append(frame)
            records.append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                            'signal_dates':len(frame),'stocks':len(frame.columns),
                            'finite_values':int(np.isfinite(frame.to_numpy()).sum())})
        merged=pd.concat(frames,axis=1,verify_integrity=True).sort_index(axis=1)
        absent=merged.index[merged.notna().sum(axis=1).eq(0)]
        if len(absent):
            raise ValueError(f'{prefix}合并后有{len(absent)}个信号日全空，首先为{absent[0].date()}。请补齐历史原始数据，未写该指标。')
        merged.index.name='trade_date'
        save_csv(merged,out/f'{name}.csv',index=True)
        print(f'{name}: {merged.shape[0]} dates x {merged.shape[1]} stocks',flush=True)
    (out/'style_sources.json').write_text(json.dumps({'sources':records,
        'operations':'Select exact SIM_corr signal dates; concatenate SH/SZ/BJ columns; no fill; raw circ_mv and raw pb',
        'units':'circ_mv: 10,000 CNY; pb: raw ratio; neither transformed nor standardized'},
        ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--factor',type=Path,default=HERE/'data/factors/SIM_corr_K_20.csv')
    cli.add_argument('--out',type=Path,default=HERE/'data/factors')
    a=cli.parse_args();prepare(a.source,a.factor,a.out)
