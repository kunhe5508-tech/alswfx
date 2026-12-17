"""计算研报表 1 的后五个指标，并输出五张宽表 CSV。

输出：factor_data/additional/{capital,fixast,debttoasset,opgrow,profitgrownet}.csv
所有财务值只在公告日之后生效；原始 CSV 不会被修改。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from factor_ttm import HERE, RAW, SOURCE, load_grid, read_folder, wide, ttm, map_to_trades

OUT = HERE / 'factor_data' / 'additional'


def safe_ratio(a, b):
    return a.div(b.abs().where(b.abs() > 1e-9)).replace([np.inf, -np.inf], np.nan)


def build(raw, trade_dates, columns, limit):
    income = read_folder(raw, 'income_vip', ['operate_profit', 'n_income_attr_p'])
    balance = read_folder(raw, 'balancesheet_vip', ['total_assets', 'total_liab', 'fix_assets'])
    capital = read_folder(raw, 'fina_indicator_vip', ['invest_capital'])

    op = wide(income, 'operate_profit')
    profit = wide(income, 'n_income_attr_p')
    op_available = wide(income.dropna(subset=['available']), 'available')
    profit_available = op_available

    assets = wide(balance, 'total_assets')
    liab = wide(balance, 'total_liab')
    fixast = wide(balance, 'fix_assets')
    balance_available = wide(balance.dropna(subset=['available']), 'available')
    cap = wide(capital, 'invest_capital')
    cap_available = wide(capital.dropna(subset=['available']), 'available')

    # MRQ：报告期末最新值，而不是将资产负债表项目滚动相加。
    factors = {
        'capital': (cap, cap_available),
        'fixast': (fixast, balance_available),
        'debttoasset': (safe_ratio(liab, assets) * 100, balance_available),
    }

    # 季度累计利润先还原单季，再得到 TTM；滞后四个报告期代表上年同期。
    op_ttm = ttm(op)
    profit_ttm = ttm(profit)
    factors['opgrow'] = (safe_ratio(op_ttm - op_ttm.shift(4), op_ttm.shift(4)) * 100, op_available)
    factors['profitgrownet'] = (
        safe_ratio(profit_ttm - profit_ttm.shift(4), profit_ttm.shift(4)) * 100,
        profit_available,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for name, (factor, available) in factors.items():
        panel = map_to_trades(factor, available, trade_dates, columns, limit)
        panel.index.name = 'trade_date'
        panel.to_csv(OUT / f'{name}.csv', encoding='utf-8-sig', float_format='%.10g')
        count = panel.notna().sum(axis=1)
        valid_days = int((count > 0).sum())
        avg = count[count > 0].mean() if valid_days else 0
        print(f'{name}: 覆盖交易日 {valid_days}/{len(panel)}，平均截面 {avg:.0f} 只', flush=True)
    print(f'已写出 5 个指标：{OUT}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, default=RAW)
    cli.add_argument('--panel', type=Path, default=SOURCE,
                     help='默认从 shiyanshuju 的沪深北三张 close 宽表获取交易日和股票代码')
    cli.add_argument('--ffill', type=int, default=250,
                     help='财报值最多保持到公告后的交易日数；默认约一年')
    args = cli.parse_args()
    dates, columns = load_grid(args.panel)
    print(f'输出网格：{dates.min().date()}—{dates.max().date()}，'
          f'{len(dates)} 个交易日、{len(columns)} 只股票', flush=True)
    build(args.raw, dates, columns, args.ffill)


if __name__ == '__main__':
    main()
