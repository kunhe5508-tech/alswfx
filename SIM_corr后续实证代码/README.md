# SIM_corr 因子复现与多因子模型研究——后续实证代码说明

## 1. 代码范围

本目录对应论文中十分组回测之后的年度绩效分析及多因子模型构建与回测部分。
前置的数据下载、基础因子构建、SIM_corr 构建及独立单因子分组回测不在本次提交范围内。
本次提交保留原有分析及回测实现，不重新设定因子或交易规则。

| 文件 | 用途 |
|---|---|
| single_factor_evaluation/annual_factor_analysis.py | 根据已有十分组周收益，统计 G10 的年度收益、波动率、夏普比率、最大回撤、指数收益和超额收益 |
| multifactor_model/multifactor_backtest.py | 构建 Size+BP 基准模型及 Size+BP+SIM_corr 研究模型，进行周频回测、绩效对比、年度收益及显著性检验 |
| multifactor_model/prepare_style_panels.py | 可选：将分交易所的原始市值和 PB 宽表合并为信号日宽表 |
| multifactor_model/fetch_data.py | 可选：补齐缺失的 Tushare 行情缓存（需要账号权限和环境变量中的 Token） |
| multifactor_model/data/factors/settings.json | SIM_corr 因子构建参数及口径说明 |
| requirements.txt | Python 依赖 |

## 2. 运行环境

建议 Python 3.10 或以上。安装依赖：

```cmd
pip install -r requirements.txt
```

## 3. 数据和目录

将本压缩包内容合并到原实验项目根目录（保留已有原始数据和结果）。
以下是运行所需的目录结构，标注“已有”的文件由前置实验提供，不包含在本次代码包中。

```text
项目根目录/
├── requirements.txt
├── single_factor_evaluation/
│   ├── annual_factor_analysis.py
│   └── results/                         # 已有单因子回测结果
│       ├── latest_successful_run.txt
│       └── run_.../
│           └── W/
│               ├── 00_audit/sample_and_schedule.csv
│               └── 02_groups/group_returns_net.csv
├── multifactor_model/
│   ├── multifactor_backtest.py
│   ├── prepare_style_panels.py
│   ├── fetch_data.py
│   └── data/
│       ├── index_000300_daily.csv         # 已有：价格指数
│       └── factors/
│           ├── settings.json
│           └── SIM_corr_K_20.csv          # 已有
├── factor_data/
│   ├── mv.csv                           # 已有：原始市值宽表
│   └── pb_lf.csv                        # 已有：原始市净率宽表
├── tushare_Ashare_data/raw_data/
│   ├── stock_basic.csv                   # 已有：含退市股票
│   └── trade_calendar.csv                # 已有：含自然日及 is_open
└── backtest_cache/
    ├── daily/YYYYMMDD.csv                # 已有
    ├── adj_factor/YYYYMMDD.csv           # 已有
    ├── stk_limit/YYYYMMDD.csv             # 已有
    └── namechange/history.csv            # 已有
```

因子文件为日期×股票代码的宽表，第一列为日期、其余列为股票代码。
市值和 PB 文件应为未经综合评分标准化的原始数值。指数文件至少含
`trade_date`、`close`，建议保留原始 `ts_code`。
若文件存放在其他位置，可通过对应命令行参数指定。

## 4. 年度绩效分析

在 Windows CMD 中，先进入项目根目录，再执行：

```cmd
cd single_factor_evaluation
python annual_factor_analysis.py --group G10 --index-file "..\multifactor_model\data\index_000300_daily.csv"
```

程序默认读取 results/latest_successful_run.txt 指向的独立单因子回测结果。
也可以用 `--run-dir` 指定已有的结果目录；如该路径是相对路径，则相对于脚本所在目录解析。
若结果目录被移动，需重新指定该目录，不应依赖旧机器的绝对路径。

结果默认保存在该次单因子回测目录的 annual_analysis/ 下：

- annual_performance_G10.csv：最高因子组年度绩效表。
- annual_performance_all_groups.csv：各分组年度绩效。
- annual_weekly_detail_G10.csv：周收益及日期匹配明细。
- annual_performance_G10.png：年度绩效图。

年度收益按周度收益复利计算，风险指标以52周年化，无风险利率默认0。
超额收益为策略收益与指数收益之差；样本起始及末尾年份属于不完整年度。

## 5. 多因子模型回测

模型构造：Size = -Z(log(mv))，BP = Z(1/pb)，Alpha = Z(SIM_corr)。
各信号日采用共同有效股票样本、去极值、标准化及等权合成。
选取综合得分最高的10%股票，按目标等权构建组合。
周末信号、下一交易日均价调仓，周末复权收盘价估值，卖出费率0.3%，
买入费用为0；交易受涨跌停、无成交量、缺少有效价格等限制。

从项目根目录进入 multifactor_model 目录后，执行以下命令。
日期及参数根据现存 backtest_final_sample 结果归档设置，避免使用程序不同的默认日期或默认因子路径。

```cmd
cd multifactor_model
python multifactor_backtest.py check --project ".." --mv "..\factor_data\mv.csv" --pb "..\factor_data\pb_lf.csv" --index "data\index_000300_daily.csv" --start 2015-08-28 --end 2024-09-27 --min-stocks 10 --top-fraction 0.1 --fee 0.003 --out "results\reproduce"
python multifactor_backtest.py run --project ".." --mv "..\factor_data\mv.csv" --pb "..\factor_data\pb_lf.csv" --index "data\index_000300_daily.csv" --start 2015-08-28 --end 2024-09-27 --min-stocks 10 --top-fraction 0.1 --fee 0.003 --out "results\reproduce"
```

check 检查输入与调仓日期；确认无缺失后执行 run。
若缺少数据，可从原实验缓存补齐；可选 fetch 阶段采用与 check 相同的参数，
需自行设置 TUSHARE_TOKEN 环境变量，且仅在确有缺失时调用。
已有 mv.csv 和 pb_lf.csv 时无需运行 prepare_style_panels.py。

主要输出位于 results/reproduce/：

| 文件 | 含义 |
|---|---|
| tables/metrics.csv | 三种组合的累计收益、年化收益、波动率、夏普比率、最大回撤等 |
| tables/excess_metrics.csv | 超额收益、信息比率和 Newey–West 显著性检验 |
| tables/yearly_returns.csv | 分年度收益 |
| tables/weekly_returns.csv | 各组合周度收益 |
| tables/weekly_nav.csv | 累计净值 |
| tables/signal_alignment.csv | 实际信号、执行及估值日期 |
| tables/run_config.json | 实际运行参数及输入路径，便于复现 |
| figures/three_nav.png | 两个模型与沪深300指数的净值比较 |
| figures/drawdown.png | 最大回撤相关曲线 |
| figures/relative_nav.png | 相对净值曲线 |

多因子主程序同时生成共同样本上的分组收益和 IC 等辅助结果，
它们与独立单因子回测并非同一个样本口径，不能直接混用。

## 6. 指数口径和结果复现说明

本次整理的多因子脚本明确要求沪深300价格指数（000300.SH），
不包含现金分红再投资。不得将 H00300.CSI 数据改名或改代码标签作为价格指数输入。
策略采用复权价格，两种收益口径存在差异。两个多因子模型之间的直接比较不依赖市场指数。

已归档的多因子样本为463期；基准模型及研究模型的年化收益率约为15.00%和18.19%，
价格指数年化收益率约为1.16%。上述数值用于核对该归档版本，而非保证所有不同数据版本都得到相同结果。
如需使用全收益指数，应另行修改并验证指数处理代码、重算指数相关指标，再更新论文口径。

本代码包不含大体量原始行情、因子 CSV 或历史回测结果；
完整复现需要原项目的数据和缓存。未重新获取或修改任何历史行情。
