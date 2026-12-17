# SIM_corr 因子复现与多因子模型研究——分组回测与后续实证代码说明

## 1. 代码范围

本目录对应论文中独立单因子十分组回测、年度绩效分析及多因子模型构建与回测部分。
前置的数据下载、基础因子构建及 SIM_corr 构建不在本次提交范围内。
本次提交保留原有分析及回测实现，不重新设定因子或交易规则。

| 文件 | 用途 |
|---|---|
| single_factor_evaluation/evaluate_sim_corr.py | 独立 SIM_corr 因子 IC 检验及十分组回测，输出费用前后组合收益与净值 |
| single_factor_evaluation/evaluation_config.json | 独立单因子分组回测配置 |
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
以下是运行所需的目录结构，标注“已有”的数据由前置实验提供，不包含在本次代码包中；单因子 results 可通过本包中的分组回测生成。

```text
项目根目录/
├── requirements.txt
├── single_factor_evaluation/
│   ├── evaluate_sim_corr.py
│   ├── evaluation_config.json
│   ├── annual_factor_analysis.py
│   ├── factor/
│   │   └── SIM_corr_K_20.csv             # 已有：独立单因子输入
│   └── results/                         # 分组回测生成（也可复用已有结果）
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

## 4. 独立单因子十分组回测

在项目根目录打开 Windows CMD，进入 single_factor_evaluation：

```cmd
cd single_factor_evaluation
python evaluate_sim_corr.py check --root "."
python evaluate_sim_corr.py run --root "."
```

check 仅核验输入文件与日期覆盖；确认检查通过后再运行 run。
显式指定 --root "." 可避免脚本原有的 Windows 绝对路径默认值影响其他电脑。
若因子文件不在默认 factor/ 目录，可追加
`--factor-file "../multifactor_model/data/factors/SIM_corr_K_20.csv"`
（相对于 --root 目录解析）。

随包 evaluation_config.json 按用户实际成功运行记录设置：
计划起点2015-01-01、参考终点2024-10-31、数据截止2024-09-30、
周频、最小股票数500、卖出费率0.3%、买入费率0、Newey--West 滞后4期。
最小股票数由早期配置的10调整为已有成功运行记录中的500，
其余计算逻辑保留原脚本。实际有效样本以因子及筛选结果为准；
已有成功运行记录为2015-08-28首个信号日至2024-09-30最后估值日，共464期。

各信号日根据 SIM_corr 从低到高划分 G01--G10，按目标等权构建组合，
采用相同的交易约束与交易费用，输出费用前和费用后表现。
程序新建 results/run_.../W/，完成后更新 latest_successful_run.txt，不覆盖旧结果。

主要输出：

| 文件（W/ 下） | 含义 |
|---|---|
| 01_ic/ic_summary.csv | IC 与 RankIC 检验汇总 |
| 02_groups/group_summary.csv | 十组收益及风险指标（论文表格选取 net 行） |
| 02_groups/group_returns_net.csv | 扣除卖出费用后的周度收益 |
| 02_groups/group_nav_net.csv | 十组累计净值 |
| 02_groups/group_nav_net.png | 十组累计净值曲线 |
| 00_audit/sample_and_schedule.csv | 调仓日期与样本审计（年度分析所需） |

原脚本还会生成 03_long_short/ 理论多空诊断结果；
论文若不报告该部分，可不引用其输出，不影响分组回测与年度分析。
本次独立脚本为非中性化周频版本，不应与其他月频或中性化版本的结果混用。

## 5. 年度绩效分析

完成上一步 run 后，在 single_factor_evaluation 目录运行（若从项目根目录开始则先 cd single_factor_evaluation）：

```cmd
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

## 6. 多因子模型回测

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

## 7. 指数口径和结果复现说明

本次整理的多因子脚本明确要求沪深300价格指数（000300.SH），
不包含现金分红再投资。不得将 H00300.CSI 数据改名或改代码标签作为价格指数输入。
策略采用复权价格，两种收益口径存在差异。两个多因子模型之间的直接比较不依赖市场指数。

已归档的多因子样本为463期；基准模型及研究模型的年化收益率约为15.00%和18.19%，
价格指数年化收益率约为1.16%。上述数值用于核对该归档版本，而非保证所有不同数据版本都得到相同结果。
如需使用全收益指数，应另行修改并验证指数处理代码、重算指数相关指标，再更新论文口径。

本代码包不含大体量原始行情、因子 CSV 或历史回测结果；
完整复现需要原项目的数据和缓存。未重新获取或修改任何历史行情。
