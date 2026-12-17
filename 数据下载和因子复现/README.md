# A 股数据下载与因子复现

本项目用于课程实务研究，基于 Tushare Pro 下载沪、深、北 A 股行情及财务数据，构造 19 个基础因子，开展月频、周频单因子检验及截面相关性分析，并基于五维特征构造 SIM、RSIM 和 SIM_corr 相似度因子。

当前仓库主要提供 Python 脚本，运行所需的数据、缓存和分析结果需自行下载或生成。相似度因子的精确公式未在所参考研报中完整披露，本项目采用代码中明确记录的近似定义，不能据此声称已严格复刻研报结果。

## 1. 项目结构

```text
.
├── README.md
├── datadownload.py                                  # Tushare 数据下载与指标宽表导出
├── 因子计算/
│   ├── factor_ttm.py                               # 5 个 TTM 财务因子
│   ├── factor_five.py                              # 3 个五年指标及股息率、市销率
│   └── factor_additional.py                        # 资本、固定资产、负债率与增长率
├── factor_preprocess_对基础19个指标进行清洗.py       # 本地宽表清洗与行情因子生成
├── factor_backtest_19个因子的月频周频结果.py        # 单因子十档组合与 RankIC 检验
├── factor_correlation_计算19个因子之间的相关系数.py # 逐期截面相关性及热力图
├── similarity_factors_根据五位特征生成SIM_RSIM_SIM_corr.py
└── similarity_evaluation_对复权版SIM_corr做月频周频.py
```

运行过程中使用的主要目录：

| 目录 | 内容 |
| --- | --- |
| `tushare_Ashare_data/raw_data/` | 股票列表、交易日历和报告期财务原始数据 |
| `../shiyanshuju/` | 按交易所拆分的日频指标宽表，路径可配置 |
| `factor_data/values/` | 清洗后的经济数值 |
| `factor_data/winsorized/`、`factor_data/zscore/` | MAD 截尾及标准化版本 |
| `factor_data/ttm/`、`factor_data/five/`、`factor_data/additional/` | 财务因子计算结果 |
| `factor_data/19个因子/` | 汇总后的 19 张因子宽表，供分析与回测读取 |
| `backtest_cache/` | 行情、复权因子、涨跌停、历史名称及行业缓存 |
| `backtest_results/` | 基础因子、相关性及相似度因子检验结果 |
| `similarity_results/` | 相似度因子、覆盖统计与参数记录 |

宽表 CSV 的第一列为交易日期 `trade_date`，其余列为带交易所后缀的股票代码，如 `600000.SH`、`000001.SZ`；单元格为对应指标数值。

## 2. 环境准备

建议使用 Python 3.10 或更新版本，以及支持 `QE`、`YE` 日期频率别名的 pandas 版本（2.2 或更新）。以下命令均在项目根目录的 PowerShell 中执行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy "pandas>=2.2" scipy tushare tqdm requests matplotlib
```

`matplotlib` 用于绘制相关性热力图；未安装时相关性脚本仍可输出 CSV。

下载数据或补齐缓存前，在当前终端设置自己的 Tushare Token：

```powershell
$env:TUSHARE_TOKEN = "替换为你的Tushare Token"
```

账户需要具备相应接口权限。基础下载使用 `stock_basic`、`trade_cal`、`daily_basic`、`income_vip`、`cashflow_vip`、`balancesheet_vip`、`fina_indicator_vip`；回测还会使用 `daily`、`adj_factor`、`stk_limit`、`namechange`，行业中性化可能使用 `index_member_all`。请勿将真实 Token 写入代码或提交到仓库。

### 2.1 统一数据路径

`datadownload.py` 中的 `BASE_DIR`、`OUTPUT_DIR` 当前为作者本机绝对路径。运行前需修改，使其与其他脚本读取的目录一致。推荐在该文件中配置为：

```python
PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR / "tushare_Ashare_data"
OUTPUT_DIR = PROJECT_DIR.parent / "shiyanshuju"
```

其中原始缓存最终位于 `BASE_DIR / "raw_data"`。其他脚本也可通过 `--raw`、`--data`、`--panel`、`--source` 等参数指定输入路径，具体以各脚本 `--help` 为准。

### 2.2 准备模块别名

部分分析脚本通过 `import factor_backtest` 和 `from factor_correlation import ...` 导入模块，但当前仓库的对应文件带有中文说明后缀。运行分析前，需要提供这两个模块名。可执行以下命令复制出对应模块：

```powershell
Copy-Item "factor_backtest_19个因子的月频周频结果.py" "factor_backtest.py"
Copy-Item "factor_correlation_计算19个因子之间的相关系数.py" "factor_correlation.py"
```

后续若修改原脚本，应同步更新副本，避免两份代码行为不一致。下文命令沿用仓库中的原始文件名。

## 3. 数据下载

```powershell
python datadownload.py
```

脚本默认下载区间为 **2015-01-01 至 2026-11-25**，包括上市、退市和暂停上市状态的股票列表，并导出沪、深、北三市场指标宽表。财务原始数据从起始年份前一年开始读取，当前报告期截止日期单独写在 `get_report_periods()` 中，为 `2026-09-30`。

输出指标包括营业收入、净利润、经营现金流、总资产、总负债、归母权益、固定资产、投入资本、总市值、流通市值、估值指标及收盘价等。例如：

```text
shiyanshuju/
├── close_sh.csv
├── close_sz.csv
├── close_bj.csv
├── total_mv_sh.csv
├── n_income_attr_p_sh.csv
└── ...
```

下载脚本支持分页、失败重试和本地 CSV 缓存，日志写入 `tushare_Ashare_data/download.log`。更改日期区间后需检查交易日历与财报缓存是否覆盖新范围；当前日历缓存刷新逻辑主要检查起始日期，不能保证扩大结束日期后自动补齐。

默认后续处理会读取沪、深、北三市场文件，因此若关闭北交所导出，还需相应调整读取逻辑。

## 4. 构造 19 个基础因子

### 4.1 清洗原始指标

```powershell
python "factor_preprocess_对基础19个指标进行清洗.py" --data "../shiyanshuju" --out "factor_data" --missing keep
```

该步骤合并三市场宽表，以有效收盘价作为基础样本掩码，处理无穷值和部分不合理取值，生成原值、MAD 截尾、Z-Score 三种版本，同时输出 `quality_report.csv` 和 `factor_definitions.csv`。

默认保留缺失值；`--missing median` 可对有有效价格的股票用当日截面中位数填充特征。该脚本不会仅凭日频财务宽表推算缺乏报告期信息的 TTM、同比或五年指标，这些指标需继续使用原始财报计算。

### 4.2 计算财务因子

```powershell
python "因子计算/factor_ttm.py" --raw "tushare_Ashare_data/raw_data" --panel "../shiyanshuju"
python "因子计算/factor_additional.py" --raw "tushare_Ashare_data/raw_data" --panel "../shiyanshuju"
python "因子计算/factor_five.py" --raw "tushare_Ashare_data/raw_data" --source "../shiyanshuju" --data "factor_data"
```

TTM 计算先将年初累计值还原为单季值，再滚动四季求和。TTM 与 additional 脚本默认最多向前填充 250 个交易日，可通过 `--ffill` 调整。五年指标要求连续五个年度的数据，ROA、ROE 还需要上一年资产或权益，因此样本前期可能存在较长缺失区间。

| 因子 | 含义或计算口径 | 来源 |
| --- | --- | --- |
| `operate_rt` | 营业收入 TTM | `ttm` |
| `profit` | 归母净利润 TTM | `ttm` |
| `cashflow` | 经营活动现金流量净额 TTM | `ttm` |
| `roa1_ttm` | 净利润 TTM / 平均总资产 × 100 | `ttm` |
| `roe_ttm` | 归母净利润 TTM / 平均归母权益 × 100 | `ttm` |
| `profittomv_5` | 连续五年归母净利润均值 / 当日总市值 | `five` |
| `roa_ttm_5` | 连续五年年报 ROA 均值 | `five` |
| `roe_ttm_5` | 连续五年年报 ROE 均值 | `five` |
| `pd_ttm` | Tushare `dv_ttm`，股息率，百分数 | `five` |
| `ps_ttm` | 滚动市销率 | `five` |
| `capital` | 全部投入资本，最新报告期值 | `additional` |
| `fixast` | 固定资产，最新报告期值 | `additional` |
| `debttoasset` | 总负债 / 总资产 × 100 | `additional` |
| `opgrow` | 营业利润 TTM 同比变化 / 上年同期绝对值 × 100 | `additional` |
| `profitgrownet` | 归母净利润 TTM 同比变化 / 上年同期绝对值 × 100 | `additional` |
| `pe_ttm` | 滚动市盈率，保留有限负值 | `values` |
| `pb_lf` | 市净率，保留有限负值 | `values` |
| `price` | 未复权收盘价，用于特征构造 | `values` |
| `mv` | 流通市值，Tushare 原单位为万元 | `values` |

`profittomv_5` 使用总市值，计算时将万元转换为元。`cashflow` 的实现采用经营现金流，若研报定义为现金净增额，需要另行调整口径。

### 4.3 汇总为 19 张因子表

完整预处理不会自动将所有财务计算结果汇总到回测目录。完成以上步骤后执行：

```powershell
New-Item -ItemType Directory -Force "factor_data/19个因子" | Out-Null
Copy-Item "factor_data/ttm/*.csv" "factor_data/19个因子/"
Copy-Item "factor_data/five/*.csv" "factor_data/19个因子/"
Copy-Item "factor_data/additional/*.csv" "factor_data/19个因子/"
foreach ($name in @("pe_ttm", "pb_lf", "price", "mv")) {
    Copy-Item "factor_data/values/$name.csv" "factor_data/19个因子/"
}
```

该目录应只包含表中列出的 19 个 CSV；相关性脚本会校验数量。若只需重建四个行情与估值因子，并同步更新它们在汇总目录中的副本，可执行：

```powershell
python "factor_preprocess_对基础19个指标进行清洗.py" --only-market --data "../shiyanshuju" --out "factor_data"
```

## 5. 单因子月频与周频检验

```powershell
# 检验全部因子，分别输出月频和周频结果
python "factor_backtest_19个因子的月频周频结果.py" --freq both

# 仅检验指定因子
python "factor_backtest_19个因子的月频周频结果.py" --freq M --factors pe_ttm pb_lf
```

回测区间在脚本中固定为 **2015-01-01 至 2024-09-30**，与数据下载区间不同。每期末收盘形成信号，下一交易日按成交额与成交量推算的复权均价换仓，构建十档等权组合，并计算 RankIC、ICIR 和年化 ICIR。

主要约定：

- 股票需上市满一年，并按历史名称记录排除 ST 股票。
- 因子在当期可选截面上重新执行 MAD 截尾和 Z-Score 标准化。
- 用日收盘封涨跌停作为不可交易代理；不可卖出的旧仓保留，买不到的新仓份额留现金。
- 卖出金额按 `FEE = 0.003` 扣费。
- 停牌延用最近估值；无清算报价的摘牌股票按零回收。

结果写入 `backtest_results/M/` 和 `backtest_results/W/`，包括各因子的 `*_ic.csv`、`*_groups.csv`，以及 `summary.csv`、`group_summary.csv`。缺少缓存时会使用 Token 补取数据。

## 6. 基础因子相关性分析

```powershell
python "factor_correlation_计算19个因子之间的相关系数.py" --freq M --min-pairs 30
```

每个信号日使用历史可选股票池，在逐因子预处理后，对共同有效股票计算 Pearson 截面相关系数，再对各期系数取平均。`--freq W` 可改为周频。

输出位于 `backtest_results/correlation/M/` 或 `W/`，包括：

- `monthly_pair_correlations.csv`：逐期因子对相关系数及共同样本数；周频也沿用该文件名。
- `pair_summary.csv`、`correlation_matrix.csv`：因子对统计与平均相关矩阵。
- `factor_coverage.csv`、`correlation_heatmap.png`：覆盖统计与热力图。

## 7. 相似度因子生成与检验

### 7.1 五维特征与因子定义

使用 `price`、`mv`、`pb_lf`、`roa1_ttm`、`fixast` 五项特征。其中价格和流通市值取对数，正市净率取倒数，然后执行截面 MAD 截尾与标准化，以欧氏距离搜索近邻。

默认选取 **20 个近邻**，历史收益窗口为 **12 周**，近邻权重按 `1 / (1 + 距离)` 归一化，排除股票自身：

- **SIM**：近邻最近一周收益的加权平均。
- **RSIM**：SIM 减去自身最近一周收益。
- **SIM_corr**：自身与固定近邻组合在历史窗口内周收益序列的 Pearson 相关系数。

### 7.2 补齐行情并生成复权版因子

```powershell
python "similarity_evaluation_对复权版SIM_corr做月频周频.py" fetch
python "similarity_factors_根据五位特征生成SIM_RSIM_SIM_corr.py" --return-prices adjusted --k 20 --window 12
```

复权模式要求所有所需周末的 `daily`、`adj_factor`、`stk_limit` 缓存齐全，并进行可交易性筛选。输出为 `similarity_results/factors_adjusted/` 中的三张因子表、`coverage.csv` 和 `settings.json`。

相似度生成脚本默认模式为 `--return-prices raw`，使用未复权周收盘价，输出到 `similarity_results/factors/`，适合探索和核查定义；分红送转可能造成收益跳变，后续 SIM_corr 评估脚本要求使用复权版本。

### 7.3 月频、周频及中性化检验

```powershell
# 非中性化版本：一次执行周频和月频检验
python "similarity_evaluation_对复权版SIM_corr做月频周频.py" evaluate

# 获取历史行业成分，再同时检验中性化版本
python "similarity_evaluation_对复权版SIM_corr做月频周频.py" fetch-industry
python "similarity_evaluation_对复权版SIM_corr做月频周频.py" evaluate --industry-history "backtest_cache/industry_history.csv"
```

行业历史表需要 `ts_code`、`l1_code`、`in_date`、`out_date` 四个字段。中性化使用历史行业固定效应和流通市值对数的截面回归残差，不使用当前行业回填历史；当有效因子的历史行业覆盖低于 80% 时会停止。

月频检验使用截至月末最近的周频信号，允许的最长滞后为 14 个自然日。结果位于 `backtest_results/similarity/W/`、`M/`，包括信号对齐记录、RankIC、分组收益及汇总指标。汇总中的多空年化价差为高低组收益差均值乘以年频次，不等同于独立多空账户的复合年化收益。

## 8. 复现时的口径说明

财务处理以 `f_ann_date` 优先、`ann_date` 补缺，并映射至不早于公告日的交易日；当前实现允许公告当日生效，未进一步区分盘前与盘后披露。代码按报告期去重时偏好较晚披露记录，TTM 跨表合并也未完整保留各报表及全部历史窗口的独立披露时间，因此仍需核验历史修订与可用时点，不能将现有实现视为完整的财务历史版本回放。

五年指标依赖足够长的年报历史；当前下载脚本仅向前扩展一年，早期缺失属于预期现象。若需覆盖样本起点的五年指标，应增加更早报告期数据。

交易限制、停牌估值与退市回收采用上述日频近似约定，结果受这些假设影响。仓库没有随附可验证的收益结果或固定依赖锁定文件；具体复现结果取决于接口权限、数据版本、缓存、日期范围与参数配置。
