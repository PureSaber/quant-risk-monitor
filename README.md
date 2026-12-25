# quant-risk-monitor

为量化研究、回测和模拟交易提供风险计量、目标组合检查与订单风险检查。本仓库不发送实盘订单。

## 四层风控架构

组合处置、留出期归因和多账户管理共用[风险状态与预算接口](docs/CONTINUOUS_RISK.md#从复核到处置)。A 股研究端调用这些接口约束目标仓位，Quant Studio 展示配对回放。风险引擎不修改任何账本。

**模型共享，市场规则按市场维护，策略自己选择风险暴露，账户统一执行硬限额。**
例如，指数增强关注相对基准的跟踪误差，小市值选股则可能有意保留小盘偏好。两者可以共用同一套风险模型。

<img src="docs/assets/risk-layers.svg" width="100%" alt="L1 通用风险模型与 L2 市场规则共同支持 L3 策略风控。L4 穿透 ETF、分配情景损失预算并复核模拟账户。">

图中展示各层的职责。**L1** 提供计量工具，**L2** 由市场数据和执行模块提供规则，**L3** 的配置跟随策略仓库。
**L4** 合并直接持仓和 ETF 底层敞口，支持固定预算、按波动率动态分配预算和模拟账户持续监控。

[四层分工与建设路线](docs/RISK_ARCHITECTURE.md) · [A 股组合检查示例](docs/RISK_ARCHITECTURE.md#两只股票为何触发行业上限) · [查看原图](docs/assets/risk-layers.svg)

### 一次检查多个策略

按下方安装说明准备环境后，运行随仓的合成案例。

```sh
quant-risk check-layered --policy configs/layered_account.json --input examples/layered_snapshot.json --out state/layered.json
```

**预期退出码为 1**。两个策略各占一半资金，分别持有 8% 和 6% 的股票 A。各自都满足 10% 的单股上限，
合并后却达到 7%，超过账户的 5% 上限。报告给出各策略的贡献、受交易限制后的权重和触发层级。
[输入、预算计算和通过案例](docs/RISK_ARCHITECTURE.md#多策略联合检查)

### 复核模拟账户

在新目录生成两个合成账户，读取净值和实际持仓。以下命令复现 ETF 与直接持股叠加导致的集中度告警，预期退出码为 1。

```sh
python examples/paper_risk_demo.py state/paper-demo
quant-risk monitor-paper --policy state/paper-demo/policy.json --input state/paper-demo/snapshot.json --out state/paper-risk.json
```

在第二条命令末尾加 `--follow 10` 可每 10 秒重查一次，按 Ctrl+C 结束。只读监控输出暂停或继续信号，由调用方决定如何执行。
[动态预算、ETF 披露和模拟账户接入](docs/CONTINUOUS_RISK.md)

## 怎样确认这次风控真的执行了

日常自动检查使用 `quant-risk check --config configs/default.yaml --out state/alerts.json --require-complete`。先看退出码和报告中的 `metrics.evaluation_status`，再看告警。

| 看到的结果 | 下一步 |
|---|---|
| complete | 对照 requested 和 attempted，逐条检查告警。退出码 1 表示严重告警，退出码 0 仍可能有一般警告。 |
| partial | 共用配置里部分基础规则缺少净值或持仓文件。查 skipped 补齐，或明确删去本次不执行的规则。严格模式将这种情况判为不可评估。 |
| unavailable 或退出码 2 | 本次风控未完成。修正配置、数据和覆盖率后重跑。不能使用旧报告放行。 |

使用 `configs/paper_smoke.yaml` 检查模拟账户时，回撤和单日损失至少需要两个不同日期的净值。新账户仅有首日数据时会返回 `unavailable`（退出码 2）。收到下一期有效净值后再运行检查。

持仓只有表头时无法判断账户是否空仓。全现金样例应显式给出持仓权重 0。配置解析失败会尝试原子替换旧报告。如果输出路径不可写，请以进程错误为准。

## 先选要回答的问题

在仓库根目录按 [Existing analytics and CLI](#existing-analytics-and-cli) 安装锁定环境。

- **昨天的持仓触发了哪些规则？** 运行 `quant-risk check --config configs/default.yaml --out state/alerts.json`。
  配置读取随仓净值和持仓样例，写入告警文件。退出码 1 表示出现严重告警，2 表示输入不可用。
- **目标仓位是否超限？** 调用 `check_decision_portfolio`，输入目标组合与 `DecisionPortfolioLimits`。
- **哪些风险暴露值得复核？** 按[因子风险说明](docs/ADVANCED_FACTOR_RISK.md)准备行业分类、描述子和收益。
  用 `effective_at` 标出生效时间，`available_at` 标出当时可见时间。默认检查不会自动执行模型校准。

**Studio** 的 A 股四类因子模板通过 A 股仓接入。查看该次方案是否启用了目标检查或因子风险，别把其他策略的仓位限制一律归到本仓。

`DecisionPortfolioLimits.from_mapping` rejects unknown field names. A misspelled limit now
fails input validation instead of silently reverting to the default threshold.

Barra风格风险研究现支持统一PIT风格暴露、加权与行业约束回归、EWMA/Newey–West、
波动状态调整、行业贝叶斯特异风险和独立留出期校准。新增`build-exposures`、
`calibrate-risk`、`verify-research`命令，完整合成示例、公式与证据边界见
[深化模型说明](docs/ADVANCED_FACTOR_RISK.md)。原有默认配置保留。

暴露定义 v2 提供标准化后的非线性规模、成对交易日 Beta/残差波动率、
多期限流动性、三年收入/利润成长及可用描述子组合；日缓存支持跨组合复用，
组合风险计算使用因子矩阵。配置、缺失处理和实测结论见
[暴露定义 v2](docs/EXPOSURE_V2.md)。v2 必须显式启用。

组合级连续情景资金压力见[资金路径接口](docs/FUNDING_PATH.md)：读取外部原生账户情景估值，
计算保证金、抵押品、清算容量、结算延迟和资金缺口；多抵押池汇总不假设自动资金划转。
这是一项离线压力研究，不修改执行账本。

多策略持仓重叠报告已提供`quant-risk portfolio-overlap`：复用 QDK 的 PIT ETF 穿透，显示
直接持仓与 ETF 共同底层证券、净/总敞口、已覆盖/未知/过期/未来/循环/深度限制比例及来源
哈希。只有完整资料才输出有效 overlap ratio；known-only 只作不可用诊断。输入 schema、
合成手算例和风险预测核验摘要见[使用说明](docs/PORTFOLIO_EXPOSURE.md)。

逐期风险预测校验已提供`quant-risk validate-forecasts`和`verify-forecasts`：
按预测期初可得输入估计风险，再对精确匹配的成熟收益评价组合、主动和单资产总风险。
可运行合成示例、公式与证据边界见[使用说明](docs/RISK_FORECAST_VALIDATION.md)。
评分完成不代表校准通过，不改变风险限制或前向账户。

Advanced liquidity checks require non-empty positions, finite market values and positive finite
ADV for every position, with unique symbols. Participation must be in `(0, 1]`; the optional
`max_days_to_exit` must be finite and non-negative. Invalid or incomplete liquidity inputs
replace the report with `evaluation_status: unavailable` and exit code 2. A valid horizon
breach exits 1; a valid passing check exits 0. JSON reports never emit NaN or Infinity.

Point-in-time cross-asset risk policy and portfolio analytics for PureSaber research,
backtesting, and paper trading. The package cannot send live orders:
`CrossAssetRiskPolicy.sends_live_orders` is always `False`.

Version `0.4.0` implements the `quant_execution.PortfolioRiskPolicy` protocol frozen in the
Cross-Asset & Multi-Frequency v2 RFC. The [project metadata](pyproject.toml) declares the
data and execution dependencies. Install the revisions pinned in [requirements.lock](requirements.lock).

## Cross-asset policy

`CrossAssetRiskPolicy` is immutable and composes through the real QExec gate:

```python
from quant_execution import RuleBookRiskGate
from quant_risk_monitor import (
    CrossAssetRiskLimits,
    CrossAssetRiskPolicy,
    PITRiskInputs,
)

policy = CrossAssetRiskPolicy(
    instruments=instrument_registry,
    limits=CrossAssetRiskLimits(
        max_gross_leverage="2.0",
        max_abs_net_leverage="1.0",
        max_instrument_concentration="0.20",
        max_margin_utilization="0.50",
        max_adv_participation="0.10",
        max_days_to_liquidate="5",
    ),
    inputs=PITRiskInputs(prices=price_observations),
)
gate = RuleBookRiskGate(instruments=instrument_registry, ledger=ledger, policies=[policy])
```

Order checks combine QExec's signed `projected_notional_base` with the current
`PortfolioRiskSnapshot`, so every decision is based on the proposed post-order portfolio.
`reduce_only` projections can only reduce the current absolute position and cannot be counted as
new exposure. Existing position-derived limit breaches may decline monotonically during an unwind.
Portfolio-level analytics snapshots are not recomputed from an individual proposed order, so an
active analytics breach continues to block `reduce_only` orders until the caller supplies a fresh,
compliant snapshot or applies an explicit recovery policy outside this library.

Supported controls:

- gross and absolute net leverage;
- instrument, asset-class, settlement-currency, venue, and current-strategy concentration;
- initial margin, maintenance margin, and initial-margin/NAV utilization;
- order ADV participation and position days-to-liquidate;
- additive instrument, asset-class, currency, and venue stress scenarios;
- historical/parametric VaR-CVaR and factor-exposure drift thresholds.

All money, quantity, price, margin, ADV, FX, and analytics inputs crossing the QExec boundary use
`FixedPoint`. Limits and stress shocks are normalized to exact `Decimal` values.

## Target-portfolio decision gate

`DecisionPortfolioLimits` and `check_decision_portfolio` validate a long-only target before a
strategy emits order intents. The pure check covers single-name and total invested weight, minimum
cash, number of positions, traded-value turnover, industry concentration, and estimated cost/NAV.
When industry risk is enabled, every target must have an explicit classification. Results include
machine-readable metrics and stable critical alert codes for dashboards and unattended workflows.

## PIT input contract

`PriceObservation`, `FxRateObservation`, `LiquidityObservation`,
`StrategyExposureSnapshot`, and `AnalyticsRiskSnapshot` carry both `observed_at` and
`available_at`. The policy selects the latest causally available value and never reads the network
or substitutes a future/latest value. Recency is determined first by `observed_at`; `available_at`
selects the latest revision of the same observation. A late-arriving older observation cannot mask
a fresher value.

Enabled rules fail closed with stable codes. Examples include `MISSING_PIT_PRICE`,
`PIT_PRICE_NOT_AVAILABLE`, `MISSING_PIT_FX`, `PIT_FX_MISMATCH`, `MISSING_PIT_ADV`,
`PIT_ADV_NOT_AVAILABLE`, `MISSING_CLASSIFICATION`, `MISSING_STRATEGY_EXPOSURE`, and
`MISSING_FACTOR_DRIFT`. When a factor-drift threshold is enabled, an empty drift map is rejected.
`required_factor_drift_factors` can declare the required factor universe; every declared factor
must be present, while every supplied factor is checked against the threshold.
QExec remains the source of truth for positions, marks, FX conversion, margin, Funding,
Settlement, and NAV; the policy verifies supplied PIT values against the QExec snapshot.

QExec v0.4 does not place strategy attribution in `PortfolioRiskSnapshot`. Therefore current
strategy concentration is supplied as an immutable `StrategyExposureSnapshot`, produced at or
before the decision time. Missing strategy attribution is rejected instead of treated as zero.

## Existing analytics and CLI

The original CSV-based CLI remains compatible:

```bash
python -m pip install --no-deps -r requirements.lock
python -m pip check
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
quant-risk check --config configs/default.yaml --out state/alerts.json
```

Existing drawdown, daily-loss, single-name, stress, liquidity, covariance/risk-contribution, and
factor-exposure outputs are preserved. Tail-risk output now also includes parametric VaR-CVaR;
optional `parametric_var_limit` and `parametric_cvar_limit` rules add critical alerts without
changing the historical `var_limit` and `cvar_limit` semantics. Advanced CSV inputs remain
documented in `configs/advanced.example.yaml`. The CLI exits with code 1 for a critical risk alert.
Invalid or unavailable input produces an `input_data_invalid` critical alert,
`evaluation_status: unavailable`, and exit code 2, replacing any previous output report.
NAV checks require at least two finite, non-negative observations with unique valid dates and
a positive opening value. Invalid NAV rows are never dropped; invalid holdings weights are
never filled with zero. The original holdings CSV contract is long-only: finite non-negative
weights, nonempty symbols, and at least one row. Rows sharing a symbol are aggregated before
concentration checks (leading zeroes are preserved). Existing fraction/relative-weight
normalization is unchanged; explicit zero weights remain valid for a cash-only portfolio.

Incomplete non-zero holdings now fail closed in both covariance and factor-exposure analytics.
Successful advanced checks include explicit input coverage; missing or non-finite exposure/return
history produces a critical `*_not_evaluable` alert rather than a zero-risk estimate. A configured
decision cost limit likewise requires a finite cost estimate. Stress scenarios reject missing or
non-finite returns for every non-zero holding, tail-risk estimators reject infinite or non-numeric
observations, and risk attribution rejects non-PSD covariance matrices.

## Barra-style statistical risk model

The public `fit_barra_style_risk_model` API estimates point-in-time cross-sectional factor returns,
a shrunk PSD factor covariance `F`, shrunk specific variance `D`, and asset covariance
`Σ=XFXᵀ+D`. It reports absolute and benchmark-relative factor exposures, annualized portfolio risk,
tracking error, and factor/specific variance attribution. Inputs carry separate effective,
observation, and availability times; incomplete coverage, immature returns, rank deficiency, and
ill-conditioned exposures stop estimation.

Model matrices are stored privately and public accessors return defensive copies. Before analysis
or serialization, the model verifies label alignment, finiteness, PSD covariance, and the exact
`Σ=XFXᵀ+D` identity; inconsistent state is rejected rather than repaired silently.

This is an independently implemented Barra-style linear risk model, not an MSCI Barra model.
Return-derived or statistical exposures must use `model_kind="statistical_proxy"`; this label is
preserved in model snapshots, diagnostics, and portfolio reports. The library never invents a
market factor or other missing descriptor. See
[`docs/BARRA_STYLE_FACTOR_MODEL.md`](docs/BARRA_STYLE_FACTOR_MODEL.md) and run
`python examples/barra_style_proxy.py` for the complete contract and example.

## Quality gates

```bash
ruff check src tests
ruff format --check src tests
pytest -q --cov=quant_risk_monitor --cov-branch --cov-fail-under=80
```

CI runs Python 3.10, 3.11, and 3.12. Full-project coverage must be at least 80%, and
`cross_asset.py` branch coverage must be at least 90%. Integration tests use the real
`RuleBookRiskGate` and `DeterministicRunEngine` to verify rejected order events, runtime risk
events after Funding/Settlement/mark changes, boundary acceptance, and three-run determinism.

## M6 governance and rollback

`[tool.quant-workspace]` declares the real QDK `puresaber.instrument-spec` and QExec
`puresaber.execution.account-snapshot`/`puresaber.execution.order-intent` contracts consumed by
the policy. The risk monitor is strictly a QExec gate plugin: it can reject an intent but cannot
amend the ledger, position, mark, FX, margin, Funding, Settlement, or NAV source of truth.

`requirements.lock` is the only audited Python3.10-3.12 lock for runtime, development, and
editable-build dependencies. Rebuild it from Python3.10 only:

```bash
python -m piptools compile --extra dev --build-deps-for editable --allow-unsafe --strip-extras \
  --resolver backtracking --index-url https://pypi.org/simple \
  --constraint requirements-constraints.txt --output-file requirements.lock pyproject.toml
```

After a rebuild, run the locked install commands above, both Ruff commands, the full test suite,
and the QExec integration/determinism tests on Python3.10,3.11,and3.12. Roll back this governance
change with `git revert` so `pyproject.toml`, constraints, and the lock return together. Existing
tags and immutable run artifacts must never be moved, deleted, or recreated.

## Model diagnostics

`quant-risk diagnose-model` reports chronological signal, risk, cost, performance
and operational diagnostics with explicit uncertainty and sample sufficiency.
See [the diagnostic contract and example](docs/MODEL_DIAGNOSTICS.md).
