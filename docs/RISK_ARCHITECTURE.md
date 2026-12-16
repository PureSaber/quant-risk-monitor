# 四层风控的分工与建设路线

同一只股票在两套策略里都可能合规，合并后却让账户过度集中。反过来，给所有策略强制做市值中性化，又可能消除小市值策略想要获取的收益来源。四层分工要同时解决这两个问题。

![共享风险计量和市场规则支持策略配置，全局风控检查合并后的风险](assets/risk-layers.svg)

图中箭头表示谁提供信息、谁施加限制。各层可以分别调用。联合检查支持固定预算和动态预算，示例用于研究、回测与模拟交易。

## 一条规则应该写在哪里

| 层级 | 负责人和输入 | 产出与边界 |
| --- | --- | --- |
| L1 通用风险模型 | 本仓库接收决策时点已可得的收益、行业、风格和仓位 | [因子模型](ADVANCED_FACTOR_RISK.md)估计协方差与风险贡献，[预测校验](RISK_FORECAST_VALIDATION.md)比较预测与实现值。模型不替策略选择目标暴露。 |
| L2 市场规则 | 市场数据与执行模块维护证券状态、合约条款和规则有效期 | 策略按当时可交易范围构建目标，执行端再次核对。停牌造成的未成交仓位仍计入风险。 |
| L3 策略风控 | 策略仓库保存基准、调仓周期、主动暴露和限额，组合优化器据此求解 | 本仓库用 [目标组合检查](../src/quant_risk_monitor/decision.py)复核多头权重。跟踪误差和主动因子约束由启用相应模型的策略流程处理。 |
| L4 全局风控 | 账户侧提供统一时点的账本快照、策略归属与独立限额 | [跨资产策略](../src/quant_risk_monitor/cross_asset.py)接入 QExec 后可拒绝超限订单意图。[持仓重叠报告](PORTFOLIO_EXPOSURE.md)只做分析，不能自动调整预算或仓位。 |

**限额冲突时，策略只能收紧账户硬限额。** 这是接入设计原则，调用方需独立加载账户规则并执行两级检查。只有在对象、分母、时点和计量方式都相同时，才可以直接比较两个上限。策略净值占比和全账户净值占比必须分别计算。

## A 股多因子如何配置

先在[策略仓库](https://github.com/PureSaber/a-share-multifactor/blob/main/docs/ADVANCED_FACTOR_RISK.md)记录策略想承担的风险，再决定哪些偏离需要限制。三个研究例子可以共用风险计算方法。

| 研究方向 | 希望保留什么 | 如何检验 |
| --- | --- | --- |
| 指数增强 | 相对基准的个股选择 | 同时观察跟踪误差、行业主动权重和扣费后超额收益 |
| 小市值选股 | 小盘风格暴露 | 比较加入市值中性化前后的收益归因、成交参与率和退出天数 |
| 行业轮动 | 有依据的行业偏离 | 分开统计行业配置与行业内选股贡献，再测行业反转情景 |

### 两只股票为何触发行业上限

在[安装仓库依赖](../README.md#existing-analytics-and-cli)后运行下面的合成示例。两只股票都低于单股上限 10%，但合计占净值 15%，超过行业上限 12%。其余 85% 为现金。数字只用于验证检查逻辑。

```python
from quant_risk_monitor import DecisionPortfolioLimits, check_decision_portfolio

limits = DecisionPortfolioLimits.from_mapping(
    {"max_single_weight": "0.10", "max_industry_weight": "0.12"}
)
result = check_decision_portfolio(
    target_weights={"A": "0.08", "B": "0.07"},
    classifications={"A": "银行", "B": "银行"},
    limits=limits,
)
assert result.has_critical
assert [a.rule_id for a in result.alerts] == ["portfolio.max_industry_weight"]
print(result.metrics["industry_weights"])  # {'银行': 0.15}
```

这是 L3 的行业绝对权重检查。若问题改为“相对基准超配多少”，还需要同一时点的基准持仓。若启用了行业上限却缺失分类，检查会返回 `portfolio.missing_classification`。调用方应读取告警后再决定是否生成订单意图。

### 两个策略都通过后，账户为什么仍可能拒绝

假设两个策略各占账户净值的一半，分别把本策略净值的 8% 和 6% 投向同一只股票，各自上限为 10%。全账户对该股票的权重是 **50% × 8% + 50% × 6% = 7%**。若账户上限是 5%，两个策略都通过也不能放行这组目标。

这个手算例假设同币种、无杠杆、无其他敞口。实际检查应以账本当前持仓和拟成交变化为准。若还通过 ETF 间接持有该股，先核对穿透覆盖率。报告标记为 `unavailable` 时，未知持仓不能按零处理。穿透报告不会自动进入逐单检查。

## 多策略联合检查

[`check_layered_portfolio`](../src/quant_risk_monitor/layered.py) 检查同一时点、同一计价货币下多套多头策略的完整目标组合。
账户侧提供[独立规则](../configs/layered_account.json)，研究侧汇总[市场与策略快照](../examples/layered_snapshot.json)。
每套策略在快照中只出现一次，未投资部分视为现金。所有数值均为合成测试数据。

```python
import json
from pathlib import Path
from quant_risk_monitor import check_layered_portfolio

policy = json.loads(Path("configs/layered_account.json").read_text(encoding="utf-8"))
snapshot = json.loads(Path("examples/layered_snapshot.json").read_text(encoding="utf-8"))
report = check_layered_portfolio(policy=policy, snapshot=snapshot)
assert report.alerts[0].details == {"layer": "L4", "symbol": "A", "actual": 0.07, "limit": 0.05}

# 只修改指数增强的目标，账户限额保持原值。
snapshot["strategies"]["index"]["target_weights"]["A"] = 0.04
revised = check_layered_portfolio(policy=policy, snapshot=snapshot)
assert revised.metrics["account"]["projected_weights"]["A"] == 0.05
assert not revised.has_critical
```

### 从快照读到报告

1. **计量**。快照的 `effective_at` 和 `available_at` 都不能晚于 `as_of`，时间须带时区。调用方负责逐条对齐行情、分类和因子数据，再提供统一快照。共享的 `exposures` 按证券列出因子值，账户的 `scenarios` 按情景列出证券收益率。每套策略和合并账户使用同一组冲击。
2. **交易方向**。对发生变化的证券，`trading` 必须给出 `both`、`buy`、`sell` 或 `halted`，依次表示双向、仅买、仅卖或暂停。若某方向不可交易，报告记录 `market.blocked`，在该证券上保留原权重。其他调仓按目标投影，现金不足也会触发检查。投影只用于解释风险，不代表实际成交。
3. **策略限制**。`current_weights` 和 `target_weights` 以策略净值为分母，缺席的目标证券表示清仓。每份 `limits` 独立调用原有组合检查。`factor_bounds` 的上下限包含端点，传入 `benchmark_weights` 时检查相对基准的因子暴露，否则检查绝对暴露。可用空对象关闭因子限制。示例中指数增强约束相对规模暴露，小市值策略保留负向规模暴露。
4. **账户限制**。`nav_weights` 决定资金占比，`budget_shares` 决定损失预算占比。两组都要完整覆盖策略且各自合计为 1。先将各证券权重乘以资金占比，再按证券合并。账户换手按合并前后权重之差的绝对值求和，策略间的反向调仓可以抵消。若启用账户成本限制，每套策略都要提供 `estimated_cost_rate`，按资金占比合计。

### 预算如何计算

示例把账户的单情景损失上限设为净值的 4%。按 40% 和 60% 分配后，指数增强与小市值的预算分别为**账户净值的 1.6% 和 2.4%**。
在 `selloff` 中，两个策略分别贡献 −1.2% 和 −1.8%，合并损失 3%。这组预算都通过，触发告警的是单股集中度。

每个情景单独核算。策略损失超出本期额度触发 `account.strategy_budget`，即使其他策略在同一情景盈利也保留告警。账户净损失超限触发 `account.stress_loss`。默认份额固定，启用 `dynamic_budget` 后按近期波动率分配，均不主动调整仓位。

CLI 在 `metrics.input_sha256` 记录两份输入的文件摘要。退出码 0 表示通过，1 表示出现严重告警，2 表示输入不可评估。查看 `alerts[].details.layer` 和 `strategy` 定位问题，查看 `metrics.strategies` 下的 `account_weights` 与 `account_scenario_contribution` 核对贡献。

**使用边界**。联合检查默认处理直接持仓，启用 `lookthrough` 后按当时可用的披露穿透指定 ETF。执行端仍需按最新账本检查逐笔订单和实际成交。跟踪误差由对应的模型流程计算。详见[动态预算与模拟账户监控](CONTINUOUS_RISK.md)。

## 建设顺序与验收

以下是后续工作，保留现有入口与默认参数。优先复用本仓库和策略仓库，暂不新增服务。

| 顺序 | 建设内容 | 验收条件 |
| --- | --- | --- |
| 1 · 固定计量口径 | L1 为每次研究记录数据可得时间、风险期限、模型版本及校准样本 | 冻结输入能重算风险贡献。用独立留出期比较预测误差和覆盖率，未达预设标准时保留原模型。 |
| 2 · 对齐市场与策略 | L2 与 L3 共用规则版本，先在 A 股跑通指数增强和小市值两份配置 | 同一停牌样本在研究与执行回放中都不能假设卖出成功。更换策略配置只改变预期约束，结果能追溯到配置版本。 |
| 3 · 验证约束的代价 | 固定信号、样本、交易成本和调仓日，依次单独加入行业、市值、流动性约束，再比较联合约束 | 每组报告样本外超额收益、跟踪误差、回撤、换手和未成交比例，区分约束影响与交易成本。 |
| 4 · 验证合并风险 | 用相同历史账户和情景对比[固定预算](../tests/test_layered.py)与[动态预算](../tests/test_continuous.py) | 分析穿透覆盖率、超限持续时间、暂停次数和恢复后的损失，单独记录资料不完整的时段。 |

已有研究说明了第一步的必要性。[公开 A 股校准记录](PUBLIC_A_SHARE_VALIDATION.md)中，增强模型的平均留出期 QLIKE 较低，但完整留出日期只有 79 个，少于预设的 80 个，行业波动率偏差也超过容忍范围。因此该次研究保留了原默认模型。

核对现有实现可从[目标组合测试](../tests/test_decision.py)、[跨资产订单测试](../tests/test_cross_asset_policy.py)和[持仓重叠测试](../tests/test_portfolio_overlap.py)开始。
