# 从策略目标到模拟账户持续监控

## 从复核到处置

每次**已完成的收盘**调用一次 `advance_risk(previous, session=..., breach=..., drawdown=..., utilization=...)`，将返回的状态随账本检查记录保存。目标检查、订单重试和重复读取不能推进恢复期。输入回撤为正数，利用率为最差情景损失占分配额度的比例。A 股端用策略与合并账户中较大的回撤。

| 状态 | 适用条件与动作 |
|---|---|
| normal | 允许提交经约束检查的目标 |
| restricted | 预算接近耗尽，新增买入比例为零 |
| reduce_only | 持仓已超限，以当前持仓为上界重新求解 |
| paused | 达到严重回撤线时暂停交易，回撤降到恢复线再重新评估 |
| cooldown | 连续合规观察期，禁止新增买入 |
| recovering | 逐日提高允许的新增买入比例，再次超限重新减仓 |

公共层给出状态和买入比例。研究端负责将可交易方向、现金、单股与行业、因子和情景约束传给 quant-portfolio。成交端按真实手数复核并撮合。暂停后持仓继续计价，现金账户本身不一定能靠收益恢复。传统 monitor-paper 调用方仍可使用原有 pause / continue 信号。

### 相关性预算与退出容量

在下方示例的 policy.json 中选用以下参数。数字仅用于演示。

~~~json
{
  "dynamic_budget": {"method":"covariance", "window":20, "volatility_floor":0.001, "shrinkage":0.2},
  "liquidity": {"participation":0.05, "max_days":3, "spread_bps":5, "impact_bps":30}
}
~~~

协方差来自共同收盘收益，非对角项乘以 1 − shrinkage，对角保留样本方差并设波动率下限。以实际资金比例 w 计算组合波动率 σ 和边际波动率 Σw / σ，逐项乘以 w 得有符号的风险贡献。基准预算份额除以设下限后的边际波动率再归一化。该方法只重新分配压力损失额度，不转移资金，也不保证等风险贡献。预热期沿用固定份额。查看 metrics.allocation 和 metrics.paper.sleeves 的分配金额、相对基准变动与最差损失。

启用退出检查时，在快照的 adv 中按实际交易代码提供当时可得的平均日成交额，在 trading 中标明交易方向。独立目标检查另传同币种 account_nav。监控模式直接使用合并账户净值。每个代码合并后只占用一次市场容量，ETF 以基金本身估算退出时间。预计天数为仓位市值除以日成交额与参与率的乘积。不可卖或成交额为零返回空值并告警。估计费用按市值乘以半价差假设与平方根冲击之和计算，单独披露，不重复计入实际账本。

### 配对研究

`quant_risk_monitor.paired.paired_study` 接收共享交易日索引的每日账本表，原始组命名为 baseline。传入收盘权益 nav、显式费用 fees、双边成交金额 notional、委托量 submitted 和对应成交量 filled，可附日基准收益 benchmark。按预先指定的 holdout_start 切分，留出期使用分界前最后一笔权益。净收益差分解为费前差与显式费用贡献，滑点留在成交价中。回撤改善为原始组减实验组。短期年化值不能代替长期验证。

`check-layered` 复核拟调仓目标。`monitor-paper` 读取每个策略实际成交后的持仓和净值，按同一套风险模型复核。两种入口都支持动态预算和 ETF 穿透。未配置时保留[固定预算和直接持仓](RISK_ARCHITECTURE.md#多策略联合检查)的行为。

## 复现一笔穿透后才出现的超限

在仓库根目录按 [README](../README.md#existing-analytics-and-cli) 安装依赖。使用新目录生成[合成样例](../examples/paper_risk_demo.py)。脚本只生成监控输入，不能用它初始化交易账本。

```sh
python examples/paper_risk_demo.py state/paper-demo
quant-risk monitor-paper --policy state/paper-demo/policy.json --input state/paper-demo/snapshot.json --out state/paper-risk.json
```

两个账户的最新净值分别为 99.99 和 99.84。指数策略持有市值 16 的 ETF，其中 50% 是 A、40% 是 B、10% 是现金。小市值策略直接持有市值 6 的 A。只看直接持仓，A 约占总净值的 3%。合并后 A 的权重为 **(16 × 50% + 6) / 199.83 ≈ 7.006%**。账户限额为 5%，所以返回 1。查看 `alerts[0].details` 可找到证券、实际值、限额和 L4 层级。

样例中的两个策略各有两期收益。指数策略为 +1%、−1%，小市值策略为 +4%、−4%。两者基准预算相同，波动率相差四倍，最终分到 80% 和 20% 的损失预算。总限额为净值的 12%，对应 9.6% 和 2.4%。**预算份额只影响损失检查，资金权重仍取实际净值占比。** 这些参数用于手算核验，未做市场校准。

## 接入模拟账户

在生成的 `policy.json` 中，`paper.accounts` 的键是策略名，值是对应 [quant-paper-sim](https://github.com/PureSaber/quant-paper-sim) 的状态目录，相对路径按策略账户政策文件所在目录解析。每套策略使用独立目录，计价货币和估值时点须一致。在 `snapshot.json` 中按同名策略提供 `limits` 和 `factor_bounds`，更新生效时间、可见时间、行业、暴露和披露。

1. 模拟盘完成 `quant-paper step` 后，监控器按 `projection_manifest.json` 核对 `nav.csv` 和 `holdings.csv` 的文件摘要。执行日志的验证和恢复由模拟盘自身的 `verify` 和 `status` 负责。
2. 按各自的最新市值和净值重算持仓权重，使用相同日期序列的净值计算资金占比。此时目标等于当前持仓，增量换手和预估交易费用为零。先前提交的目标、静态资金占比和未成交数量都不会替代实际持仓。
3. 从共同的第一条净值开始回放合并账户。回撤达到 `halt_drawdown` 时暂停，降到 `resume_drawdown` 或以下才解除回撤暂停。历史转折保存在 `metrics.paper.transitions`。重启后仍按净值历史恢复状态，假设期间没有外部资金进出。
4. `metrics.paper.action` 为 `pause` 时，调用方应暂停新增风险并检查告警。只有回撤暂停已解除且其他检查均通过时才给出 `continue`。该字段是只读信号，监控器不发送订单、不修改模拟账户。

单次运行可接在每次模拟步进之后。若需要持续观察最新状态，运行以下命令，按 Ctrl+C 结束。

```sh
quant-risk monitor-paper --policy state/paper-demo/policy.json --input state/paper-demo/snapshot.json --out state/paper-risk.json --follow 10
```

每 10 秒重新读取输入，结果变化时原子替换最新报告。账户正在提交、日期不同步、披露覆盖不全时，报告为 `unavailable`，给出 `pause` 并在下一轮重试。单次运行退出码为 0（通过）、1（超限）或 2（无法评估）。轮询只掌握最新持仓，若两次读取间发生多次步进，净值历史可以复算回撤，但中间持仓需要逐步运行才能留存。

## 动态预算

账户政策增加 `"dynamic_budget": {"window": 20, "volatility_floor": 0.001}`。窗口单位为估值期数，波动率下限与单期简单收益同单位。监控模式从模拟账本读取历史。目标检查则在快照中提供共同估值序列，例如

```json
{
  "nav_history": [
    {"as_of": "2025-02-01T07:00:00Z", "available_at": "2025-02-01T07:01:00Z", "nav": {"index": 100, "small": 100}},
    {"as_of": "2025-02-02T07:00:00Z", "nav": {"index": 101, "small": 104}},
    {"as_of": "2025-02-03T07:00:00Z", "nav": {"index": 99.99, "small": 99.84}}
  ]
}
```

仅纳入估值和可见时间均不晚于决策时点的记录，省略 `available_at` 表示估值时已知。每个策略取最近 `window + 1` 个净值，计算逐期简单收益的样本标准差。将每个基准份额除以该策略波动率与下限的较大值，再归一化。历史不足时使用基准份额并标记 `fixed_warmup`。查看 `metrics.allocation`、各策略的 `budget_share` 和 `stress_budget`。与固定模式相同，账户总限额独立检查。

## ETF 穿透的计算口径

在政策中加入 `"lookthrough": {"funds": ["ETF"], "base_currency": "CNY", "max_age_days": 60, "max_depth": 8}`。在快照中提供与[重叠分析](PORTFOLIO_EXPOSURE.md)一致的 `disclosures` 数组。明确列出直接持有和基准使用的基金代码。未列出的代码按直接证券处理。

| 口径 | 检查项目 |
| --- | --- |
| 原始仓位 `projected_weights` | 可交易方向、持仓数、总仓位、可用现金、换手与交易成本 |
| 穿透仓位 `underlying_weights` | 单股和行业集中度、因子暴露、相对基准暴露、情景损益 |
| 单位基金构成 `fund_constituents` | 每份基金对应的底层证券与内部现金。内部现金不当作账户可用现金 |

同一只证券的直接和间接权重相加，基金本身不再重复进入因子或情景计算。模型需要覆盖底层证券。缺失、未来才可用、过期、循环、超出深度或部分未披露的成分均不能生成完整检查结论。需要分析未知部分时，可单独运行 `portfolio-overlap`。

[实现](../src/quant_risk_monitor/paper_monitor.py) · [分配与穿透](../src/quant_risk_monitor/allocation.py) · [回归测试](../tests/test_continuous.py)
