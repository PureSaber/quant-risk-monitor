# quant-risk-monitor

Portfolio risk rule checker.

## Commands

按 README 的 Existing analytics and CLI 安装锁定依赖。默认 check 读取样例并覆盖指定告警文件。
目标组合检查与模型校准各有入口，分别核对 `tests/test_decision.py`、`tests/test_risk_research.py`。
Studio 的 A 股模板经 A 股仓调用相应功能，调试前先确认方案使用哪条路径。

```bash
quant-risk check --config configs/default.yaml --out state/alerts.json
pytest -q
ruff check src tests
```
