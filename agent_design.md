# 真 Agent 版设计（2026-11-12，待用户选大模型提供方后实施）

目标：按简历描述，把现在固定流程的脚本改成“以大模型为核心的量化选股 Agent”。
简历原文要点：Agent 自主编排数据、因子、模型全链路；大模型综合因子信号生成调仓决策；
Agent 自动生成回测报告与优化推荐；适配长/短线双场景。

## 现状与差距（2026-11-12 核实）

- 现状：`run_backtest.py` 是固定流程脚本（拉数据→算因子→训随机森林→选股→
  均值-方差优化→回测→出报告），步骤顺序写死；调仓机械地按 RF 预测收益取 Top N；
  报告“解读”是规则模板，明确标注“规则版占位，非大模型输出”。
- 差距：没有 LLM 参与决策；没有自主规划/调工具的循环；没有调仓决策理由记录。

## 架构：Agent 循环 + 确定性量化工具

大模型只做编排与决策，不直接算数、不直接碰原始数据。所有数值计算仍由现有
确定性模块完成（因子、随机森林、均值-方差、回测），保证可复现、可审计。

```
用户目标（回测区间、长/短线场景）
  → Agent 循环（规划 → 行动 → 观察，最多 N 步，温度 0）
      → 工具调用（见下）
  → 每次调仓：大模型读因子信号摘要 + RF 预测 + 风险统计，做调仓决策并写理由
  → 回测 → 大模型写报告解读与优化推荐
  → 全部 LLM 调用与决策记入 agent_trace.jsonl（可审计）
```

## 工具注册表（复用现有模块，不重写数值逻辑）

| 工具 | 内部实现 | 输入 | 输出 |
|---|---|---|---|
| fetch_data | data/tushare_source.load_all | universe_date, start, end | universe/daily/benchmark 摘要（行数、覆盖日期、缺失率） |
| build_factors | factors.add_raw_factors | 日线 | 因子表摘要（各因子覆盖率） |
| train_model | model.build_training_samples + train | 训练窗口 | 验证 RMSE/相关系数、特征重要性 |
| predict_returns | model.predict | 调仓日因子快照 | 每只候选股的预测收益（Top 30 列表） |
| optimize_weights | portfolio.mean_variance_weights | 候选股 + 因子表 + 调仓日 | 权重表（失败回退等权并注明） |
| run_backtest | backtest.run | 持仓、区间、成本 | 总收益/超额/夏普/回撤/胜率/换手 |
| write_report | report.write_report + plot_nav | 指标、持仓、解读 | report.md、nav 图 |

工具调用格式：LLM 输出 JSON `{"tool": "...", "args": {...}}`；解析失败或
工具报错时记入 trace 并允许 LLM 重试一次，再失败则回退到固定流程并在报告中注明。

## 调仓决策（大模型真正做决策的地方）

每月调仓日，LLM 收到以下材料（只含调仓日及之前的数据，无前视）：

- 候选股 Top 30：代码、RF 预测收益、各因子 z-score（mom20/mom60/vol20/换手/size/价值）
- 组合现状：上一期持仓、换手成本预估、当前回撤
- 约束：多头 only、单只 ≤10%、不加杠杆、长线 Top20 / 短线 Top10

LLM 返回 JSON：`{"topn": 20, "exclude": [...], "risk_aversion": 5.0,
"reasons": "...", "confidence": "high|medium|low"}`。
topn 不得超过场景上限；exclude 须在候选内并给出理由；risk_aversion 只能在
[3, 8] 内浮动。决策与理由原样记入 `outputs/decisions.jsonl`。

LLM 调用失败时：回退机械 TopN 决策，并在 decisions.jsonl 中标记
`"source": "rule_fallback"`，报告中如实说明。

## 防作弊红线

- LLM 看不到调仓日之后的数据；工具层只传截至调仓日的数据。
- 代理池、因子定义、模型超参、成本假设与旧版完全一致，不为凑简历数字调参。
- 回测数字以 `backtest.run` 的输出为准，LLM 只解读、不改数字。
- 每次运行的 LLM 调用（prompt + 原始返回）全部落盘，可复核。

## 运行与验证

- 新增 `agent.py`（Agent 循环）与 `agent_config.yaml`（LLM 侧参数：base_url、
  model、temperature=0、max_steps、超时与重试），key 只从环境变量读。
- 冒烟：先跑 2025-08 单月，验证循环能走完、决策日志完整、数字与旧版
  同口径可比。
- 全量：先跑 2025.6–2025.8 与旧版对照；用户定的“多跑几个月”窗口
  （截止月份待定）再跑延长版。
- 交付：`outputs/agent_report.md`（含每次调仓决策理由）、`decisions.jsonl`、
  `agent_trace.jsonl`，README 增加 Agent 版一节并与旧版逐项对比。

## 待用户定

1. 大模型提供方与 key（DeepSeek / Qwen / OpenAI，OpenAI 兼容接口）。
2. 回测延长窗口的截止月份（2025-11 底或 2025 年底）。
