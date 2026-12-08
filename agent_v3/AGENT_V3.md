# 量化选股 Agent v3（视频三层架构重构 + 策略驱动因子发现）

> 状态（2026-11-30）：代码完成。默认冒烟（`--smoke --no-llm`）与 v2 冒烟逐项对上；
> 策略冒烟（`--smoke --no-llm --strategy "动量"`）流程跑通，报告如实写了“结果不好”。
> **全量 LLM 版已跑**（2026-11-30 17:20–17:27，硅基流动 DeepSeek-V3.2，保险库凭证，
> trace_id `dcf37f10e111`，约 7 分钟）：LLM 调用 37 次、回退 0 次，大模型决策 6/6，
> 长线 22.21%、短线 25.48%。详见“冒烟核对结果 e”。
> v2 的文件（`agent_v2.py`、`agent.py`、`AGENT_V2.md`、`outputs_agent_v2*`）一个字没动；
> v3 是新目录 `agent_v3/`，配置仍读 `agent_config_v2.yaml`（数值口径不变）。

## 文件清单

| 文件 | 说明 |
|---|---|
| `agent_v3/main.py` | 组装根 + CLI：唯一知道具体类的地方；三轮编排（setup→逐调仓日→final） |
| `agent_v3/quant_backend/domain/` | 领域层：`messages.py`（ToolCall/三种消息）、`session.py`（Session）、`tool.py`（Tool 抽象基类）、`catalog.py`（因子目录 + 实验允许清单 + 策略默认映射）、`records.py`（DecisionRecord/ExperimentRecord/FactorAttemptRecord）、`context.py`（Decision/Context/Assistant/QuantToolCallReviewer） |
| `agent_v3/quant_backend/app/` | 应用层：`service.py`（QuantAgentService 循环 + ModelSettings）、`llm.py`（LlmCaller，直接调模型的那条路）、`trace.py`（TraceWriter） |
| `agent_v3/quant_backend/adapters/` | 适配层：`model_clients.py`（OpenAICompatibleClient/RuleModelClient）、`jsonl_store.py`（JsonlSessionStore）、`quant_engine.py`（QuantEngine，全部确定性逻辑）、`tools.py`（10 个工具类）、`report.py`（解读 + 报告写出器） |
| `agent_v3/outputs_agent_v3_smoke/` | 默认冒烟产物（`--smoke --no-llm`，trace_id `805aae6367d6`） |
| `agent_v3/outputs_agent_v3_strategy_smoke/` | 策略冒烟产物（`--smoke --no-llm --strategy "动量"`，trace_id `61961bb3316b`） |
| `agent_v3/agent_v3_run.log` | v3 运行日志（最后一次为策略冒烟） |

## 三层分工图（哪段代码在第几层）

```
组装根  agent_v3/main.py
  │  唯一知道具体类的地方：new OpenAICompatibleClient / RuleModelClient、
  │  JsonlSessionStore、10 个工具、QuantToolCallReviewer、QuantAgentService。
  │  换模型、换存储只改这里。
  ▼
应用层  quant_backend/app/service.py      QuantAgentService
  │  只管循环怎么走：发上下文给模型 → 有工具调用先审核 → 执行 → 结果塞回再发
  │  → 模型调 finish 才结束；最多 12 步（max_steps）；解析失败让模型重出一次，
  │  2 次后走固定顺序兜底；某轮没走完时 ensure_* 按固定顺序补齐。
  │  不知道具体模型是谁（只拿 model_client.generate）、不知道数据存哪（只拿 store）。
  ├─ quant_backend/app/llm.py            LlmCaller
  │    decide / interpret 用的直接调用：与 v2 的 _llm 同格式 trace，
  │    失败返回 None 由调用方回退。
  └─ quant_backend/app/trace.py          TraceWriter
       trace 写出器：记录格式与 v2 的 _trace 一字不改。
  ▼
领域层  quant_backend/domain/
  │  只定义概念：消息（messages.py）、会话（session.py）、工具抽象（tool.py）、
  │  上下文与角色（context.py）、记录（records.py）、因子目录与实验清单（catalog.py）。
  │  不知道模型是谁、数据存哪。换模型、换存储，领域层一行都不用改。
  ▼
适配层  quant_backend/adapters/
   ├─ model_clients.py   OpenAICompatibleClient（翻译 Context↔OpenAI messages+tools）、
   │                      RuleModelClient（无 key 时的确定性替身，按固定顺序出工具调用）
   ├─ jsonl_store.py     JsonlSessionStore（sessions.jsonl，每条消息追加后马上存盘）
   ├─ redis_pgsql_store.py  HybridSessionStore（Redis 热 + TTL + PGSQL 持久，见下节；
   │                      与 JsonlSessionStore 同接口，--session-store redis 切换）
   ├─ quant_engine.py    QuantEngine（全部确定性数值逻辑：取数/因子/训练/预测/决策/
   │                      优化/回测/实验评价/选因子/固定顺序兜底）
   ├─ tools.py           10 个工具类（把引擎方法包成 Tool 的样子）
   └─ report.py          解读 + agent_report.md 写出器
```

### 会话存储：Redis 热 + PGSQL 持久（2026-12-02 新增）

`adapters/redis_pgsql_store.py` 的 `HybridSessionStore`，与 `JsonlSessionStore`
同一个接口（save / get / list_sessions），service 不用改。写：先写 PGSQL（持久化，
全量事实来源），再写 Redis（热数据，带 TTL，默认 4 小时）；读：先读 Redis，命中
直接回，没命中读 PGSQL，命中则回填 Redis 再回；list_sessions 只问 PGSQL。
启动时连不上就报错，不静默回退到 JSONL。

默认仍是 JSONL（`sessions.jsonl`），用 `--session-store redis` 切换；连接走环境变量
`REDIS_URL` / `PGSQL_DSN`（本地默认 redis://localhost:6379/0；PGSQL_DSN 须显式设置，
不设默认密码），TTL 走 `SESSION_TTL_SECONDS`。KV Cache 不在这一层：那是模型服务侧 GPU 显存里的东西，
我们放 Redis 的是会话上下文（消息列表）。
本地开发注意：Redis / PGSQL 是 apt 装在本机的，虚拟机换代后会丢，要重装
（apt-get install -y redis-server postgresql）、重起（redis-server --daemonize yes；
service postgresql start）、重建库和用户（quant_agent），再跑才行。

验证（2026-12-02，`outputs_agent_v3_smoke_redis/`，trace `c8ca8e3c7f69`）：
带真模型（硅基流动 DeepSeek）的冒烟轮，21 次 LLM 调用、回退 0、决策 2/2 全 LLM、
17 次工具调用全走原生；跑完 Redis 和 PGSQL 里各有 3 个会话（setup /
rebalance_2025-08-01 / final），TTL 均已设（约 14091–14253 秒）；新 outdir 里没有
sessions.jsonl。回测长线 9.51%、短线 14.90%——与修法后冒烟的 19.27%/18.10% 不同，
原因是那轮是 --no-llm 规则替身机械 TopN（topn 10/5、无排除），本轮是真 LLM 决策
（topn 5/3、有排除）；引擎数逐项一致（基线 -0.0040/0.0173，histgbr_7 0.0750/0.0652
采用），差在决策层，不在存储。

## 10 个工具表

| 工具 | 入参 | 干什么（确定性实现在 `quant_engine.py`） |
|---|---|---|
| `select_factors`（v3 新增） | `{factors: [因子名...]}` | 按策略从因子目录选 3–10 个因子，供 `train_model` 用；名字不在目录里、数量超限、换因子轮数已满时拒绝 |
| `fetch_data` | `{source}` | 拉取数据：Tushare/缓存取股票池、日线与沪深300基准 |
| `build_factors` | `{}` | 构建因子：动量/波动/换手/size/价值，截面 winsorize+z-score（全量计算，选因子只决定训练用哪几列） |
| `train_model` | `{}` | 训练随机森林：时间顺序切分验证，返回验证指标与特征重要性；策略模式下只用选中因子列训练 |
| `predict_returns` | `{date}` | 预测：某调仓日全部候选股的下月收益预测摘要 |
| `decide_rebalance` | `{scene, date, topn_limit?}` | 某调仓日调仓决策：内部算 snapshot+predict 再调 decide 逻辑（LLM 给 JSON，校验失败回退机械 TopN） |
| `optimize_weights` | `{scene, date}` | 组合优化：用上一步 decide 的持仓调均值-方差优化，失败回退等权并注明 |
| `run_backtest` | `{scene}` | 跑回测并返回指标，不改数字；最多 2 次 |
| `run_experiment` | `{candidate}` | 跑一个候选实验并按固定规则判定采用/丢弃；只能从允许清单选 |
| `finish` | `{}` | 本轮目标已完成，结束本轮；service 在分发/审核前拦截，execute 永不被调用 |

白名单按轮限制（照 v2 的三张表，策略模式 setup 轮前面加 `select_factors`）：
- setup：`[select_factors,] fetch_data, build_factors, train_model, run_experiment, finish`
- 逐调仓日：`[predict_returns, decide_rebalance, optimize_weights, finish]`
- final：`[decide_rebalance, optimize_weights, run_backtest, finish]`

## 与视频架构的对应关系

| 视频（agent_complete.py） | v3（quant_backend） | 说明 |
|---|---|---|
| 领域层：ToolCall/三种消息/Session/Tool/Context/Assistant/ToolCallReviewer | `domain/` 全套 | 一字不改语义照搬；另加 `catalog.py`（因子目录+实验清单）与 `records.py`（三类记录） |
| 应用层：AgentService + ModelSettings | `app/service.py` QuantAgentService | 循环结构照搬；`send_message(session_id, text, allowed_tools, phase, ctx)` 是一轮 ReAct，main.py 用它驱动三轮 |
| 适配层：OpenAICompatibleClient/FakeModelClient/JsonlSessionStore/BashTool/CalculatorTool | `adapters/` | FakeModelClient 换成 RuleModelClient（按固定顺序出工具调用）；工具换成 10 个量化工具；存储照搬 |
| 组装根：`if __name__ == "__main__"` 那一段 | `agent_v3/main.py` | 唯一知道具体类的地方；默认模型改成硅基流动 DeepSeek-V3.2 |

## 与视频不同的两处（及原因）

1. **审核员规则化，不用第二个模型。**
   视频里审核员是第二个模型角色（`ToolCallReviewer.context` 拼审核指令，让模型回
   Decision）。v3 的 `QuantToolCallReviewer.review()` 是确定性规则：`select_factors`
   的因子名不在目录里、或数量不在 3–10 个、或换因子轮数已满，一律拒绝；实验不在
   允许清单或预算已满拒绝；`decide_rebalance` 缺 scene/date 拒绝；`run_backtest`
   超过 2 次拒绝；不在本轮白名单的工具拒绝。拒绝时把“拒绝：原因”当 ToolResult
   塞回会话让模型换办法，不抛异常（视频的原话照搬）。
   原因：量化工具的安全可规则判定，用模型审每步多一次 LLM 调用——实测一次决策
   就要 141–235 秒（2026-11-30 全量 180 秒重跑），太慢且没必要。换成模型审核员的
   接口保留着：service 只调 `reviewer.review()`，把这里换成调模型回 Decision
   的实现即可，循环不用改；`context()` 方法也留着，就是干这个用的。
2. **模型回 JSON 文本也兼容，不只认原生 tool_calls。**
   视频的 `OpenAICompatibleClient.generate()` 只认返回里的 `tool_calls`。v3 先认
   原生 `tool_calls`，没有时再按 v2 的 `extract_json` 解析 `{"thought","tool","args"}`
   文本成一次工具调用，解析不出才当纯文本回。这是为了接 v2 的协议：v2 的 ReAct
   就是让模型只输出 JSON 文本的，硅基流动/efunds 这些网关上的模型未必都走原生
   function calling。另外 v3 保留了 v2 的一条：没调工具的纯文本不算结束，算解析失败
   （`react_parse_fail`，让模型重出一次，2 次后走固定顺序兜底），模型必须显式调
   `finish` 才算一轮做完——视频里“没工具调用就结束”在量化循环里不适用，
   否则模型回一句空话循环就提前断了。

其他与视频/ v2 的小差别（都写在这里，不藏着）：
- `reasoning_effort` 不发：v2 验证过的请求体只有 model/messages/temperature，
  DeepSeek-V3.2 不吃 `reasoning_effort`，不敢多加；`ModelSettings.effort` 先只记在
  设置里、供以后映射。助理 effort 默认 3，审核员 effort 默认 1（视频的原话）。
- 无 key 时启动即报错退出：不带 `--no-llm` 且无 `OPENAI_API_KEY` 时，v3 在 main.py
  里直接退出（exit 2，见验收第 3 条）。v2 是逐调用回退仍出数，容易把规则替身的数
  当成模型跑出来的数；`--no-llm` 才是明确的规则替身模式。
- 报告标题与对照表里的“v2 本次”改成 v3；字段名、数字格式一字不改。默认模式也记一套
  因子尝试（就是基线 7 因子），报告里“因子尝试记录”一节才有内容；但“结果不好”的
  结论句只在策略模式下写（v2 的报告本来就没有这句，见下节）。
- trace 新增一个 kind：`factor_attempt`（因子尝试记录）。其余 kind 名与 v2 一致。

## 策略驱动的因子发现循环（v3 新增）

**策略怎么进来。** CLI 加 `--strategy "策略描述"`（例如 `"动量"`、`"低估值价值股"`、
`"高股息"`）。不传时默认走 v2 的 7 因子行为，默认口径一个字不改。传了之后 setup 轮
白名单前面加 `select_factors`：`select_factors → fetch_data → build_factors →
train_model → run_experiment`；system prompt 里追加策略说明与因子目录。

**因子目录在哪。** `quant_backend/domain/catalog.py` 的 `FACTOR_CATALOG`，23 个因子，
定义逐字取自 `factors.py` 的模块 docstring，只加了“经济含义”一栏；因子本身的计算方式
（`factors.add_raw_factors`）一个字没动。目录同时放进 `select_factors` 的工具描述和
system prompt。模型编造目录里没有的因子名时，审核员先拦一道（返回“未知因子：xxx，
可选：…”），引擎的 `select_factors` 里又校验一道，不许静默造数。
`build_factors` 仍全量计算 23 个因子，`select_factors` 只决定训练用哪几列——
`train_model` 在策略模式下把训练样本投影到选中列，再调 `model.train(features=选中列表)`，
训练代码本身没动。默认模式（不传 `--strategy`）仍走 7 因子基线，口径一个字不改。

| 因子 | 定义 | 经济含义 |
|---|---|---|
| mom20 | 过去 20 个交易日收益率 | 短期动量，越大越好 |
| mom60 | 过去 60 个交易日收益率 | 中期动量，越大越好 |
| vol20 | 过去 20 个交易日日收益率标准差 | 波动率；建模前取负，低波越大越好 |
| turnover | 当日换手率（缺失用过去 20 日均值） | 交易活跃度，越大越好 |
| size | log(总市值)，建模前取负 | 规模；小市值越大越好 |
| value_pe | -log(PE)，PE<=0 或缺失为 NA | 价值：越便宜越大越好 |
| value_pb | -log(PB)，同理 | 价值：越便宜越大越好 |
| mom120 | 过去 120 个交易日收益率 | 长期动量，越大越好 |
| rev20 | -(过去 20 个交易日收益率)，即 -mom20 | 短期反转；与 mom20 完全负相关，单用是反转视角 |
| vol60 | 过去 60 个交易日日收益率标准差 | 长期波动率；建模前取负，低波越大越好 |
| turnover20 | 过去 20 个交易日平均换手率 | 持续交易活跃度，越大越好 |
| amihud | 过去 20 日 \|日收益\|/成交额 均值，建模前取负 | 流动性：冲击成本越低越大越好 |
| maxret20 | 过去 20 个交易日最大单日收益率，建模前取负 | MAX 因子：越没暴涨过越大越好 |
| bias20 | 乖离率：close / 过去 20 日均价 - 1 | 价格相对 20 日均线的位置，越大短期偏强 |
| rsi14 | 14 日 RSI（Wilder，EMA 平滑），建模前取负 | 超买超卖：RSI 越高越超买，取负号后越大越好 |
| quality_roe | 加权 ROE（ROEJQ，%），最新已公告季报 | 盈利质量：ROE 越高越大越好 |
| quality_roa | 总资产净利率（ZZCJLL，%），最新已公告季报 | 盈利质量：ROA 越高越大越好 |
| quality_pm | 销售净利率（XSJLL，%），最新已公告季报 | 盈利质量：净利率越高越大越好 |
| quality_gm | 销售毛利率（XSMLL，%），最新已公告季报 | 盈利质量：毛利率越高越大越好；银行等金融股为 NA |
| growth_rev | 营业总收入同比增长（TOTALOPERATEREVETZ，%），最新已公告季报 | 成长：营收增速越高越大越好 |
| growth_profit | 归母净利润同比增长（PARENTNETPROFITTZ，%），最新已公告季报 | 成长：净利润增速越高越大越好 |
| value_ps | -log(PS_ttm)，PS_ttm = 总市值 / TTM 营收 | 价值：PS 越低（越便宜）越大越好 |
| dividend | TTM 股息率 = 过去 12 个月除权除息的派息之和 / 10 / 调仓日收盘价 | 股息：股息率越高越大越好；窗口内无分红记 0 |

2026-11-30 扩池说明（两步）：第一步从 7 个扩到 15 个，只用缓存里已有的列
（open/high/low/close/volume/amount/pct_chg/turnover_rate/pe/pb/total_mv），没新拉数据，
加了 mom120/rev20/vol60/turnover20/amihud/maxret20/bias20/rsi14；
第二步从 15 个扩到 23 个，新 8 个（质量 ROE/ROA/毛利率/净利率、
成长营收/净利润增速、value_ps、股息率）来自 AkShare 新拉的数据——东财季度财务
（`stock_financial_analysis_indicator_em`，482 只全量，含 NOTICE_DATE 公告日）+
新浪分红事件（`stock_history_dividend_detail`，482 只全量，含除权除息日），
拉取脚本 `akshare_financial_pull.py` / `akshare_dividend_pull.py`，
合并脚本 `akshare_factors_merge.py`，面板存 `data/cache/akshare_factors_panel.parquet`
（482 只 × 15 个调仓日 = 7,230 行；质量/成长覆盖率 99.6%+，毛利率 90.1%——银行无毛利率，
value_ps 98.8%，股息率 99.1%）。口径：质量/成长取 NOTICE_DATE <= 调仓日的最新一期季报；
PS_ttm = 总市值 / 最近 4 个已公告单季营收之和；股息率按除权除息日落在过去 12 个月内算，
都不前视。面板只在调仓日有值，`add_raw_factors` 左连接后按股票 ffill（不 bfill）；
面板文件不存在时这 8 列全为 NA，原有口径不受影响。仍加不了的：分析师预期——没有这个
数据源，这是数据的缺口，不是模型的问题。`factors.py` 里必填集
`CORE_FACTORS` 仍是原来 7 个（快照“缺失即不参与”只看这 7 个），新因子只进输出列，
默认模式的训练集/持仓口径才和以前完全一致；`model.py` 的 `FEATURES` 也仍是 7 个，
策略模式靠 `train(features=选中列表)` 用新因子。

**换因子的判断标准和上限。** 以验证相关系数为唯一标准（固定切分 + 3 折滚动向前，
沿用 v2 的选型口径，与实验采用同一套评价函数）：因子集“不好” =（固定切分与滚动向前
都低于 0.02）或（两项没有同时比基线 RF-7 好 >0.02）。这个判定写死在
`quant_engine.factor_set_is_bad()` 里，不由模型定；模型只决定换不换。
上限：首次选因子不计轮数，之后每换一次计 1 轮，**最多换 2 轮（总共最多 3 套因子集）**，
超了审核员直接拒绝。回测收益仍然绝不参与选因子/选实验，只做报告。
无 LLM 时的固定顺序（RuleModelClient）：策略按关键词映射到因子集
（`catalog.py` 的 `STRATEGY_FACTOR_MAP`：含“动量”→ mom20/mom60/mom120；
含“价值”/“低估值”→ value_pe/value_pb/size；含“低波”/“波动”→ vol20/vol60/maxret20；
含“小市值”→ size/value_pe/value_pb；含“反转”→ rev20/bias20/rsi14；
含“流动性”/“换手”→ turnover/turnover20/amihud；含“趋势”→ mom60/mom120/bias20；
含“质量”→ quality_roe/quality_roa/quality_pm/quality_gm；
含“高股息”/“股息”→ dividend/value_pb/value_pe；
含“成长”→ growth_rev/growth_profit/quality_roe），
没有关键词时用默认 7 因子并在记录里注明。
2026-11-30 拉新数据后，“高股息”“质量”“成长”已映射到专属因子，
旧口径（“目录里没有股息/质量因子、缓存里没有 dv_ratio/ps/财务列”）已作废。
2026-11-30 动量映射由 mom20/mom60/vol20 改为 mom20/mom60/mom120
（纯动量；vol20 是波动不是动量），旧“动量”冒烟数作废，以新映射重跑的为准。

**结果不好时报告怎么写。** 每套因子集都记 `factor_attempts.jsonl`（第几套、因子、
两项验证数、逐月值、是否不好、理由、备注），报告里新增一节“因子尝试记录”。
策略模式下最终一套仍不好时，该节末尾必须明写 **“结果不好”**：写清楚验证相关系数
是多少、换过哪几套因子、为什么不好，并注明“回测收益不参与选因子，下面回测部分的
数字只是报告，不代表因子找到了信号”。不许把差结果写成好结果。
一个小提醒：策略模式下 `model.train()` 会在 stdout 打印它原有的 WARNING
（“以下宣称的因子……已被丢弃”），那是 `model.py` 的“丢列大声报错”逻辑——
列是被 `select_factors` 主动投影掉的，不是数据缺失，别被这句吓到。

## 实验规则（v2 原样保留，写死在代码里；2026-11-30 晚改成“赢过在岗模型”，见 h-2）

候选只能是 `rf_price3 / histgbr_7 / ridge_7 / rf_rank_7 / histgbr_15 / rf_15 / histgbr_23 / rf_23 / histgbr_strategy`
（`*_15` 是 2026-11-30 扩池后加的，全池 15 因子；`*_23` 是同日拉新数据后加的，
全池 23 因子，含 AkShare 质量/成长/PS/股息；`histgbr_strategy` 是同日晚加的动态候选，
HistGBR 训在当前选中的策略因子上，只在策略模式下可用）；
**采用规则：固定切分与 3 折滚动向前都要比当前在岗模型好 >0.02 才采用**——
在岗模型初始是基线 RF-7（默认模式一直是它，规则与改前等价），策略模式训完策略 RF 后
在岗=策略 RF，实验被采用后在岗=该候选；回测收益绝不参与选型；最多 2 个实验。
基线 RF 7 因子：固定切分 -0.0040，3 折滚动向前 0.0173（逐月 [0.0444, 0.0243, -0.0169]），
n_valid=829。换因子循环的判定仍对着基线（见上节），与实验采用规则分开。

## 运行命令

```bash
cd quant-agent-repro
# 默认冒烟（已跑通）：仅 2025-08 单月、TopN 减半，不调 LLM
.venv/bin/python agent_v3/main.py --smoke --no-llm --outdir outputs_agent_v3_smoke
# 策略冒烟（已跑通）：策略“动量”，无 LLM 走固定顺序选动量因子
.venv/bin/python agent_v3/main.py --smoke --no-llm --strategy "动量" --outdir outputs_agent_v3_strategy_smoke
# 实验代码验证（与 v2 同钩子）：不经 LLM 直接跑指定实验，最多 2 个
.venv/bin/python agent_v3/main.py --smoke --no-llm --experiments rf_rank_7,histgbr_7 --outdir outputs_agent_v3_expcheck
# 全量 LLM 版（未跑，需 key；key 只从环境变量读，不写进任何文件）：
#   默认走硅基流动：OPENAI_BASE_URL 默认 https://api.siliconflow.cn/v1，
#   LLM_MODEL 默认 deepseek-ai/DeepSeek-V3.2；均可被环境变量覆盖。
#   2026-11-30 用户已把硅基流动的 key 存进保险库（custom.siliconflow），
#   下次跑从保险库取，不要再让他贴 key。
TUSHARE_DAILY_FILE=daily_tushare_filled.parquet \
  .venv/bin/python agent_v3/main.py --outdir outputs_agent_v3_full
```

数据口径：默认读补全版缓存 `data/cache/daily_tushare_filled.parquet`（153,948 行，
与 v1 全量同一份数据），缓存命中直接读，**绝不新拉 Tushare**。
`--smoke` 只改回测窗口与 TopN，不改数据文件。输出默认 `outputs_agent_v3/`，
不碰 v2 的输出目录。

## 冒烟核对结果

### a. 默认冒烟（`--smoke --no-llm`，2025-08 单月，trace_id `805aae6367d6`，32 秒）

| 指标 | v2 冒烟 | v3 冒烟 | 对得上？ |
|---|---|---|---|
| 长线总收益 | 19.27% | 19.27% | ✓ |
| 短线总收益 | 18.10% | 18.10% | ✓ |
| 基准收益 | 10.90% | 10.90% | ✓ |
| 超额（长/短） | 8.37% / 7.20% | 8.37% / 7.20% | ✓ |
| 夏普（长/短） | 9.31 / 7.85 | 9.31 / 7.85 | ✓ |
| 回撤（长/短） | -1.71% / -1.94% | -1.71% / -1.94% | ✓ |
| 验证相关系数 | -0.004046212781981682 | -0.004046212781981682 | ✓ |
| LLM 调用 / 回退 | 0 次 / 15 次 | 0 次 / 15 次 | ✓ |
| 大模型决策 | 0/2 | 0/2 | ✓ |
| 回测调用 | 1 次 | 1 次 | ✓ |

trace 逐项：v2 共 27 行 `{llm_skip: 15, tool_call: 8, react_finish: 3, backtest_done: 1}`；
v3 共 28 行， kinds 完全相同，只多 1 行新增的 `factor_attempt`（默认模式记的
基线 7 因子那一套）。`decisions.jsonl` 与 v2 逐字节一致；`nav_long.csv` /
`nav_short.csv` 逐字节一致。
两处 1e-15 量级的浮点尾差已核实是 v2 自身就有的 run-to-run 抖动，不是重构改出来的：
`experiments.jsonl` 的固定切分 v2 原始是 -0.004046212781981696，v3 是
-0.004046212781981686，而把 v2 自己重跑一遍得到的是 -0.004046212781981689，
`holdings.csv` 的 pred 列同理（随机森林 `n_jobs=-1` 并行求和的顺序抖动）。
四舍五入到 4 位小数后全部一致，持仓选择与权重一个没变。

### b. 策略冒烟（`--smoke --no-llm --strategy "动量"`，trace_id `a00c4dff58cb`，约 30 秒）

- 固定顺序走通：`select_factors` 选了 `mom20/mom60/mom120`（策略含关键词“动量”的
  确定性映射；2026-11-30 扩池后由 mom20/mom60/vol20 改为纯动量三因子，
  旧数固定 -0.0253、滚动 -0.0285 作废）→ 取数 → 建因子 → 训练 → 决策 → 优化 →
  回测 → 报告，全程退出码 0。
- 因子尝试 1 套：固定切分 0.0137、滚动向前 -0.0329（逐月 [-0.1404, 0.038, 0.0036]），
  两项都低于 0.02 且没比基线好 >0.02，判不好；报告“因子尝试记录”一节末尾明写
  **“结果不好”**，写清了验证数、换过的因子集与原因（见 `factor_attempts.jsonl`）。
- 回测数字（只做报告，不代表因子有效）：长线 2.72%/超额 -8.18%/夏普 1.53/回撤 -3.80%，
  短线 -2.55%/超额 -13.45%/夏普 -1.14/回撤 -5.31%。长线比默认冒烟低是因子集换了，
  不是口径变了。
- trace：`{llm_skip: 16, tool_call: 9, factor_attempt: 1, react_finish: 3, backtest_done: 1}`，
  比默认冒烟多 1 次 llm_skip 与 1 次 tool_call，正好是多出来的 `select_factors` 那一步。

### c. 三策略对照冒烟（2026-11-30 扩池后，`--smoke --no-llm`，各约 30 秒）

用户要求：不同策略要选出不同因子、跑出不同数据。规则替身（无 LLM）下三套映射各跑一轮：

| 策略 | 因子集 | 固定切分 | 滚动向前（逐月） | 判定 | 冒烟回测长线 / 短线 |
|---|---|---|---|---|---|
| 动量 | mom20/mom60/mom120 | 0.0137 | -0.0329（[-0.1404, 0.038, 0.0036]） | 结果不好 | 2.72% / -2.55% |
| 反转 | rev20/bias20/rsi14 | 0.0359 | 0.0728（[0.0622, 0.0953, 0.0609]） | 验证通过 | 9.24% / 5.97% |
| 低估值价值股 | value_pe/value_pb/size | 0.0297 | 0.0502（[0.0381, 0.0895, 0.023]） | 验证通过 | 7.87% / 11.47% |

三套的因子集、验证数、回测数全都不一样，策略确实能驱动出不同结果。
但“验证通过”只是代码的机械判定：3 折滚动每折只有一个月的样本，固定切分标准误
约 0.032，0.036/0.073 这个量级顶多算“有点意思”，不能当成找到信号；而且冒烟回测
只有 2025-08 单月、决策 0/2 全是机械回退 TopN，数字只证明组合不一样，不证明策略赚钱。
反转、价值这两套值得下一步用 LLM 跑全量（3 个月回测、模型自己决策）再看。
输出目录：`outputs_agent_v3_strat_mom15/`（trace `a00c4dff58cb`）、
`outputs_agent_v3_strat_rev15/`（trace `b1bf878c9b92`）、
`outputs_agent_v3_strat_val15/`（trace `8f887d79a276`）。
扩池回归：默认冒烟重跑（`outputs_agent_v3_smoke15/`，trace `6eb08f9b43c1`）
长线 19.27%/短线 18.10%，与扩池前逐项一致，基线没动。

### c-2. 新数据三策略对照冒烟（2026-11-30 拉新数据后，`--smoke --no-llm`，各约 30 秒）

拉完东财财务 + 新浪分红后，新 8 个因子进目录，质量/高股息/成长三套映射各跑一轮：

| 策略 | 因子集 | 固定切分 | 滚动向前（逐月） | 判定 | 冒烟回测长线 / 短线 |
|---|---|---|---|---|---|
| 质量 | quality_roe/quality_roa/quality_pm/quality_gm | 0.0125 | -0.0160（[-0.1129, 0.0837, -0.0187]） | 结果不好 | 18.37% / 18.01% |
| 高股息 | dividend/value_pb/value_pe | -0.0111 | -0.0309（[-0.0837, 0.0364, -0.0455]） | 结果不好 | 20.33% / 21.98% |
| 成长 | growth_rev/growth_profit/quality_roe | -0.0226 | -0.0402（[-0.0703, 0.0575, -0.1079]） | 结果不好 | 29.69% / 29.83% |

三套验证全是“结果不好”：固定切分与滚动向前都没过 0.02、都没比基线好 >0.02。
尤其注意成长那套：冒烟回测 29.69%/29.83% 看着很能打，但它只是 2025-08 单月、
决策 0/2 全是机械回退 TopN 的数；当月沪深 300 基准本身就涨了 10.90%，是强行情月，
而成长因子选出的持仓 Top5 全是科创板（688449/688772/688599/600111/688522），
等于搭上了当月科创的行情，不是因子找到了信号。验证相关系数（固定 -0.0226、
滚动 -0.0402，比基线还差）才是判断因子有没有预测力的口径，按这个口径三套都不行。
输出目录：`outputs_agent_v3_strat_qual23/`（trace `172fae7c794e`）、
`outputs_agent_v3_strat_div23/`（trace `b60fe0c60460`）、
`outputs_agent_v3_strat_growth23/`（trace `6ecd15d9b4ab`）。
拉新数据回归：默认冒烟重跑（`outputs_agent_v3_smoke23/`，trace `00d7047e9a38`）
长线 19.27%/短线 18.10%，与 15 因子扩池前逐项一致，基线没动。

### c. 无 key 时的报错（验收第 3 条）

`--smoke` 不带 `--no-llm` 且无 `OPENAI_API_KEY` 时，启动即报错退出，
退出码 2，信息：“未设置 OPENAI_API_KEY。不带 --no-llm 需要真模型 key；
无 key 请加 --no-llm 走规则替身（RuleModelClient），不要静默用假模型出数。”
不生成任何输出目录、不出数。

### d. 审核员规则单测（9 条，全过）

未知因子（`dividend_yield`）→ 拒绝并列出可选目录；因子 2 个 → 拒绝（须 3–10 个）；
换满 2 轮再换 → 拒绝；正常选因子 → 通过；实验名不在清单 → 拒绝；实验预算用完 →
拒绝；`decide_rebalance` 缺 date/scene → 拒绝；回测满 2 次 → 拒绝，未满 → 通过；
白名单外的工具（如 `bash`）→ 拒绝。

### e. 全量 LLM 版（2026-11-30 17:20–17:27，硅基流动 DeepSeek-V3.2，保险库凭证 custom.siliconflow，trace_id `dcf37f10e111`，约 7 分钟，产物 `outputs_agent_v3_full/`）

- LLM 调用 37 次、回退 0 次；**调仓决策 6 次全部由大模型做（6/6，第一次）**：长线 06-03（topn 15、排掉 5 只、ra 6.0）、短线 06-03（topn 5、排掉 5 只、ra 7.0）、长线 07-01（topn 15、排掉 8 只、ra 6.0）、短线 07-01（topn 10、排掉 8 只、ra 6.0）、长线 08-01（topn 20、排掉 5 只、ra 6.0）、短线 08-01（topn 10、排掉 4 只、ra 6.0）。6 次决策每次只花 10–14 秒（glm 网关上要 141–235 秒）。
- 实验：rf_price3 被拒（固定 -0.0253、滚动 -0.0285），histgbr_7 采用（固定 0.0750、滚动 0.0652），与 v2 两轮全量一致。
- 结果：长线 22.21%/超额 5.47%/夏普 3.85/回撤 -5.14%，短线 25.48%/超额 8.74%/夏普 3.79/回撤 -5.34%。对照：v2 全量 60 秒版（glm，决策 0/6）21.93%/22.86%；v2 全量 180 秒版（glm，决策 3/6）22.07%/23.09%；v1 全量（DeepSeek，决策 5/6）37.24%/45.27%。v3 短线比 v2 两轮都高、长线基本持平，但回撤比 v2 180 秒版差（-5.14%/-5.34% 对 -3.27%/-3.49%），仍低于 v1——不是同口径对照，别说成谁比谁强。
- 调用路径核实（2026-11-30 更正）：本轮 trace 只记了归一化后的 text + tool_calls，
  没记原始返回走的是原生还是 JSON 文本，所以“29 次走 JSON 文本”这个说法不成立，
  噜噜之前是按错的办法数的，收回。单独探针（/tmp/probe_native.py）已验证：
  同样的新提示词 + 同样的客户端，DeepSeek-V3.2 在硅基流动上回的是原生 tool_calls
  （tool_choice auto 和强制都回了）。v3 已加 `via` 字段（`domain/messages.py` 的
  AssistantMessage.via，generate() 里 native/json_text/text 三档，记进 trace 的
  llm_call），见下面 f 节的验证结果。
- 中间有 3 次工具报错，都被循环接住恢复了，不影响最终 6 次决策：2 次 `decide_rebalance` 报 HistGBR 0 样本（模型某次传参后无可用样本），1 次 `optimize_weights` 被模型拿 2024-01-15 这个回测窗口外的日期调、工具直接拒绝。最终 6 次决策的日期全是 3 个正确调仓日。
- 解读核对：长线解读大体靠谱；短线解读里“换手率 83.33% 较高，可能产生显著交易成本（未在收益中体现）”是错的——回测里单边 0.15% 成本是扣过的，报告头里也写明了，只是解读用的上下文里没传成本字段，别引用那句。特征重要性为 None 是实的（HistGBR 没有）。

### f. 原生工具调用验证（2026-11-30 17:38–17:59，硅基流动 DeepSeek-V3.2，保险库凭证 custom.siliconflow）

- 改造：`main.py` 的 SYSTEM_PROMPT 改成“直接调用提供的工具，不要只回文字、不要输出 JSON 文本”；新增 FinishTool 并注册进工具字典（原生调用只能调清单里的工具，finish 不进清单就调不到）；`service.py` 的 PARSE_FAIL_HINT 改原生口径；JSON 文本兼容保留作兜底。`model_clients.py` 的 generate() 本来就原生分支在前、JSON 兼容在后，未动。
- 第一轮（`outputs_agent_v3_full_native/`，trace_id `b736d12ba79e`，约 8 分钟）：LLM 调用 36 次、回退 0 次，决策 5/6（短线 06-03 模型想 topn=0 空仓被校验拒绝、回退机械 TopN，和 v1 那次一样）；长线 22.69%/超额 5.96%/夏普 3.97/回撤 -4.44%，短线 25.80%/超额 9.06%/夏普 4.22/回撤 -5.34%。这一轮的 trace 仍没记 via，所以分支比例未核实。
- 验证轮（`outputs_agent_v3_full_native2/`，trace_id `82ff42403df4`，约 8 分钟）：**30 次 ReAct 调用全部走原生 tool_calls，JSON 文本 0 次**（trace 的 llm_call 按 via 统计：native 30；另 9 次是 decide/interpret 的 `chat()` 文本路径，不走 generate()，没有 via）。LLM 调用 39 次、回退 0 次，决策 6/7（7 次里含 1 次 2024-12-31 的初始持仓决策；短线 06-03 仍是 topn=0 回退机械 TopN）；长线 22.78%/超额 6.05%/夏普 3.67/回撤 -5.41%，短线 22.58%/超额 5.84%/夏普 3.99/回撤 -5.76%。两轮短线差 3 个点是模型每次决策不完全一样（长线 06-03 topn 15 对 5、长线 08-01 topn 20 对 15），不是口径变了。
- 中间插曲：验证轮第一次跑到 3 分半钟被运行环境重启打断（只剩 14/14 原生、3 次决策的半成品 trace，无报告），已用同一 outdir 完整重跑一遍，上面是重跑的数。

### g. 自主模式 `--autonomous`（2026-11-30 18:24–18:32，硅基流动 DeepSeek-V3.2，trace_id `4417d6b7a47b`，约 8 分钟，产物 `outputs_agent_v3_full_auto/`）

- 改了什么（默认模式一行不动）：`main.py` 加 `--autonomous`；一个 48 步开放循环代替三段式，10 个量化工具 + `update_plan` + `record_lesson` 一次全给，不再按阶段分白名单；每轮状态提醒（计划 + 清单 + 剩余预算，每 8 步换成反思提醒）；`decide` 校验失败时多给 2 次带错误反馈的重出机会（`engine.autonomous` 开关，默认模式保持一次就回退）；跨轮教训本 `agent_v3/lessons.md`，跑前读进目标，跑中可调 `record_lesson` 追加。循环、审核员、数值逻辑都没动；跑完模型漏掉的调仓日/回测仍按固定顺序补齐，保证报告口径与默认模式一致。
- 结果：LLM 调用 42 次、回退 0 次，**34 次 ReAct 调用全走原生 tool_calls，JSON 文本 0 次**；决策 6/6（无回退）；实验 rf_price3 被拒、histgbr_7 采用，与之前各轮一致；计划 13 步，`update_plan` 调了 14 次；`record_lesson` 一次没调，本轮新教训 0 条。
- **长短场景坍缩（本轮最值得说的发现）**：模型给 long 和 short 完全相同的决策——6 次 topn 全是 10、每对排除同一批代码，long 一次都没用 Top20 的空间。`holdings.csv` 里 long 和 short 的（日期、代码、权重）集合完全相同，`nav_long.csv` 与 `nav_short.csv` 字节一致。长线 25.80% 不是长线变好了，是长线被模型做成了短线；场景差异目前只靠 `topn_limit` 上限约束，不靠模型推理。
- 短线组合与第一轮原生全量字节一致：同一批预测下模型排除选择稳定——07-01、08-01 两轮排除的代码集合完全相同；06-03 那 5 个排除项不在 pred 前 10 里，所以回退版（无排除、topn 10）和排除版选出同一组。
- topn=0 本轮没再犯（0 次 `decide_retry`、0 次回退），但不能证明是教训本的功劳，只说没再犯。反思提醒 4 次，只有训完基线那次有实质回顾（“验证相关系数 -0.004，接近 0，该选实验了”），其余 3 次只是计划打卡。
- 冒烟：`--autonomous --smoke --no-llm` 跑通，数字与默认冒烟完全一致（19.27%/18.10%），确定性引擎没动着。

### h. 策略全量 LLM 版（2026-11-30 19:42–20:02，硅基流动 DeepSeek-V3.2，保险库凭证 custom.siliconflow）

反转、价值是机械验证门里仅有的两套“验证通过”，各跑一轮全量（3 个月回测、模型自己决策）：

**反转**（`outputs_agent_v3_full_rev23/`，trace `f55353f0f679`，约 9 分钟）：
- LLM 调用 41 次、工具回退 0 次；决策 7/8——06-03 短线模型又给 topn=0 被校验拒绝、回退机械 TopN（topn=0 第四次出现：v1、全量原生轮、原生验证轮、本轮；教训本只在自主模式进提示词，默认模式仍会犯）。
- 模型自选 9 个因子（rev20/rsi14/maxret20/vol20/vol60/turnover/size/value_pe/value_pb），RF 验证固定切分 0.0456、滚动向前 0.0545（逐月 [0.0628, 0.0578, 0.0429]），**通过验证门**——全量里第一次有模型自选的因子集通过。但 0.0456 只约 1.4 倍标准误（固定切分标准误约 0.032），仍是“有点意思”级别，不是找到信号。
- 实验：rf_price3 被拒（-0.0253/-0.0285），histgbr_7 采用（0.0750/0.0652），与之前各轮一致。
- 回测：长线 21.25%/超额 4.51%/夏普 3.88/回撤 -3.87%，短线 25.80%/超额 9.06%/夏普 4.22/回撤 -5.34%，基准 16.74%。报告自己写了警示：回测仅 64 天、单边上涨环境，高夏普低回撤可能受市场环境影响。

**低估值价值股**（`outputs_agent_v3_full_val23/`，trace `159a995693e5`，约 9 分钟）：
- LLM 调用 43 次、工具回退 0 次；决策 6/7——06-03 长线模型又给 topn=0 回退机械 TopN。
- 模型换了 3 套因子（上限 2 轮用满），三套都用了新拉的因子（value_ps、dividend、quality_roe/roa/pm），但全是结果不好：(-0.0131/-0.0084)、(0.0054/-0.0129)、(0.0019/-0.0127)。报告“因子尝试记录”一节末尾明写**“结果不好”**，机制按预期工作。
- 实验：同反转轮（rf_price3 被拒，histgbr_7 采用）。
- 回测：长线 21.54%/超额 4.80%/夏普 3.90/回撤 -3.31%，短线 25.48%/超额 8.74%/夏普 3.79/回撤 -5.34%，基准 16.74%。

**本轮最重要的发现——策略因子与最终预测是脱钩的（已核实）：**
两轮报告都写“采用模型：histgbr_7（基线 RF-7）”；决策理由里引的验证相关系数 0.075 也是 histgbr_7 的固定切分值。`tool_train_model` 里因子集的验证是用 RF 在选中因子上训的（`_evaluate_feats(feats, "rf", "raw", ...)`），但 `run_experiment` 采用后，`state["model"]` 被换成 histgbr_7（7 个基线因子），最终预测、决策、回测全走它。证据：两轮 08-01 长线持仓 20 只完全相同、07-01 短线 10 只完全相同；两轮回测的差别只来自决策层面的不同（topn 取值、排除项、两次 topn=0 回退各落在一个不同的场景上），不来自因子集。
所以：**反转那套“验证通过”只说明这 9 个因子经 RF 验证有点预测力，它没有进最终预测；两轮回测的 21%–26% 是 histgbr_7 + 模型决策在牛市里的数，不是反转/价值因子的功劳。** 面试里不能说“反转策略赚了 21%”，要说“反转因子集验证通过（0.046/0.055），但最终预测模型仍是 histgbr_7，这是当前实现的一个缺口”。下一步的修法：实验候选里加上按选中因子集训的模型（例如 histgbr_9 用这 9 个因子），让验证通过的因子集真正进预测；或者把 train_model 训出的 RF 直接作为候选之一。
附带：两轮决策理由里模型反复写“相关系数 0.075，预测能力有限/较弱”，confidence 全是 low——模型自己也在说信号弱，这句可以引用。

### h-2. 脱钩修法与验证（2026-11-30 20:20–20:40，用户拍板“照按你说的改”，基线保持 RF-7）

修法两处（`quant_engine.py` + `catalog.py` + `context.py`，其余不动）：
① 动态候选 `histgbr_strategy`：HistGBR 训在当前选中的策略因子上（`ALLOWED_EXPERIMENTS` 里 `feats=None`，评价时按 `selected_factors` 解析；审核员没选因子时直接拒绝；引擎没因子时记 experiment_fail，不崩）。
② 采用规则从“两项都比基线好 >0.02”改成“两项都比**当前在岗模型**好 >0.02”：`engine.incumbent`（{name, fixed_corr, wf_mean}）初始=基线，策略模式训完策略 RF 后在岗=策略 RF（`adopted_model` 同步改成 `rf_strategy`），实验被采用后在岗=该候选。默认模式在岗一直是基线，规则与改前等价；换因子判定仍对着基线，不动。
附带小修：`RunExperimentTool` 的 description 候选名单从 4 个补到 9 个（旧名单就是各轮全量里 `*_15`/`*_23` 从没被试过的原因之一）；main.py 默认/自主两处 setup 提示词同步补全，并在策略模式下明示可试 `histgbr_strategy`；decide 主提示词加了“topn 须是 1 到上限之间的整数，topn=0 无效”（原来只写“不得超过上限”没写下限，默认模式因此反复犯 topn=0）。
基线没换成沪深 300：算过，“只猜大盘”基线在现有口径下固定切分 0.1641、滚动算不出来（同月内大盘预测对所有股票是同一个数，无选股信息），采用永远通不过；“跑赢大盘”继续只在回测报告里看超额收益。

验证（先规则替身、再 LLM 全量）：
- 默认冒烟重跑（`outputs_agent_v3_smoke23_fix/`，trace `50cbf8f10b0f`）：长线 19.27%/短线 18.10%，与改前一字没变。
- 规则替身钩子（`outputs_agent_v3_hook_fix/`，`--strategy "反转" --experiments histgbr_strategy,histgbr_7`）：反转默认 3 因子 RF 成在岗（0.0359/0.0728）；histgbr_strategy（0.0163/0.0772）与 histgbr_7（0.0750/0.0652）都被拒——旧规则下 histgbr_7 会被采用；最终模型就是策略 RF，脱钩在规则层面没了。
- **反转全量 LLM 版（2026-11-30 20:30–20:40，硅基流动 DeepSeek-V3.2，trace `93c4a11595c1`，约 10 分钟，产物 `outputs_agent_v3_full_rev23b/`）**：LLM 调用 44 次（34 次 ReAct 全走原生，JSON 文本 0 次；另 10 次 decide/interpret 文本路径）、回退 0 次；决策 **8/8 全由 LLM 做，topn=0 一次没出现**（topn 5/5/15/5/15/5/5/10，含 2024-12-31 两期初始决策）；回测调用 2 次，两轮数字完全相同（21.16%/33.13%），无样本内调整失真。
- 模型第一套自选因子 [rev20, rsi14, maxret20, bias20, vol20, amihud, turnover] 验证不好（-0.0135/-0.0011），换了一轮；第二套 [rev20, rsi14, maxret20, vol20, amihud, turnover20, size, value_pe] 验证通过（固定 0.0236、滚动 0.0443，逐月 [0.0544, 0.0667, 0.0117]）——比上轮反转那套（0.0456/0.0545）弱，仍是约 0.7–1.4 倍标准误，机械判定通过，不是找到信号。
- 实验 2 个全被拒：模型**试了 histgbr_strategy**（固定 0.0014、滚动 0.0588，对着在岗 rf_strategy 0.0236/0.0443，两项都没好 >0.02）；rf_15（-0.0379/-0.0049）也被拒。**最终采用模型：rf_strategy**——策略因子训出的 RF 就是最终预测模型，特征重要性 rev20 0.175、size 0.148、rsi14 0.145，脱钩已闭合。
- 回测：长线 21.16%/超额 4.43%/夏普 2.89/回撤 -6.70%，短线 33.13%/超额 16.39%/夏普 4.21/回撤 -6.44%，基准 16.74%。短线 33.13% 高于上轮反转的 25.80%，但**不是信号变好**：短线每期只持 5 只（各 20%），全是科创/创业板（688126、301269、688063、688017、688728 等），验证相关系数仍只有 0.024，收益差别是持仓集中 + 牛市窗口的差别，报告对照表也只写“决策/模型不同”。

## 已知局限（沿用 v2 的 5 条，重构没动数值逻辑，所以一条都没消除）

1. ReAct 的 LLM 分支已由全量验证，**原生 tool_calls 已验证：2026-11-30 验证轮 30 次 ReAct 调用全走原生，
   JSON 文本 0 次**（trace 的 llm_call 按 `via` 统计；见 f 节）。decide / interpret 用 `chat()` 文本路径，已验证。
2. 实验采用规则偏弱（3 折滚动向前月数太少，均值噪声大；“好 >0.02”在 3 折下证据很弱）。
3. 实验是顺序覆盖，不是多臂比较；预算只有 2 个。
4. decide 提示词里模型验证相关系数取自当前采用模型的固定切分值，不是每次重算；
   调仓决策仍是逐月独立的，没有跨月记忆（除上一期持仓外）。
5. 最终阶段的回测后调整是样本内调整，报告里已标注；不要把它讲成样本外改进。
6. （v3 新增，2026-11-30 已扩到 23 个）因子目录已补齐股息/分红、质量、PS、成长
   （东财财务 + 新浪分红，见上）；仍没有分析师预期这类因子。新 8 个因子是季度频
   （财报季才更新），月频快照之间靠 ffill，公告日到调仓日之间新公告的财报要等下个
   调仓日才进快照——这是设计（与调仓节奏一致），不是 bug。换因子上限 2 轮是硬编码，
   没做自适应预算。
7. （自主模式新增）模型不区分 long/short 场景：自主轮 6 次决策 topn 全给 10、
   排除同一批，长线组合与短线完全相同；场景差异只靠 topn_limit 上限约束，
   不靠模型推理。反思提醒多半只起计划打卡作用，record_lesson 本轮一次没调，
   跨轮教训本目前是只读的。
8. （2026-11-30 策略全量轮发现，**同日晚已修，见 h-2**）~~策略因子与最终预测脱钩~~：修法是动态候选
   `histgbr_strategy` + 采用规则改成“赢过当前在岗模型”；反转全量验证轮（`outputs_agent_v3_full_rev23b/`）
   最终采用模型就是策略 RF（`rf_strategy`），脱钩已闭合。旧口径留档：修前策略因子集只参与
   验证把关，`run_experiment` 采用后最终预测走的是 histgbr_7（7 个基线因子）。
   另：topn=0 在默认模式仍会犯（反转/价值全量轮各一次）——**同日晚已修**：decide 主提示词
   加了下限提醒，验证轮 8/8 决策 topn=0 一次没出现。

## 90 秒面试讲法（按自主模式讲，每点都能在代码里指出来）

> 这个项目我现在是按自主模式讲的：一个开放循环，没有分阶段流程，模型自己写计划、自己定顺序，什么时候实验、什么时候回测、什么时候 finish，自己决定。循环还是老样子：发上下文给模型，有工具调用先审核，执行完结果塞回去再发，直到模型调 finish 才结束；每轮开头注入状态提醒，计划、完成清单、剩余预算都在里面，每 8 步换成反思提醒，让它对照计划回顾卡点。这段在 `app/service.py` 的 `send_message` 和 `app/autonomous.py` 里。
> 代码分了三层：领域层只定义概念，消息、会话、工具抽象都在 `domain/` 里，不知道模型是谁；应用层只管循环怎么走，不知道具体模型和存储；适配层把外部东西翻译进来，模型客户端、会话存盘、12 个工具都在 `adapters/` 里，10 个量化工具加 update_plan 和 record_lesson；组装根 `main.py` 是唯一知道具体类的地方，换模型只改那里。
> 审核那步我没用第二个模型，改成了确定性规则——`domain/context.py` 里的 QuantToolCallReviewer，因子名不在目录里、实验不在清单里、回测超 2 次都直接拒绝，拒绝了把原因塞回去让模型换办法，不抛异常；因为量化工具的安全可规则判定，用模型审每步多一次调用，实测一次决策就要两三分钟，太慢了。
> 工具调用走原生 function calling，JSON 文本只当兜底。自主那轮跑下来 34 次调用全是原生，一次 JSON 文本都没走，trace 里每条调用都记了走的哪条路。
> 计划是模型自己写的，13 步，开头写了一次，之后按步骤打勾走完，文字本身没改过——实话实说，规划这块它还只是照清单走，没做到动态调整。长短场景也暴露了一个问题：6 次决策 topn 全给 10，排除同一批，长线和短线做了完全相同的决策，场景差异它没分出来，只靠上限在约束。
> 记忆做了个教训本，模型能调 record_lesson 往里写，跑前读进目标，下一轮接着用；但那轮一次没调，闭环还没跑通过，机制在、正在接通。
> 策略因子那块后加的：用户说一句“反转”，select_factors 就从 23 个因子的目录里选，拿验证相关系数判断好不好，不好最多换两轮。原来有个脱钩，策略因子只参与验证把关，最终预测还是 histgbr_7；后来修了两处，加了动态候选 histgbr_strategy，HistGBR 直接训在选中的策略因子上，采用规则改成挑战者必须赢过当前在岗的模型。重跑了一轮反转全量，模型试了 histgbr_strategy，没赢过策略 RF，最后采用的模型就是策略 RF 本身，脱钩闭合了；但验证相关系数还是只有 0.024，回测长线 21%、短线 33% 是牛市窗口的数，我没把它当成信号。
> 每条消息马上存盘：热数据放 Redis（TTL 4 小时），同时落 PGSQL 持久化，读不到再从 PGSQL 回填；每轮一个会话，断了也能从 trace 和会话记录里复盘。
