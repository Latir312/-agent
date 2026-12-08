"""领域层：量化目录——因子目录与实验允许清单。

这些是写死在代码里的规则，不由 LLM 定（v2 的原话，v3 原样保留）。
因子定义逐字取自 factors.py 的模块 docstring，只加了“经济含义”一栏；
因子本身的计算方式（factors.add_raw_factors）一个字没动。
"""
from __future__ import annotations

# 因子目录：目前 factors.py 能算的就这 23 个。模型只能从这里选，
# 编造目录外的名字时工具要拒绝并返回“未知因子：xxx，可选：...”，不许静默造数。
FACTOR_CATALOG = [
    {"name": "mom20", "definition": "过去 20 个交易日收益率 close/close.shift(20)-1",
     "meaning": "短期动量/趋势：过去 20 日涨得多，越大越好", "group": "动量"},
    {"name": "mom60", "definition": "过去 60 个交易日收益率",
     "meaning": "中期动量/趋势：过去 60 日涨得多，越大越好", "group": "动量"},
    {"name": "vol20", "definition": "过去 20 个交易日日收益率标准差",
     "meaning": "波动率；建模前取负号，低波动越大越好", "group": "波动"},
    {"name": "turnover", "definition": "当日换手率，缺失用过去 20 日均值",
     "meaning": "交易活跃度/流动性：换手越高，越大越好", "group": "流动性"},
    {"name": "size", "definition": "log(总市值)，建模前取负号",
     "meaning": "规模；小市值越大越好（A 股常见小市值效应）", "group": "规模"},
    {"name": "value_pe", "definition": "-log(PE)，PE<=0 或缺失为 NA",
     "meaning": "价值：越便宜越大越好", "group": "价值"},
    {"name": "value_pb", "definition": "-log(PB)，同理",
     "meaning": "价值：越便宜越大越好", "group": "价值"},
    {"name": "mom120", "definition": "过去 120 个交易日收益率",
     "meaning": "长期动量/趋势：过去 120 日涨得多，越大越好", "group": "动量"},
    {"name": "rev20", "definition": "-(过去 20 个交易日收益率)，即 -mom20",
     "meaning": "短期反转：过去 20 日跌得多，越大越好；与 mom20 完全负相关，"
                "单用是反转视角，与 mom20 同用不增加信息", "group": "反转"},
    {"name": "vol60", "definition": "过去 60 个交易日日收益率标准差",
     "meaning": "长期波动率；建模前取负号，低波动越大越好", "group": "波动"},
    {"name": "turnover20", "definition": "过去 20 个交易日平均换手率",
     "meaning": "持续交易活跃度：20 日平均换手越高，越大越好", "group": "流动性"},
    {"name": "amihud", "definition": "Amihud 非流动性：过去 20 日 |日收益|/成交额 的均值，建模前取负号",
     "meaning": "流动性：冲击成本越低（流动性越好），越大越好", "group": "流动性"},
    {"name": "maxret20", "definition": "过去 20 个交易日最大单日收益率，建模前取负号",
     "meaning": "MAX 因子：单日暴涨过的股票未来收益偏低，取负号后越没暴涨过越大越好",
     "group": "波动"},
    {"name": "bias20", "definition": "乖离率：close / 过去 20 日均价 - 1",
     "meaning": "价格相对 20 日均线的位置，越大表示短期偏强", "group": "技术"},
    {"name": "rsi14", "definition": "14 日 RSI（Wilder，EMA 平滑），建模前取负号",
     "meaning": "超买超卖：RSI 越高越超买，取负号后低 RSI 越大越好（反转视角）",
     "group": "技术"},
    {"name": "quality_roe", "definition": "加权 ROE（ROEJQ，%），最新已公告季报",
     "meaning": "盈利质量：ROE 越高越大越好", "group": "质量"},
    {"name": "quality_roa", "definition": "总资产净利率（ZZCJLL，%），最新已公告季报",
     "meaning": "盈利质量：ROA 越高越大越好", "group": "质量"},
    {"name": "quality_pm", "definition": "销售净利率（XSJLL，%），最新已公告季报",
     "meaning": "盈利质量：净利率越高越大越好", "group": "质量"},
    {"name": "quality_gm", "definition": "销售毛利率（XSMLL，%），最新已公告季报",
     "meaning": "盈利质量：毛利率越高越大越好；银行等金融股为 NA", "group": "质量"},
    {"name": "growth_rev", "definition": "营业总收入同比增长（TOTALOPERATEREVETZ，%），最新已公告季报",
     "meaning": "成长：营收增速越高越大越好", "group": "成长"},
    {"name": "growth_profit", "definition": "归母净利润同比增长（PARENTNETPROFITTZ，%），最新已公告季报",
     "meaning": "成长：净利润增速越高越大越好", "group": "成长"},
    {"name": "value_ps", "definition": "-log(PS_ttm)，PS_ttm = 总市值 / TTM 营收",
     "meaning": "价值：PS 越低（越便宜）越大越好", "group": "价值"},
    {"name": "dividend", "definition": "TTM 股息率 = 过去 12 个月除权除息的派息之和 / 10 / 调仓日收盘价",
     "meaning": "股息：股息率越高越大越好；窗口内无分红记 0", "group": "股息"},
]

CATALOG_NAMES = [f["name"] for f in FACTOR_CATALOG]

# 默认 7 因子（v2 的 TRUE7；不传 --strategy 时 v3 的行为与 v2 完全一致）。
TRUE7 = ["mom20", "mom60", "vol20", "turnover", "size", "value_pe", "value_pb"]
DEFAULT_FACTORS = list(TRUE7)
# 全部 15 个因子（扩池后）；实验清单里的 *_15 候选、策略映射都用它。
ALL15 = list(TRUE7) + ["mom120", "rev20", "vol60", "turnover20",
                       "amihud", "maxret20", "bias20", "rsi14"]
# 全部 23 个因子（2026-11-30 拉新数据后：15 个价格/成交量因子 + 8 个 AkShare
# 质量/成长/PS/股息因子）；实验清单里的 *_23 候选、策略映射都用它。
AK8 = ["quality_roe", "quality_roa", "quality_pm", "quality_gm",
       "growth_rev", "growth_profit", "value_ps", "dividend"]
ALL23 = list(ALL15) + AK8
# 仅 3 个价格因子（v2 的 PRICE3；策略“动量”在无 LLM 时的固定映射）。
PRICE3 = ["mom20", "mom60", "vol20"]

# select_factors 的数量上下限（任务定的是 3–10 个）。
# 目录已扩到 15 个，上限 10 现在会真正起作用：模型一次最多选 10 个。
MIN_FACTORS = 3
MAX_FACTORS = 10
# 换因子轮数上限：首次选因子不计轮数，之后每换一次计 1 轮，最多换 2 轮（总共最多 3 套因子集）。
MAX_FACTOR_SWAPS = 2

CATALOG_TEXT = (
    "因子目录（只能从这里选，目录外的一律拒绝）：\n"
    + "\n".join(f"- {f['name']}：{f['definition']}；{f['meaning']}" for f in FACTOR_CATALOG)
)

# 无 LLM 时策略到因子的确定性映射（RuleModelClient 的固定顺序用）。
# 关键词按顺序匹配；策略里没有任何关键词时用默认 7 因子，并在记录里注明“无对应因子映射”。
# 2026-11-30 拉新数据后补齐：质量（东财 ROE/ROA/毛利率/净利率）、成长（营收/净利润增速）、
# PS（总市值/TTM 营收）、股息（新浪分红事件 TTM 股息率）都有了，“高股息”“质量”“成长”
# 不再映射不到专属因子。旧口径（“目录里没有股息/质量因子、缓存里没有 dv_ratio/ps/财务列”）
# 已作废。数据来源与对齐口径见 factors.py 模块 docstring 与 akshare_factors_merge.py。
# 2026-11-30 扩池说明：动量映射由 mom20/mom60/vol20 改为 mom20/mom60/mom120
# （纯动量；vol20 是波动不是动量），旧“动量”冒烟数作废，以新映射重跑的为准。
STRATEGY_FACTOR_MAP = [
    ("动量", ["mom20", "mom60", "mom120"]),
    ("价值", ["value_pe", "value_pb", "size"]),
    ("低估值", ["value_pe", "value_pb", "size"]),
    ("低波", ["vol20", "vol60", "maxret20"]),
    ("波动", ["vol20", "vol60", "maxret20"]),
    ("小市值", ["size", "value_pe", "value_pb"]),
    ("反转", ["rev20", "bias20", "rsi14"]),
    ("流动性", ["turnover", "turnover20", "amihud"]),
    ("换手", ["turnover", "turnover20", "amihud"]),
    ("趋势", ["mom60", "mom120", "bias20"]),
    ("质量", ["quality_roe", "quality_roa", "quality_pm", "quality_gm"]),
    ("高股息", ["dividend", "value_pb", "value_pe"]),
    ("股息", ["dividend", "value_pb", "value_pe"]),
    ("成长", ["growth_rev", "growth_profit", "quality_roe"]),
]


def default_factors_for_strategy(strategy: str | None) -> tuple[list[str], str]:
    """策略的默认因子集 + 说明。返回 (因子列表, 说明文字)。"""
    s = strategy or ""
    for kw, facs in STRATEGY_FACTOR_MAP:
        if kw in s:
            return list(facs), f"策略含关键词“{kw}”，用对应因子"
    return list(DEFAULT_FACTORS), f"策略“{s}”在目录里没有对应因子映射，暂用默认 7 因子"


# 实验允许清单（v2 原样搬过来，一字不改）。
# kind: rf | histgbr | ridge ；target: raw（下月收益）| rank（截面排名分位）。
ALLOWED_EXPERIMENTS = {
    "rf_price3": {"label": "RF 仅 3 个价格因子", "feats": PRICE3, "kind": "rf", "target": "raw"},
    "histgbr_7": {"label": "HistGBR 7 因子", "feats": TRUE7, "kind": "histgbr", "target": "raw"},
    "ridge_7": {"label": "Ridge 7 因子", "feats": TRUE7, "kind": "ridge", "target": "raw"},
    "rf_rank_7": {"label": "RF 7 因子、目标改截面排名", "feats": TRUE7, "kind": "rf", "target": "rank"},
    "histgbr_15": {"label": "HistGBR 15 因子（全池）", "feats": ALL15, "kind": "histgbr", "target": "raw"},
    "rf_15": {"label": "RF 15 因子（全池）", "feats": ALL15, "kind": "rf", "target": "raw"},
    "histgbr_23": {"label": "HistGBR 23 因子（全池，含 AkShare 质量/成长/PS/股息）", "feats": ALL23, "kind": "histgbr", "target": "raw"},
    "rf_23": {"label": "RF 23 因子（全池，含 AkShare 质量/成长/PS/股息）", "feats": ALL23, "kind": "rf", "target": "raw"},
    # 动态候选：feats=None，评价时按当前选中的策略因子解析（见 _evaluate_candidate）。
    # 只在策略模式下可用（审核员拦住未选因子的调用，引擎没因子时也抛错记 fail）。
    "histgbr_strategy": {"label": "HistGBR 当前策略因子", "feats": None, "kind": "histgbr", "target": "raw"},
}
