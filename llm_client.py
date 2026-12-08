"""LLM 解读接口：可插拔。

默认 mode=rule：规则版解读器，根据因子暴露、持仓变化、回测指标生成文字，
输出中明确标注“规则版占位，非大模型输出”，不假装调用了大模型。
mode=openai_compatible：接 OpenAI 兼容 API，key/base_url/model 全部从环境变量
OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL 读取，不硬编码；无 key 时回退
到规则版并注明。
"""
import os


def interpret(context, mode="rule"):
    if mode == "openai_compatible" and os.environ.get("OPENAI_API_KEY"):
        try:
            return _call_openai(context)
        except Exception as e:
            return rule_interpret(context) + "\n\n[注：大模型调用失败，已回退规则版解读。错误：" + str(e) + "]"
    return rule_interpret(context)


def rule_interpret(context):
    lines = ["【规则版占位，非大模型输出】以下解读由确定性规则生成，仅描述数据事实，不含模型判断。"]
    m = context.get("metrics", {})
    sharpe = m.get("annualized_sharpe")
    sharpe_s = ("%.2f" % sharpe) if sharpe is not None else "未计算"
    lines.append(
        "本期（" + str(context.get("period", "")) + "）" + str(context.get("scene", "")) + "组合总收益 "
        + ("%.2f%%" % (m.get("total_return", 0) * 100)) + "，相对沪深300超额 "
        + ("%.2f%%" % (m.get("excess_return", 0) * 100)) + "，年化夏普 " + sharpe_s
        + "，最大回撤 " + ("%.2f%%" % (m.get("max_drawdown", 0) * 100)) + "。")
    top = context.get("top_holdings", [])
    if top:
        lines.append("权重最高的持仓为：" + "、".join(c + "（%.1f%%" % (w * 100) + "）" for c, w in top[:5]) + "。")
    imp = context.get("feature_importance", {})
    if imp:
        ranked = sorted(imp.items(), key=lambda kv: -kv[1])[:3]
        lines.append("训练期特征重要性前三为：" + "、".join(k + "（%.2f" % v + "）" for k, v in ranked) + "。")
    lines.append("优化建议（规则生成）：若最大回撤偏大，可考虑降低单只权重上限或提高风险厌恶系数；"
                 "若换手偏高，可考虑延长持有期或提高调仓阈值。以上为通用规则建议，未经回测验证。")
    return "\n".join(lines)


def _call_openai(context):
    import json
    import urllib.request
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    prompt = "你是量化投研助手，请基于以下回测事实写一段中文解读，不要编造数据：\n" + json.dumps(context, ensure_ascii=False, default=str)
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"]
