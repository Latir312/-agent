"""领域层：量化领域的记录——调仓决策、实验、因子尝试。

to_dict() 的键顺序与 v2 写 decisions.jsonl / experiments.jsonl 时的顺序一致，
字段名一字不改，v2 的旧文件不用改格式就能对上。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DecisionRecord:
    """一次调仓决策（v2 decide() 的返回记录）。"""
    scene: str
    date: str
    topn_limit: int
    source: str  # "llm" 或 "rule_fallback"
    topn: int
    exclude: list = field(default_factory=list)
    risk_aversion: float = 5.0
    reasons: str = ""
    confidence: str = ""

    def to_dict(self) -> dict:
        return {"scene": self.scene, "date": self.date, "topn_limit": self.topn_limit,
                "source": self.source, "topn": self.topn, "exclude": list(self.exclude),
                "risk_aversion": self.risk_aversion, "reasons": self.reasons,
                "confidence": self.confidence}


@dataclass
class ExperimentRecord:
    """一次实验的评价记录（v2 _run_experiment 的记录）。"""
    candidate: str
    label: str
    fixed_corr: float | None = None
    wf_mean: float | None = None
    wf_monthly: list | None = None
    n_valid: int | None = None
    source: str | None = None
    baseline_fixed_corr: float | None = None
    baseline_wf_mean: float | None = None
    # 采用规则实际比的对象（在岗模型）：默认模式就是基线，策略模式是策略 RF 或上一个被采用的候选。
    incumbent: str | None = None
    incumbent_fixed_corr: float | None = None
    incumbent_wf_mean: float | None = None
    adopted: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        # 键顺序照 v2 的候选记录；为 None 的键不写（基线记录本来就没有 source/baseline_*）。
        d: dict = {"candidate": self.candidate, "label": self.label}
        if self.source is not None:
            d["source"] = self.source
        d["fixed_corr"] = self.fixed_corr
        d["wf_mean"] = self.wf_mean
        d["wf_monthly"] = self.wf_monthly
        d["n_valid"] = self.n_valid
        if self.baseline_fixed_corr is not None:
            d["baseline_fixed_corr"] = self.baseline_fixed_corr
        if self.baseline_wf_mean is not None:
            d["baseline_wf_mean"] = self.baseline_wf_mean
        if self.incumbent is not None:
            d["incumbent"] = self.incumbent
        if self.incumbent_fixed_corr is not None:
            d["incumbent_fixed_corr"] = self.incumbent_fixed_corr
        if self.incumbent_wf_mean is not None:
            d["incumbent_wf_mean"] = self.incumbent_wf_mean
        d["adopted"] = self.adopted
        d["reason"] = self.reason
        return d


@dataclass
class FactorAttemptRecord:
    """一次因子集尝试（v3 新增，写 factor_attempts.jsonl，报告里“因子尝试记录”一节用它）。

    is_bad 按写死的规则判（见 quant_engine.factor_set_is_bad）：
    固定切分与滚动向前都低于 0.02，或两项没有同时比基线好 >0.02。
    """
    n: int  # 第几套（从 1 起）
    factors: list
    fixed_corr: float | None = None
    wf_mean: float | None = None
    wf_monthly: list | None = None
    baseline_fixed_corr: float | None = None
    baseline_wf_mean: float | None = None
    is_bad: bool = False
    reason: str = ""
    adopted_as_model: bool = False
    note: str = ""

    def to_dict(self) -> dict:
        return {"n": self.n, "factors": list(self.factors),
                "fixed_corr": self.fixed_corr, "wf_mean": self.wf_mean,
                "wf_monthly": self.wf_monthly,
                "baseline_fixed_corr": self.baseline_fixed_corr,
                "baseline_wf_mean": self.baseline_wf_mean,
                "is_bad": self.is_bad, "reason": self.reason,
                "adopted_as_model": self.adopted_as_model, "note": self.note}
