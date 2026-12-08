"""领域层：只定义“这是什么”，不知道模型是谁、数据存哪。

换模型、换存储，领域层一行都不用改（视频架构的原话，v3 照搬）。
"""
from .messages import AssistantMessage, Message, ToolCall, ToolResult, UserMessage
from .session import Session
from .tool import Tool
from .catalog import (
    ALLOWED_EXPERIMENTS,
    ALL15,
    ALL23,
    CATALOG_NAMES,
    CATALOG_TEXT,
    DEFAULT_FACTORS,
    FACTOR_CATALOG,
    MAX_FACTOR_SWAPS,
    MAX_FACTORS,
    MIN_FACTORS,
    PRICE3,
    TRUE7,
    default_factors_for_strategy,
)
from .records import DecisionRecord, ExperimentRecord, FactorAttemptRecord
from .context import Assistant, Context, Decision, QuantToolCallReviewer, Reviewer

__all__ = [
    "AssistantMessage", "Message", "ToolCall", "ToolResult", "UserMessage",
    "Session", "Tool",
    "ALLOWED_EXPERIMENTS", "ALL15", "ALL23", "CATALOG_NAMES", "CATALOG_TEXT", "DEFAULT_FACTORS",
    "FACTOR_CATALOG", "MAX_FACTOR_SWAPS", "MAX_FACTORS", "MIN_FACTORS",
    "PRICE3", "TRUE7", "default_factors_for_strategy",
    "DecisionRecord", "ExperimentRecord", "FactorAttemptRecord",
    "Assistant", "Context", "Decision", "QuantToolCallReviewer", "Reviewer",
]
