"""领域层：工具抽象基类。照搬视频单文件版的定义。

所有工具都要长这样，Agent 才能统一调用。加新工具只要继承 Tool、
写好这四样、放进白名单，循环一行都不用改。
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Tool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict = {}

    @abstractmethod
    def execute(self, args: dict) -> str:
        """真正干活的方法，返回结果的 JSON 字符串；失败时抛异常，由调用方包成 error 观测。"""
        raise NotImplementedError
