"""统一异常类型。

作用：
    CLI、批处理与后续评测代码可以通过异常类型区分"用户输入问题"和"系统内部问题"，
    从而给出不同的退出码与提示，而不是把 Python 原始堆栈直接抛给使用者。

原理：
    所有业务异常继承自 ``PipelineError``；输入相关异常再继承 ``InputError``，
    便于上层用 ``except InputError`` 一次捕获（例如命令退出码 2）。
"""

from __future__ import annotations


class PipelineError(Exception):
    """流水线业务异常的基类。"""


class InputError(PipelineError):
    """输入不可读、为空、过大或格式不符合要求。"""


class UnsupportedModalityError(InputError):
    """无法判断输入属于文字/图片/音频/视频中的哪一类。"""


class DetectorError(PipelineError):
    """检测器未注册、执行失败或输出不符合契约。"""
