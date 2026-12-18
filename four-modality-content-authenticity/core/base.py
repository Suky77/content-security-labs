"""检测器接口（插件契约）。

原理：
    使用 ``typing.Protocol`` 定义"结构化子类型"——任何类只要拥有
    ``modality``、``name``、``version`` 属性并实现 ``predict``，
    就被视为检测器，不需要继承特定基类。这样后续接入 PyTorch、
    Transformers 或其他框架时，不会被单继承限制。

作用：
    把"检测器应该长什么样"从具体实现中抽离。
    注册表（core/registry.py）、流水线（core/pipeline.py）只依赖本协议。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from core.schema import Modality, Sample, SignalSet


@runtime_checkable
class Detector(Protocol):
    """所有模态检测器必须满足的最小接口。"""

    modality: Modality
    name: str
    version: str

    def predict(self, sample: Sample) -> SignalSet:
        """对单个样本给出未校准信号。

        Args:
            sample: 统一输入对象，已包含原始字节、模态与质量信息。

        Returns:
            SignalSet：必须包含 p_ai；证据与子信号可为空，但建议提供，
            因为四层输出中的"证据层"直接依赖它们。
        """
        ...
