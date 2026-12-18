"""检测器注册表。

功能：
    维护"模态 → 检测器实例"的映射，供流水线按样本模态自动路由。

原理：
    注册表只在启动时组装一次；检测器通过注册而非硬编码进入系统。
    这就是"插件化"：新增或替换某个模态的检测器，只改注册处，
    不需要修改输入适配、融合、决策与 CLI。

作用：
    满足"统一接口、支持任意模态输入"的要求，并让 P2/P3 的替换成本最小。
"""

from __future__ import annotations

from collections.abc import Callable

from core.base import Detector
from core.errors import UnsupportedModalityError
from core.schema import Modality


class DetectorRegistry:
    """一个模态最多注册一个检测器的简单注册表。

    P0 之所以"一个模态一个检测器"，是为了让四层输出的来源清晰可追溯；
    同一模态多模型集成可在检测器内部实现，或在 P3 扩展为列表。
    """

    def __init__(self) -> None:
        self._detectors: dict[Modality, Detector] = {}
        self._factories: dict[Modality, Callable[[], Detector]] = {}

    def register(self, detector: Detector) -> None:
        """注册检测器；重复注册同一模态会立即报错，防止静默覆盖。"""
        if not isinstance(detector.modality, Modality):
            raise TypeError(f"检测器 {detector!r} 的 modality 必须是 Modality 枚举")
        if not callable(getattr(detector, "predict", None)):
            raise TypeError(f"检测器 {detector!r} 缺少 predict(sample) 方法")
        if detector.modality in self._detectors:
            raise ValueError(f"模态 {detector.modality.value} 已注册检测器，不能重复注册")
        self._detectors[detector.modality] = detector

    def register_lazy(
        self, modality: Modality, factory: Callable[[], Detector]
    ) -> None:
        """登记按需构造器；只有真正分析该模态时才加载其大权重。"""
        if not isinstance(modality, Modality):
            raise TypeError("modality 必须是 Modality 枚举")
        if not callable(factory):
            raise TypeError("factory 必须可调用")
        if modality in self._detectors or modality in self._factories:
            raise ValueError(f"模态 {modality.value} 已注册，不能重复注册")
        self._factories[modality] = factory

    def get(self, modality: Modality) -> Detector:
        """按模态取检测器；未注册时给出可读错误，而不是裸 KeyError。"""
        if modality in self._detectors:
            return self._detectors[modality]
        factory = self._factories.get(modality)
        if factory is not None:
            detector = factory()
            if detector.modality is not modality or not callable(
                getattr(detector, "predict", None)
            ):
                raise TypeError(f"模态 {modality.value} 的懒加载结果不符合检测器契约")
            self._detectors[modality] = detector
            del self._factories[modality]
            return detector
        available = ", ".join(m.value for m in self.modalities()) or "无"
        raise UnsupportedModalityError(
            f"没有为模态 {modality.value} 注册检测器；当前可用：{available}"
        )

    def modalities(self) -> list[Modality]:
        """返回已注册模态，保持稳定顺序，方便测试与展示。"""
        registered = set(self._detectors) | set(self._factories)
        return sorted(registered, key=lambda item: item.value)

    def describe(self) -> dict[str, str]:
        """返回"模态 → 检测器名"的摘要，写入启动日志或报告附录。"""
        loaded = {
            modality.value: f"{detector.name} v{detector.version}"
            for modality, detector in sorted(
                self._detectors.items(), key=lambda item: item[0].value
            )
        }
        for modality in sorted(set(self._factories) - set(self._detectors)):
            loaded[modality.value] = "按需加载"
        return loaded
