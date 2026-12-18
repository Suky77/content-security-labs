"""输入适配层。

功能：
    1. 模态探测：文件魔数（magic bytes）→ 扩展名/MIME → 文本启发式；
    2. 安全读取：检查存在性、非空、大小上限，并计算内容哈希生成样本 ID；
    3. 质量探针：在不依赖 Pillow/ffmpeg 的前提下，解析常见格式的
       尺寸、采样率、时长等元信息，为后续"质量门控"提供依据。

原理：
    - 只信任扩展名是不安全的（改后缀即可绕过），所以优先看魔数；
    - 文本没有统一魔数，因此最后用"可解码 + 可打印字符比例"做启发式判断；
    - 模态识别结果与依据写入 ``Sample.meta``，让报告能解释"为什么把它当成这一类"。

作用：
    满足"任意模态输入自动路由"和"统一接口"的要求；
    同时把解析细节集中在输入层，检测器不必重复处理编码/容器问题。
"""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path

from core.config import (
    MAX_FILE_BYTES,
    MIN_AUDIO_SECONDS,
    MIN_IMAGE_SIDE,
    MIN_TEXT_CHARS,
)
from core.errors import InputError, UnsupportedModalityError
from core.schema import Modality, Quality, Sample

# ---------------------------------------------------------------------------
# 扩展名映射：仅在魔数无法识别时作为回退依据
# ---------------------------------------------------------------------------
_TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl",
              ".xml", ".html", ".htm", ".log", ".py", ".js", ".yaml", ".yml"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".wma"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}

_EXT_MAP: dict[str, Modality] = {
    **{ext: Modality.TEXT for ext in _TEXT_EXTS},
    **{ext: Modality.IMAGE for ext in _IMAGE_EXTS},
    **{ext: Modality.AUDIO for ext in _AUDIO_EXTS},
    **{ext: Modality.VIDEO for ext in _VIDEO_EXTS},
}

# CLI 批处理用：列出系统"明面上"支持的扩展名（未知扩展名仍会尝试文本启发式）
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(sorted(_EXT_MAP))


@dataclass(frozen=True, slots=True)
class ModalityDecision:
    """模态识别结果 + 可读依据。"""

    modality: Modality
    reason: str


def _sniff_magic(head: bytes, suffix: str) -> tuple[Modality | None, str]:
    """根据文件头判断模态。

    ``head`` 只需前 64 字节。返回 (模态, 依据)；无法判断时返回 (None, "")。
    对 RIFF/Matroska/ISO BMFF 这类"容器"格式，借助扩展名区分音频/视频。
    """
    # ---- 图片 ----
    if head.startswith(b"\xff\xd8\xff"):
        return Modality.IMAGE, "JPEG 魔数"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return Modality.IMAGE, "PNG 魔数"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return Modality.IMAGE, "GIF 魔数"
    if head.startswith(b"BM"):
        return Modality.IMAGE, "BMP 魔数"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return Modality.IMAGE, "TIFF 魔数"

    # ---- RIFF 容器：WAVE / WEBP / AVI ----
    if len(head) >= 12 and head[:4] == b"RIFF":
        kind = head[8:12]
        if kind == b"WAVE":
            return Modality.AUDIO, "RIFF/WAVE 魔数"
        if kind == b"WEBP":
            return Modality.IMAGE, "RIFF/WEBP 魔数"
        if kind == b"AVI ":
            return Modality.VIDEO, "RIFF/AVI 魔数"

    # ---- ISO BMFF（MP4/MOV/M4A）：第 4~8 字节为 ftyp ----
    if len(head) >= 12 and head[4:8] == b"ftyp":
        # 本项目自采 real 音频存在“M4A/AAC 改名 .wav”的情况；
        # 若按后缀判成 video，batch 会走错模态，因此 .wav 也按音频处理。
        if suffix in {".m4a", ".m4b", ".aac", ".wav"}:
            return Modality.AUDIO, "ISO BMFF/音频扩展名（含 M4A 改名 .wav）"
        return Modality.VIDEO, "ISO BMFF(ftyp) 魔数"

    # ---- Matroska/WebM ----
    if head.startswith(b"\x1aE\xdf\xa3"):
        return (Modality.AUDIO if suffix == ".mka" else Modality.VIDEO), "Matroska 魔数"

    # ---- 其他音频 ----
    if head.startswith(b"fLaC"):
        return Modality.AUDIO, "FLAC 魔数"
    if head.startswith(b"OggS"):
        return (Modality.VIDEO if suffix == ".ogv" else Modality.AUDIO), "Ogg 魔数"
    if head.startswith(b"ID3"):
        return Modality.AUDIO, "ID3/MP3 魔数"
    # MP3 帧同步字：11 个 1。放在 JPEG 判断之后，避免与 FF D8 冲突。
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        return Modality.AUDIO, "MPEG 音频帧同步字"
    if head.startswith(b"FORM") and len(head) >= 12 and head[8:12] in (b"AIFF", b"AIFC"):
        return Modality.AUDIO, "AIFF 魔数"

    return None, ""


def _looks_like_text(head: bytes) -> bool:
    """无扩展名/无魔数时的文本启发式。

    判据：不含 NUL 字节；能按 UTF-8 或 GB18030 解码；
    可打印字符（含换行/制表符）比例不低于 90%。
    只读文件头，误判成本由后续检测器与质量告警共同兜底。
    """
    if not head or b"\x00" in head:
        return False
    for encoding in ("utf-8", "gb18030"):
        try:
            text = head.decode(encoding, errors="ignore")
        except (LookupError, UnicodeError):
            continue
        if not text:
            continue
        printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in text)
        if printable / len(text) >= 0.9:
            return True
    return False


def detect_modality(
    path: str | Path,
    override: Modality | None = None,
) -> ModalityDecision:
    """识别输入模态。

    优先级：用户显式指定 > 魔数 > 扩展名/MIME > 文本启发式。
    魔数优先于扩展名，是为了防止"改后缀"导致的误路由；
    若两者冲突，在 reason 中明确记录"以魔数为准"。
    """
    if override is not None:
        return ModalityDecision(override, "命令行显式指定，跳过自动识别")

    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise InputError(f"输入文件不存在或不是普通文件：{file_path}")

    suffix = file_path.suffix.lower()
    try:
        with file_path.open("rb") as handle:
            head = handle.read(64)
    except OSError as exc:
        raise InputError(f"无法读取文件：{file_path}（{exc}）") from exc

    magic_modality, magic_reason = _sniff_magic(head, suffix)
    extension_modality = _EXT_MAP.get(suffix)

    if magic_modality is not None:
        if extension_modality is not None and extension_modality is not magic_modality:
            return ModalityDecision(
                magic_modality,
                f"{magic_reason}；扩展名 {suffix or '(无)'} 与实际格式不一致，以魔数为准",
            )
        return ModalityDecision(magic_modality, magic_reason)

    if extension_modality is not None:
        return ModalityDecision(
            extension_modality,
            f"未识别到已知魔数，按扩展名 {suffix} 归类（置信度较低）",
        )

    if _looks_like_text(head):
        return ModalityDecision(Modality.TEXT, "无已知扩展名/魔数，但内容可解码为文本")

    supported = "、".join(ext for ext in SUPPORTED_EXTENSIONS)
    raise UnsupportedModalityError(
        f"无法识别输入模态：{file_path.name}。"
        f"请提供文字/图片/音频/视频文件，或使用 --modality 显式指定。"
        f"已登记扩展名：{supported}"
    )


def decode_text(raw: bytes) -> tuple[str, str, bool]:
    """解码文本，返回 (文本, 实际编码, 是否严格成功)。

    先试 UTF-8（含 BOM），再试 GB18030（兼容 Windows 中文文本）；
    都失败时用 UTF-8 替换非法字节，并返回 ``ok=False``，
    让质量探针把它记录为告警而不是直接中断分析。
    """
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding), encoding, True
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)", False


# ---------------------------------------------------------------------------
# 质量探针：只解析常用格式，避免 P0 引入第三方解码库
# ---------------------------------------------------------------------------
def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """解析 JPEG 的 SOF 段获取宽高。

    JPEG 由若干 marker 段组成；宽度/高度位于 SOF（Start of Frame）段内。
    逐个 marker 跳过，遇到 SOF 读取即可；遇到 SOS（扫描开始）仍未找到则放弃。
    """
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    index = 2
    sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                   0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while index + 3 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA:  # 进入压缩数据，SOF 应在之前出现
            break
        if index + 2 > len(data):
            break
        segment_length = int.from_bytes(data[index:index + 2], "big")
        if segment_length < 2:
            break
        if marker in sof_markers and index + 7 <= len(data):
            height = int.from_bytes(data[index + 3:index + 5], "big")
            width = int.from_bytes(data[index + 5:index + 7], "big")
            return width, height
        index += segment_length
    return None


def _image_dimensions(data: bytes) -> tuple[int, int] | None:
    """解析 PNG/GIF/BMP/JPEG 的宽高；WebP 等复杂格式留待 P2。"""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data.startswith((b"GIF87a", b"GIF89a")) and len(data) >= 10:
        return (int.from_bytes(data[6:8], "little"),
                int.from_bytes(data[8:10], "little"))
    if data.startswith(b"BM") and len(data) >= 26:
        width = int.from_bytes(data[18:22], "little", signed=True)
        height = abs(int.from_bytes(data[22:26], "little", signed=True))
        return width, height
    if data.startswith(b"\xff\xd8"):
        return _jpeg_dimensions(data)
    return None


def _wav_info(data: bytes) -> dict[str, int | float] | None:
    """解析 WAV 的 fmt/data 块，计算采样率、声道数与时长。

    WAV 是 RIFF 容器的特例，块结构为：
        4 字节块 ID + 4 字节小端长度 + 负载（长度为奇数时补 1 字节对齐）
    时长 = data 块字节数 / 每秒字节数（byte_rate）。
    """
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None

    index = 12
    info: dict[str, int | float] = {}
    while index + 8 <= len(data):
        chunk_id = data[index:index + 4]
        chunk_size = int.from_bytes(data[index + 4:index + 8], "little")
        body = index + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and body + 16 <= len(data):
            info["channels"] = int.from_bytes(data[body + 2:body + 4], "little")
            info["sample_rate"] = int.from_bytes(data[body + 4:body + 8], "little")
            info["byte_rate"] = int.from_bytes(data[body + 8:body + 12], "little")
        elif chunk_id == b"data":
            info["data_size"] = chunk_size
        step = chunk_size + (chunk_size & 1)  # 偶数对齐
        if step <= 0:
            break
        index = body + step

    byte_rate = int(info.get("byte_rate", 0) or 0)
    data_size = int(info.get("data_size", 0) or 0)
    if byte_rate > 0 and data_size > 0:
        info["duration_s"] = data_size / byte_rate
    return info or None


def probe_quality(raw: bytes, modality: Modality) -> Quality:
    """对输入做轻量质量检查，返回结构化结果与告警。

    这些告警不会阻断分析，而是随报告一起输出：
    低质量输入给出的高置信结论需要被人工审慎对待。
    """
    quality = Quality()

    if modality is Modality.TEXT:
        text, _, strict_ok = decode_text(raw)
        quality.char_count = len(text)
        if not strict_ok:
            quality.add_warning("文本编码不合法，已用替换字符解码，可能影响分析")
        if len(text) < MIN_TEXT_CHARS:
            quality.add_warning(
                f"文本仅 {len(text)} 字符（少于 {MIN_TEXT_CHARS}），统计特征不稳定"
            )

    elif modality is Modality.IMAGE:
        dimensions = _image_dimensions(raw)
        if dimensions is None:
            quality.add_warning("P0 无法解析该图像尺寸（格式可能较特殊）")
        else:
            quality.width, quality.height = dimensions
            if min(dimensions) < MIN_IMAGE_SIDE:
                quality.add_warning(
                    f"图像尺寸 {dimensions[0]}×{dimensions[1]} 偏小"
                    f"（最短边少于 {MIN_IMAGE_SIDE} px），取证信号可能不足"
                )

    elif modality is Modality.AUDIO:
        wav = _wav_info(raw)
        if wav is None:
            quality.add_warning("P0 仅解析 WAV 的采样率/时长；其他音频格式将在 P3 接入")
        else:
            quality.sample_rate = int(wav.get("sample_rate", 0)) or None
            quality.channels = int(wav.get("channels", 0)) or None
            duration = wav.get("duration_s")
            if duration is not None:
                quality.duration_s = round(float(duration), 3)
                if quality.duration_s < MIN_AUDIO_SECONDS:
                    quality.add_warning(
                        f"音频时长 {quality.duration_s:.2f}s 少于 {MIN_AUDIO_SECONDS:.1f}s"
                    )

    elif modality is Modality.VIDEO:
        # P0 不做视频解码：视频时长/帧率等留给 P3 的视频预处理
        quality.add_warning("P0 未解析视频时长/帧率；当前仅完成容器识别与链路验证")

    if len(raw) < 1024:
        quality.add_warning("文件体积小于 1 KiB，可能影响后续分析")

    return quality


def read_sample(
    path: str | Path,
    override: Modality | None = None,
) -> Sample:
    """读取文件并构造统一 ``Sample``。

    流程：
        路径/大小校验 → 读取字节 → 模态识别 → 质量探针 → 哈希与 SID。
        SID 采用"模态前缀 + sha256 前 12 位"，同一文件稳定可复现，
        也便于按内容去重。
    """
    file_path = Path(path).resolve()
    try:
        stat = file_path.stat()
    except OSError as exc:
        raise InputError(f"无法访问输入文件：{file_path}（{exc}）") from exc

    if not file_path.is_file():
        raise InputError(f"输入不是普通文件：{file_path}")
    if stat.st_size == 0:
        raise InputError(f"输入文件为空：{file_path}")
    if stat.st_size > MAX_FILE_BYTES:
        raise InputError(
            f"输入文件过大：{stat.st_size / 1024 / 1024:.1f} MiB，"
            f"P0 上限为 {MAX_FILE_BYTES / 1024 / 1024:.0f} MiB"
        )

    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise InputError(f"读取文件失败：{file_path}（{exc}）") from exc

    decision = detect_modality(file_path, override)
    quality = probe_quality(raw, decision.modality)
    digest = hashlib.sha256(raw).hexdigest()
    sid = f"{decision.modality.value}_{digest[:12]}"

    mime, _ = mimetypes.guess_type(file_path.name)
    meta = {
        "detected_by": decision.reason,
        "suffix": file_path.suffix.lower(),
        "mime": mime or "application/octet-stream",
    }

    return Sample(
        sid=sid,
        modality=decision.modality,
        path=file_path,
        raw=raw,
        sha256=digest,
        size_bytes=stat.st_size,
        quality=quality,
        meta=meta,
    )
