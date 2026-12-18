"""P1 数据质检与切分工具。

功能：
    - 读取文本/图片/音频/视频的基础质量信息；
    - 计算图片 dHash，用于近重复检测；
    - 按「模态 + 标签」分层，生成可复现的 5 折交叉验证分配。

原理：
    - sha256 只能发现完全相同的文件；ELA/生成模型数据中更常见的是
      重新保存、轻微缩放后的近重复，因此图片额外使用 dHash（差分哈希）：
      缩放到 9×8 灰度图，比较水平相邻像素的明暗关系，得到 64 bit 指纹；
      汉明距离越小，视觉内容越接近。
    - 5 折分层：先按 (modality, label) 分组，组内用固定种子打乱，
      再轮流分配到 0–4 折。这样每个折内的类别比例与总体接近，
      且同一份数据只出现一次，不会跨折泄漏。

作用：
    - 供 fetch_* / build_manifest / validate_data 复用，避免每个脚本各写一套；
    - 所有输出只依赖文件本身，可重复执行、结果稳定。

注意：
    这些函数属于数据准备工具，不进入 P0 检测运行时；P0 的“零第三方依赖”
    约束不受影响。P1 已确认环境具备 Pillow、soundfile 与 ffprobe。
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image


def probe_text(path: str | Path, min_chars: int = 200) -> dict[str, Any]:
    """读取文本长度并给出质量标记。

    编码优先 UTF-8（含 BOM），回退 GB18030；解码失败时用替换字符，
    并在 flags 中记录，便于报告统计“编码异常”样本。
    """
    raw = Path(path).read_bytes()
    flags: list[str] = []
    encoding = "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        try:
            encoding = "gb18030"
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            encoding = "utf-8(replace)"
            text = raw.decode("utf-8", errors="replace")
            flags.append("encoding_replaced")

    char_count = len(text)
    if char_count < min_chars:
        flags.append("text_too_short")
    return {
        "char_count": char_count,
        "encoding": encoding,
        "flags": flags,
    }


def _dhash_from_image(image: Image.Image, hash_size: int = 8) -> str:
    """对已打开的 PIL 图像计算 dHash（64 bit，十六进制字符串）。"""
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS,
    )
    pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            left = pixels[offset + col]
            right = pixels[offset + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:016x}"


def dhash(path: str | Path, hash_size: int = 8) -> str:
    """计算图片文件的 dHash。"""
    with Image.open(path) as image:
        return _dhash_from_image(image, hash_size)


def hamming_hex(left: str, right: str) -> int:
    """两个十六进制哈希之间的汉明距离（bit 差异数）。"""
    return bin(int(left, 16) ^ int(right, 16)).count("1")


def probe_image(path: str | Path, min_side: int = 96) -> dict[str, Any]:
    """校验图片可读性，返回尺寸、模式与 dHash。"""
    flags: list[str] = []
    try:
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            image.verify()  # 校验文件结构；verify 后需重新打开才能读像素
        with Image.open(path) as image:
            image.load()
            fingerprint = _dhash_from_image(image)
    except Exception as exc:  # 损坏/不支持的图片
        return {
            "width": None,
            "height": None,
            "mode": None,
            "dhash": None,
            "flags": [f"image_unreadable:{type(exc).__name__}"],
        }

    if min(width, height) < min_side:
        flags.append("image_too_small")
    if mode not in {"RGB", "RGBA", "L"}:
        flags.append(f"image_mode:{mode}")
    return {
        "width": width,
        "height": height,
        "mode": mode,
        "dhash": fingerprint,
        "flags": flags,
    }


def probe_audio(path: str | Path, min_seconds: float = 1.0) -> dict[str, Any]:
    """读取音频采样率、声道数与时长，检查是否适合声学分析。"""
    import soundfile as sf  # 延迟导入：只有音频分支需要

    flags: list[str] = []
    try:
        info = sf.info(str(path))
    except Exception as exc:
        return {
            "duration_s": None,
            "sample_rate": None,
            "channels": None,
            "flags": [f"audio_unreadable:{type(exc).__name__}"],
        }

    if info.duration < min_seconds:
        flags.append("audio_too_short")
    if info.samplerate != 16000:
        flags.append(f"sample_rate_{info.samplerate}")
    if info.channels != 1:
        flags.append(f"channels_{info.channels}")
    return {
        "duration_s": round(float(info.duration), 3),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "flags": flags,
    }


def probe_video(path: str | Path) -> dict[str, Any]:
    """用 ffprobe 读取视频时长与首条视频流分辨率。

    P1 只做质量统计，不抽帧；P3 才进行帧级视觉分析。
    """
    flags: list[str] = []
    command = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip()[:200])
        payload = json.loads(completed.stdout)
    except Exception as exc:
        return {
            "duration_s": None,
            "width": None,
            "height": None,
            "flags": [f"video_unreadable:{type(exc).__name__}"],
        }

    duration = payload.get("format", {}).get("duration")
    video_stream = next(
        (stream for stream in payload.get("streams", [])
         if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        flags.append("no_video_stream")
    if duration is None:
        flags.append("no_duration")
    else:
        try:
            duration = round(float(duration), 3)
        except (TypeError, ValueError):
            duration = None
            flags.append("bad_duration")

    width = video_stream.get("width") if video_stream else None
    height = video_stream.get("height") if video_stream else None
    if width is not None and height is not None and min(width, height) < 64:
        flags.append("video_too_small")
    return {
        "duration_s": duration,
        "width": width,
        "height": height,
        "flags": flags,
    }


def assign_folds(
    rows: list[dict[str, Any]],
    n_splits: int = 5,
    seed: int = 2026,
) -> dict[str, int]:
    """按 (modality, label) 分层，给每个 sid 分配折号。

    Args:
        rows: 至少包含 sid、modality、label 的记录。
        n_splits: 折数，默认 5。
        seed: 固定随机种子，保证切分可复现。

    Returns:
        {sid: fold}，fold 从 0 开始。
    """
    groups: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        key = (str(row["modality"]), str(row["label"]))
        groups.setdefault(key, []).append(str(row["sid"]))

    rng = random.Random(seed)
    assignments: dict[str, int] = {}
    for key in sorted(groups):
        sids = sorted(groups[key])
        rng.shuffle(sids)
        for index, sid in enumerate(sids):
            assignments[sid] = index % n_splits
    return assignments


def split_counts(rows: list[dict[str, Any]], assignments: dict[str, int]) -> dict[str, dict[str, int]]:
    """统计每个折内各 (modality,label) 的数量，供报告表格使用。"""
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        sid = str(row["sid"])
        if sid not in assignments:
            continue
        fold = assignments[sid]
        key = f"{row['modality']}|{row['label']}"
        counts.setdefault(str(fold), {}).setdefault(key, 0)
        counts[str(fold)][key] += 1
    return counts
