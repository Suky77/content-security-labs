"""P3 音频特征：DSP 统计 + 冻结 wav2vec2 嵌入。

功能：
    - ``load_audio``：统一读成 16 kHz 单声道 float32 波形；
    - ``split_windows``：2 s 窗、1 s 步长（50% 重叠），末尾不足一窗补齐；
    - ``frame_features``：单窗 DSP 统计（log-Mel 频带、谱形状、能量、
      频谱通量、基频与停顿等）；
    - ``aggregate_windows``：窗口特征按均值/标准差聚合为文件级特征；
    - ``Wav2Vec2Encoder``：冻结 wav2vec2-base，取时间维均值作为语音嵌入；
    - ``AudioFeatureExtractor``：把上述步骤封装成训练/推理共用入口。

原理：
    1. DSP 通道：TTS/语音转换常在谱平坦度、基频稳定性、停顿与气口、
       高频能量和频谱通量上留下与真人不同的统计规律；这些量可解释、
       可在报告中作为证据展示。
    2. 学习型通道：wav2vec2 在大规模语音上预训练，能学到更稳的声学表征；
       样本只有 50 条，因此**冻结骨干、只训练线性头**，降低过拟合。
    3. 文件级聚合 = 各窗口特征的均值 + 标准差：均值描述整体，
       标准差描述“段内是否稳定”，后者对拼接/转换类伪造尤其有用。
    4. wav2vec2 文件级嵌入取各窗口嵌入的均值，保证训练与推理走同一条路径，
       同时窗口嵌入可直接用于证据里的“窗口级参考分数”。

作用：
    为音频检测器、评测脚本与证据模块提供唯一一套特征实现，
    避免训练/推理两套代码造成分布漂移。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64
MEL_BANDS = 8
WAV2VEC2_MODEL = "facebook/wav2vec2-base"

# 若已把权重下载到项目内，就用本地目录（离线可复现、避免运行时再联网）
LOCAL_WAV2VEC_DIR = Path(__file__).resolve().parents[2] / "models" / "p3" / "wav2vec2-base"


def resolve_wav2vec_source(model_name: str = WAV2VEC2_MODEL) -> str:
    """优先使用项目内本地权重目录，否则回退到 HF 模型名。"""
    if LOCAL_WAV2VEC_DIR.exists():
        has_config = (LOCAL_WAV2VEC_DIR / "config.json").exists()
        has_weights = any(
            (LOCAL_WAV2VEC_DIR / name).exists()
            for name in ("pytorch_model.bin", "model.safetensors")
        )
        if has_config and has_weights:
            return str(LOCAL_WAV2VEC_DIR)
    return model_name

# 单窗 DSP 特征名，顺序必须与 frame_features 的返回值一致
DSP_NAMES = [
    *[f"logmel_band_{index}" for index in range(MEL_BANDS)],
    "logmel_std",
    "centroid_mean",
    "centroid_std",
    "bandwidth_mean",
    "bandwidth_std",
    "rolloff_mean",
    "rolloff_std",
    "flatness_mean",
    "flatness_std",
    "zcr_mean",
    "zcr_std",
    "rms_mean",
    "rms_std",
    "flux_mean",
    "flux_std",
    "hf_ratio",
    "f0_mean",
    "f0_std",
    "voiced_ratio",
    "pause_ratio",
    "jitter",
]

# 文件级聚合特征名：每个单窗特征的跨窗口均值（avg）与标准差（sd）
AGG_NAMES = [f"{name}_avg" for name in DSP_NAMES] + [
    f"{name}_sd" for name in DSP_NAMES
]


def load_audio(path: str | os.PathLike[str]) -> np.ndarray:
    """读取音频并统一为 16 kHz 单声道，返回 float32 波形。

    优先使用 soundfile（无损、快）；遇到 MP3/AAC 等 libsndfile 不支持的
    格式时回退到 librosa（其内部会调用 ffmpeg）。去直流分量避免
    频谱在 0 Hz 处出现与内容无关的峰。
    """
    import soundfile as sf

    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        wave = data.mean(axis=1)
    except Exception:
        import librosa

        wave, sample_rate = librosa.load(str(path), sr=None, mono=True)
        wave = np.asarray(wave, dtype=np.float32)

    if int(sample_rate) != SAMPLE_RATE:
        import librosa

        wave = librosa.resample(
            np.asarray(wave, dtype=np.float32),
            orig_sr=int(sample_rate),
            target_sr=SAMPLE_RATE,
        )

    wave = np.asarray(wave, dtype=np.float32)
    if wave.size:
        wave = wave - float(wave.mean())
    return np.nan_to_num(wave, nan=0.0, posinf=0.0, neginf=0.0)


def split_windows(
    wave: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = WINDOW_SECONDS,
    hop_seconds: float = HOP_SECONDS,
) -> tuple[list[np.ndarray], list[float]]:
    """把波形切成重叠窗口，返回 (窗口列表, 起点秒数列表)。

    末尾不足一窗时，追加一个以文件末尾为终点的窗口，保证长音频的尾部
    有完整上下文；短于一窗的文件补零，并在 ``meta`` 中记录真实时长。
    """
    window = int(round(window_seconds * sample_rate))
    hop = max(1, int(round(hop_seconds * sample_rate)))
    length = int(len(wave))

    if length == 0:
        return [np.zeros(window, dtype=np.float32)], [0.0]
    if length < window:
        padded = np.pad(wave, (0, window - length))
        return [padded.astype(np.float32)], [0.0]

    starts = list(range(0, length - window + 1, hop))
    if starts[-1] + window < length:
        starts.append(length - window)
    return (
        [wave[start:start + window].astype(np.float32) for start in starts],
        [start / sample_rate for start in starts],
    )


def frame_features(window: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """计算单个窗口的 DSP 特征向量（29 维）。

    参数与单位：
        - log-Mel：64 个 Mel 频带按 8 组取均值，单位 dB（相对最大值）；
        - 谱形状：质心/带宽/滚降点（Hz）；
        - flatness：谱平坦度，噪声/TTS 常偏“平”，真人口音与气口更起伏；
        - zcr/rms：过零率与能量，反映清浊音与响度；
        - flux：相邻帧归一化幅度谱的欧氏距离，衡量瞬态变化；
        - hf_ratio：4 kHz 以上能量占比，压缩/合成常削弱高频；
        - f0：60–400 Hz 基频统计，jitter 为相邻基频差的相对波动；
        - pause_ratio：低于峰值 −35 dB 的帧占比，近似停顿/气口比例。
    """
    import librosa

    y = np.asarray(window, dtype=np.float32)
    if y.size < N_FFT:
        y = np.pad(y, (0, N_FFT - y.size))

    magnitude = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    power = magnitude ** 2

    centroid = librosa.feature.spectral_centroid(S=magnitude, sr=sample_rate)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=sample_rate)[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=magnitude, sr=sample_rate, roll_percent=0.85
    )[0]
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmax=sample_rate / 2,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    band_means = [
        float(np.mean(band)) for band in np.array_split(log_mel, MEL_BANDS, axis=0)
    ]

    # 频谱通量：先按帧归一化幅度谱，再算相邻帧差的 L2 范数
    normalized = magnitude / (magnitude.sum(axis=0, keepdims=True) + 1e-8)
    flux = np.sqrt((np.diff(normalized, axis=1) ** 2).sum(axis=0))

    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=N_FFT)
    total_energy = float(power.sum()) + 1e-12
    high_energy = float(power[frequencies >= 4000].sum())
    hf_ratio = high_energy / total_energy

    # 基频：pyin 对清浊音做了显式判决；失败时安全退化为 0
    try:
        f0, _, _ = librosa.pyin(
            y,
            fmin=60,
            fmax=400,
            sr=sample_rate,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH,
        )
        voiced = np.asarray(f0, dtype=np.float64)
        voiced = voiced[~np.isnan(voiced)]
    except Exception:
        voiced = np.array([], dtype=np.float64)

    if voiced.size >= 2:
        f0_mean = float(voiced.mean())
        f0_std = float(voiced.std())
        jitter = float(np.mean(np.abs(np.diff(voiced))) / (f0_mean + 1e-8))
        voiced_ratio = float(voiced.size / max(len(f0), 1)) if f0 is not None else 0.0
    else:
        f0_mean = f0_std = jitter = voiced_ratio = 0.0

    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    pause_ratio = float(np.mean(rms_db < -35.0))

    features = np.array([
        *band_means,
        float(log_mel.std()),
        float(centroid.mean()), float(centroid.std()),
        float(bandwidth.mean()), float(bandwidth.std()),
        float(rolloff.mean()), float(rolloff.std()),
        float(flatness.mean()), float(flatness.std()),
        float(zcr.mean()), float(zcr.std()),
        float(rms.mean()), float(rms.std()),
        float(flux.mean()) if flux.size else 0.0,
        float(flux.std()) if flux.size else 0.0,
        float(hf_ratio),
        f0_mean, f0_std, voiced_ratio,
        pause_ratio, jitter,
    ], dtype=np.float32)

    if features.size != len(DSP_NAMES):
        raise RuntimeError(
            f"DSP 特征维度不一致：期望 {len(DSP_NAMES)}，实际 {features.size}"
        )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def aggregate_windows(per_window: np.ndarray) -> np.ndarray:
    """窗口级特征 → 文件级特征：各维均值 + 各维标准差。"""
    values = np.atleast_2d(np.asarray(per_window, dtype=np.float32))
    return np.hstack([values.mean(axis=0), values.std(axis=0)]).astype(np.float32)


class Wav2Vec2Encoder:
    """冻结 wav2vec2 语音编码器（只做前向，不参与反向传播）。

    输出约定：对每个音频窗口取 ``last_hidden_state`` 在时间维的均值，
    得到 hidden_size（base 模型为 768）维向量。所有窗口等长（2 s），
    因此无需处理 attention mask；mask 只影响零填充部分，均值池化可忽略。
    """

    def __init__(self, model_name: str = WAV2VEC2_MODEL) -> None:
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2Model

        self.torch = torch
        self.model_name = model_name
        self.source = resolve_wav2vec_source(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoFeatureExtractor.from_pretrained(self.source)
        self.model = Wav2Vec2Model.from_pretrained(self.source).to(self.device)
        self.model.eval()
        self.hidden_size = int(self.model.config.hidden_size)

    def encode(self, waves: list[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """批量编码等长波形，返回 [N, hidden_size] 的均值池化嵌入。"""
        outputs: list[np.ndarray] = []
        with self.torch.inference_mode():
            for start in range(0, len(waves), batch_size):
                batch = [
                    np.asarray(wave, dtype=np.float32)
                    for wave in waves[start:start + batch_size]
                ]
                inputs = self.processor(
                    batch, sampling_rate=SAMPLE_RATE, return_tensors="pt"
                )
                inputs = {
                    key: value.to(self.device) for key, value in inputs.items()
                }
                hidden = self.model(**inputs).last_hidden_state
                pooled = hidden.mean(dim=1)
                outputs.append(pooled.cpu().numpy().astype(np.float32))
        if not outputs:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        return np.concatenate(outputs, axis=0)


class AudioFeatureExtractor:
    """音频特征提取门面：训练脚本与运行时检测器共用。

    ``allow_wav2vec=False`` 或环境变量 ``MMDET_P3_NO_WAV2VEC=1`` 时
    只提取 DSP 特征。下载/加载失败不会中断流程，而是记录
    ``wav2vec_error``，由调用方在报告与证据中明确说明降级原因。
    """

    def __init__(
        self,
        wav2vec_model: str = WAV2VEC2_MODEL,
        allow_wav2vec: bool = True,
    ) -> None:
        self.wav2vec_model = wav2vec_model
        self.encoder: Wav2Vec2Encoder | None = None
        self.wav2vec_error: str | None = None

        enabled = allow_wav2vec and os.environ.get("MMDET_P3_NO_WAV2VEC") != "1"
        if enabled:
            try:
                self.encoder = Wav2Vec2Encoder(wav2vec_model)
            except Exception as exc:  # 下载失败/离线/显存不足都走降级路径
                self.wav2vec_error = f"{type(exc).__name__}: {exc}"

    @property
    def wav2vec_available(self) -> bool:
        return self.encoder is not None

    def extract(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        """提取单个音频文件的全部分支特征。"""
        wave = load_audio(path)
        windows, starts = split_windows(wave)
        per_window = np.vstack([frame_features(window) for window in windows])
        dsp = aggregate_windows(per_window)

        wav2vec: np.ndarray | None = None
        wav2vec_windows: np.ndarray | None = None
        if self.encoder is not None:
            wav2vec_windows = self.encoder.encode(windows)
            wav2vec = wav2vec_windows.mean(axis=0).astype(np.float32)

        return {
            "wave": wave,
            "dsp": dsp,
            "dsp_windows": per_window,
            "wav2vec": wav2vec,
            "wav2vec_windows": wav2vec_windows,
            "meta": {
                "duration_s": round(len(wave) / SAMPLE_RATE, 3),
                "sample_rate": SAMPLE_RATE,
                "n_windows": len(windows),
                "starts_s": starts,
                "window_seconds": WINDOW_SECONDS,
                "hop_seconds": HOP_SECONDS,
            },
            "wav2vec_available": self.wav2vec_available,
            "wav2vec_error": self.wav2vec_error,
            "wav2vec_source": (
                self.encoder.source if self.encoder is not None else None
            ),
        }
