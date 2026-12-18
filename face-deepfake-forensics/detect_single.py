# -*- coding: utf-8 -*-
"""
Face X-Ray 单图伪造检测脚本
============================
流程：加载 4-best_model.pth.tar -> dlib 人脸检测/裁剪 -> HRNet 推理
     -> 保存预测的 X-Ray 灰度图 (result_xray.jpg) 和日志 (result_log.txt)

用法：
    python detect_single.py
    python detect_single.py --image output.jpg --weights 4-best_model.pth.tar
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import dlib
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def imread_unicode(path):
    """cv2.imread 不支持中文路径，用 imdecode 兜底。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, image):
    """cv2.imwrite 不支持中文路径，用 imencode + tofile 兜底。"""
    ext = os.path.splitext(str(path))[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def get_boundingbox(face, width, height, scale=1.7):
    """
    dlib 人脸框 -> 正方形裁剪框（与原项目 detect_video.py 一致）。
    :return: x, y, size（左上角坐标与边长）
    """
    x1, y1 = face.left(), face.top()
    x2, y2 = face.right(), face.bottom()
    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

    x1 = max(int(center_x - size_bb // 2), 0)
    y1 = max(int(center_y - size_bb // 2), 0)
    # 防止越界
    size_bb = min(width - x1, size_bb)
    size_bb = min(height - y1, size_bb)
    return x1, y1, size_bb


def detect_largest_face(detector, image, upsample_levels=(0, 1, 2)):
    """依次尝试不同上采样倍数，返回面积最大的人脸框。"""
    for level in upsample_levels:
        faces = detector(image, level)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda r: r.area(), reverse=True)
            return faces[0], level, len(faces)
    return None, None, 0


# ----------------------------------------------------------------------------
# 模型加载 / 推理
# ----------------------------------------------------------------------------
def build_model(repo_dir, weights_path, device):
    """构建 HRDetectNet 并加载权重（兼容 DataParallel 的 module. 前缀）。"""
    repo_dir = Path(repo_dir).resolve()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from HRNet import get_net  # noqa: E402  (依赖 sys.path)

    cfg_file = repo_dir / "HRNet" / "hrnet_config" / "experiments" / \
        "cls_hrnet_w18_sgd_lr5e-2_wd1e-4_bs32_x100.yaml"
    if not cfg_file.is_file():
        raise FileNotFoundError("找不到 HRNet 配置文件: {}".format(cfg_file))

    net = get_net(cfg_file=str(cfg_file), devices=[device])

    if not Path(weights_path).is_file():
        raise FileNotFoundError("找不到模型权重: {}".format(weights_path))

    # 权重文件是完整 checkpoint（包含 epoch/optimizer 等），取出 state_dict
    try:
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    except TypeError:  # 旧版 torch 没有 weights_only 参数
        ckpt = torch.load(str(weights_path), map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    # 多卡训练保存的权重带 "module." 前缀，单卡加载时需要去掉
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k[7:] if k.startswith("module.") else k] = v

    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "权重与模型结构不匹配！missing={}, unexpected={}".format(
                list(missing)[:5], list(unexpected)[:5])
        )

    net = net.to(device)
    net.eval()
    meta = {
        "epoch": ckpt.get("epoch", None) if isinstance(ckpt, dict) else None,
        "best_auc": ckpt.get("best_auc", None) if isinstance(ckpt, dict) else None,
    }
    return net, meta


def predict(net, cropped_face, device):
    """cropped_face: BGR HxWx3 (256x256)。返回 (mask HxW float, probs tensor[2])。

    训练时使用 skimage.io.imread (RGB) + ToTensor，因此推理也转成 RGB。
    """
    rgb = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
    tensor = transforms.ToTensor()(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        mask, logits = net(tensor)
    probs = F.softmax(logits, dim=1)[0]          # [P(real), P(fake)]
    xray = mask[0, 0].clamp(0, 1).cpu().numpy()   # 256x256, [0,1]
    return xray, probs.cpu()


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def parse_args():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Face X-Ray 单图伪造检测（X-Ray 图 + 日志）")
    parser.add_argument("--image", default=str(base / "output.jpg"),
                        help="待检测图片路径 (默认: output.jpg)")
    parser.add_argument("--weights", default=str(base / "4-best_model.pth.tar"),
                        help="模型权重路径 (默认: 4-best_model.pth.tar)")
    parser.add_argument("--dlib-model", default=str(
        base / "shape_predictor_68_face_landmarks.dat"),
        help="dlib 68 点模型路径")
    parser.add_argument("--repo", default=str(base / "1-Face-X-Ray"),
                        help="Face-X-Ray 源码目录")
    parser.add_argument("--output-dir", default=str(base),
                        help="结果输出目录")
    parser.add_argument("--xray-name", default="result_xray.jpg",
                        help="X-Ray 灰度图文件名")
    parser.add_argument("--log-name", default="result_log.txt",
                        help="日志文件名")
    parser.add_argument("--device", default="auto",
                        help="auto / cuda / cpu")
    return parser.parse_args()


def main():
    # Windows 控制台默认 GBK，强制 UTF-8 避免中文乱码（Python 3.7+）
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()

    image_path = Path(args.image).resolve()
    weights_path = Path(args.weights).resolve()
    dlib_path = Path(args.dlib_model).resolve()
    repo_dir = Path(args.repo).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    xray_path = out_dir / args.xray_name
    overlay_path = out_dir / (Path(args.xray_name).stem + "_overlay.jpg")
    log_path = out_dir / args.log_name

    # ---------------- 设备 ----------------
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA 但当前环境不可用，请检查 PyTorch 安装。")

    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("=" * 60)
    log("Face X-Ray 单图检测")
    log("=" * 60)
    log("时间            : {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    log("图片            : {}".format(image_path))
    log("权重            : {}".format(weights_path))
    log("dlib 模型       : {}".format(dlib_path))

    if not image_path.is_file():
        raise FileNotFoundError("找不到图片: {}".format(image_path))
    if not dlib_path.is_file():
        raise FileNotFoundError("找不到 dlib 模型: {}".format(dlib_path))

    image = imread_unicode(image_path)
    if image is None:
        raise ValueError("图片读取失败: {}".format(image_path))
    height, width = image.shape[:2]
    log("图片尺寸        : {}x{}".format(width, height))
    log("设备            : {} {}".format(
        device, "({})".format(torch.cuda.get_device_name(device))
        if device.type == "cuda" else ""))

    # ---------------- 加载模型 ----------------
    t0 = time.time()
    log("加载模型 ...")
    net, meta = build_model(repo_dir, weights_path, device)
    log("模型加载完成    : {:.2f}s".format(time.time() - t0))
    if meta["epoch"] is not None:
        log("Checkpoint epoch: {}".format(meta["epoch"]))
    if meta["best_auc"] is not None:
        log("Checkpoint AUC  : {:.4f}".format(float(meta["best_auc"])))

    # ---------------- dlib 人脸预处理 ----------------
    detector = dlib.get_frontal_face_detector()
    # 提前加载 68 点模型，确保 dlib 环境与 .dat 文件可用
    predictor = dlib.shape_predictor(str(dlib_path))

    face, upsample, num_faces = detect_largest_face(detector, image)
    if face is None:
        log("错误：未检测到人脸，无法检测。")
        log_path.write_text("\n".join(log_lines), encoding="utf-8")
        return 2

    landmarks_count = 0
    try:
        landmarks = predictor(image, face)
        landmarks_count = len(landmarks.parts())
    except Exception as exc:  # 关键点只用于自检，失败不影响主流程
        log("提示：68 点关键点提取失败（不影响检测）: {}".format(exc))

    x, y, size = get_boundingbox(face, width, height)
    log("人脸检测        : {} 张人脸, 采用最大脸".format(num_faces))
    log("dlib 关键点     : {} 点".format(landmarks_count))
    log("人脸框          : x={}, y={}, w={}, h={}, crop={}x{} (scale=1.7)".format(
        face.left(), face.top(), face.right() - face.left(),
        face.bottom() - face.top(), size, size))
    log("检测上采样倍数  : {}".format(upsample))

    crop = image[y:y + size, x:x + size]
    if crop.size == 0:
        raise ValueError("裁剪区域为空，请检查人脸框。")
    crop_256 = cv2.resize(crop, (256, 256))

    # ---------------- 推理 ----------------
    t1 = time.time()
    xray, probs = predict(net, crop_256, device)
    cost = (time.time() - t1) * 1000
    fake_prob = float(probs[1])
    real_prob = float(probs[0])
    pred = int(torch.argmax(probs).item())
    label = "FAKE" if pred == 1 else "REAL"

    log("推理耗时        : {:.2f} ms".format(cost))
    log("Softmax         : real={:.6f}, fake={:.6f}".format(real_prob, fake_prob))
    log("X-Ray 数值      : min={:.4f}, max={:.4f}, mean={:.4f}".format(
        float(xray.min()), float(xray.max()), float(xray.mean())))
    log("预测结果        : {} (阈值 0.5)".format(label))
    log("置信度          : {:.6f}".format(fake_prob if pred == 1 else real_prob))

    # ---------------- 保存 X-Ray 灰度图 ----------------
    xray_u8 = (xray * 255.0).astype(np.uint8)          # 256x256
    if not imwrite_unicode(xray_path, xray_u8):
        raise IOError("X-Ray 图保存失败: {}".format(xray_path))
    log("X-Ray 灰度图    : {} ({}x{}, 灰度, 均值={:.2f})".format(
        xray_path, xray_u8.shape[1], xray_u8.shape[0], float(xray_u8.mean())))

    # 叠加可视化：红色表示模型预测的伪造区域
    overlay = crop_256.astype(np.float32).copy()
    red = np.zeros_like(overlay)
    red[:, :, 2] = 255.0
    alpha = np.clip(xray[..., None], 0.0, 1.0)
    overlay = overlay * (1 - alpha) + red * alpha
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    if imwrite_unicode(overlay_path, overlay):
        log("叠加可视化      : {}".format(overlay_path))
    else:
        log("提示：叠加图保存失败，已忽略。")

    log("-" * 60)
    log("[RESULT] label={} fake_prob={:.6f} real_prob={:.6f} -> {}".format(
        label, fake_prob, real_prob, xray_path.name))
    log("=" * 60)

    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n日志已保存: {}".format(log_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
