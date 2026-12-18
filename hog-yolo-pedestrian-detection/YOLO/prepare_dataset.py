import random
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset" / "PennFudanPed"
OUTPUT = ROOT / "dataset" / "pennfudan_yolo"

SIZE_PATTERN = re.compile(
    r"Image size \(X x Y x C\) : (\d+) x (\d+) x \d+"
)
BOX_PATTERN = re.compile(
    r"Bounding box for object \d+ .*?: "
    r"\((\d+), (\d+)\) - \((\d+), (\d+)\)"
)


def convert_annotation(annotation_path):
    text = annotation_path.read_text(encoding="utf-8")

    size = SIZE_PATTERN.search(text)
    if size is None:
        raise ValueError(f"读不到图片尺寸：{annotation_path}")

    image_width, image_height = map(int, size.groups())
    boxes = BOX_PATTERN.findall(text)

    yolo_lines = []
    for xmin, ymin, xmax, ymax in boxes:
        xmin, ymin, xmax, ymax = map(
            int, (xmin, ymin, xmax, ymax)
        )

        center_x = ((xmin + xmax) / 2) / image_width
        center_y = ((ymin + ymax) / 2) / image_height
        box_width = (xmax - xmin) / image_width
        box_height = (ymax - ymin) / image_height

        yolo_lines.append(
            f"0 {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    return yolo_lines


def main():
    image_dir = SOURCE / "PNGImages"
    annotation_dir = SOURCE / "Annotation"
    images = sorted(image_dir.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"没有找到 PNG 图片：{image_dir}")

    # 固定随机种子，方便复现实验的数据划分
    random.Random(42).shuffle(images)

    train_end = int(len(images) * 0.7)
    val_end = int(len(images) * 0.9)
    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split_name, split_images in splits.items():
        output_images = OUTPUT / "images" / split_name
        output_labels = OUTPUT / "labels" / split_name
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            annotation_path = annotation_dir / f"{image_path.stem}.txt"
            if not annotation_path.is_file():
                raise FileNotFoundError(f"缺少标注文件：{annotation_path}")

            labels = convert_annotation(annotation_path)

            shutil.copy2(image_path, output_images / image_path.name)
            label_path = output_labels / f"{image_path.stem}.txt"
            label_path.write_text(
                "\n".join(labels) + "\n",
                encoding="utf-8",
            )

        print(f"{split_name} 图片数：{len(split_images)}")

    yaml_text = (
        f'path: "{OUTPUT.as_posix()}"\n'
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
    )
    (OUTPUT / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"YOLO 格式数据集已生成：{OUTPUT}")
    print(f"数据配置文件：{OUTPUT / 'data.yaml'}")


if __name__ == "__main__":
    main()