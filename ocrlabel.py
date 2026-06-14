#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from datetime import datetime
from statistics import mean

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("需要安装 Pillow: pip install Pillow")
    sys.exit(1)

CONFIG_FILE = ".labelrc"
ANNOTATION_EXT = ".json"
HISTORY_DIR = ".history"

ASCII_RAMP = " .:-=+*#%@"


def load_config(project_dir=None):
    if project_dir is None:
        project_dir = os.getcwd()
    config_path = os.path.join(project_dir, CONFIG_FILE)
    if not os.path.exists(config_path):
        print(f"未找到项目配置 {CONFIG_FILE}，请先运行 init 命令")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config, project_dir=None):
    if project_dir is None:
        project_dir = os.getcwd()
    config_path = os.path.join(project_dir, CONFIG_FILE)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_annotations(annotation_path):
    if os.path.exists(annotation_path):
        with open(annotation_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"image": "", "width": 0, "height": 0, "boxes": []}


def save_annotations(annotation_path, data, action=None, details=None):
    os.makedirs(os.path.dirname(annotation_path) or ".", exist_ok=True)
    if action is not None:
        save_history(annotation_path, data, action, details)
    with open(annotation_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def box_iou(box1, box2):
    x1 = max(box1["x1"], box2["x1"])
    y1 = max(box1["y1"], box2["y1"])
    x2 = min(box1["x2"], box2["x2"])
    y2 = min(box1["y2"], box2["y2"])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    area2 = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def box_overlap_ratio(box1, box2):
    x1 = max(box1["x1"], box2["x1"])
    y1 = max(box1["y1"], box2["y1"])
    x2 = min(box1["x2"], box2["x2"])
    y2 = min(box1["y2"], box2["y2"])
    if x1 >= x2 or y1 >= y2:
        return 0.0, 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    area2 = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    return inter / area1 if area1 > 0 else 0.0, inter / area2 if area2 > 0 else 0.0


def box_area(box):
    return (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])


def save_history(annotation_path, data, action, details=None):
    ann_dir = os.path.dirname(annotation_path) or "."
    history_dir = os.path.join(ann_dir, HISTORY_DIR)
    os.makedirs(history_dir, exist_ok=True)
    base = Path(annotation_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    history_file = os.path.join(history_dir, f"{base}_{timestamp}.json")
    snapshot = json.loads(json.dumps(data))
    record = {
        "timestamp": datetime.now().isoformat(),
        "action": action,
        "details": details or {},
        "snapshot": snapshot,
    }
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return history_file


def get_history_files(annotation_path):
    ann_dir = os.path.dirname(annotation_path) or "."
    history_dir = os.path.join(ann_dir, HISTORY_DIR)
    base = Path(annotation_path).stem
    if not os.path.isdir(history_dir):
        return []
    files = []
    for f in sorted(os.listdir(history_dir), reverse=True):
        if f.startswith(base + "_") and f.endswith(".json"):
            files.append(os.path.join(history_dir, f))
    return files


def load_history_record(history_path):
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_image_files(img_dir):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = []
    if not os.path.isdir(img_dir):
        return files
    for f in sorted(os.listdir(img_dir)):
        if Path(f).suffix.lower() in exts:
            files.append(f)
    return files


def get_annotation_path(config, image_name):
    ann_dir = config.get("annotation_dir", "annotations")
    base = Path(image_name).stem + ANNOTATION_EXT
    return os.path.join(ann_dir, base)


def image_to_ascii(img_path, width=80):
    try:
        img = Image.open(img_path).convert("L")
    except Exception as e:
        return f"无法打开图片: {e}"
    aspect = img.height / img.width
    char_aspect = 0.5
    height = int(width * aspect * char_aspect)
    if height < 1:
        height = 1
    img = img.resize((width, height))
    pixels = list(img.tobytes())
    lines = []
    for y in range(height):
        row = ""
        for x in range(width):
            pixel = pixels[y * width + x]
            idx = int(pixel / 256 * len(ASCII_RAMP))
            if idx >= len(ASCII_RAMP):
                idx = len(ASCII_RAMP) - 1
            row += ASCII_RAMP[idx]
        lines.append(row)
    return "\n".join(lines)


def cmd_init(args):
    project_dir = args.project_dir or os.getcwd()
    img_dir = args.image_dir or "images"
    ann_dir = args.annotation_dir or "annotations"
    default_lang = args.default_lang or "zh"
    export_format = args.export_format or "coco"

    abs_img_dir = os.path.join(project_dir, img_dir)
    abs_ann_dir = os.path.join(project_dir, ann_dir)
    os.makedirs(abs_img_dir, exist_ok=True)
    os.makedirs(abs_ann_dir, exist_ok=True)

    config = {
        "version": "1.0",
        "created": datetime.now().isoformat(),
        "default_lang": default_lang,
        "image_dir": img_dir,
        "annotation_dir": ann_dir,
        "export_format": export_format,
        "project_dir": project_dir,
    }
    save_config(config, project_dir)
    print(f"项目已初始化: {project_dir}")
    print(f"  图片目录:   {img_dir}")
    print(f"  标注目录:   {ann_dir}")
    print(f"  默认语言:   {default_lang}")
    print(f"  导出格式:   {export_format}")


def cmd_add(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]
    image_name = args.image
    img_path = os.path.join(img_dir, image_name)

    if not os.path.exists(img_path):
        print(f"图片不存在: {img_path}")
        sys.exit(1)

    try:
        img = Image.open(img_path)
        w, h = img.size
    except Exception as e:
        print(f"无法打开图片: {e}")
        sys.exit(1)

    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)
    if os.path.exists(ann_path):
        print(f"标注文件已存在: {ann_path}")
        ann = load_annotations(ann_path)
    else:
        ann = {"image": image_name, "width": w, "height": h, "boxes": []}
        save_annotations(ann_path, ann, action="create", details={"image": image_name})
        print(f"已创建标注文件: {ann_path}")

    print(f"图片: {image_name} ({w}x{h})")
    print(f"当前标注数: {len(ann['boxes'])}")
    print("\nASCII 预览:")
    print(image_to_ascii(img_path, width=min(80, shutil.get_terminal_size().columns - 2)))


def cmd_add_box(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img_dir = config["image_dir"]

    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        img_path = os.path.join(img_dir, image_name)
        if not os.path.exists(img_path):
            print(f"图片不存在: {img_path}")
            sys.exit(1)
        img = Image.open(img_path)
        w, h = img.size
        ann = {"image": image_name, "width": w, "height": h, "boxes": []}
    else:
        ann = load_annotations(ann_path)

    coords = args.coords.split(",")
    if len(coords) != 4:
        print("坐标格式: x1,y1,x2,y2")
        sys.exit(1)
    try:
        x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
    except ValueError:
        print("坐标必须为整数")
        sys.exit(1)

    text = args.text
    lang = args.lang or config.get("default_lang", "zh")
    if lang not in ("zh", "en", "num"):
        print("语言标签必须为 zh/en/num")
        sys.exit(1)

    box_id = max([b["id"] for b in ann["boxes"]], default=0) + 1
    box = {
        "id": box_id,
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "text": text,
        "lang": lang,
    }
    ann["boxes"].append(box)
    save_annotations(ann_path, ann, action="add_box", details={"box_id": box_id, "coords": [x1, y1, x2, y2], "text": text})
    print(f"已添加标注 #{box_id}: ({x1},{y1})-({x2},{y2}) \"{text}\" [{lang}]")


def cmd_modify_box(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        print(f"标注文件不存在: {ann_path}")
        sys.exit(1)

    ann = load_annotations(ann_path)
    box_id = args.box_id
    box = None
    for b in ann["boxes"]:
        if b["id"] == box_id:
            box = b
            break
    if box is None:
        print(f"标注 #{box_id} 不存在")
        sys.exit(1)

    if args.coords:
        parts = args.coords.split(",")
        if len(parts) != 4:
            print("坐标格式: x1,y1,x2,y2")
            sys.exit(1)
        try:
            box["x1"], box["y1"], box["x2"], box["y2"] = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            print("坐标必须为整数")
            sys.exit(1)

    if args.text:
        box["text"] = args.text

    if args.lang:
        if args.lang not in ("zh", "en", "num"):
            print("语言标签必须为 zh/en/num")
            sys.exit(1)
        box["lang"] = args.lang

    save_annotations(ann_path, ann, action="modify_box", details={"box_id": box_id, "coords": [box["x1"], box["y1"], box["x2"], box["y2"]], "text": box["text"]})
    print(f"已修改标注 #{box_id}: ({box['x1']},{box['y1']})-({box['x2']},{box['y2']}) \"{box['text']}\" [{box['lang']}]")


def cmd_delete_box(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        print(f"标注文件不存在: {ann_path}")
        sys.exit(1)

    ann = load_annotations(ann_path)
    box_id = args.box_id
    deleted_box = None
    for b in ann["boxes"]:
        if b["id"] == box_id:
            deleted_box = dict(b)
            break
    original_len = len(ann["boxes"])
    ann["boxes"] = [b for b in ann["boxes"] if b["id"] != box_id]
    if len(ann["boxes"]) == original_len:
        print(f"标注 #{box_id} 不存在")
        sys.exit(1)

    save_annotations(ann_path, ann, action="delete_box", details={"box_id": box_id, "deleted": deleted_box})
    print(f"已删除标注 #{box_id}")


def cmd_list_images(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]
    files = get_image_files(img_dir)

    if not files:
        print("目录中没有图片文件")
        return

    header = f"{'文件名':<30} {'尺寸':<14} {'已标注':<8} {'区域数':<8}"
    print(header)
    print("-" * len(header))

    for f in files:
        img_path = os.path.join(img_dir, f)
        try:
            img = Image.open(img_path)
            size_str = f"{img.width}x{img.height}"
        except Exception:
            size_str = "无法读取"

        ann_path = os.path.join(ann_dir, Path(f).stem + ANNOTATION_EXT)
        if os.path.exists(ann_path):
            ann = load_annotations(ann_path)
            labeled = "是" if ann["boxes"] else "否"
            box_count = len(ann["boxes"])
        else:
            labeled = "否"
            box_count = 0

        print(f"{f:<30} {size_str:<14} {labeled:<8} {box_count:<8}")


def cmd_preview(args):
    config = load_config()
    img_dir = config["image_dir"]
    image_name = args.image
    img_path = os.path.join(img_dir, image_name)

    if not os.path.exists(img_path):
        print(f"图片不存在: {img_path}")
        sys.exit(1)

    term_width = shutil.get_terminal_size().columns - 2
    width = args.width or min(80, term_width)
    print(image_to_ascii(img_path, width=width))


def cmd_export_voc(ann_dir, export_dir, img_dir):
    os.makedirs(export_dir, exist_ok=True)
    count = 0
    for ann_file in sorted(os.listdir(ann_dir)):
        if not ann_file.endswith(ANNOTATION_EXT):
            continue
        ann = load_annotations(os.path.join(ann_dir, ann_file))
        if not ann["boxes"]:
            continue

        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = img_dir
        ET.SubElement(root, "filename").text = ann["image"]
        size_el = ET.SubElement(root, "size")
        ET.SubElement(size_el, "width").text = str(ann["width"])
        ET.SubElement(size_el, "height").text = str(ann["height"])
        ET.SubElement(size_el, "depth").text = "3"

        for box in ann["boxes"]:
            obj_el = ET.SubElement(root, "object")
            ET.SubElement(obj_el, "name").text = box["lang"]
            ET.SubElement(obj_el, "text").text = box["text"]
            bndbox = ET.SubElement(obj_el, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(box["x1"])
            ET.SubElement(bndbox, "ymin").text = str(box["y1"])
            ET.SubElement(bndbox, "xmax").text = str(box["x2"])
            ET.SubElement(bndbox, "ymax").text = str(box["y2"])

        xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
        xml_name = Path(ann_file).stem + ".xml"
        with open(os.path.join(export_dir, xml_name), "w", encoding="utf-8") as f:
            f.write(xml_str)
        count += 1
    return count


def cmd_export_coco(ann_dir, export_dir, img_dir):
    os.makedirs(export_dir, exist_ok=True)
    coco = {
        "info": {"description": "OCR Label Export", "version": "1.0", "date_created": datetime.now().isoformat()},
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "zh", "supercategory": "text"},
            {"id": 2, "name": "en", "supercategory": "text"},
            {"id": 3, "name": "num", "supercategory": "text"},
        ],
    }
    cat_map = {"zh": 1, "en": 2, "num": 3}
    ann_id = 1

    for img_id, ann_file in enumerate(sorted(os.listdir(ann_dir)), start=1):
        if not ann_file.endswith(ANNOTATION_EXT):
            continue
        ann = load_annotations(os.path.join(ann_dir, ann_file))
        if not ann["boxes"]:
            continue

        coco["images"].append({
            "id": img_id,
            "file_name": ann["image"],
            "width": ann["width"],
            "height": ann["height"],
        })

        for box in ann["boxes"]:
            w = box["x2"] - box["x1"]
            h = box["y2"] - box["y1"]
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_map.get(box["lang"], 1),
                "bbox": [box["x1"], box["y1"], w, h],
                "area": w * h,
                "text": box["text"],
                "iscrowd": 0,
            })
            ann_id += 1

    out_path = os.path.join(export_dir, "coco_annotations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)
    return len(coco["images"])


def cmd_export_yolo(ann_dir, export_dir, img_dir):
    os.makedirs(export_dir, exist_ok=True)
    cat_map = {"zh": 0, "en": 1, "num": 2}
    count = 0

    for ann_file in sorted(os.listdir(ann_dir)):
        if not ann_file.endswith(ANNOTATION_EXT):
            continue
        ann = load_annotations(os.path.join(ann_dir, ann_file))
        if not ann["boxes"]:
            continue

        img_w = ann["width"]
        img_h = ann["height"]
        if img_w == 0 or img_h == 0:
            continue

        lines = []
        for box in ann["boxes"]:
            cat_id = cat_map.get(box["lang"], 0)
            cx = ((box["x1"] + box["x2"]) / 2) / img_w
            cy = ((box["y1"] + box["y2"]) / 2) / img_h
            bw = (box["x2"] - box["x1"]) / img_w
            bh = (box["y2"] - box["y1"]) / img_h
            lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        txt_name = Path(ann_file).stem + ".txt"
        with open(os.path.join(export_dir, txt_name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        txt_meta = Path(ann_file).stem + "_classes.txt"
        with open(os.path.join(export_dir, txt_meta), "w", encoding="utf-8") as f:
            f.write("zh\nen\nnum\n")

        count += 1
    return count


def cmd_export(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img_dir = config["image_dir"]
    fmt = args.format or config.get("export_format", "coco")
    export_dir = args.output or "export"

    if not os.path.isdir(ann_dir) or not os.listdir(ann_dir):
        print("没有标注数据可导出")
        sys.exit(1)

    if fmt == "voc":
        count = cmd_export_voc(ann_dir, export_dir, img_dir)
        print(f"已导出 PASCAL VOC XML: {count} 个文件 -> {export_dir}/")
    elif fmt == "coco":
        count = cmd_export_coco(ann_dir, export_dir, img_dir)
        print(f"已导出 COCO JSON: {count} 张图片 -> {export_dir}/coco_annotations.json")
    elif fmt == "yolo":
        count = cmd_export_yolo(ann_dir, export_dir, img_dir)
        print(f"已导出 YOLO TXT: {count} 个文件 -> {export_dir}/")
    else:
        print(f"不支持的格式: {fmt} (支持: voc, coco, yolo)")
        sys.exit(1)


def cmd_auto_grid(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]
    image_name = args.image
    img_path = os.path.join(img_dir, image_name)

    if not os.path.exists(img_path):
        print(f"图片不存在: {img_path}")
        sys.exit(1)

    img = Image.open(img_path)
    w, h = img.size
    rows = args.rows
    cols = args.cols
    lang = args.lang or config.get("default_lang", "zh")

    cell_w = w // cols
    cell_h = h // rows

    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)
    ann = load_annotations(ann_path) if os.path.exists(ann_path) else {
        "image": image_name, "width": w, "height": h, "boxes": []
    }
    if ann["width"] == 0:
        ann["width"] = w
        ann["height"] = h
        ann["image"] = image_name

    next_id = max([b["id"] for b in ann["boxes"]], default=0) + 1
    added = 0

    for r in range(rows):
        for c in range(cols):
            x1 = c * cell_w
            y1 = r * cell_h
            x2 = min((c + 1) * cell_w, w)
            y2 = min((r + 1) * cell_h, h)
            box = {
                "id": next_id + added,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "text": f"R{r+1}C{c+1}",
                "lang": lang,
            }
            ann["boxes"].append(box)
            added += 1

    save_annotations(ann_path, ann, action="auto_grid", details={"rows": rows, "cols": cols, "added": added})
    print(f"已添加 {added} 个网格区域 ({rows}x{cols}) 到 {image_name}")


def cmd_copy_box(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img_dir = config["image_dir"]
    src_name = args.source
    dst_name = args.dest

    src_ann_path = os.path.join(ann_dir, Path(src_name).stem + ANNOTATION_EXT)
    if not os.path.exists(src_ann_path):
        print(f"源标注文件不存在: {src_ann_path}")
        sys.exit(1)

    src_ann = load_annotations(src_ann_path)
    if not src_ann["boxes"]:
        print("源图片没有标注")
        sys.exit(1)

    dst_img_path = os.path.join(img_dir, dst_name)
    if not os.path.exists(dst_img_path):
        print(f"目标图片不存在: {dst_img_path}")
        sys.exit(1)

    dst_img = Image.open(dst_img_path)
    dst_ann_path = os.path.join(ann_dir, Path(dst_name).stem + ANNOTATION_EXT)
    dst_ann = load_annotations(dst_ann_path) if os.path.exists(dst_ann_path) else {
        "image": dst_name, "width": dst_img.width, "height": dst_img.height, "boxes": []
    }

    next_id = max([b["id"] for b in dst_ann["boxes"]], default=0) + 1
    added = 0

    for box in src_ann["boxes"]:
        if args.box_ids and box["id"] not in args.box_ids:
            continue
        new_box = dict(box)
        new_box["id"] = next_id + added
        dst_ann["boxes"].append(new_box)
        added += 1

    save_annotations(dst_ann_path, dst_ann, action="copy_box", details={"source": src_name, "dest": dst_name, "added": added})
    print(f"已复制 {added} 个标注从 {src_name} 到 {dst_name}")


def cmd_validate(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img_dir = config["image_dir"]

    if not os.path.isdir(ann_dir):
        print("标注目录不存在")
        return

    errors = []
    checked = 0

    for ann_file in sorted(os.listdir(ann_dir)):
        if not ann_file.endswith(ANNOTATION_EXT):
            continue
        ann = load_annotations(os.path.join(ann_dir, ann_file))
        img_w = ann["width"]
        img_h = ann["height"]

        for box in ann["boxes"]:
            checked += 1
            issues = []
            if box["x1"] < 0 or box["y1"] < 0:
                issues.append("坐标为负")
            if box["x2"] > img_w or box["y2"] > img_h:
                issues.append("坐标超出图片范围")
            if box["x1"] >= box["x2"] or box["y1"] >= box["y2"]:
                issues.append("坐标无效(x1>=x2 或 y1>=y2)")
            if not box["text"].strip():
                issues.append("标注文本为空")
            if issues:
                errors.append(f"  {ann['image']} #{box['id']}: {', '.join(issues)}")

    print(f"检查了 {checked} 个区域")
    if errors:
        print(f"发现 {len(errors)} 个问题:")
        for e in errors:
            print(e)
    else:
        print("所有标注坐标有效")


def cmd_stats(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]

    image_files = get_image_files(img_dir)
    total_images = len(image_files)
    labeled_images = 0
    unlabeled_images = 0
    total_boxes = 0
    lang_dist = {"zh": 0, "en": 0, "num": 0}
    total_area = 0
    total_image_area = 0

    for f in image_files:
        img_path = os.path.join(img_dir, f)
        try:
            img = Image.open(img_path)
            img_w, img_h = img.size
        except Exception:
            continue

        total_image_area += img_w * img_h
        ann_path = os.path.join(ann_dir, Path(f).stem + ANNOTATION_EXT)

        if os.path.exists(ann_path):
            ann = load_annotations(ann_path)
            if ann["boxes"]:
                labeled_images += 1
                for box in ann["boxes"]:
                    total_boxes += 1
                    lang_dist[box.get("lang", "zh")] = lang_dist.get(box.get("lang", "zh"), 0) + 1
                    area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
                    total_area += area
            else:
                unlabeled_images += 1
        else:
            unlabeled_images += 1

    avg_boxes = total_boxes / labeled_images if labeled_images > 0 else 0
    coverage = (total_area / total_image_area * 100) if total_image_area > 0 else 0

    print("=" * 40)
    print("标注统计")
    print("=" * 40)
    print(f"图片总数:       {total_images}")
    print(f"已标注图片数:   {labeled_images}")
    print(f"未标注图片数:   {unlabeled_images}")
    print(f"总区域数:       {total_boxes}")
    print(f"语言分布:       zh={lang_dist.get('zh',0)}  en={lang_dist.get('en',0)}  num={lang_dist.get('num',0)}")
    print(f"平均区域数/图:  {avg_boxes:.1f}")
    print(f"标注覆盖率:     {coverage:.1f}%")
    print("=" * 40)


def cmd_progress(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]
    image_files = get_image_files(img_dir)
    total = len(image_files)
    done = 0

    for f in image_files:
        ann_path = os.path.join(ann_dir, Path(f).stem + ANNOTATION_EXT)
        if os.path.exists(ann_path):
            ann = load_annotations(ann_path)
            if ann["boxes"]:
                done += 1

    pct = (done / total * 100) if total > 0 else 0
    bar_len = 30
    filled = int(bar_len * pct / 100)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"进度: [{bar}] {pct:.0f}% ({done}/{total})")


def cmd_suggest(args):
    config = load_config()
    img_dir = config["image_dir"]
    ann_dir = config["annotation_dir"]
    image_name = args.image
    img_path = os.path.join(img_dir, image_name)

    if not os.path.exists(img_path):
        print(f"图片不存在: {img_path}")
        sys.exit(1)

    img = Image.open(img_path)
    target_w, target_h = img.size

    ref_images = []
    if args.reference:
        for ref in args.reference:
            ref_path = os.path.join(ann_dir, Path(ref).stem + ANNOTATION_EXT)
            if os.path.exists(ref_path):
                ref_images.append(load_annotations(ref_path))
            else:
                print(f"参考标注不存在: {ref_path}")
    else:
        prefix = Path(image_name).stem.split("_")[0] if "_" in Path(image_name).stem else ""
        for ann_file in sorted(os.listdir(ann_dir)):
            if not ann_file.endswith(ANNOTATION_EXT):
                continue
            if Path(ann_file).stem == Path(image_name).stem:
                continue
            ref_ann = load_annotations(os.path.join(ann_dir, ann_file))
            if not ref_ann["boxes"]:
                continue
            if prefix and not Path(ann_file).stem.startswith(prefix):
                if ref_ann["width"] != target_w or ref_ann["height"] != target_h:
                    continue
            ref_images.append(ref_ann)

    if not ref_images:
        print("没有找到可用的参考标注")
        sys.exit(1)

    print(f"使用 {len(ref_images)} 张参考标注进行模板学习...")

    template_boxes = []
    for ref in ref_images:
        if ref["width"] == 0 or ref["height"] == 0:
            continue
        scale_x = target_w / ref["width"]
        scale_y = target_h / ref["height"]
        for box in ref["boxes"]:
            template_boxes.append({
                "rx1": box["x1"] / ref["width"],
                "ry1": box["y1"] / ref["height"],
                "rx2": box["x2"] / ref["width"],
                "ry2": box["y2"] / ref["height"],
                "lang": box["lang"],
                "text_hint": box["text"],
            })

    if not template_boxes:
        print("模板为空，无法生成建议")
        sys.exit(1)

    n = len(ref_images)
    avg_boxes = []
    per_cluster = len(template_boxes) // n if n > 0 else len(template_boxes)
    cluster_size = per_cluster if per_cluster > 0 else len(template_boxes)

    positions = list(zip(*[
        (t["rx1"], t["ry1"], t["rx2"], t["ry2"]) for t in template_boxes
    ]))
    if not positions:
        print("无有效模板数据")
        sys.exit(1)

    box_order = sorted(range(len(template_boxes)), key=lambda i: (template_boxes[i]["ry1"], template_boxes[i]["rx1"]))
    grouped = []
    seen = set()
    for idx in box_order:
        if idx in seen:
            continue
        t = template_boxes[idx]
        cluster = [t]
        seen.add(idx)
        for jdx in box_order:
            if jdx in seen or jdx == idx:
                continue
            u = template_boxes[jdx]
            dist = abs(t["rx1"] - u["rx1"]) + abs(t["ry1"] - u["ry1"]) + abs(t["rx2"] - u["rx2"]) + abs(t["ry2"] - u["ry2"])
            if dist < 0.2:
                cluster.append(u)
                seen.add(jdx)
        grouped.append(cluster)

    suggestions = []
    for cluster in grouped:
        avg_rx1 = mean(b["rx1"] for b in cluster)
        avg_ry1 = mean(b["ry1"] for b in cluster)
        avg_rx2 = mean(b["rx2"] for b in cluster)
        avg_ry2 = mean(b["ry2"] for b in cluster)
        langs = {}
        for b in cluster:
            langs[b["lang"]] = langs.get(b["lang"], 0) + 1
        lang = max(langs, key=langs.get) if langs else "zh"
        hints = [b["text_hint"] for b in cluster if b["text_hint"]]
        text_hint = hints[0] if hints else ""
        x1 = max(0, int(avg_rx1 * target_w))
        y1 = max(0, int(avg_ry1 * target_h))
        x2 = min(target_w, int(avg_rx2 * target_w))
        y2 = min(target_h, int(avg_ry2 * target_h))
        if x2 > x1 and y2 > y1:
            suggestions.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "lang": lang,
                "text_hint": text_hint,
            })

    if not suggestions:
        print("未生成有效建议区域")
        sys.exit(1)

    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)
    ann = load_annotations(ann_path) if os.path.exists(ann_path) else {
        "image": image_name, "width": target_w, "height": target_h, "boxes": []
    }
    if ann["width"] == 0:
        ann["width"] = target_w
        ann["height"] = target_h
        ann["image"] = image_name

    existing_ids = set(b["id"] for b in ann["boxes"])
    next_id = max(existing_ids, default=0) + 1

    print(f"\n为 {image_name} 生成 {len(suggestions)} 个建议区域:")
    print(f"{'序号':<6} {'坐标':<22} {'语言':<6} {'文本提示'}")
    print("-" * 70)
    for i, s in enumerate(suggestions):
        coord = f"({s['x1']},{s['y1']})-({s['x2']},{s['y2']})"
        hint = s["text_hint"][:20] if s["text_hint"] else "(无)"
        print(f"{i+1:<6} {coord:<22} {s['lang']:<6} {hint}")

    if args.accept_all:
        added = 0
        for s in suggestions:
            box = {
                "id": next_id + added,
                "x1": s["x1"], "y1": s["y1"], "x2": s["x2"], "y2": s["y2"],
                "text": s["text_hint"],
                "lang": s["lang"],
            }
            ann["boxes"].append(box)
            added += 1
        save_annotations(ann_path, ann, action="suggest_accept_all", details={"added": added})
        print(f"\n已自动接受全部 {added} 个建议区域")
        return

    if not args.interactive:
        print("\n使用 --accept-all 一键接受全部，或使用 --interactive 逐个确认")
        return

    added = 0
    for i, s in enumerate(suggestions):
        coord = f"({s['x1']},{s['y1']})-({s['x2']},{s['y2']})"
        print(f"\n建议 #{i+1}: {coord} [{s['lang']}] 提示: {s['text_hint'] or '(无)'}")
        resp = input("确认接受? [y/n/q(全部退出)]: ").strip().lower()
        if resp == "q":
            break
        if resp == "y":
            text = s["text_hint"]
            if not text:
                text_input = input("输入标注文本 (回车留空): ").strip()
                text = text_input
            lang_input = input(f"语言标签 [{s['lang']}]: ").strip()
            lang = lang_input if lang_input in ("zh", "en", "num") else s["lang"]
            box = {
                "id": next_id + added,
                "x1": s["x1"], "y1": s["y1"], "x2": s["x2"], "y2": s["y2"],
                "text": text,
                "lang": lang,
            }
            ann["boxes"].append(box)
            added += 1
            print(f"  -> 已添加 #{box['id']}")
        else:
            print("  -> 已跳过")

    if added > 0:
        save_annotations(ann_path, ann, action="suggest_interactive", details={"added": added, "total": len(suggestions)})
    print(f"\n完成: 添加了 {added}/{len(suggestions)} 个建议区域")


def cmd_merge(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        print(f"标注文件不存在: {ann_path}")
        sys.exit(1)

    ann = load_annotations(ann_path)
    boxes = ann["boxes"]
    if len(boxes) < 2:
        print("标注区域不足 2 个，无需合并")
        return

    threshold = args.threshold if args.threshold else 0.5
    merged = True
    merge_count = 0

    while merged:
        merged = False
        n = len(boxes)
        for i in range(n):
            if boxes[i] is None:
                continue
            for j in range(i + 1, n):
                if boxes[j] is None:
                    continue
                r1, r2 = box_overlap_ratio(boxes[i], boxes[j])
                if r1 >= threshold or r2 >= threshold:
                    b1, b2 = boxes[i], boxes[j]
                    new_box = {
                        "id": b1["id"],
                        "x1": min(b1["x1"], b2["x1"]),
                        "y1": min(b1["y1"], b2["y1"]),
                        "x2": max(b1["x2"], b2["x2"]),
                        "y2": max(b1["y2"], b2["y2"]),
                        "text": b1["text"] + (" " + b2["text"] if b2["text"] else ""),
                        "lang": b1["lang"],
                    }
                    boxes[i] = new_box
                    boxes[j] = None
                    merged = True
                    merge_count += 1
                    print(f"合并 #{b1['id']} 和 #{b2['id']} -> 新 #{new_box['id']}: \"{new_box['text']}\"")
                    break
            if merged:
                break
        boxes = [b for b in boxes if b is not None]

    ann["boxes"] = boxes
    if merge_count > 0:
        save_annotations(ann_path, ann, action="merge", details={"merge_count": merge_count, "threshold": threshold})
        print(f"\n共合并 {merge_count} 对重叠区域，剩余 {len(boxes)} 个区域")
    else:
        print(f"没有需要合并的重叠区域 (阈值={threshold})")


def cmd_check(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    issues_all = []

    if not os.path.isdir(ann_dir):
        print("标注目录不存在")
        return

    if args.image:
        image_name = args.image
        ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)
        files_to_check = [(image_name, ann_path)]
        if not os.path.exists(ann_path):
            print(f"标注文件不存在: {ann_path}")
            sys.exit(1)
    else:
        files_to_check = []
        for ann_file in sorted(os.listdir(ann_dir)):
            if not ann_file.endswith(ANNOTATION_EXT):
                continue
            ann_path = os.path.join(ann_dir, ann_file)
            files_to_check.append((ann_file, ann_path))

    total_checked = 0

    for image_name, ann_path in files_to_check:
        ann = load_annotations(ann_path)
        img_w = ann["width"]
        img_h = ann["height"]
        boxes = ann["boxes"]

        for i, box in enumerate(boxes):
            total_checked += 1
            area = box_area(box)
            if area < 100:
                issues_all.append({
                    "image": ann["image"],
                    "box_id": box["id"],
                    "type": "too_small",
                    "msg": f"面积过小: {area} 像素 (< 100)",
                    "severity": "warning",
                })

            if box["x1"] < 0 or box["y1"] < 0 or box["x2"] > img_w or box["y2"] > img_h:
                issues_all.append({
                    "image": ann["image"],
                    "box_id": box["id"],
                    "type": "out_of_bounds",
                    "msg": f"越界: 坐标 ({box['x1']},{box['y1']})-({box['x2']},{box['y2']}) 超出图片范围 ({img_w}x{img_h})",
                    "severity": "error",
                })

            text_len = len(box["text"].strip())
            if text_len > 0:
                density = text_len / area if area > 0 else 0
                if density > 0.5:
                    issues_all.append({
                        "image": ann["image"],
                        "box_id": box["id"],
                        "type": "density_high",
                        "msg": f"字密度异常高: {density:.3f} 字/像素 (字数={text_len}, 面积={area})",
                        "severity": "warning",
                    })
                elif density < 0.0001 and text_len > 0:
                    issues_all.append({
                        "image": ann["image"],
                        "box_id": box["id"],
                        "type": "density_low",
                        "msg": f"字密度异常低: {density:.5f} 字/像素 (字数={text_len}, 面积={area})",
                        "severity": "warning",
                    })

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                iou = box_iou(boxes[i], boxes[j])
                if iou > 0.8:
                    issues_all.append({
                        "image": ann["image"],
                        "box_id": f"{boxes[i]['id']} & {boxes[j]['id']}",
                        "type": "overlap",
                        "msg": f"重叠度过高: IoU={iou:.3f} (> 0.8)，可能为重复标记",
                        "severity": "error",
                    })

    print(f"检查了 {total_checked} 个区域")
    if not issues_all:
        print("未发现标注质量问题 ✓")
        return

    errors = [i for i in issues_all if i["severity"] == "error"]
    warnings = [i for i in issues_all if i["severity"] == "warning"]
    print(f"发现 {len(errors)} 个错误，{len(warnings)} 个警告:")
    print()

    current_img = None
    for issue in issues_all:
        if issue["image"] != current_img:
            current_img = issue["image"]
            print(f"[{current_img}]")
        marker = "✗" if issue["severity"] == "error" else "!"
        print(f"  {marker} #{issue['box_id']} [{issue['type']}]: {issue['msg']}")

    return issues_all


def cmd_fix(args):
    config = load_config()
    ann_dir = config["annotation_dir"]

    if not os.path.isdir(ann_dir):
        print("标注目录不存在")
        return

    if args.image:
        image_name = args.image
        ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)
        files_to_fix = [(image_name, ann_path)]
        if not os.path.exists(ann_path):
            print(f"标注文件不存在: {ann_path}")
            sys.exit(1)
    else:
        files_to_fix = []
        for ann_file in sorted(os.listdir(ann_dir)):
            if not ann_file.endswith(ANNOTATION_EXT):
                continue
            ann_path = os.path.join(ann_dir, ann_file)
            files_to_fix.append((ann_file, ann_path))

    total_fixed = 0
    total_removed = 0
    total_clipped = 0
    total_flagged = 0

    for image_name, ann_path in files_to_fix:
        ann = load_annotations(ann_path)
        img_w = ann["width"]
        img_h = ann["height"]
        boxes = ann["boxes"]
        changed = False

        to_remove = set()
        for i, box in enumerate(boxes):
            area = box_area(box)
            if area < 100:
                if args.auto:
                    to_remove.add(box["id"])
                    print(f"[{ann['image']}] 删除过小区域 #{box['id']} (面积={area})")
                    total_removed += 1
                    changed = True
                else:
                    box["_suspect"] = True
                    print(f"[{ann['image']}] 标记可疑区域 #{box['id']} (面积过小: {area})")
                    total_flagged += 1
                    changed = True

            text_len = len(box["text"].strip())
            if text_len > 0:
                density = text_len / area if area > 0 else 0
                if density > 0.5 or (density < 0.0001 and text_len > 0):
                    if not args.auto:
                        box["_suspect"] = True
                        print(f"[{ann['image']}] 标记可疑区域 #{box['id']} (字密度异常: {density:.5f})")
                        total_flagged += 1
                        changed = True

            if box["x1"] < 0 or box["y1"] < 0 or box["x2"] > img_w or box["y2"] > img_h:
                old_coords = (box["x1"], box["y1"], box["x2"], box["y2"])
                box["x1"] = max(0, box["x1"])
                box["y1"] = max(0, box["y1"])
                box["x2"] = min(img_w, box["x2"])
                box["y2"] = min(img_h, box["y2"])
                if box["x1"] >= box["x2"] or box["y1"] >= box["y2"]:
                    to_remove.add(box["id"])
                    print(f"[{ann['image']}] 删除裁剪后无效的越界区域 #{box['id']}")
                    total_removed += 1
                else:
                    print(f"[{ann['image']}] 裁剪越界区域 #{box['id']}: {old_coords} -> ({box['x1']},{box['y1']})-({box['x2']},{box['y2']})")
                    total_clipped += 1
                changed = True

        overlap_remove = set()
        for i in range(len(boxes)):
            if boxes[i]["id"] in to_remove or boxes[i]["id"] in overlap_remove:
                continue
            for j in range(i + 1, len(boxes)):
                if boxes[j]["id"] in to_remove or boxes[j]["id"] in overlap_remove:
                    continue
                iou = box_iou(boxes[i], boxes[j])
                if iou > 0.8:
                    if box_area(boxes[i]) >= box_area(boxes[j]):
                        overlap_remove.add(boxes[j]["id"])
                        removed_id = boxes[j]["id"]
                        kept_id = boxes[i]["id"]
                    else:
                        overlap_remove.add(boxes[i]["id"])
                        removed_id = boxes[i]["id"]
                        kept_id = boxes[j]["id"]
                    print(f"[{ann['image']}] 删除重复标记 #{removed_id} (与 #{kept_id} IoU={iou:.3f})")
                    total_removed += 1
                    changed = True

        all_remove = to_remove | overlap_remove
        boxes = [b for b in boxes if b["id"] not in all_remove]
        ann["boxes"] = boxes

        if changed:
            save_annotations(ann_path, ann, action="fix", details={
                "removed": total_removed,
                "clipped": total_clipped,
                "flagged": total_flagged,
            })
            total_fixed += 1

    print(f"\n修复总结:")
    print(f"  处理文件:       {total_fixed}")
    print(f"  删除重复/无效:  {total_removed}")
    print(f"  裁剪越界区域:   {total_clipped}")
    print(f"  标记可疑区域:   {total_flagged}")


def cmd_history(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    history_files = get_history_files(ann_path)
    if not history_files:
        print("暂无变更历史")
        return

    limit = args.limit if args.limit else 20
    history_files = history_files[:limit]

    print(f"{image_name} 的变更历史 (最近 {len(history_files)} 条):")
    print(f"{'序号':<6} {'时间':<26} {'操作':<18} {'详情'}")
    print("-" * 80)

    for idx, hf in enumerate(history_files):
        rec = load_history_record(hf)
        ts = rec.get("timestamp", "")
        action = rec.get("action", "unknown")
        details = rec.get("details", {})
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        if len(detail_str) > 40:
            detail_str = detail_str[:37] + "..."
        print(f"{idx+1:<6} {ts:<26} {action:<18} {detail_str}")


def cmd_undo(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        print(f"标注文件不存在: {ann_path}")
        sys.exit(1)

    history_files = get_history_files(ann_path)
    if len(history_files) < 2:
        print("没有足够的历史记录用于回退")
        return

    current_record_path = history_files[0]
    prev_record_path = history_files[1]

    current = load_history_record(current_record_path)
    prev = load_history_record(prev_record_path)

    print(f"回退: {current.get('action', 'unknown')} -> {prev.get('action', 'unknown')}")
    print(f"  当前时间: {current.get('timestamp', '')}")
    print(f"  回退到:   {prev.get('timestamp', '')}")
    print(f"  当前区域数: {len(current['snapshot']['boxes'])}")
    print(f"  回退后区域数: {len(prev['snapshot']['boxes'])}")

    if not args.yes:
        resp = input("确认回退? [y/N]: ").strip().lower()
        if resp != "y":
            print("已取消")
            return

    snapshot = prev["snapshot"]
    save_annotations(ann_path, snapshot, action="undo", details={"reverted_to": prev.get("timestamp", "")})
    print("回退成功")


def cmd_diff(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img1_name = args.image1
    img2_name = args.image2

    ann1_path = os.path.join(ann_dir, Path(img1_name).stem + ANNOTATION_EXT)
    ann2_path = os.path.join(ann_dir, Path(img2_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann1_path):
        print(f"标注文件不存在: {ann1_path}")
        sys.exit(1)
    if not os.path.exists(ann2_path):
        print(f"标注文件不存在: {ann2_path}")
        sys.exit(1)

    ann1 = load_annotations(ann1_path)
    ann2 = load_annotations(ann2_path)

    boxes1 = {b["id"]: b for b in ann1["boxes"]}
    boxes2 = {b["id"]: b for b in ann2["boxes"]}

    ids1 = set(boxes1.keys())
    ids2 = set(boxes2.keys())

    added = ids2 - ids1
    removed = ids1 - ids2
    common = ids1 & ids2

    modified = []
    for bid in common:
        b1 = boxes1[bid]
        b2 = boxes2[bid]
        if (b1["x1"] != b2["x1"] or b1["y1"] != b2["y1"] or
            b1["x2"] != b2["x2"] or b1["y2"] != b2["y2"] or
            b1["text"] != b2["text"] or b1["lang"] != b2["lang"]):
            modified.append(bid)

    print(f"对比: {img1_name} -> {img2_name}")
    print("=" * 60)
    print(f"原区域数: {len(ids1)}  新区域数: {len(ids2)}")
    print(f"新增: {len(added)}  删除: {len(removed)}  修改: {len(modified)}")
    print("=" * 60)

    if added:
        print("\n[新增区域]")
        for bid in sorted(added):
            b = boxes2[bid]
            print(f"  + #{bid}: ({b['x1']},{b['y1']})-({b['x2']},{b['y2']}) \"{b['text']}\" [{b['lang']}]")

    if removed:
        print("\n[删除区域]")
        for bid in sorted(removed):
            b = boxes1[bid]
            print(f"  - #{bid}: ({b['x1']},{b['y1']})-({b['x2']},{b['y2']}) \"{b['text']}\" [{b['lang']}]")

    if modified:
        print("\n[修改区域]")
        for bid in sorted(modified):
            b1 = boxes1[bid]
            b2 = boxes2[bid]
            print(f"  ~ #{bid}:")
            changes = []
            if b1["x1"] != b2["x1"] or b1["y1"] != b2["y1"] or b1["x2"] != b2["x2"] or b1["y2"] != b2["y2"]:
                changes.append(f"    坐标: ({b1['x1']},{b1['y1']})-({b1['x2']},{b1['y2']}) -> ({b2['x1']},{b2['y1']})-({b2['x2']},{b2['y2']})")
            if b1["text"] != b2["text"]:
                changes.append(f"    文本: \"{b1['text']}\" -> \"{b2['text']}\"")
            if b1["lang"] != b2["lang"]:
                changes.append(f"    语言: {b1['lang']} -> {b2['lang']}")
            for c in changes:
                print(c)

    if not added and not removed and not modified:
        print("\n两个标注文件完全相同 ✓")


def cmd_import(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    img_dir = config["image_dir"]
    input_path = args.input

    if not os.path.exists(input_path):
        print(f"文件不存在: {input_path}")
        sys.exit(1)

    fmt = args.format
    if not fmt:
        ext = Path(input_path).suffix.lower()
        if ext == ".xml":
            fmt = "voc"
        elif ext == ".json":
            try:
                with open(input_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "images" in data and "annotations" in data:
                    fmt = "coco"
                else:
                    fmt = "internal"
            except Exception:
                print("无法识别 JSON 文件格式")
                sys.exit(1)
        else:
            print(f"无法从扩展名推断格式，请使用 --format 指定")
            sys.exit(1)

    imported_count = 0

    if fmt == "internal":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "image" in data and "boxes" in data:
            data_list = [data]
        elif isinstance(data, list):
            data_list = data
        else:
            print("内部格式 JSON 结构无效")
            sys.exit(1)
        for item in data_list:
            out_path = os.path.join(ann_dir, Path(item.get("image", "imported")).stem + ANNOTATION_EXT)
            save_annotations(out_path, item, action="import", details={"source": input_path, "format": fmt})
            print(f"导入: {item.get('image', '(unknown)')} ({len(item.get('boxes', []))} 个区域)")
            imported_count += 1

    elif fmt == "voc":
        if os.path.isdir(input_path):
            xml_files = [os.path.join(input_path, f) for f in os.listdir(input_path) if f.endswith(".xml")]
        else:
            xml_files = [input_path]

        lang_map = {}
        if hasattr(args, "lang_map") and args.lang_map:
            for pair in args.lang_map:
                if ":" in pair:
                    k, v = pair.split(":", 1)
                    lang_map[k] = v

        for xml_path in xml_files:
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except Exception as e:
                print(f"解析 XML 失败 {xml_path}: {e}")
                continue

            filename = root.findtext("filename", "")
            size_el = root.find("size")
            img_w = int(size_el.findtext("width", "0")) if size_el is not None else 0
            img_h = int(size_el.findtext("height", "0")) if size_el is not None else 0

            if img_w == 0 and filename:
                img_candidate = os.path.join(img_dir, filename)
                if os.path.exists(img_candidate):
                    try:
                        with Image.open(img_candidate) as im:
                            img_w, img_h = im.size
                    except Exception:
                        pass

            boxes = []
            next_id = 1
            for obj in root.findall("object"):
                name = obj.findtext("name", "")
                text = obj.findtext("text", "")
                bndbox = obj.find("bndbox")
                if bndbox is None:
                    continue
                try:
                    x1 = int(float(bndbox.findtext("xmin", "0")))
                    y1 = int(float(bndbox.findtext("ymin", "0")))
                    x2 = int(float(bndbox.findtext("xmax", "0")))
                    y2 = int(float(bndbox.findtext("ymax", "0")))
                except ValueError:
                    continue

                lang = lang_map.get(name, name) if name else "zh"
                if lang not in ("zh", "en", "num"):
                    lang = "zh"

                boxes.append({
                    "id": next_id,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "text": text or name,
                    "lang": lang,
                })
                next_id += 1

            if not filename:
                filename = Path(xml_path).stem + ".png"

            ann = {
                "image": filename,
                "width": img_w,
                "height": img_h,
                "boxes": boxes,
            }
            out_path = os.path.join(ann_dir, Path(filename).stem + ANNOTATION_EXT)
            save_annotations(out_path, ann, action="import", details={"source": input_path, "format": fmt})
            print(f"导入: {filename} ({len(boxes)} 个区域) <- {os.path.basename(xml_path)}")
            imported_count += 1

    elif fmt == "coco":
        with open(input_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_id_to_lang = {}
        if "categories" in coco:
            for cat in coco["categories"]:
                cname = cat.get("name", "")
                if cname in ("zh", "en", "num"):
                    cat_id_to_lang[cat["id"]] = cname
                else:
                    cat_id_to_lang[cat["id"]] = "zh"

        image_map = {}
        for img in coco.get("images", []):
            image_map[img["id"]] = {
                "image": img.get("file_name", ""),
                "width": img.get("width", 0),
                "height": img.get("height", 0),
                "boxes": [],
            }

        next_ids = {img_id: 1 for img_id in image_map}
        for ann in coco.get("annotations", []):
            img_id = ann.get("image_id")
            if img_id not in image_map:
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            x, y, w, h = bbox
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            text = ann.get("text", "")
            cat_id = ann.get("category_id", 1)
            lang = cat_id_to_lang.get(cat_id, "zh")

            image_map[img_id]["boxes"].append({
                "id": next_ids[img_id],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "text": text,
                "lang": lang,
            })
            next_ids[img_id] += 1

        for img_id, ann_data in image_map.items():
            if not ann_data["boxes"]:
                continue
            out_path = os.path.join(ann_dir, Path(ann_data["image"]).stem + ANNOTATION_EXT)
            save_annotations(out_path, ann_data, action="import", details={"source": input_path, "format": fmt})
            print(f"导入: {ann_data['image']} ({len(ann_data['boxes'])} 个区域)")
            imported_count += 1

    else:
        print(f"不支持的导入格式: {fmt}")
        sys.exit(1)

    print(f"\n导入完成: {imported_count} 个标注文件")


def cmd_show_boxes(args):
    config = load_config()
    ann_dir = config["annotation_dir"]
    image_name = args.image
    ann_path = os.path.join(ann_dir, Path(image_name).stem + ANNOTATION_EXT)

    if not os.path.exists(ann_path):
        print(f"标注文件不存在: {ann_path}")
        sys.exit(1)

    ann = load_annotations(ann_path)
    if not ann["boxes"]:
        print("暂无标注")
        return

    print(f"图片: {ann['image']} ({ann['width']}x{ann['height']})")
    print(f"{'ID':<5} {'坐标':<22} {'文本':<20} {'语言':<6}")
    print("-" * 55)
    for box in ann["boxes"]:
        coord = f"({box['x1']},{box['y1']})-({box['x2']},{box['y2']})"
        text_display = box["text"][:18] + ".." if len(box["text"]) > 20 else box["text"]
        print(f"{box['id']:<5} {coord:<22} {text_display:<20} {box['lang']:<6}")


def generate_samples(args):
    project_dir = args.project_dir or os.getcwd()
    config_path = os.path.join(project_dir, CONFIG_FILE)

    if not os.path.exists(config_path):
        print("请先运行 init 命令初始化项目")
        sys.exit(1)

    config = load_config(project_dir)
    img_dir = os.path.join(project_dir, config["image_dir"])
    ann_dir = os.path.join(project_dir, config["annotation_dir"])
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    samples = [
        {
            "name": "sample_doc.png",
            "width": 400, "height": 300,
            "bg": (255, 255, 255),
            "shapes": [
                {"type": "rect", "xy": (30, 30, 180, 60), "fill": (200, 200, 200)},
                {"type": "rect", "xy": (30, 80, 350, 120), "fill": (220, 220, 220)},
                {"type": "rect", "xy": (30, 140, 300, 170), "fill": (200, 200, 200)},
                {"type": "rect", "xy": (30, 200, 150, 230), "fill": (220, 220, 220)},
            ],
            "boxes": [
                {"id": 1, "x1": 30, "y1": 30, "x2": 180, "y2": 60, "text": "标题文字", "lang": "zh"},
                {"id": 2, "x1": 30, "y1": 80, "x2": 350, "y2": 120, "text": "Hello World", "lang": "en"},
                {"id": 3, "x1": 30, "y1": 140, "x2": 300, "y2": 170, "text": "正文内容区域", "lang": "zh"},
                {"id": 4, "x1": 30, "y1": 200, "x2": 150, "y2": 230, "text": "2024", "lang": "num"},
            ],
        },
        {
            "name": "sample_receipt.png",
            "width": 300, "height": 400,
            "bg": (255, 255, 245),
            "shapes": [
                {"type": "rect", "xy": (20, 20, 280, 50), "fill": (180, 180, 180)},
                {"type": "line", "xy": (20, 60, 280, 60), "fill": (150, 150, 150)},
                {"type": "rect", "xy": (20, 80, 200, 105), "fill": (210, 210, 210)},
                {"type": "rect", "xy": (20, 120, 180, 145), "fill": (210, 210, 210)},
                {"type": "rect", "xy": (20, 160, 220, 185), "fill": (210, 210, 210)},
                {"type": "line", "xy": (20, 200, 280, 200), "fill": (150, 150, 150)},
                {"type": "rect", "xy": (20, 220, 260, 250), "fill": (190, 190, 190)},
            ],
            "boxes": [
                {"id": 1, "x1": 20, "y1": 20, "x2": 280, "y2": 50, "text": "购物小票", "lang": "zh"},
                {"id": 2, "x1": 20, "y1": 80, "x2": 200, "y2": 105, "text": "Apple", "lang": "en"},
                {"id": 3, "x1": 20, "y1": 120, "x2": 180, "y2": 145, "text": "Banana", "lang": "en"},
                {"id": 4, "x1": 20, "y1": 160, "x2": 220, "y2": 185, "text": "12.50", "lang": "num"},
                {"id": 5, "x1": 20, "y1": 220, "x2": 260, "y2": 250, "text": "合计: 12.50", "lang": "zh"},
            ],
        },
        {
            "name": "sample_form.png",
            "width": 500, "height": 350,
            "bg": (255, 255, 255),
            "shapes": [
                {"type": "rect", "xy": (30, 20, 470, 55), "fill": (50, 80, 150)},
                {"type": "rect", "xy": (30, 80, 150, 105), "fill": (200, 200, 220)},
                {"type": "rect", "xy": (160, 80, 470, 105), "fill": (230, 230, 240)},
                {"type": "rect", "xy": (30, 120, 150, 145), "fill": (200, 200, 220)},
                {"type": "rect", "xy": (160, 120, 470, 145), "fill": (230, 230, 240)},
                {"type": "rect", "xy": (30, 160, 150, 185), "fill": (200, 200, 220)},
                {"type": "rect", "xy": (160, 160, 470, 185), "fill": (230, 230, 240)},
                {"type": "rect", "xy": (30, 220, 470, 260), "fill": (220, 220, 230)},
            ],
            "boxes": [
                {"id": 1, "x1": 30, "y1": 20, "x2": 470, "y2": 55, "text": "Registration Form", "lang": "en"},
                {"id": 2, "x1": 30, "y1": 80, "x2": 150, "y2": 105, "text": "姓名", "lang": "zh"},
                {"id": 3, "x1": 160, "y1": 80, "x2": 470, "y2": 105, "text": "Zhang San", "lang": "en"},
                {"id": 4, "x1": 30, "y1": 120, "x2": 150, "y2": 145, "text": "年龄", "lang": "zh"},
                {"id": 5, "x1": 160, "y1": 120, "x2": 470, "y2": 145, "text": "25", "lang": "num"},
                {"id": 6, "x1": 30, "y1": 160, "x2": 150, "y2": 185, "text": "邮箱", "lang": "zh"},
                {"id": 7, "x1": 160, "y1": 160, "x2": 470, "y2": 185, "text": "test@example.com", "lang": "en"},
                {"id": 8, "x1": 30, "y1": 220, "x2": 470, "y2": 260, "text": "提交", "lang": "zh"},
            ],
        },
        {
            "name": "sample_sign.png",
            "width": 350, "height": 200,
            "bg": (240, 240, 240),
            "shapes": [
                {"type": "rect", "xy": (20, 20, 330, 80), "fill": (200, 50, 50)},
                {"type": "rect", "xy": (20, 100, 330, 140), "fill": (220, 220, 220)},
                {"type": "rect", "xy": (20, 150, 330, 180), "fill": (200, 200, 200)},
            ],
            "boxes": [
                {"id": 1, "x1": 20, "y1": 20, "x2": 330, "y2": 80, "text": "DANGER", "lang": "en"},
                {"id": 2, "x1": 20, "y1": 100, "x2": 330, "y2": 140, "text": "危险区域", "lang": "zh"},
                {"id": 3, "x1": 20, "y1": 150, "x2": 330, "y2": 180, "text": "NO.404", "lang": "num"},
            ],
        },
        {
            "name": "sample_idcard.png",
            "width": 450, "height": 280,
            "bg": (230, 235, 240),
            "shapes": [
                {"type": "rect", "xy": (20, 15, 430, 50), "fill": (180, 30, 30)},
                {"type": "rect", "xy": (20, 65, 120, 95), "fill": (200, 200, 200)},
                {"type": "rect", "xy": (130, 65, 430, 95), "fill": (210, 210, 215)},
                {"type": "rect", "xy": (20, 105, 120, 135), "fill": (200, 200, 200)},
                {"type": "rect", "xy": (130, 105, 430, 135), "fill": (210, 210, 215)},
                {"type": "rect", "xy": (20, 145, 120, 175), "fill": (200, 200, 200)},
                {"type": "rect", "xy": (130, 145, 430, 175), "fill": (210, 210, 215)},
                {"type": "rect", "xy": (20, 195, 430, 230), "fill": (220, 220, 220)},
                {"type": "rect", "xy": (300, 60, 420, 180), "fill": (180, 180, 185)},
            ],
            "boxes": [
                {"id": 1, "x1": 20, "y1": 15, "x2": 430, "y2": 50, "text": "居民身份证", "lang": "zh"},
                {"id": 2, "x1": 20, "y1": 65, "x2": 120, "y2": 95, "text": "姓名", "lang": "zh"},
                {"id": 3, "x1": 130, "y1": 65, "x2": 430, "y2": 95, "text": "Li Ming", "lang": "en"},
                {"id": 4, "x1": 20, "y1": 105, "x2": 120, "y2": 135, "text": "性别", "lang": "zh"},
                {"id": 5, "x1": 130, "y1": 105, "x2": 430, "y2": 135, "text": "男", "lang": "zh"},
                {"id": 6, "x1": 20, "y1": 145, "x2": 120, "y2": 175, "text": "号码", "lang": "zh"},
                {"id": 7, "x1": 130, "y1": 145, "x2": 430, "y2": 175, "text": "110101199001011234", "lang": "num"},
                {"id": 8, "x1": 20, "y1": 195, "x2": 430, "y2": 230, "text": "签发机关", "lang": "zh"},
            ],
        },
    ]

    for sample in samples:
        img = Image.new("RGB", (sample["width"], sample["height"]), sample["bg"])
        draw = ImageDraw.Draw(img)
        for shape in sample["shapes"]:
            if shape["type"] == "rect":
                draw.rectangle(shape["xy"], fill=shape["fill"])
            elif shape["type"] == "line":
                draw.line(shape["xy"], fill=shape["fill"], width=2)

        img_path = os.path.join(img_dir, sample["name"])
        img.save(img_path)

        ann_data = {
            "image": sample["name"],
            "width": sample["width"],
            "height": sample["height"],
            "boxes": sample["boxes"],
        }
        ann_path = os.path.join(ann_dir, Path(sample["name"]).stem + ANNOTATION_EXT)
        save_annotations(ann_path, ann_data)

    print(f"已生成 {len(samples)} 张示例图片和标注数据")
    print(f"  图片目录: {img_dir}")
    print(f"  标注目录: {ann_dir}")
    for s in samples:
        print(f"  - {s['name']} ({s['width']}x{s['height']}, {len(s['boxes'])} 个标注)")


def main():
    parser = argparse.ArgumentParser(
        description="OCR训练数据标注工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python ocrlabel.py init --image-dir images --annotation-dir annotations
  python ocrlabel.py add sample_doc.png
  python ocrlabel.py add-box sample_doc.png 30,30,180,60 "标题文字" --lang zh
  python ocrlabel.py modify-box sample_doc.png --box-id 1 --text "新标题"
  python ocrlabel.py delete-box sample_doc.png --box-id 1
  python ocrlabel.py show-boxes sample_doc.png
  python ocrlabel.py list-images
  python ocrlabel.py preview sample_doc.png
  python ocrlabel.py auto-grid sample_doc.png --rows 3 --cols 2
  python ocrlabel.py copy-box sample_doc.png sample_form.png
  python ocrlabel.py validate
  python ocrlabel.py stats
  python ocrlabel.py progress
  python ocrlabel.py export --format coco --output export
  python ocrlabel.py generate-samples
  python ocrlabel.py suggest sample_doc.png --accept-all
  python ocrlabel.py suggest sample_doc.png --interactive
  python ocrlabel.py merge sample_doc.png --threshold 0.5
  python ocrlabel.py check --image sample_doc.png
  python ocrlabel.py fix --auto
  python ocrlabel.py history sample_doc.png
  python ocrlabel.py undo sample_doc.png --yes
  python ocrlabel.py diff sample_doc.png sample_form.png
  python ocrlabel.py import annotations.xml --format voc
  python ocrlabel.py import coco_annotations.json --format coco
        """
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    p_init = subparsers.add_parser("init", help="初始化标注项目")
    p_init.add_argument("--project-dir", help="项目目录(默认当前目录)")
    p_init.add_argument("--image-dir", help="图片目录(默认 images)")
    p_init.add_argument("--annotation-dir", help="标注目录(默认 annotations)")
    p_init.add_argument("--default-lang", choices=["zh", "en", "num"], help="默认语言(默认 zh)")
    p_init.add_argument("--export-format", choices=["voc", "coco", "yolo"], help="默认导出格式(默认 coco)")

    p_add = subparsers.add_parser("add", help="添加图片到项目/查看图片")
    p_add.add_argument("image", help="图片文件名")

    p_add_box = subparsers.add_parser("add-box", help="添加标注区域")
    p_add_box.add_argument("image", help="图片文件名")
    p_add_box.add_argument("coords", help="坐标 x1,y1,x2,y2")
    p_add_box.add_argument("text", help="标注文本")
    p_add_box.add_argument("--lang", choices=["zh", "en", "num"], help="语言标签")

    p_mod = subparsers.add_parser("modify-box", help="修改标注区域")
    p_mod.add_argument("image", help="图片文件名")
    p_mod.add_argument("--box-id", type=int, required=True, help="标注ID")
    p_mod.add_argument("--coords", help="新坐标 x1,y1,x2,y2")
    p_mod.add_argument("--text", help="新文本")
    p_mod.add_argument("--lang", choices=["zh", "en", "num"], help="新语言标签")

    p_del = subparsers.add_parser("delete-box", help="删除标注区域")
    p_del.add_argument("image", help="图片文件名")
    p_del.add_argument("--box-id", type=int, required=True, help="标注ID")

    p_show = subparsers.add_parser("show-boxes", help="显示图片的所有标注")
    p_show.add_argument("image", help="图片文件名")

    p_list = subparsers.add_parser("list-images", help="列出所有图片及标注状态")

    p_preview = subparsers.add_parser("preview", help="ASCII Art 预览图片")
    p_preview.add_argument("image", help="图片文件名")
    p_preview.add_argument("--width", type=int, help="预览宽度(字符数)")

    p_grid = subparsers.add_parser("auto-grid", help="按网格自动切割区域")
    p_grid.add_argument("image", help="图片文件名")
    p_grid.add_argument("--rows", type=int, required=True, help="行数")
    p_grid.add_argument("--cols", type=int, required=True, help="列数")
    p_grid.add_argument("--lang", choices=["zh", "en", "num"], help="语言标签")

    p_copy = subparsers.add_parser("copy-box", help="复制标注从一张图到另一张")
    p_copy.add_argument("source", help="源图片文件名")
    p_copy.add_argument("dest", help="目标图片文件名")
    p_copy.add_argument("--box-ids", type=int, nargs="*", help="只复制指定ID的标注")

    p_validate = subparsers.add_parser("validate", help="验证所有标注坐标")

    p_stats = subparsers.add_parser("stats", help="显示标注统计信息")

    p_progress = subparsers.add_parser("progress", help="显示标注进度")

    p_export = subparsers.add_parser("export", help="导出标注数据")
    p_export.add_argument("--format", choices=["voc", "coco", "yolo"], help="导出格式")
    p_export.add_argument("--output", help="输出目录(默认 export)")

    p_gen = subparsers.add_parser("generate-samples", help="生成示例图片和标注数据")
    p_gen.add_argument("--project-dir", help="项目目录")

    p_suggest = subparsers.add_parser("suggest", help="基于已有标注模式智能建议标注区域")
    p_suggest.add_argument("image", help="目标图片文件名")
    p_suggest.add_argument("--reference", nargs="*", help="参考图片文件名(自动选择同尺寸/同前缀图片)")
    p_suggest.add_argument("--accept-all", action="store_true", help="一键接受所有建议")
    p_suggest.add_argument("--interactive", action="store_true", help="逐个交互式确认")

    p_merge = subparsers.add_parser("merge", help="合并重叠度超过阈值的标注框")
    p_merge.add_argument("image", help="图片文件名")
    p_merge.add_argument("--threshold", type=float, help="重叠阈值(0-1, 默认 0.5)")

    p_check = subparsers.add_parser("check", help="检查标注质量(重叠/过小/密度/越界)")
    p_check.add_argument("--image", help="指定单张图片检查(默认检查全部)")

    p_fix = subparsers.add_parser("fix", help="自动修复标注质量问题")
    p_fix.add_argument("--image", help="指定单张图片修复(默认修复全部)")
    p_fix.add_argument("--auto", action="store_true", help="自动删除可疑区域(否则仅标记)")

    p_history = subparsers.add_parser("history", help="查看标注变更历史")
    p_history.add_argument("image", help="图片文件名")
    p_history.add_argument("--limit", type=int, help="显示最近 N 条(默认 20)")

    p_undo = subparsers.add_parser("undo", help="回退最近一次标注操作")
    p_undo.add_argument("image", help="图片文件名")
    p_undo.add_argument("--yes", action="store_true", help="无需确认直接回退")

    p_diff = subparsers.add_parser("diff", help="对比两个标注文件的差异")
    p_diff.add_argument("image1", help="第一个图片文件名")
    p_diff.add_argument("image2", help="第二个图片文件名")

    p_import = subparsers.add_parser("import", help="从外部标注文件导入(VOC XML / COCO JSON)")
    p_import.add_argument("input", help="输入文件或目录路径")
    p_import.add_argument("--format", choices=["voc", "coco", "internal"], help="输入格式(自动检测)")
    p_import.add_argument("--lang-map", nargs="*", help="VOC 类别名映射, 格式: 原名:zh 原名:en")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    commands = {
        "init": cmd_init,
        "add": cmd_add,
        "add-box": cmd_add_box,
        "modify-box": cmd_modify_box,
        "delete-box": cmd_delete_box,
        "show-boxes": cmd_show_boxes,
        "list-images": cmd_list_images,
        "preview": cmd_preview,
        "auto-grid": cmd_auto_grid,
        "copy-box": cmd_copy_box,
        "validate": cmd_validate,
        "stats": cmd_stats,
        "progress": cmd_progress,
        "export": cmd_export,
        "generate-samples": generate_samples,
        "suggest": cmd_suggest,
        "merge": cmd_merge,
        "check": cmd_check,
        "fix": cmd_fix,
        "history": cmd_history,
        "undo": cmd_undo,
        "diff": cmd_diff,
        "import": cmd_import,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
