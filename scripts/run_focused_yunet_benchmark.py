"""Focused YuNet benchmark on 10 high-quality primary images + 1 helmeted case.

Usage (from repository root):
    python scripts/run_focused_yunet_benchmark.py
    python scripts/run_focused_yunet_benchmark.py --coco-json datasets/annotations/revised_tight_face/instances_default.json --images-dir datasets/annotations/revised_tight_face/selected_images --output-dir datasets/results/focused_yunet_benchmark_revised
"""

from pathlib import Path
import argparse
import csv
import json
import math
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import (  # noqa: E402
    CONDITIONAL_FALLBACK_SCALE as FALLBACK_SCALE,
    YUNET_MODEL_PATH as MODEL_PATH,
    YUNET_NMS_THRESHOLD as NMS_THRESHOLD,
    YUNET_SCORE_THRESHOLD as SCORE_THRESHOLD,
    YUNET_TOP_K as TOP_K,
    create_yunet_detector,
)

IOU_THRESHOLDS = [0.50, 0.30, 0.25]

PRIMARY_IMAGES = [
    ("55_Sports_Coach_Trainer_sportcoaching_55_69.jpg", "portrait"),
    ("55_Sports_Coach_Trainer_sportcoaching_55_527.jpg", "portrait"),
    ("55_Sports_Coach_Trainer_sportcoaching_55_1029.jpg", "portrait"),
    ("36_Football_americanfootball_ball_36_218.jpg", "portrait"),
    ("55_Sports_Coach_Trainer_sportcoaching_55_994.jpg", "small_group"),
    ("55_Sports_Coach_Trainer_sportcoaching_55_587.jpg", "small_group"),
    ("36_Football_americanfootball_ball_36_989.jpg", "small_group"),
    ("36_Football_americanfootball_ball_36_824.jpg", "medium_larger_group"),
    ("36_Football_Football_36_135.jpg", "medium_larger_group"),
    ("55_Sports_Coach_Trainer_sportcoaching_55_294.jpg", "medium_larger_group"),
]

SPECIAL_IMAGES = [
    ("46_Jockey_Jockey_46_251.jpg", "special_condition"),
]

SAMPLE_DIR = ROOT / "datasets" / "sample"
COCO_JSON_PATH = ROOT / "datasets" / "annotations" / "instances_default.json"
HIST_ORIG_CSV = ROOT / "datasets" / "results" / "detection_results.csv"
HIST_FB_CSV = (
    ROOT / "datasets" / "results" / "conditional_fallback" / "conditional_fallback_results.csv"
)

OUTPUT_DIR = ROOT / "datasets" / "results" / "focused_yunet_benchmark"
ORIG_DIR = OUTPUT_DIR / "original_yunet"
FB_DIR = OUTPUT_DIR / "conditional_fallback"
SBS_DIR = OUTPUT_DIR / "side_by_side"
CONTACT_DIR = OUTPUT_DIR / "contact_sheets"

# Visual palette (BGR)
COLOR_GT_MATCHED = (0, 210, 0)     # Green dashed
COLOR_GT_MISSED = (0, 0, 255)      # Red dashed
COLOR_PRED_TP = (255, 80, 0)       # Blue solid
COLOR_PRED_FP = (0, 140, 255)      # Orange solid
COLOR_HEADER_BG = (30, 30, 30)
COLOR_TEXT_LIGHT = (245, 245, 245)


def compute_intersection(box_a: list[float], box_b: list[float]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = compute_intersection(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = (box_a[2] * box_a[3]) + (box_b[2] * box_b[3]) - inter
    return inter / union if union > 0.0 else 0.0


def compute_containment(pred_box: list[float], gt_box: list[float]) -> float:
    """Fraction of pred_box area contained inside gt_box."""
    pred_area = pred_box[2] * pred_box[3]
    if pred_area <= 0.0:
        return 0.0
    return compute_intersection(pred_box, gt_box) / pred_area


def safe_divide(num: float, den: float) -> float:
    return (num / den) if den > 0.0 else 0.0


def map_detections(
    faces, scale_x: float, scale_y: float, orig_w: int, orig_h: int
) -> list[dict]:
    if faces is None or len(faces) == 0:
        return []
    mapped: list[dict] = []
    for idx, face in enumerate(faces, start=1):
        rx, ry, rw, rh = (float(v) for v in face[:4])
        ox1 = max(0.0, min(rx / scale_x, float(orig_w)))
        oy1 = max(0.0, min(ry / scale_y, float(orig_h)))
        ox2 = max(ox1, min((rx + rw) / scale_x, float(orig_w)))
        oy2 = max(oy1, min((ry + rh) / scale_y, float(orig_h)))
        landmarks = [
            (
                max(0.0, min(float(face[4 + 2 * i]) / scale_x, float(orig_w))),
                max(0.0, min(float(face[5 + 2 * i]) / scale_y, float(orig_h))),
            )
            for i in range(5)
        ]
        mapped.append({
            "pred_id": idx,
            "bbox": [round(ox1, 2), round(oy1, 2), round(ox2 - ox1, 2), round(oy2 - oy1, 2)],
            "landmarks": landmarks,
            "score": float(face[14]),
        })
    return mapped


def match_one_to_one(
    gt_boxes: list[dict],
    predictions: list[dict],
    iou_threshold: float,
) -> dict:
    """Existing greedy one-to-one IoU matching sorted by confidence descending."""
    ordered_preds = sorted(
        enumerate(predictions),
        key=lambda item: (-item[1]["score"], item[0]),
    )
    matched_gt_to_pred: dict[int, tuple[int, float]] = {}
    matched_pred_to_gt: dict[int, tuple[int, float]] = {}

    for pred_idx, pred in ordered_preds:
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt in enumerate(gt_boxes):
            if gt_idx in matched_gt_to_pred:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0:
            matched_gt_to_pred[best_gt_idx] = (pred_idx, best_iou)
            matched_pred_to_gt[pred_idx] = (best_gt_idx, best_iou)

    tp = len(matched_pred_to_gt)
    fp = len(predictions) - tp
    fn = len(gt_boxes) - len(matched_gt_to_pred)
    matched_ious = [v[1] for v in matched_pred_to_gt.values()]
    matched_containments = [
        compute_containment(predictions[p_idx]["bbox"], gt_boxes[g_idx]["bbox"])
        for p_idx, (g_idx, _) in matched_pred_to_gt.items()
    ]

    best_ious_per_pred = []
    best_contain_per_pred = []
    for pred in predictions:
        if not gt_boxes:
            best_ious_per_pred.append(0.0)
            best_contain_per_pred.append(0.0)
        else:
            best_gt = max(gt_boxes, key=lambda g: compute_iou(pred["bbox"], g["bbox"]))
            best_ious_per_pred.append(compute_iou(pred["bbox"], best_gt["bbox"]))
            best_contain_per_pred.append(compute_containment(pred["bbox"], best_gt["bbox"]))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(2.0 * safe_divide(tp, tp + fp) * safe_divide(tp, tp + fn), safe_divide(tp, tp + fp) + safe_divide(tp, tp + fn)),
        "matched_ious": matched_ious,
        "matched_containments": matched_containments,
        "matched_gt_to_pred": matched_gt_to_pred,
        "matched_pred_to_gt": matched_pred_to_gt,
        "best_ious_per_pred": best_ious_per_pred,
        "best_contain_per_pred": best_contain_per_pred,
    }


def load_gt_for_selected(coco_path: Path, filenames: set[str]) -> dict[str, list[dict]]:
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    id_to_fn = {im["id"]: im["file_name"] for im in data["images"]}
    gt_by_fn: dict[str, list[dict]] = {fn: [] for fn in filenames}
    for ann in data["annotations"]:
        fn = id_to_fn[ann["image_id"]]
        if fn in gt_by_fn:
            gt_by_fn[fn].append({
                "gt_id": ann["id"],
                "bbox": [float(v) for v in ann["bbox"]],
            })
    for fn in gt_by_fn:
        gt_by_fn[fn].sort(key=lambda g: g["gt_id"])
    return gt_by_fn


def draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    dash_len, gap_len = 8, 5
    step = dash_len + gap_len
    for (sx, sy), (ex, ey) in edges:
        dist = math.hypot(ex - sx, ey - sy)
        if dist == 0:
            continue
        dx, dy = (ex - sx) / dist, (ey - sy) / dist
        pos = 0.0
        while pos < dist:
            end_pos = min(pos + dash_len, dist)
            cv2.line(
                img,
                (int(round(sx + dx * pos)), int(round(sy + dy * pos))),
                (int(round(sx + dx * end_pos)), int(round(sy + dy * end_pos))),
                color,
                thickness,
                cv2.LINE_AA,
            )
            pos += step


def draw_compact_label(img: np.ndarray, text: str, x: int, y: int, bg_color: tuple[int, int, int], font_scale: float = 0.36) -> None:
    h_img, w_img = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 3, 2
    bw, bh = tw + 2 * pad_x, th + baseline + 2 * pad_y
    bx1 = max(0, min(x, w_img - bw))
    by1 = max(0, min(y, h_img - bh))
    cv2.rectangle(img, (bx1, by1), (min(w_img, bx1 + bw), min(h_img, by1 + bh)), bg_color, -1)
    cv2.putText(img, text, (bx1 + pad_x, by1 + pad_y + th), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def render_overlay(
    image: np.ndarray,
    filename: str,
    approach_label: str,
    gt_boxes: list[dict],
    predictions: list[dict],
    match_50: dict,
    match_30: dict,
    match_25: dict,
    source_tag: str,
) -> np.ndarray:
    """Render GT (dashed) and Prediction (solid) boxes using IoU>=0.50 match status plus multi-threshold header."""
    canvas = image.copy()
    h_img, w_img = canvas.shape[:2]

    for gt_idx, gt in enumerate(gt_boxes):
        x, y, w, h = (int(round(v)) for v in gt["bbox"])
        x1, y1 = max(0, min(x, w_img - 1)), max(0, min(y, h_img - 1))
        x2, y2 = max(x1 + 1, min(x + w, w_img - 1)), max(y1 + 1, min(y + h, h_img - 1))
        matched = gt_idx in match_50["matched_gt_to_pred"]
        color = COLOR_GT_MATCHED if matched else COLOR_GT_MISSED
        draw_dashed_rect(canvas, (x1, y1), (x2, y2), color, thickness=2)
        gt_tag = f"G{gt_idx + 1}" if len(gt_boxes) > 6 else f"GT {gt['gt_id']} - {'MATCHED' if matched else 'MISSED'}"
        draw_compact_label(canvas, gt_tag, x1, max(0, y1 - 16), color)

    for pred_idx, pred in enumerate(predictions):
        x, y, w, h = (int(round(v)) for v in pred["bbox"])
        x1, y1 = max(0, min(x, w_img - 1)), max(0, min(y, h_img - 1))
        x2, y2 = max(x1 + 1, min(x + w, w_img - 1)), max(y1 + 1, min(y + h, h_img - 1))
        if pred_idx in match_50["matched_pred_to_gt"]:
            _, iou = match_50["matched_pred_to_gt"][pred_idx]
            color = COLOR_PRED_TP
            label = f"P{pred['pred_id']} TP {iou:.2f}" if len(gt_boxes) > 6 else f"PRED {pred['pred_id']} - TP IoU {iou:.2f}"
        else:
            best_iou = match_50["best_ious_per_pred"][pred_idx]
            color = COLOR_PRED_FP
            label = f"P{pred['pred_id']} ({best_iou:.2f})" if len(gt_boxes) > 6 else f"PRED {pred['pred_id']} - FP (IoU {best_iou:.2f})"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        draw_compact_label(canvas, label, x1, y2 + 2, color)

    header_h = 48
    header = np.full((header_h, w_img, 3), COLOR_HEADER_BG, dtype=np.uint8)
    title = (
        f"{approach_label} ({source_tag}) | {filename} | GT:{len(gt_boxes)} Pred:{len(predictions)} | "
        f"TP@0.50:{match_50['tp']} TP@0.30:{match_30['tp']} TP@0.25:{match_25['tp']}"
    )
    cv2.putText(header, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_TEXT_LIGHT, 1, cv2.LINE_AA)

    lx = 8
    for text, color in [
        ("GT MATCHED@0.50 (dashed)", COLOR_GT_MATCHED),
        ("GT UNMATCHED@0.50 (dashed)", COLOR_GT_MISSED),
        ("PRED TP@0.50 (solid)", COLOR_PRED_TP),
        ("PRED UNMATCHED@0.50 (solid)", COLOR_PRED_FP),
    ]:
        cv2.rectangle(header, (lx, 27), (lx + 11, 38), color, -1)
        cv2.putText(header, text, (lx + 15, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_LIGHT, 1, cv2.LINE_AA)
        lx += 15 + len(text) * 6 + 16
        if lx > w_img - 60:
            break

    return np.vstack([header, canvas])


def make_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    if left.shape[0] != h:
        left = np.vstack([left, np.full((h - left.shape[0], left.shape[1], 3), COLOR_HEADER_BG, dtype=np.uint8)])
    if right.shape[0] != h:
        right = np.vstack([right, np.full((h - right.shape[0], right.shape[1], 3), COLOR_HEADER_BG, dtype=np.uint8)])
    divider = np.full((h, 8, 3), (85, 85, 85), dtype=np.uint8)
    return np.hstack([left, divider, right])


def build_group_contact_sheet(title: str, sbs_images: list[np.ndarray], out_path: Path) -> None:
    target_w = 2048
    rows: list[np.ndarray] = []
    header = np.full((42, target_w, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(header, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    rows.append(header)

    for sbs in sbs_images:
        h, w = sbs.shape[:2]
        scale = target_w / w
        resized = cv2.resize(sbs, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        rows.append(resized)
        rows.append(np.full((10, target_w, 3), (60, 60, 60), dtype=np.uint8))

    sheet = np.vstack(rows[:-1])
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def load_historical_counts() -> tuple[dict[str, int], dict[str, int]]:
    orig_counts: dict[str, int] = {}
    with HIST_ORIG_CSV.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            orig_counts[row["image_filename"]] = int(row["num_detected_faces"])
    fb_counts: dict[str, int] = {}
    with HIST_FB_CSV.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fb_counts[row["image_filename"]] = int(row["final_num_faces"])
    return orig_counts, fb_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run focused YuNet benchmark on 10 primary images + 1 helmeted case."
    )
    parser.add_argument(
        "--coco-json",
        type=Path,
        default=COCO_JSON_PATH,
        help="Path to COCO ground-truth JSON.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=SAMPLE_DIR,
        help="Directory containing the 11 selected images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where benchmark results and overlays are written.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    coco_json_path: Path = args.coco_json
    images_dir: Path = args.images_dir
    output_dir: Path = args.output_dir
    orig_dir = output_dir / "original_yunet"
    fb_dir = output_dir / "conditional_fallback"
    sbs_dir = output_dir / "side_by_side"
    contact_dir = output_dir / "contact_sheets"

    for p in (MODEL_PATH, images_dir, coco_json_path, HIST_ORIG_CSV, HIST_FB_CSV):
        if not p.exists():
            print(f"ERROR: Missing required input: {p}")
            return 1

    for d in (output_dir, orig_dir, fb_dir, sbs_dir, contact_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_selected = [(fn, cat, "primary_benchmark") for fn, cat in PRIMARY_IMAGES] + [
        (fn, cat, "special_condition") for fn, cat in SPECIAL_IMAGES
    ]
    gt_by_fn = load_gt_for_selected(coco_json_path, {fn for fn, _, _ in all_selected})
    hist_orig, hist_fb = load_historical_counts()

    # Warm up YuNet ONNX session once so first image isn't penalized by cold DLL/ONNX init
    warmup_det = create_yunet_detector()
    warmup_det.detect(np.zeros((320, 320, 3), dtype=np.uint8))

    per_image_metric_rows: list[list[object]] = []
    detection_comp_rows: list[list[object]] = []
    sbs_by_category: dict[str, list[np.ndarray]] = {
        "portrait": [],
        "small_group": [],
        "medium_larger_group": [],
        "special_condition": [],
    }

    agg_stats: dict[tuple[str, str, float], dict[str, float]] = {}

    for fn, category, bench_group in all_selected:
        img_path = images_dir / fn
        image = cv2.imread(str(img_path))
        if image is None or image.size == 0:
            print(f"ERROR: Could not read {img_path}")
            return 1
        orig_h, orig_w = image.shape[:2]
        gt_boxes = gt_by_fn[fn]

        # Approach A: Original YuNet
        det_a = create_yunet_detector()
        t0 = time.perf_counter()
        det_a.setInputSize((orig_w, orig_h))
        _, faces_a = det_a.detect(image)
        primary_ms = (time.perf_counter() - t0) * 1000.0
        preds_a = map_detections(faces_a, 1.0, 1.0, orig_w, orig_h)

        # Approach B: Conditional 50% fallback
        fallback_triggered = len(preds_a) == 0
        fallback_ms = 0.0
        if not fallback_triggered:
            preds_b = preds_a
            source_b = "PRIMARY"
        else:
            det_b = create_yunet_detector()
            t1 = time.perf_counter()
            new_w = max(1, int(round(orig_w * FALLBACK_SCALE)))
            new_h = max(1, int(round(orig_h * FALLBACK_SCALE)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            det_b.setInputSize((new_w, new_h))
            _, faces_b = det_b.detect(resized)
            fallback_ms = (time.perf_counter() - t1) * 1000.0
            preds_b = map_detections(faces_b, new_w / orig_w, new_h / orig_h, orig_w, orig_h)
            source_b = "FALLBACK" if preds_b else "NONE"

        total_cond_ms = primary_ms + fallback_ms

        # Cross-check against existing historical CSVs
        if len(preds_a) != hist_orig[fn] or len(preds_b) != hist_fb[fn]:
            print(
                f"WARNING [{fn}]: count mismatch vs historical CSVs "
                f"(orig {len(preds_a)} vs {hist_orig[fn]}, fb {len(preds_b)} vs {hist_fb[fn]})"
            )

        matches_a = {t: match_one_to_one(gt_boxes, preds_a, t) for t in IOU_THRESHOLDS}
        matches_b = {t: match_one_to_one(gt_boxes, preds_b, t) for t in IOU_THRESHOLDS}

        for app_name, preds, m_dict in [
            ("original_yunet", preds_a, matches_a),
            ("conditional_fallback", preds_b, matches_b),
        ]:
            for t in IOU_THRESHOLDS:
                m = m_dict[t]
                mean_iou = safe_divide(sum(m["matched_ious"]), len(m["matched_ious"]))
                mean_matched_cont = safe_divide(
                    sum(m["matched_containments"]), len(m["matched_containments"])
                )
                mean_best_cont = safe_divide(
                    sum(m["best_contain_per_pred"]), len(m["best_contain_per_pred"])
                )
                ge_80_cont = sum(1 for c in m["best_contain_per_pred"] if c >= 0.80)

                per_image_metric_rows.append([
                    fn,
                    bench_group,
                    category,
                    app_name,
                    f"{t:.2f}",
                    len(gt_boxes),
                    len(preds),
                    m["tp"],
                    m["fp"],
                    m["fn"],
                    f"{m['precision']:.6f}",
                    f"{m['recall']:.6f}",
                    f"{m['f1']:.6f}",
                    f"{mean_iou:.6f}",
                    f"{mean_matched_cont:.6f}",
                    f"{mean_best_cont:.6f}",
                    ge_80_cont,
                ])

                for scope in (bench_group, "overall_11_images"):
                    key = (scope, app_name, t)
                    st = agg_stats.setdefault(
                        key,
                        {
                            "imgs": 0, "gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0,
                            "iou_sum": 0.0, "iou_n": 0, "time_sum": 0.0,
                            "cont_sum": 0.0, "cont_n": 0,
                        },
                    )
                    st["imgs"] += 1
                    st["gt"] += len(gt_boxes)
                    st["pred"] += len(preds)
                    st["tp"] += m["tp"]
                    st["fp"] += m["fp"]
                    st["fn"] += m["fn"]
                    st["iou_sum"] += sum(m["matched_ious"])
                    st["iou_n"] += len(m["matched_ious"])
                    st["cont_sum"] += sum(m["best_contain_per_pred"])
                    st["cont_n"] += len(m["best_contain_per_pred"])
                    st["time_sum"] += primary_ms if app_name == "original_yunet" else total_cond_ms

        m_a50, m_b50 = matches_a[0.50], matches_b[0.50]
        low_iou_high_cont_b = sum(
            1
            for iou, cont in zip(m_b50["best_ious_per_pred"], m_b50["best_contain_per_pred"])
            if iou < 0.50 and cont >= 0.80
        )
        mean_best_iou_b = safe_divide(
            sum(m_b50["best_ious_per_pred"]), len(m_b50["best_ious_per_pred"])
        )
        mean_best_cont_b = safe_divide(
            sum(m_b50["best_contain_per_pred"]), len(m_b50["best_contain_per_pred"])
        )

        detection_comp_rows.append([
            fn,
            bench_group,
            category,
            orig_w,
            orig_h,
            len(gt_boxes),
            len(preds_a),
            fallback_triggered,
            source_b,
            len(preds_b),
            f"{primary_ms:.2f}",
            f"{fallback_ms:.2f}" if fallback_triggered else "",
            f"{total_cond_ms:.2f}",
            matches_a[0.50]["tp"],
            matches_a[0.30]["tp"],
            matches_a[0.25]["tp"],
            matches_b[0.50]["tp"],
            matches_b[0.30]["tp"],
            matches_b[0.25]["tp"],
            f"{mean_best_iou_b:.4f}",
            f"{mean_best_cont_b:.4f}",
            low_iou_high_cont_b,
        ])

        overlay_a = render_overlay(
            image, fn, "Original YuNet", gt_boxes, preds_a,
            matches_a[0.50], matches_a[0.30], matches_a[0.25],
            "PRIMARY" if preds_a else "NONE",
        )
        overlay_b = render_overlay(
            image, fn, "Conditional Fallback", gt_boxes, preds_b,
            matches_b[0.50], matches_b[0.30], matches_b[0.25],
            source_b,
        )
        sbs = make_side_by_side(overlay_a, overlay_b)

        cv2.imwrite(str(orig_dir / fn), overlay_a)
        cv2.imwrite(str(fb_dir / fn), overlay_b)
        cv2.imwrite(str(sbs_dir / fn), sbs)
        sbs_by_category[category].append(sbs)

    # Contact sheets by category
    sheet_titles = {
        "portrait": "Primary Benchmark - Individual Portraits (4 images)",
        "small_group": "Primary Benchmark - Small Groups (3 images)",
        "medium_larger_group": "Primary Benchmark - Medium & Larger Groups (3 images)",
        "special_condition": "Special-Condition Helmeted Face Case (1 image)",
    }
    for cat, imgs in sbs_by_category.items():
        build_group_contact_sheet(
            sheet_titles[cat], imgs, contact_dir / f"{cat}_sheet.jpg"
        )

    # Save per_image_metrics.csv
    with (output_dir / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image_filename", "benchmark_group", "category", "approach", "iou_threshold",
            "gt_faces", "predicted_faces", "tp", "fp", "fn",
            "precision", "recall", "f1_score",
            "mean_matched_iou", "mean_matched_containment",
            "mean_best_containment_all_preds", "preds_ge_80pct_contained",
        ])
        w.writerows(per_image_metric_rows)

    # Save detection_comparison.csv
    with (output_dir / "detection_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image_filename", "benchmark_group", "category", "width", "height",
            "gt_faces", "orig_pred_faces", "fallback_triggered", "fb_detection_source",
            "fb_pred_faces", "primary_time_ms", "fallback_time_ms", "total_conditional_time_ms",
            "orig_tp_050", "orig_tp_030", "orig_tp_025",
            "fb_tp_050", "fb_tp_030", "fb_tp_025",
            "fb_mean_best_iou", "fb_mean_best_containment", "fb_low_iou_high_containment_count",
        ])
        w.writerows(detection_comp_rows)

    # Save aggregate_metrics.csv
    agg_rows: list[list[object]] = []
    print("\n" + "=" * 78)
    print("Focused YuNet Benchmark Aggregate Results")
    print("=" * 78)
    for bench_group in ("overall_11_images", "primary_benchmark", "special_condition"):
        print(f"\n--- {bench_group.upper()} ---")
        for app in ("original_yunet", "conditional_fallback"):
            for t in IOU_THRESHOLDS:
                st = agg_stats[(bench_group, app, t)]
                p = safe_divide(st["tp"], st["tp"] + st["fp"])
                r = safe_divide(st["tp"], st["tp"] + st["fn"])
                f1 = safe_divide(2 * p * r, p + r)
                miou = safe_divide(st["iou_sum"], st["iou_n"])
                mcont = safe_divide(st["cont_sum"], st["cont_n"])
                avg_ms = safe_divide(st["time_sum"], st["imgs"])
                agg_rows.append([
                    bench_group,
                    app,
                    f"{t:.2f}",
                    int(st["imgs"]),
                    int(st["gt"]),
                    int(st["pred"]),
                    int(st["tp"]),
                    int(st["fp"]),
                    int(st["fn"]),
                    f"{p:.6f}",
                    f"{r:.6f}",
                    f"{f1:.6f}",
                    f"{miou:.6f}",
                    f"{mcont:.6f}",
                    f"{avg_ms:.2f}",
                ])
                print(
                    f"{app:<20} IoU>={t:.2f} | GT={int(st['gt']):>2} Pred={int(st['pred']):>2} "
                    f"TP={int(st['tp']):>2} FP={int(st['fp']):>2} FN={int(st['fn']):>2} | "
                    f"P={p:.4f} R={r:.4f} F1={f1:.4f} | meanIoU={miou:.4f} meanCont={mcont:.4f} | avg_ms={avg_ms:.2f}"
                )
    with (output_dir / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "scope", "approach", "iou_threshold", "images", "gt_faces", "predicted_faces",
            "tp", "fp", "fn", "precision", "recall", "f1_score",
            "mean_matched_iou", "mean_containment", "avg_time_ms",
        ])
        w.writerows(agg_rows)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
