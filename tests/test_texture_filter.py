"""
Texture Filter Testi
====================
Kayan pencere bounding box'larını ve texture filtresi sonuçlarını görselleştirir.

Kullanım:
    python -m tests.test_texture_filter
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.segmentation_input import load_masks_from_txt, classify_masks
from modules.skeleton_utils import extract_skeleton
from modules.path_ordering import skeleton_to_ordered_path
from modules.radial_thickness import compute_radial_thickness
from modules.anomaly_detection import signal_analysis, detect_anomaly_segments
from modules.texture_filter import filter_by_texture, compute_baseline_intensity
from utils.config import SEGMENT_PARAMS

IMAGES = [
    ('data/images/IMG_2493.png', 'data/labels/IMG_2493.txt'),
    ('data/images/IMG_2494.png', 'data/labels/IMG_2494.txt'),
]
OUTPUT_DIR = 'output/test_texture'
WINDOW_SIZE = 40
STEP = 10
ROLES = [2, 3]  # IP2 ve IP3


def run_detection(mask_bin, role_id):
    seg_p = SEGMENT_PARAMS[role_id]
    skel = extract_skeleton(mask_bin)
    if np.sum(skel > 0) < 10:
        return None
    ordered_points, _ = skeleton_to_ordered_path(skel)
    if len(ordered_points) < 20:
        return None
    radius_profile, inner_profile, outer_profile, cumulative_dist, center = \
        compute_radial_thickness(mask_bin, ordered_points)
    signals = signal_analysis(radius_profile, cumulative_dist,
                              baseline_window_ratio=seg_p.get('baseline_window_ratio'))
    anomaly_segments = detect_anomaly_segments(
        signals, ordered_points, cumulative_dist,
        median_deviation=seg_p.get('median_deviation'),
        z_threshold=seg_p.get('z_threshold'),
        min_segment_points=seg_p['min_segment_points'],
        min_path_length=seg_p['min_path_length'],
        merge_gap=seg_p['merge_gap'],
        score_path_divisor=seg_p['score_path_divisor'],
        edge_trim_ratio=seg_p['edge_trim_ratio'],
    )
    return ordered_points, anomaly_segments


def draw_texture_test(img, ordered_points, anomaly_segments, confirmed, rejected,
                      window_size, step, base, role_id):
    """
    Kayan pencereleri ve sonuçlarını çiz.
    - Sarı kutu: kontrol edilen pencere
    - Yeşil segment: onaylı anomali
    - Kırmızı segment: elenen (false positive)
    """
    vis = img.copy()
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    confirmed_ids = {id(s) for s in confirmed}

    all_segs = confirmed + rejected
    for seg in all_segs:
        pts = ordered_points[seg['start_idx']:seg['end_idx'] + 1]
        color = (0, 255, 0) if id(seg) in confirmed_ids else (0, 0, 255)

        # Segment polyline
        p = pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [p], False, color, 3, cv2.LINE_AA)

        # Kayan pencere bounding box'ları
        for i in range(0, len(pts), max(1, step)):
            x, y = int(pts[i][0]), int(pts[i][1])
            half = window_size // 2
            x0, y0 = max(0, x - half), max(0, y - half)
            x1 = min(img.shape[1], x + half)
            y1 = min(img.shape[0], y + half)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 1)

        # Etiket
        mid = pts[len(pts) // 2].astype(int)
        texture_mean = seg.get('texture_mean', 0)
        baseline = seg.get('baseline_mean', 0)
        status = 'ONAY' if id(seg) in confirmed_ids else 'ELENDI'
        label = f"{status} t={texture_mean:.0f}/b={baseline:.0f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
        cv2.rectangle(vis, (mid[0]+5, mid[1]-th-4),
                      (mid[0]+9+tw, mid[1]+4), (0, 0, 0), -1)
        cv2.putText(vis, label, (mid[0]+7, mid[1]),
                    font, 0.6, color, 2, cv2.LINE_AA)

    # Baseline yoğunluğu hesapla ve yaz
    baseline_val = compute_baseline_intensity(img_gray, ordered_points,
                                              all_segs, window_size, step)
    header = f"IP{role_id} | {base} | baseline={baseline_val:.1f} | pencere={window_size}px"
    cv2.putText(vis, header, (30, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(vis, header, (30, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (255, 255, 255), 3, cv2.LINE_AA)

    return vis


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_path, lbl_path in IMAGES:
        base = os.path.splitext(os.path.basename(img_path))[0]
        img = cv2.imread(img_path)
        if img is None:
            print(f"Goruntu okunamadi: {img_path}")
            continue
        h, w = img.shape[:2]
        masks = load_masks_from_txt(lbl_path, w, h)
        classified = classify_masks(masks)

        for role_id in ROLES:
            if role_id not in classified:
                print(f"  {base} IP{role_id}: bulunamadi")
                continue

            result = run_detection(classified[role_id]['mask'], role_id)
            if result is None:
                print(f"  {base} IP{role_id}: skeleton yetersiz")
                continue

            ordered_points, anomaly_segments = result
            print(f"  {base} IP{role_id}: {len(anomaly_segments)} aday")

            confirmed, rejected = filter_by_texture(
                img, ordered_points, anomaly_segments,
                window_size=WINDOW_SIZE, step=STEP)
            print(f"    -> {len(confirmed)} onaylı, {len(rejected)} elendi")

            vis = draw_texture_test(img, ordered_points, anomaly_segments,
                                    confirmed, rejected,
                                    WINDOW_SIZE, STEP, base, role_id)

            out_path = os.path.join(OUTPUT_DIR, f"{base}_IP{role_id}_texture.png")
            cv2.imwrite(out_path, vis)
            print(f"    -> {out_path}")


if __name__ == '__main__':
    main()
