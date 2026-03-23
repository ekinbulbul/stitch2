"""
Sadece Radyal Kalınlık Tespiti Testi
=====================================
Texture filter olmadan, yalnızca median_deviation tabanlı
kalınlık tespitini test eder. Pipeline ile aynı parametreleri kullanır.

Kullanım:
    python -m tests.test_radial_detection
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
from utils.config import SEGMENT_PARAMS

IMAGES = [
    ('data/images/IMG_2493.png', 'data/labels/IMG_2493.txt'),
    ('data/images/IMG_2494.png', 'data/labels/IMG_2494.txt'),
]
OUTPUT_DIR = 'output/test_radial_detection'
ROLES = [2, 3]
MEDIAN_DEV = 0.20


def draw_overlay(img, anomaly_segments):
    vis = img.copy()
    for seg in anomaly_segments:
        pts = seg['points'].astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], False, (0, 255, 255), 4, cv2.LINE_AA)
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

        result_img = img.copy()

        for role_id in ROLES:
            if role_id not in classified:
                continue

            seg_p = SEGMENT_PARAMS[role_id]
            mask_bin = classified[role_id]['mask']

            skel = extract_skeleton(mask_bin)
            if np.sum(skel > 0) < 10:
                continue
            ordered_points, _ = skeleton_to_ordered_path(skel)
            if len(ordered_points) < 20:
                continue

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

            print(f"  {base} IP{role_id}: {len(anomaly_segments)} anomali "
                  f"(median_dev={seg_p.get('median_deviation')})")

            result_img = draw_overlay(result_img, anomaly_segments)

        out_path = os.path.join(OUTPUT_DIR, f"{base}_radyal_deteksiyon.png")
        cv2.imwrite(out_path, result_img)
        print(f"  -> {out_path}\n")


if __name__ == '__main__':
    main()
