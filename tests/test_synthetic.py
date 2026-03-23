"""
Sentetik Veri Testi
Bilinen kalınlaşma bölgeleri ile pipeline'ın doğruluğunu kontrol eder.

Kullanım:
    python -m tests.test_synthetic
"""

import os
import sys
import cv2
import numpy as np

# Proje kök dizinini path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.skeleton_utils import extract_skeleton
from modules.path_ordering import skeleton_to_ordered_path
from modules.thickness_profile import compute_thickness_profile
from modules.anomaly_detection import signal_analysis, detect_anomaly_segments
from modules.visualization import draw_anomaly_overlay, plot_thickness_profile


def create_synthetic_stitch(h=800, w=1200):
    """
    Bilinen kalınlaşma bölgeleri ile sentetik dikiş maskesi oluştur.
    
    Returns:
        mask: binary maske
        img: BGR görüntü
        ground_truth: beklenen anomali bölgeleri
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    ground_truth = [
        {'name': 'strong_small', 'x_range': (300, 350), 'thickness': 25},
        {'name': 'strong_narrow', 'x_range': (600, 620), 'thickness': 35},
        {'name': 'mild_wide', 'x_range': (800, 860), 'thickness': 14},
    ]
    normal_thickness = 8

    for i in range(100, 1100):
        y = int(400 + 100 * np.sin(i * np.pi / 500))
        thickness = normal_thickness

        for gt in ground_truth:
            if gt['x_range'][0] <= i <= gt['x_range'][1]:
                thickness = gt['thickness']

        cv2.circle(mask, (i, y), thickness // 2, 1, -1)

    img = np.full((h, w, 3), 200, dtype=np.uint8)
    img[mask > 0] = [50, 50, 50]

    return mask, img, ground_truth


def run_test():
    """Sentetik test çalıştır ve sonuçları doğrula."""
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output', 'test')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("  SENTETİK TEST")
    print("=" * 60)

    mask, img, ground_truth = create_synthetic_stitch()

    print(f"\n  Beklenen anomaliler: {len(ground_truth)}")
    for gt in ground_truth:
        print(f"    {gt['name']}: x={gt['x_range']}, thickness={gt['thickness']}px")

    # Pipeline
    skel = extract_skeleton(mask)
    ordered_points, graph = skeleton_to_ordered_path(skel)
    radius_profile, cumulative_dist = compute_thickness_profile(mask, ordered_points)
    signals = signal_analysis(radius_profile, cumulative_dist)
    anomaly_segments = detect_anomaly_segments(
        signals, ordered_points, cumulative_dist, z_threshold=1.5)

    print(f"\n  Bulunan anomaliler: {len(anomaly_segments)}")
    for i, seg in enumerate(anomaly_segments):
        pts = seg['points']
        x_min = pts[:, 0].min()
        x_max = pts[:, 0].max()
        print(f"    [{i}] severity={seg['severity']}, "
              f"x_range=({x_min:.0f}, {x_max:.0f}), max_z={seg['max_z']:.2f}")

    # Görselleştirme
    result_img = draw_anomaly_overlay(
        img, ordered_points, anomaly_segments, signals,
        instance_id=0, mode='debug')
    cv2.imwrite(os.path.join(output_dir, 'synthetic_anomaly.png'), result_img)
    plot_thickness_profile(signals, anomaly_segments, 0,
                           os.path.join(output_dir, 'synthetic_profile.png'))

    # Doğrulama: her ground truth bölgesi için en az bir anomali segment olmalı
    matched = 0
    for gt in ground_truth:
        gt_x_min, gt_x_max = gt['x_range']
        found = False
        for seg in anomaly_segments:
            pts = seg['points']
            seg_x_min = pts[:, 0].min()
            seg_x_max = pts[:, 0].max()
            # Overlap kontrolü
            if seg_x_max >= gt_x_min and seg_x_min <= gt_x_max:
                found = True
                break
        if found:
            matched += 1
            print(f"  ✅ {gt['name']}: bulundu")
        else:
            print(f"  ❌ {gt['name']}: BULUNAMADI")

    print(f"\n  Sonuç: {matched}/{len(ground_truth)} anomali doğru tespit edildi")

    if matched == len(ground_truth):
        print("  ✅ TEST BAŞARILI")
    else:
        print("  ⚠️ TEST KISMI BAŞARILI")

    print(f"\n  Çıktılar: {output_dir}/")
    return matched == len(ground_truth)


if __name__ == '__main__':
    success = run_test()
    sys.exit(0 if success else 1)
