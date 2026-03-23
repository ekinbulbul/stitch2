"""
Radyal Kalınlık Testi — IP2 (İç Çember)

Gerçek görüntü ve label üzerinde compute_radial_thickness'i test eder.
Distance transform yöntemiyle karşılaştırmalı görsel çıktı üretir.

Kullanım:
    python -m tests.test_radial_thickness
"""

import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.segmentation_input import load_masks_from_txt, classify_masks
from modules.skeleton_utils import extract_skeleton
from modules.path_ordering import skeleton_to_ordered_path
from modules.thickness_profile import compute_thickness_profile
from modules.radial_thickness import compute_radial_thickness

# ── Renklendirme modu ──
# 'relative' : min kalınlık=yeşil, max kalınlık=kırmızı (göreli, görüntüye özel)
# 'median'   : medyan=yeşil, medyan'ın MEDIAN_DEVIATION üstü=kırmızı (mutlak sapma)
COLOR_MODE = 'median'
MEDIAN_DEVIATION = 0.20   # medyan'ın kaç katı sapma kırmızıya eşit (0.20 = %20)

IMAGE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'images', 'IMG_2493.png')
LABEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'labels', 'IMG_2493.txt')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output', 'test_radial')


def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"Goruntu okunamadi: {IMAGE_PATH}")
        return
    h, w = img.shape[:2]
    print(f"Goruntu: {w}x{h}")

    masks = load_masks_from_txt(LABEL_PATH, w, h)
    classified = classify_masks(masks)

    if 2 not in classified:
        print("IP2 bulunamadi.")
        return

    mask_data = classified[2]
    mask_bin = mask_data['mask']
    print(f"IP2 maskesi alindi, alan={mask_bin.sum()} piksel")

    # Skeleton + ordered path
    skel = extract_skeleton(mask_bin)
    ordered_points, _ = skeleton_to_ordered_path(skel)
    print(f"Ordered path: {len(ordered_points)} nokta")

    if len(ordered_points) < 20:
        print("Path cok kisa.")
        return

    # Yontem 1: Distance transform
    dt_profile, cum_dist = compute_thickness_profile(mask_bin, ordered_points)

    # Yontem 2: Radyal (merkez → ic/dis kenar)
    rad_profile, inner_profile, outer_profile, cum_dist2, center = \
        compute_radial_thickness(mask_bin, ordered_points)

    print(f"\nDistance Transform — min={dt_profile.min():.1f}, "
          f"max={dt_profile.max():.1f}, mean={dt_profile.mean():.1f}")
    print(f"Radyal Kalinlik   — min={rad_profile.min():.1f}, "
          f"max={rad_profile.max():.1f}, mean={rad_profile.mean():.1f}")
    print(f"Inner radius      — min={inner_profile.min():.1f}, "
          f"max={inner_profile.max():.1f}, mean={inner_profile.mean():.1f}")
    print(f"Outer radius      — min={outer_profile.min():.1f}, "
          f"max={outer_profile.max():.1f}, mean={outer_profile.mean():.1f}")
    print(f"Merkez: ({center[0]:.1f}, {center[1]:.1f})")

    # ── 1. Karsilastirmali profil grafigi ──
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('IP2 Kalinlik Profili: Distance Transform vs Radyal', fontsize=13)

    axes[0].plot(cum_dist, dt_profile * 2, color='blue', linewidth=1.5,
                 label='Distance Transform (x2 = tam kalinlik)')
    axes[0].plot(cum_dist2, rad_profile, color='red', linewidth=1.5,
                 label='Radyal (outer - inner)')
    axes[0].set_ylabel('Kalinlik (px)')
    axes[0].set_title('Kalinlik Profili Karsilastirmasi')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(cum_dist2, inner_profile, color='green', linewidth=1.2,
                 label='Inner radius (merkez → ic kenar)')
    axes[1].plot(cum_dist2, outer_profile, color='purple', linewidth=1.2,
                 label='Outer radius (merkez → dis kenar)')
    axes[1].set_ylabel('Mesafe (px)')
    axes[1].set_title('Ic / Dis Kenar Mesafeleri')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(cum_dist2, rad_profile, color='red', linewidth=1.2)
    axes[2].axhline(np.median(rad_profile), color='gray', linestyle='--',
                    linewidth=1, label=f'Medyan = {np.median(rad_profile):.1f}px')
    axes[2].set_ylabel('Radyal Kalinlik (px)')
    axes[2].set_xlabel('Path mesafesi (px)')
    axes[2].set_title('Radyal Kalinlik Profili')
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    profile_path = os.path.join(OUTPUT_DIR, 'IP2_radyal_profil.png')
    plt.savefig(profile_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nProfil grafigi: {profile_path}")

    # ── 2. Gorsel overlay ──
    vis = img.copy()

    # Maske overlay
    overlay = vis.copy()
    overlay[mask_bin > 0] = [0, 80, 180]
    cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

    # Merkez
    cx, cy = int(round(center[0])), int(round(center[1]))
    cv2.circle(vis, (cx, cy), 8, (0, 255, 255), -1)
    cv2.putText(vis, 'C', (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Skeleton — radyal kalinliga gore renklendirme
    if len(rad_profile) > 0:
        if COLOR_MODE == 'median':
            median_r = np.median(rad_profile)
            dev = median_r * MEDIAN_DEVIATION if median_r > 0 else 1.0

        r_min = rad_profile.min()
        r_max = rad_profile.max()
        r_range = r_max - r_min if r_max > r_min else 1.0

        for i, (x, y) in enumerate(ordered_points):
            if COLOR_MODE == 'median':
                ratio = np.clip((rad_profile[i] - median_r) / dev, 0, 1)
            else:  # 'relative'
                ratio = (rad_profile[i] - r_min) / r_range
            r = int(255 * ratio)
            g = int(255 * (1 - ratio))
            cv2.circle(vis, (int(x), int(y)), 2, (0, g, r), -1)

    # Her 50. noktada ikme ciz
    step = max(1, len(ordered_points) // 60)
    for i in range(0, len(ordered_points), step):
        x, y = ordered_points[i]
        dx = x - center[0]
        dy = y - center[1]
        dist = np.sqrt(dx * dx + dy * dy)
        if dist < 1e-6:
            continue
        ndx, ndy = dx / dist, dy / dist

        # Ic kenar noktasi
        if inner_profile[i] > 0:
            ix = int(round(center[0] + ndx * inner_profile[i]))
            iy = int(round(center[1] + ndy * inner_profile[i]))
            cv2.circle(vis, (ix, iy), 3, (0, 255, 0), -1)

        # Dis kenar noktasi
        if outer_profile[i] > 0:
            ox = int(round(center[0] + ndx * outer_profile[i]))
            oy = int(round(center[1] + ndy * outer_profile[i]))
            cv2.circle(vis, (ox, oy), 3, (0, 0, 255), -1)

        # Kalinlik cizgisi
        if inner_profile[i] > 0 and outer_profile[i] > 0:
            ix = int(round(center[0] + ndx * inner_profile[i]))
            iy = int(round(center[1] + ndy * inner_profile[i]))
            ox = int(round(center[0] + ndx * outer_profile[i]))
            oy = int(round(center[1] + ndy * outer_profile[i]))
            cv2.line(vis, (ix, iy), (ox, oy), (255, 255, 0), 1, cv2.LINE_AA)

    overlay_path = os.path.join(OUTPUT_DIR, 'IP2_radyal_overlay.png')
    cv2.imwrite(overlay_path, vis)
    print(f"Overlay gorsel:  {overlay_path}")
    print("\nTest tamamlandi.")


if __name__ == '__main__':
    run()
