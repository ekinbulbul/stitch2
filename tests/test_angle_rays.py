"""
Acisal Isin Tabanli Kalinlik Testi
====================================
Mask merkezinden esit acilarla isinlar gonderir.
Her isin icin ic/dis kenar mesafeleri olculerek kalinlik hesaplanir.
Ortalama kalinligin uzerindeki bolgelere kirmizi isin, altindalara yesil isin cizilir.
Kirmizi bolgelerin baslangic ve bitisine siyah nokta konur.

Kullanim:
    python -m tests.test_angle_rays
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.segmentation_input import load_masks_from_txt, classify_masks

IMAGES = [
    ('data/images/IMG_2493.png', 'data/labels/IMG_2493.txt'),
    ('data/images/IMG_2494.png', 'data/labels/IMG_2494.txt'),
]
OUTPUT_DIR = 'output/test_angle_rays'
ROLES = [2, 3]
N_RAYS = 720


def cast_rays(mask, cx, cy, n_rays):
    """
    Merkezden n_rays kadar isin gonderir.
    Her isin icin ic kenar (inner) ve dis kenar (outer) mesafelerini dondurur.
    """
    h, w = mask.shape
    max_dist = int(np.sqrt(h ** 2 + w ** 2)) + 1

    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    inner_dists = np.zeros(n_rays)
    outer_dists = np.zeros(n_rays)

    for i in range(n_rays):
        dx, dy = cos_a[i], sin_a[i]
        inner_found = False
        for d in range(1, max_dist):
            x = int(round(cx + dx * d))
            y = int(round(cy + dy * d))
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            if mask[y, x] > 0:
                if not inner_found:
                    inner_dists[i] = d
                    inner_found = True
                outer_dists[i] = d
            elif inner_found:
                # Maskin disina ciktik, dur
                break

    return angles, inner_dists, outer_dists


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
                print(f"  {base} IP{role_id}: bulunamadi")
                continue

            mask_bin = classified[role_id]['mask']

            # Merkez: mask piksellerinin centroid'i
            ys, xs = np.where(mask_bin > 0)
            if len(xs) == 0:
                continue
            cx, cy = float(np.mean(xs)), float(np.mean(ys))

            # Isinlari gonder
            angles, inner_dists, outer_dists = cast_rays(mask_bin, cx, cy, N_RAYS)
            thicknesses = outer_dists - inner_dists

            # Sadece gercek hit olan isinlar
            valid = (inner_dists > 0) & (outer_dists > 0)
            if not np.any(valid):
                print(f"  {base} IP{role_id}: hit bulunamadi")
                continue

            mean_thickness = float(np.mean(thicknesses[valid]))
            print(f"  {base} IP{role_id}: ortalama kalinlik={mean_thickness:.1f}px  "
                  f"min={thicknesses[valid].min():.1f}  max={thicknesses[valid].max():.1f}")

            is_thick = valid & (thicknesses > mean_thickness)

            # Isinlari ciz
            for i in range(N_RAYS):
                if not valid[i]:
                    continue
                dx = np.cos(angles[i])
                dy = np.sin(angles[i])
                ix = int(round(cx + dx * inner_dists[i]))
                iy = int(round(cy + dy * inner_dists[i]))
                ox = int(round(cx + dx * outer_dists[i]))
                oy = int(round(cy + dy * outer_dists[i]))
                color = (0, 0, 255) if is_thick[i] else (0, 255, 0)
                cv2.line(result_img, (ix, iy), (ox, oy), color, 1, cv2.LINE_AA)


        out_path = os.path.join(OUTPUT_DIR, f"{base}_angle_rays.png")
        cv2.imwrite(out_path, result_img)
        print(f"  -> {out_path}\n")


if __name__ == '__main__':
    main()
