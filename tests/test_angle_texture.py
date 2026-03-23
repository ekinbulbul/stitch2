"""
Acisal Isin + Texture Filtresi Testi
======================================
Angle rays ile tespit edilen kirmizi bolgeleri orijinal goruntu
piksel yogunluguyla dogrular.

Adimlar:
  1. Mask merkezinden 720 isin gonder, kalin bolgeleri bul (kirmizi isinlar)
  2. Her kirmizi isin boyunca orta noktalari sliding window merkezi olarak kullan
  3. Orijinal goruntude o penceredeki gri piksel ortalamasini olc
  4. Kirmizi bolge disindaki isinlardan baseline parlaklik hesapla
  5. Kirmizi bolgenin ortalamasi < baseline * darkness_ratio ise -> gercek kalinlasma

Cikti:
  - Onaylanan kirmizi bolgeler: mavi isinlar
  - Elenen kirmizi bolgeler: sari isinlar
  - Yesil isinlar: normal (ince) bolgeler

Kullanim:
    python -m tests.test_angle_texture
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
OUTPUT_DIR = 'output/test_angle_texture'
ROLES = [2, 3]
N_RAYS = 720
WINDOW_SIZE = 40
DARKNESS_RATIO = 0.8
THICKNESS_RATIO = 0.90  # kalin esigi: mean * bu deger (ortalamanin %90indan kalin olan isinlar kirmizi)


def cast_rays(mask, cx, cy, n_rays):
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
                break
    return angles, inner_dists, outer_dists


def window_mean(img_gray, cx, cy, size):
    h, w = img_gray.shape
    half = size // 2
    x0 = max(0, int(cx) - half)
    x1 = min(w, int(cx) + half)
    y0 = max(0, int(cy) - half)
    y1 = min(h, int(cy) + half)
    patch = img_gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 255.0
    return float(np.mean(patch))


def ray_midpoint(cx, cy, angle, inner_d, outer_d):
    mid_d = (inner_d + outer_d) / 2.0
    return cx + np.cos(angle) * mid_d, cy + np.sin(angle) * mid_d


def find_thick_regions(is_thick, n_rays):
    """Bitisik kirmizi isinlari grupla, liste olarak dondur."""
    regions = []
    i = 0
    while i < n_rays:
        if is_thick[i]:
            start = i
            while i < n_rays and is_thick[i]:
                i += 1
            regions.append((start, i - 1))
        else:
            i += 1
    return regions


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_path, lbl_path in IMAGES:
        base = os.path.splitext(os.path.basename(img_path))[0]
        img = cv2.imread(img_path)
        if img is None:
            print(f"Goruntu okunamadi: {img_path}")
            continue
        h, w = img.shape[:2]
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        masks = load_masks_from_txt(lbl_path, w, h)
        classified = classify_masks(masks)

        result_img = img.copy()

        for role_id in ROLES:
            if role_id not in classified:
                print(f"  {base} IP{role_id}: bulunamadi")
                continue

            mask_bin = classified[role_id]['mask']
            ys, xs = np.where(mask_bin > 0)
            if len(xs) == 0:
                continue
            cx, cy = float(np.mean(xs)), float(np.mean(ys))

            angles, inner_dists, outer_dists = cast_rays(mask_bin, cx, cy, N_RAYS)
            thicknesses = outer_dists - inner_dists
            valid = (inner_dists > 0) & (outer_dists > 0)
            if not np.any(valid):
                continue

            mean_thickness = float(np.mean(thicknesses[valid]))
            is_thick = valid & (thicknesses > mean_thickness * THICKNESS_RATIO)

            # Baseline: kirmizi olmayan isinlarin orta noktalarindaki ortalama parlaklik
            baseline_vals = []
            for i in range(N_RAYS):
                if valid[i] and not is_thick[i]:
                    mx, my = ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
                    baseline_vals.append(window_mean(img_gray, mx, my, WINDOW_SIZE))
            baseline = float(np.mean(baseline_vals)) if baseline_vals else 128.0
            threshold = baseline * DARKNESS_RATIO

            print(f"  {base} IP{role_id}: mean_thickness={mean_thickness:.1f}px  "
                  f"baseline_brightness={baseline:.1f}  threshold={threshold:.1f}")

            # Kirmizi bolgeleri bul ve texture filtresi uygula
            regions = find_thick_regions(is_thick, N_RAYS)
            region_confirmed = []
            for start, end in regions:
                ray_vals = []
                for i in range(start, end + 1):
                    if valid[i]:
                        mx, my = ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
                        ray_vals.append(window_mean(img_gray, mx, my, WINDOW_SIZE))
                if not ray_vals:
                    region_confirmed.append(False)
                    continue
                seg_mean = float(np.mean(ray_vals))
                confirmed = seg_mean <= threshold
                region_confirmed.append(confirmed)
                status = 'ONAY' if confirmed else 'ELENDI'
                print(f"    Bolge [{start}-{end}]: brightness={seg_mean:.1f} -> {status}")

            # Isin indeksine gore onay durumu
            ray_confirmed = np.zeros(N_RAYS, dtype=bool)
            ray_rejected = np.zeros(N_RAYS, dtype=bool)
            for (start, end), confirmed in zip(regions, region_confirmed):
                for i in range(start, end + 1):
                    if confirmed:
                        ray_confirmed[i] = True
                    else:
                        ray_rejected[i] = True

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
                if ray_confirmed[i]:
                    color = (255, 0, 0)    # mavi: onaylandi
                elif ray_rejected[i]:
                    color = (0, 255, 255)  # sari: elendi
                else:
                    color = (0, 255, 0)    # yesil: normal
                cv2.line(result_img, (ix, iy), (ox, oy), color, 1, cv2.LINE_AA)

            # Sliding window kutularini ciz (her 10 isinde bir)
            for i in range(0, N_RAYS, 10):
                if not (ray_confirmed[i] or ray_rejected[i]):
                    continue
                if not valid[i]:
                    continue
                mx, my = ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
                half = WINDOW_SIZE // 2
                x0 = max(0, int(mx) - half)
                y0 = max(0, int(my) - half)
                x1 = min(w, int(mx) + half)
                y1 = min(h, int(my) + half)
                cv2.rectangle(result_img, (x0, y0), (x1, y1), (255, 0, 255), 1)

        out_path = os.path.join(OUTPUT_DIR, f"{base}_angle_texture.png")
        cv2.imwrite(out_path, result_img)
        print(f"  -> {out_path}\n")


if __name__ == '__main__':
    main()
