"""
Dikiş Kalınlaşma Tespiti – Ana Pipeline
========================================
Tüm modülleri orkestre eden ana çalıştırıcı.

Kullanım:
    # Tek görüntü + label
    python run_pipeline.py --image foto.png --label labels/foto.txt

    # Tek görüntü + YOLO
    python run_pipeline.py --image foto.png --model stitch_model.pt

    # Klasör
    python run_pipeline.py --image-dir images/ --label-dir labels/

    # Parametrelerle
    python run_pipeline.py --image foto.png --label foto.txt --z-threshold 1.5 --mode debug
"""

import os
import sys
import argparse
import cv2
import numpy as np

# Proje kök dizinini path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.segmentation_input import load_masks_from_txt, load_masks_from_yolo, classify_masks
from utils.config import SEGMENT_PARAMS
from modules.skeleton_utils import extract_skeleton
from modules.path_ordering import skeleton_to_ordered_path
from modules.radial_thickness import compute_radial_thickness

# Angle rays + texture filtresi parametreleri
N_RAYS = 720
WINDOW_SIZE = 40
DARKNESS_RATIO = 0.905
THICKNESS_RATIO = 0.90


def _cast_rays(mask, cx, cy, n_rays):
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


def _window_mean(img_gray, cx, cy, size):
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


def _ray_midpoint(cx, cy, angle, inner_d, outer_d):
    mid_d = (inner_d + outer_d) / 2.0
    return cx + np.cos(angle) * mid_d, cy + np.sin(angle) * mid_d


def _find_thick_regions(is_thick, n_rays):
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


def _draw_angle_texture_overlay(img, mask_bin, role_id):
    """
    Mask merkezinden isinlar gonderir, kalın bolgeleri texture filtresiyle dogrular.
    Mavi: onaylanan kalin bolgeler, Sari: elenen, Yesil: normal.
    """
    vis = img.copy()
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]

    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return vis
    cx, cy = float(np.mean(xs)), float(np.mean(ys))

    angles, inner_dists, outer_dists = _cast_rays(mask_bin, cx, cy, N_RAYS)
    thicknesses = outer_dists - inner_dists
    valid = (inner_dists > 0) & (outer_dists > 0)
    if not np.any(valid):
        return vis

    mean_thickness = float(np.mean(thicknesses[valid]))
    is_thick = valid & (thicknesses > mean_thickness * THICKNESS_RATIO)

    # Baseline: ince bolgelerin ortalama parlakligi
    baseline_vals = []
    for i in range(N_RAYS):
        if valid[i] and not is_thick[i]:
            mx, my = _ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
            baseline_vals.append(_window_mean(img_gray, mx, my, WINDOW_SIZE))
    baseline = float(np.mean(baseline_vals)) if baseline_vals else 128.0
    threshold = baseline * DARKNESS_RATIO

    print(f"    [IP{role_id}] mean_thickness={mean_thickness:.1f}px  "
          f"baseline={baseline:.1f}  threshold={threshold:.1f}")

    # Texture filtresi
    regions = _find_thick_regions(is_thick, N_RAYS)
    ray_confirmed = np.zeros(N_RAYS, dtype=bool)
    ray_rejected = np.zeros(N_RAYS, dtype=bool)
    for start, end in regions:
        ray_vals = []
        for i in range(start, end + 1):
            if valid[i]:
                mx, my = _ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
                ray_vals.append(_window_mean(img_gray, mx, my, WINDOW_SIZE))
        if not ray_vals:
            continue
        confirmed = float(np.mean(ray_vals)) <= threshold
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
            color = (255, 0, 0)
        elif ray_rejected[i]:
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)
        cv2.line(vis, (ix, iy), (ox, oy), color, 1, cv2.LINE_AA)

    # Sliding window kutulari (her 10 isinde bir)
    for i in range(0, N_RAYS, 10):
        if not (ray_confirmed[i] or ray_rejected[i]) or not valid[i]:
            continue
        mx, my = _ray_midpoint(cx, cy, angles[i], inner_dists[i], outer_dists[i])
        half = WINDOW_SIZE // 2
        x0 = max(0, int(mx) - half)
        y0 = max(0, int(my) - half)
        x1 = min(w, int(mx) + half)
        y1 = min(h, int(my) + half)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 255), 1)

    return vis


def analyze_single_instance(mask_bin, instance_id=0, role_id=None,
                            min_branch_length=15):
    """
    Tek bir dikiş instance'ı için analiz pipeline'ı.
    Aşama B → C → D

    role_id: IP tipi (1/2/3).
    """
    role_label = f"IP{role_id}" if role_id else f"#{instance_id}"

    # B: Skeleton
    skel = extract_skeleton(mask_bin)
    skel_pixels = np.sum(skel > 0)
    print(f"    Skeleton: {skel_pixels} piksel")

    if skel_pixels < 10:
        print(f"    Skeleton cok kisa, atlaniyor.")
        return None

    # C: Skeleton ordering
    ordered_points, graph = skeleton_to_ordered_path(skel, min_branch_length)
    print(f"    Ordered path: {len(ordered_points)} nokta")

    if len(ordered_points) < 20:
        print(f"    Ordered path cok kisa, atlaniyor.")
        return None

    # D: Radyal kalınlık profili
    radius_profile, inner_profile, outer_profile, cumulative_dist, radial_center = \
        compute_radial_thickness(mask_bin, ordered_points)
    print(f"    [{role_label}] Radius: min={radius_profile.min():.1f}, "
          f"max={radius_profile.max():.1f}, mean={radius_profile.mean():.1f}")

    return {
        'instance_id': instance_id,
        'role_id': role_id,
        'skeleton': skel,
        'ordered_points': ordered_points,
        'graph': graph,
        'radius_profile': radius_profile,
        'inner_profile': inner_profile,
        'outer_profile': outer_profile,
        'radial_center': radial_center,
        'cumulative_dist': cumulative_dist,
        'mask': mask_bin,
    }


def _draw_radial_overlay(img, ordered_points, radius_profile,
                         inner_profile=None, outer_profile=None,
                         center=None, median_deviation=0.20):
    """
    Kalınlık overlay'i — IP2 ve IP3 için ortak.
    Skeleton noktaları medyandan sapma oranına göre yeşil→kırmızı renklenir.
    Kırmızı (kalın) bölgelerin başına ve sonuna siyah dolu daire çizilir.
    inner/outer/center verilirse (IP2) ışın + kenar noktaları da çizilir.
    """
    vis = img.copy()

    median_r = np.median(radius_profile)
    dev = median_r * median_deviation if median_r > 0 else 1.0
    threshold = median_r * (1 + median_deviation)

    # Skeleton — kalınlığa göre renk
    for i, (x, y) in enumerate(ordered_points):
        ratio = np.clip((radius_profile[i] - median_r) / dev, 0, 1)
        r = int(255 * ratio)
        g = int(255 * (1 - ratio))
        cv2.circle(vis, (int(x), int(y)), 2, (0, g, r), -1)


    return vis


def _plot_radial_profile(radius_profile, inner_profile, outer_profile,
                         cumulative_dist, output_path):
    """Test scriptindeki ile birebir aynı 3 panelli profil grafiği."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('IP2 Radyal Kalınlık Profili', fontsize=13)

    axes[0].plot(cumulative_dist, inner_profile, color='green', linewidth=1.2,
                 label='Inner radius (merkez → iç kenar)')
    axes[0].plot(cumulative_dist, outer_profile, color='purple', linewidth=1.2,
                 label='Outer radius (merkez → dış kenar)')
    axes[0].set_ylabel('Mesafe (px)')
    axes[0].set_title('İç / Dış Kenar Mesafeleri')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(cumulative_dist, radius_profile, color='red', linewidth=1.2)
    axes[1].axhline(np.median(radius_profile), color='gray', linestyle='--',
                    linewidth=1, label=f'Medyan = {np.median(radius_profile):.1f}px')
    axes[1].set_ylabel('Radyal Kalınlık (px)')
    axes[1].set_title('Radyal Kalınlık Profili (outer - inner)')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(cumulative_dist, np.gradient(radius_profile), color='teal', linewidth=1)
    axes[2].axhline(0, color='gray', linestyle='--', linewidth=0.5)
    axes[2].set_ylabel('Gradient')
    axes[2].set_xlabel('Path mesafesi (px)')
    axes[2].set_title('Profil Türevi')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def process_single_image(image_path, label_path=None, yolo_model=None,
                         output_dir='output', mode='both'):
    """
    Tek bir görüntüyü işle.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Görüntü okunamadı: {image_path}")
        return None
    h, w = img.shape[:2]
    print(f"\n▶ {base_name} ({w}x{h})")

    # A: Segmentasyon
    masks = []
    if label_path and os.path.exists(label_path):
        masks = load_masks_from_txt(label_path, w, h)
        print(f"  Label'dan {len(masks)} maske okundu")
    elif yolo_model is not None:
        masks = load_masks_from_yolo(image_path, yolo_model)
        print(f"  YOLO'dan {len(masks)} maske alındı")
    else:
        print("  ❌ Ne label ne YOLO mevcut.")
        return None

    if not masks:
        print("  ⚠️ Maske bulunamadı.")
        return None

    # A+: Segment sınıflandırması (IP1/IP2/IP3)
    classified = classify_masks(masks)
    role_names = {1: 'IP1-dis_cember', 2: 'IP2-ic_cember', 3: 'IP3-kuyruklu'}
    print(f"  Sınıflandırma: {list(classified.keys())} segment bulundu")

    result_img = img.copy()

    for role_id, mask_data in classified.items():
        if role_id == 1:
            continue
        print(f"\n  ── IP{role_id} ──")
        result_img = _draw_angle_texture_overlay(result_img, mask_data['mask'], role_id)

    out_path = os.path.join(output_dir, f"{base_name}_anomaly.png")
    cv2.imwrite(out_path, result_img)
    print(f"\n  Sonuc: {out_path}")

    return result_img


def main():
    parser = argparse.ArgumentParser(
        description='Dikiş Kalınlaşma Tespiti Pipeline')

    # Giriş
    parser.add_argument('--image', type=str, help='Tek görüntü yolu')
    parser.add_argument('--image-dir', type=str, help='Görüntü klasörü')
    parser.add_argument('--label', type=str, help='Tek label txt yolu')
    parser.add_argument('--label-dir', type=str, help='Label klasörü')
    parser.add_argument('--model', type=str, help='YOLO model (.pt) yolu')

    # Çıktı
    parser.add_argument('--output', type=str, default='output', help='Çıktı dizini')
    parser.add_argument('--mode', type=str, default='both',
                        choices=['debug', 'final', 'both'],
                        help='Çıktı modu')

    # Parametreler
    parser.add_argument('--min-branch', type=int, default=15,
                        help='Minimum branch uzunluğu (pruning)')

    args = parser.parse_args()

    # YOLO model yükleme
    yolo_model = None
    if args.model:
        try:
            from ultralytics import YOLO
            yolo_model = YOLO(args.model)
            print(f"✅ YOLO modeli yüklendi: {args.model}")
        except ImportError:
            print("❌ ultralytics kurulu değil. pip install ultralytics")
            return
        except Exception as e:
            print(f"❌ Model yüklenemedi: {e}")
            return

    # Tek görüntü modu
    if args.image:
        label_path = args.label
        process_single_image(
            args.image,
            label_path=label_path,
            yolo_model=yolo_model,
            output_dir=args.output,
            mode=args.mode,
        )

    # Klasör modu
    elif args.image_dir:
        image_dir = args.image_dir
        label_dir = args.label_dir
        images = [f for f in os.listdir(image_dir)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        done = 0
        for name in sorted(images):
            image_path = os.path.join(image_dir, name)
            label_path = None
            if label_dir:
                base = os.path.splitext(name)[0]
                lp = os.path.join(label_dir, base + '.txt')
                if os.path.exists(lp):
                    label_path = lp

            process_single_image(
                image_path,
                label_path=label_path,
                yolo_model=yolo_model,
                output_dir=args.output,
                mode=args.mode,
            )
            done += 1

        print(f"\n{'='*60}")
        print(f"  Tamamlandı: {done} görüntü işlendi")
        print(f"{'='*60}")

    else:
        parser.print_help()
        print("\n⚠️ --image veya --image-dir belirtilmeli.")


if __name__ == '__main__':
    main()
