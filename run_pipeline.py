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
import json
import argparse
import cv2
import numpy as np

# Proje kök dizinini path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.segmentation_input import load_masks_from_txt, load_masks_from_yolo, classify_masks
from utils.config import SEGMENT_PARAMS
from modules.skeleton_utils import extract_skeleton
from modules.path_ordering import skeleton_to_ordered_path
from modules.thickness_profile import compute_thickness_profile
from modules.anomaly_detection import signal_analysis, detect_anomaly_segments
from modules.visualization import draw_anomaly_overlay, plot_thickness_profile, generate_report


def analyze_single_instance(mask_bin, instance_id=0, role_id=None,
                            min_branch_length=15):
    """
    Tek bir dikiş instance'ı için tam analiz pipeline'ı.
    Aşama B → C → D → E → F

    role_id: IP tipi (1/2/3). Belirtilirse SEGMENT_PARAMS'tan parametreler alınır.
    """
    # Segment bazlı parametreleri belirle
    seg_p = SEGMENT_PARAMS.get(role_id, {})
    z_threshold           = seg_p.get('z_threshold', 2.0)
    min_seg_points        = seg_p.get('min_segment_points', 5)
    min_path_len          = seg_p.get('min_path_length', 8.0)
    merge_gap             = seg_p.get('merge_gap', 10)
    score_path_div        = seg_p.get('score_path_divisor', 10.0)
    baseline_window_ratio = seg_p.get('baseline_window_ratio', None)
    gradient_percentile   = seg_p.get('gradient_percentile', None)
    edge_trim_ratio       = seg_p.get('edge_trim_ratio', 0.0)

    role_label = f"IP{role_id}" if role_id else f"#{instance_id}"
    print(f"\n    Parametreler [{role_label}]: "
          f"z_thr={z_threshold}, baseline_ratio={baseline_window_ratio}, "
          f"grad_pct={gradient_percentile}, edge_trim={edge_trim_ratio}")

    # B: Skeleton
    skel = extract_skeleton(mask_bin)
    skel_pixels = np.sum(skel > 0)
    print(f"    Skeleton: {skel_pixels} piksel")

    if skel_pixels < 10:
        print("    ⚠️ Skeleton çok kısa, atlanıyor.")
        return None

    # C: Skeleton ordering
    ordered_points, graph = skeleton_to_ordered_path(skel, min_branch_length)
    print(f"    Ordered path: {len(ordered_points)} nokta")

    if len(ordered_points) < 20:
        print("    ⚠️ Ordered path çok kısa, atlanıyor.")
        return None

    # D: Thickness profile
    radius_profile, cumulative_dist = compute_thickness_profile(mask_bin, ordered_points)
    print(f"    Radius: min={radius_profile.min():.1f}, "
          f"max={radius_profile.max():.1f}, mean={radius_profile.mean():.1f}")

    # E: Signal analysis (segment bazlı baseline penceresiyle)
    signals = signal_analysis(radius_profile, cumulative_dist,
                              baseline_window_ratio=baseline_window_ratio)

    # F: Anomaly detection (segment bazlı tüm parametrelerle)
    anomaly_segments = detect_anomaly_segments(
        signals, ordered_points, cumulative_dist,
        z_threshold=z_threshold,
        min_segment_points=min_seg_points,
        min_path_length=min_path_len,
        merge_gap=merge_gap,
        score_path_divisor=score_path_div,
        gradient_percentile=gradient_percentile,
        edge_trim_ratio=edge_trim_ratio,
    )
    print(f"    Anomaliler: {len(anomaly_segments)} segment")
    for i, seg in enumerate(anomaly_segments):
        print(f"      [{i}] severity={seg['severity']}, "
              f"path={seg['path_length']:.1f}px, max_z={seg['max_z']:.2f}")

    return {
        'instance_id': instance_id,
        'role_id': role_id,
        'skeleton': skel,
        'ordered_points': ordered_points,
        'graph': graph,
        'radius_profile': radius_profile,
        'cumulative_dist': cumulative_dist,
        'signals': signals,
        'anomaly_segments': anomaly_segments,
        'mask': mask_bin,
    }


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

    # Her instance için analiz
    all_results = []
    result_img = img.copy()

    for role_id, mask_data in classified.items():
        role_name = role_names.get(role_id, f'IP{role_id}')
        print(f"\n  ── {role_name} ──")
        result = analyze_single_instance(
            mask_data['mask'], instance_id=role_id, role_id=role_id)
        if result is None:
            continue
        all_results.append(result)

        # G: Görselleştirme
        if mode in ('debug', 'both'):
            result_img = draw_anomaly_overlay(
                result_img, result['ordered_points'],
                result['anomaly_segments'], result['signals'],
                instance_id=role_id, mode='debug')
            plot_path = os.path.join(output_dir, f"{base_name}_{role_name}_profile.png")
            plot_thickness_profile(result['signals'], result['anomaly_segments'],
                                   role_id, plot_path)

        if mode in ('final', 'both'):
            result_img = draw_anomaly_overlay(
                result_img, result['ordered_points'],
                result['anomaly_segments'], result['signals'],
                instance_id=role_id, mode='final')

    # Sonuç görseli
    out_path = os.path.join(output_dir, f"{base_name}_anomaly.png")
    cv2.imwrite(out_path, result_img)
    print(f"\n  ✅ Sonuç: {out_path}")

    # JSON rapor
    report = generate_report(all_results, base_name)
    report_path = os.path.join(output_dir, f"{base_name}_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  📋 Rapor: {report_path}")

    # Özet
    total_anomalies = sum(len(r['anomaly_segments']) for r in all_results)
    print(f"\n  ÖZET: {len(all_results)} instance, {total_anomalies} anomali")

    return all_results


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
                z_threshold=args.z_threshold,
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
