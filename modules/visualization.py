"""
Aşama G – Görselleştirme ve Raporlama
Anomali bölgelerini görüntü üzerinde işaretleme ve profil grafikleri.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.config import SEVERITY_COLORS, SEVERITY_THRESHOLDS, OVERLAY_ALPHA


def draw_anomaly_overlay(img, ordered_points, anomaly_segments, signals,
                         instance_id=0, mode='final'):
    """
    Anomali bölgelerini görüntü üzerine çiz.
    
    Args:
        img: BGR görüntü
        ordered_points: sıralı skeleton koordinatları
        anomaly_segments: tespit edilen anomali segmentleri
        signals: sinyal analizi sonuçları
        instance_id: instance numarası
        mode: 'debug' (tüm skeleton renkli) veya 'final' (sadece anomaliler)
    
    Returns:
        result: işaretlenmiş BGR görüntü
    """
    overlay = img.copy()

    # Debug modda: tüm skeleton noktalarını z-score'a göre renklendir
    if mode == 'debug':
        robust_z = signals['robust_z']
        z_max = max(robust_z.max(), 1.0)

        for i, (x, y) in enumerate(ordered_points):
            z_val = robust_z[i]
            ratio = np.clip(z_val / z_max, 0, 1)
            # Yeşil (normal) → Sarı → Kırmızı (anomali)
            r = int(255 * ratio)
            g = int(255 * (1 - ratio))
            b = 0
            cv2.circle(overlay, (int(x), int(y)), 2, (b, g, r), -1)

    # Anomali segmentlerini işaretle
    for seg in anomaly_segments:
        severity = seg['severity']
        if mode == 'final' and severity < SEVERITY_THRESHOLDS['medium']:
            continue

        # Renk ve kalınlık seçimi
        if severity >= SEVERITY_THRESHOLDS['high']:
            color = SEVERITY_COLORS['high']
            thickness = 4
        elif severity >= SEVERITY_THRESHOLDS['medium']:
            color = SEVERITY_COLORS['medium']
            thickness = 3
        else:
            color = SEVERITY_COLORS['low']
            thickness = 2

        pts = seg['points']
        if len(pts) < 2:
            continue

        # Polyline
        pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts_int], False, color, thickness, cv2.LINE_AA)

        # Bounding circle
        center_pt = pts[len(pts) // 2]
        max_dist = max(np.linalg.norm(pts - center_pt, axis=1))
        radius = int(max_dist) + 10
        cv2.circle(overlay, (int(center_pt[0]), int(center_pt[1])),
                   radius, color, 2, cv2.LINE_AA)

        # Severity etiketi
        label_pos = (int(center_pt[0]) + radius + 5, int(center_pt[1]) - 5)
        txt = f"S:{severity}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(txt, font, 0.7, 2)
        cv2.rectangle(overlay,
                      (label_pos[0] - 2, label_pos[1] - th - 2),
                      (label_pos[0] + tw + 2, label_pos[1] + 2),
                      (0, 0, 0), -1)
        cv2.putText(overlay, txt, label_pos, font, 0.7, color, 2, cv2.LINE_AA)

    result = cv2.addWeighted(overlay, OVERLAY_ALPHA, img, 1 - OVERLAY_ALPHA, 0)
    return result


def plot_thickness_profile(signals, anomaly_segments, instance_id, output_path):
    """
    Kalınlık profili debug grafikleri.
    4 panel: raw+smoothed+baseline, residual, robust z-score, gradient.
    Anomali bölgeleri kırmızı arka planla vurgulanır.
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f'Dikiş #{instance_id} – Kalınlık Profili Analizi', fontsize=14)

    cum_dist = signals['cumulative_dist']

    # 1. Raw + Smoothed + Baseline
    ax = axes[0]
    ax.plot(cum_dist, signals['raw'], alpha=0.3, color='gray', label='Raw radius')
    ax.plot(cum_dist, signals['smoothed'], color='blue', linewidth=1.5, label='Smoothed')
    ax.plot(cum_dist, signals['baseline'], color='green', linewidth=2, label='Baseline (median)')
    ax.set_ylabel('Radius (px)')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_title('Yarıçap Profili')
    ax.grid(True, alpha=0.3)

    # 2. Residual
    ax = axes[1]
    ax.fill_between(cum_dist, signals['residual'], alpha=0.3, color='orange')
    ax.plot(cum_dist, signals['residual'], color='orange', linewidth=1)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_ylabel('Residual (px)')
    ax.set_title('Residual (smoothed - baseline)')
    ax.grid(True, alpha=0.3)

    # 3. Robust Z-Score
    ax = axes[2]
    ax.plot(cum_dist, signals['robust_z'], color='purple', linewidth=1)
    ax.axhline(y=2.0, color='red', linestyle='--', linewidth=1, label='Threshold (z=2)')
    ax.axhline(y=-2.0, color='red', linestyle='--', linewidth=1)
    ax.set_ylabel('Robust Z-score')
    ax.set_title('Robust Z-Score (MAD tabanlı)')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Anomali bölgelerini vurgula
    for seg in anomaly_segments:
        s, e = seg['start_idx'], seg['end_idx']
        if e < len(cum_dist):
            for a in axes:
                a.axvspan(cum_dist[s], cum_dist[e], alpha=0.15, color='red')

    # 4. Gradient
    ax = axes[3]
    ax.plot(cum_dist, signals['gradient'], color='teal', linewidth=1)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_ylabel('Gradient')
    ax.set_xlabel('Path distance (px)')
    ax.set_title('Profil Türevi')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_report(all_results, image_name):
    """
    JSON uyumlu sayısal rapor üret.
    
    Args:
        all_results: list of instance analiz sonuçları
        image_name: görüntü adı
    
    Returns:
        dict: rapor verisi
    """
    report = {
        'image': image_name,
        'total_instances': len(all_results),
        'total_anomalies': sum(len(r['anomaly_segments']) for r in all_results),
        'instances': [],
    }

    for r in all_results:
        rp = r['radius_profile']
        inst_report = {
            'instance_id': r['instance_id'],
            'path_length': float(r['cumulative_dist'][-1]) if len(r['cumulative_dist']) > 0 else 0,
            'mean_radius': float(rp.mean()),
            'max_radius': float(rp.max()),
            'anomaly_count': len(r['anomaly_segments']),
            'anomalies': [],
        }
        for seg in r['anomaly_segments']:
            inst_report['anomalies'].append({
                'severity': seg['severity'],
                'path_length': seg['path_length'],
                'max_z': seg['max_z'],
                'mean_z': seg['mean_z'],
                'max_residual': seg['max_residual'],
                'start_idx': seg['start_idx'],
                'end_idx': seg['end_idx'],
            })
        report['instances'].append(inst_report)

    return report
