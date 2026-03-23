"""
Doku Tabanlı Anomali Doğrulama Filtresi
=========================================
Radyal kalınlık tespitinin ardından ikinci filtre olarak çalışır.

Fikir:
  Gerçek kalınlaşma (çift dikiş) → orijinal görüntüde daha koyu pikseller
  False positive (ölçüm artefaktı) → normal parlaklık

Yöntem:
  1. Anomali segmentinin skeleton noktaları boyunca küçük pencereler kaydır
  2. Her penceredeki ortalama piksel parlaklığını ölç
  3. Aynı segment için anomali DIŞI baseline bölgesiyle karşılaştır
  4. Yeterince koyu değilse → false positive olarak elenecek
"""

import cv2
import numpy as np


def _window_mean_intensity(img_gray, cx, cy, window_size):
    """Belirtilen merkez etrafındaki kare penceredeki ortalama parlaklık."""
    h, w = img_gray.shape
    half = window_size // 2
    x0 = max(0, int(cx) - half)
    x1 = min(w, int(cx) + half)
    y0 = max(0, int(cy) - half)
    y1 = min(h, int(cy) + half)
    patch = img_gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 255.0
    return float(np.mean(patch))


def compute_baseline_intensity(img_gray, ordered_points, anomaly_segments,
                               window_size=40, step=5):
    """
    Anomali dışındaki skeleton bölgelerinin ortalama piksel parlaklığını hesapla.
    Bu değer 'normal' iplik parlaklığını temsil eder.
    """
    n = len(ordered_points)
    anomaly_mask = np.zeros(n, dtype=bool)
    for seg in anomaly_segments:
        anomaly_mask[seg['start_idx']:seg['end_idx'] + 1] = True

    intensities = []
    for i in range(0, n, step):
        if anomaly_mask[i]:
            continue
        x, y = ordered_points[i]
        intensities.append(_window_mean_intensity(img_gray, x, y, window_size))

    if not intensities:
        return 128.0
    return float(np.mean(intensities))


def filter_by_texture(img_bgr, ordered_points, anomaly_segments,
                      window_size=40, step=5, darkness_ratio=0.92):
    """
    Her anomali segmentini orijinal görüntü piksel yoğunluğuyla doğrula.

    Args:
        img_bgr      : orijinal BGR görüntü
        ordered_points: sıralı skeleton noktaları
        anomaly_segments: detect_anomaly_segments() çıktısı
        window_size  : kayan pencere boyutu (piksel)
        step         : pencere adım aralığı (nokta sayısı)
        darkness_ratio: anomali bölgesi baseline'ın bu oranından koyu olmalı
                        (0.92 → baseline'ın %92'sinden koyu = %8 daha karanlık)

    Returns:
        confirmed    : doğrulanan anomali segmentleri
        rejected     : elenen (false positive) segmentler
    """
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    baseline = compute_baseline_intensity(img_gray, ordered_points,
                                          anomaly_segments, window_size, step)
    threshold = baseline * darkness_ratio

    confirmed = []
    rejected = []

    for seg in anomaly_segments:
        pts = ordered_points[seg['start_idx']:seg['end_idx'] + 1]
        intensities = []
        for i in range(0, len(pts), max(1, step)):
            x, y = pts[i]
            intensities.append(_window_mean_intensity(img_gray, x, y, window_size))

        if not intensities:
            rejected.append(seg)
            continue

        seg_mean = float(np.mean(intensities))
        seg['texture_mean'] = seg_mean
        seg['baseline_mean'] = baseline

        if seg_mean <= threshold:
            confirmed.append(seg)
        else:
            rejected.append(seg)

    return confirmed, rejected
