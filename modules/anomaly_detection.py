"""
Aşama E – Sinyal İşleme + Anomaly Scoring
Aşama F – Bölgesel Anomali Tespiti

Kalınlık profilini 1D sinyal olarak işler:
  - Smoothing (Savitzky-Golay)
  - Local baseline (rolling median)
  - Residual hesaplama
  - Robust z-score (MAD tabanlı)
  - Gradient analizi
  - Segment bazlı anomali tespiti ve scoring
"""

import numpy as np
from scipy.signal import savgol_filter
from utils.config import (
    SMOOTH_POLYORDER, BASELINE_WINDOW_RATIO, MAD_SCALE,
    Z_THRESHOLD, MIN_SEGMENT_POINTS, MERGE_GAP, MIN_PATH_LENGTH,
    GRADIENT_PERCENTILE,
    SCORE_WEIGHT_MAX_RESIDUAL, SCORE_WEIGHT_MEAN_RESIDUAL,
    SCORE_WEIGHT_PATH_LENGTH, SCORE_PATH_DIVISOR,
)


# ══════════════════════════════════════════════════════════════
#  SİNYAL İŞLEME
# ══════════════════════════════════════════════════════════════

def smooth_profile(profile, window_length=None, polyorder=None):
    """
    Savitzky-Golay smoothing.
    Piksel gürültüsünü azaltır, gerçek anomalileri korur.
    """
    if polyorder is None:
        polyorder = SMOOTH_POLYORDER
    if len(profile) < 10:
        return profile.copy()
    if window_length is None:
        window_length = max(7, len(profile) // 20)
        if window_length % 2 == 0:
            window_length += 1
    window_length = min(window_length, len(profile))
    if window_length % 2 == 0:
        window_length -= 1
    if window_length < polyorder + 2:
        return profile.copy()
    return savgol_filter(profile, window_length, polyorder)


def compute_local_baseline(profile, window_size=None, window_ratio=None):
    """
    Rolling median ile lokal baseline tahmini.

    window_ratio küçüldükçe pencere büyür → baseline daha az adaptif →
    geniş/kademeli kalınlaşmalar residual'da daha iyi görünür.
    """
    n = len(profile)
    if n < 5:
        return np.full(n, np.median(profile))
    if window_size is None:
        ratio = window_ratio if window_ratio is not None else BASELINE_WINDOW_RATIO
        window_size = max(21, n // ratio)
        if window_size % 2 == 0:
            window_size += 1

    baseline = np.zeros(n)
    half = window_size // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        baseline[i] = np.median(profile[lo:hi])
    return baseline


def compute_robust_zscore(residual):
    """
    MAD (Median Absolute Deviation) tabanlı robust z-score.
    Standart deviasyon yerine MAD kullanmak outlier'lara karşı
    çok daha dayanıklıdır.
    """
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    if mad < 1e-6:
        mad = np.std(residual)
    if mad < 1e-6:
        return np.zeros_like(residual)
    return (residual - med) / (mad * MAD_SCALE)


def compute_gradient(profile):
    """
    Profil türevi — ani kalınlaşma/incelme sınırlarını tespit eder.
    """
    if len(profile) < 3:
        return np.zeros_like(profile)
    return np.gradient(profile)


def signal_analysis(radius_profile, cumulative_dist, baseline_window_ratio=None):
    """
    Tam sinyal işleme pipeline'ı.

    Args:
        radius_profile: ham yarıçap profili
        cumulative_dist: kümülatif mesafe
        baseline_window_ratio: baseline pencere oranı (küçük = büyük pencere = daha az adaptif)

    Returns:
        dict: smoothed, baseline, residual, robust_z, gradient, raw, cumulative_dist
    """
    smoothed = smooth_profile(radius_profile)
    baseline = compute_local_baseline(smoothed, window_ratio=baseline_window_ratio)
    residual = smoothed - baseline
    robust_z = compute_robust_zscore(residual)
    gradient = compute_gradient(smoothed)

    return {
        'raw': radius_profile,
        'smoothed': smoothed,
        'baseline': baseline,
        'residual': residual,
        'robust_z': robust_z,
        'gradient': gradient,
        'cumulative_dist': cumulative_dist,
    }


# ══════════════════════════════════════════════════════════════
#  BÖLGESEL ANOMALİ TESPİTİ
# ══════════════════════════════════════════════════════════════

def detect_anomaly_segments(signals, ordered_points, cumulative_dist,
                            z_threshold=None,
                            min_segment_points=None,
                            merge_gap=None,
                            min_path_length=None,
                            score_path_divisor=None,
                            gradient_percentile=None,
                            edge_trim_ratio=None,
                            median_deviation=None):
    """
    Segment bazlı anomali tespiti.

    Mantık:
    1. Ön adayları bul (robust_z > threshold veya gradient spike + pozitif residual)
    2. Ardışık adayları birleştir (merge_gap toleransıyla)
    3. Kısa / zayıf / yol kenarındaki segmentleri filtrele
    4. Her segmente severity score ata (0-100)

    Args:
        signals: signal_analysis() çıktısı
        ordered_points: sıralı koordinatlar
        cumulative_dist: kümülatif mesafe
        z_threshold: z-score eşiği (segment tipine göre farklı)
        min_segment_points: minimum segment nokta sayısı
        merge_gap: segment birleştirme boşluk toleransı
        min_path_length: minimum segment yol uzunluğu
        score_path_divisor: path uzunluğunun severity'ye katkı ölçeği
        gradient_percentile: gradient spike eşiği yüzdesi (yüksek = daha az false positive)
        edge_trim_ratio: yol başı/sonu bu oranda anomali adayından çıkarılır (artefakt önleme)

    Returns:
        list of dict: anomali segmentleri (severity'ye göre sıralı)
    """
    if z_threshold is None:
        z_threshold = Z_THRESHOLD
    if min_segment_points is None:
        min_segment_points = MIN_SEGMENT_POINTS
    if merge_gap is None:
        merge_gap = MERGE_GAP
    if min_path_length is None:
        min_path_length = MIN_PATH_LENGTH
    if score_path_divisor is None:
        score_path_divisor = SCORE_PATH_DIVISOR
    if gradient_percentile is None:
        gradient_percentile = GRADIENT_PERCENTILE
    if edge_trim_ratio is None:
        edge_trim_ratio = 0.0

    robust_z = signals['robust_z']
    residual = signals['residual']
    gradient = signals['gradient']
    smoothed = signals['smoothed']
    n = len(robust_z)

    # Yol başı/sonu artefaktlarını maskele
    trim = max(1, int(n * edge_trim_ratio))
    edge_mask = np.ones(n, dtype=bool)
    edge_mask[:trim] = False
    edge_mask[-trim:] = False

    # ── 1. Ön adaylar ──
    if median_deviation is not None:
        # Ham profil üzerinde global medyandan sapma (smoothing pikleri ezmesin)
        raw = signals['raw']
        global_median = np.median(raw)
        threshold_val = global_median * (1 + median_deviation)
        candidates = (raw > threshold_val) & edge_mask
        residual = raw - global_median  # scoring için
    else:
        candidates = np.zeros(n, dtype=bool)
        candidates |= (robust_z > z_threshold)
        grad_threshold = np.percentile(np.abs(gradient), gradient_percentile)
        candidates |= (np.abs(gradient) > grad_threshold) & (residual > 0)
        candidates &= edge_mask

    # ── 2. Segment birleştirme ──
    segments = []
    in_segment = False
    start_idx = 0
    gap_count = 0

    for i in range(n):
        if candidates[i]:
            if not in_segment:
                in_segment = True
                start_idx = i
                gap_count = 0
            else:
                gap_count = 0
        else:
            if in_segment:
                gap_count += 1
                if gap_count > merge_gap:
                    end_idx = i - gap_count
                    if end_idx > start_idx:
                        segments.append((start_idx, end_idx))
                    in_segment = False
                    gap_count = 0

    if in_segment:
        end_idx = n - 1 - gap_count if gap_count > 0 else n - 1
        if end_idx > start_idx:
            segments.append((start_idx, end_idx))

    # ── 3. Segment filtresi ──
    filtered = []
    for start, end in segments:
        seg_len = end - start + 1
        if seg_len < min_segment_points:
            continue

        path_len = cumulative_dist[end] - cumulative_dist[start] if end < len(cumulative_dist) else 0
        if path_len < min_path_length:
            continue

        seg_residual = residual[start:end+1]
        seg_z = robust_z[start:end+1]

        max_residual = float(np.max(seg_residual))
        mean_residual = float(np.mean(seg_residual))
        max_z = float(np.max(seg_z))
        mean_z = float(np.mean(seg_z))

        if median_deviation is None and mean_z < z_threshold * 0.5:
            continue

        filtered.append({
            'start_idx': start,
            'end_idx': end,
            'path_length': path_len,
            'max_residual': max_residual,
            'mean_residual': mean_residual,
            'max_z': max_z,
            'mean_z': mean_z,
            'points': ordered_points[start:end+1],
        })

    # ── 4. Severity scoring ──
    for seg in filtered:
        raw_score = (SCORE_WEIGHT_MAX_RESIDUAL * seg['max_residual'] +
                     SCORE_WEIGHT_MEAN_RESIDUAL * seg['mean_residual'] +
                     SCORE_WEIGHT_PATH_LENGTH * seg['path_length'] / score_path_divisor)
        seg['raw_score'] = raw_score

    if filtered:
        max_raw = max(s['raw_score'] for s in filtered)
        if max_raw > 0:
            for seg in filtered:
                seg['severity'] = min(100, int(seg['raw_score'] / max_raw * 100))
        else:
            for seg in filtered:
                seg['severity'] = 0

    filtered.sort(key=lambda s: s['severity'], reverse=True)
    return filtered
