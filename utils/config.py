"""
Sabitler ve ayarlanabilir parametreler.
"""


# ── Segmentasyon ──
MIN_MASK_AREA = 500          # Minimum maske alanı (piksel)
YOLO_CONF = 0.25             # YOLO güven eşiği
YOLO_IOU = 0.45              # YOLO NMS IoU eşiği

# ── Skeleton ──
MIN_BRANCH_LENGTH = 15       # Branch pruning için minimum uzunluk (piksel)
MORPH_KERNEL_SIZE = 3        # Morfolojik temizlik kernel boyutu

# ── Sinyal İşleme ──
SMOOTH_POLYORDER = 2         # Savitzky-Golay polinom derecesi
BASELINE_WINDOW_RATIO = 5    # Baseline window = profil uzunluğu / bu değer
MAD_SCALE = 1.4826           # MAD → σ dönüşüm katsayısı

# ── Anomali Tespiti ──
Z_THRESHOLD = 2.0            # Robust z-score anomali eşiği
MIN_SEGMENT_POINTS = 5       # Minimum anomali segment uzunluğu (nokta)
MERGE_GAP = 10               # Segment birleştirme boşluk toleransı (nokta)
MIN_PATH_LENGTH = 8.0        # Minimum anomali segment yol uzunluğu (piksel)
GRADIENT_PERCENTILE = 95     # Gradient spike eşiği yüzdesi

# ── Scoring ──
SCORE_WEIGHT_MAX_RESIDUAL = 0.4
SCORE_WEIGHT_MEAN_RESIDUAL = 0.3
SCORE_WEIGHT_PATH_LENGTH = 0.3
SCORE_PATH_DIVISOR = 10.0

# ── Görselleştirme ──
SEVERITY_COLORS = {
    'high':   (0, 0, 255),      # Kırmızı (BGR)
    'medium': (0, 165, 255),     # Turuncu
    'low':    (0, 255, 255),     # Sarı
}
SEVERITY_THRESHOLDS = {
    'high': 70,
    'medium': 40,
    'low': 0,
}
OVERLAY_ALPHA = 0.7

# ── IP Renkleri (mevcut scriptlerle uyumlu) ──
IP_COLORS = {
    1: (0, 0, 255),
    2: (255, 0, 0),
    3: (255, 0, 255),
}

# ── Segment Bazlı Anomali Parametreleri ──
# Her IP tipi farklı iplik kalınlığı kullandığından ayrı eşikler gerekir.
# Değerleri gerçek ölçümlere göre ayarla.
#
# z_threshold      : Anomali adayı z-score eşiği. İnce iplikte düşür (daha hassas),
#                    kalın iplikte artır (doğal varyasyona tolerans).
# min_segment_points: Kaç ardışık nokta anomali sayılır. İnce iplikte azalt.
# min_path_length  : Anomali bölgesinin minimum uzunluğu (piksel).
# merge_gap        : Ardışık adaylar arası maksimum boşluk (nokta).
# score_path_divisor: Path uzunluğunun severity'ye katkı ölçeği.
#                    İnce iplikte küçük tut (kısa anomali de önemli).
SEGMENT_PARAMS = {
    1: {  # IP1 — dış çember (kalın iplik, doğal varyasyon büyük)
        'z_threshold': 2.5,
        'min_segment_points': 7,
        'min_path_length': 10.0,
        'merge_gap': 12,
        'score_path_divisor': 12.0,
        'baseline_window_ratio': 4,  # orta büyüklükte baseline penceresi
        'gradient_percentile': 95,   # standart gradient hassasiyeti
        'edge_trim_ratio': 0.03,     # yol başı/sonu %3'ünü anomali adayından çıkar
    },
    2: {  # IP2 — iç çember (kapalı döngü, baseline adaptasyonu sorunlu)
        'z_threshold': 2.0,
        'min_segment_points': 5,
        'min_path_length': 8.0,
        'merge_gap': 10,
        'score_path_divisor': 10.0,
        'baseline_window_ratio': 3,  # büyük pencere → baseline daha az adaptif
        'gradient_percentile': 98,   # gradient kriteri neredeyse devre dışı
        'edge_trim_ratio': 0.05,     # kapalı döngü artefaktı için %5 trim
    },
    3: {  # IP3 — kuyruklu segment (ince iplik, küçük sapma bile önemli)
        'z_threshold': 1.5,
        'min_segment_points': 4,
        'min_path_length': 6.0,
        'merge_gap': 8,
        'score_path_divisor': 8.0,
        'baseline_window_ratio': 5,  # standart pencere
        'gradient_percentile': 95,   # standart gradient hassasiyeti
        'edge_trim_ratio': 0.03,     # standart trim
    },
}
