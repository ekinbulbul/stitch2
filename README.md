# Dikiş Kalınlaşma Tespiti (Stitch Thickening Detection)

Dikiş segmentasyonu sonrası, dikiş hattı boyunca oluşan **lokal kalınlaşma / iplik yığılması / overlap / düğüm** benzeri anomali bölgelerini otomatik tespit eden ve bu bölgeleri görsel üzerinde işaretleyen sistem.

## Yaklaşım

Bu proje, problemi **segmentasyon + skeleton tabanlı geometrik analiz + 1D sinyal anomali tespiti** olarak ele alır. Klasik obje tespiti yerine geometri üzerinden çalışır — bu sayede az sayıda etiketli veri ile de çalışabilir.

## Pipeline

```
Görüntü → Segmentasyon (Label/YOLO) → Skeleton → Ordering → Thickness Profile → Anomaly Detection → Görselleştirme
```

| Aşama | Modül | Açıklama |
|-------|-------|----------|
| A | `segmentation_input.py` | Label txt veya YOLO'dan maske okuma |
| B | `skeleton_utils.py` | Skeleton çıkarma, morfolojik temizlik |
| C | `path_ordering.py` | Graph tabanlı skeleton ordering, branch pruning |
| D | `thickness_profile.py` | Distance transform, ordered radius profili |
| E-F | `anomaly_detection.py` | Sinyal işleme, baseline, scoring, segment tespiti |
| G | `visualization.py` | Overlay, profil grafikleri, raporlama |

## Kurulum

```bash
pip install opencv-python-headless scikit-image scipy numpy matplotlib networkx
# YOLO kullanacaksanız:
pip install ultralytics
```

## Kullanım

### Label dosyasıyla
```bash
python run_pipeline.py --image foto.png --label labels/foto.txt --output output/
```

### YOLO modeliyle
```bash
python run_pipeline.py --image foto.png --model stitch_model.pt --output output/
```

### Tüm klasör
```bash
python run_pipeline.py --image-dir images/ --label-dir labels/ --output output/
```

### Parametreler
```
--z-threshold    Anomali z-score eşiği (varsayılan: 2.0)
--min-branch     Minimum branch uzunluğu, pruning için (varsayılan: 15)
--min-segment    Minimum anomali segment noktası (varsayılan: 5)
--mode           Çıktı modu: debug / final / both (varsayılan: both)
```

## Çıktılar

- `*_anomaly.png` — Anomali bölgeleri işaretlenmiş görüntü
- `*_instN_profile.png` — Her instance için kalınlık profili grafikleri
- `*_report.json` — Sayısal rapor (path uzunlukları, severity skorları)

## Proje Yapısı

```
stitch_thickening_detection/
├── README.md
├── run_pipeline.py              # Ana çalıştırıcı
├── modules/
│   ├── __init__.py
│   ├── segmentation_input.py    # Maske okuma (Label + YOLO)
│   ├── skeleton_utils.py        # Skeleton çıkarma
│   ├── path_ordering.py         # Graph tabanlı ordering
│   ├── thickness_profile.py     # Kalınlık profili
│   ├── anomaly_detection.py     # Anomali tespiti + scoring
│   └── visualization.py         # Görselleştirme
├── utils/
│   ├── __init__.py
│   └── config.py                # Sabitler ve parametreler
├── tests/
│   └── test_synthetic.py        # Sentetik veriyle doğrulama
└── output/                      # Çıktı dizini
```
