"""
Aşama A – Segmentasyon Girişi
Label txt veya YOLO segmentasyon modelinden maske okuma.
Her iki kaynak için ortak çıktı formatı üretir.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from utils.config import MIN_MASK_AREA, YOLO_CONF, YOLO_IOU


def load_masks_from_txt(label_path, img_w, img_h):
    """
    YOLO formatındaki label txt dosyasından polygon maskeleri oku.
    
    Args:
        label_path: .txt dosya yolu
        img_w, img_h: görüntü boyutları
    
    Returns:
        list of dict: [{'mask': ndarray, 'class_id': int}, ...]
    """
    masks = []
    with open(label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        if len(coords) % 2 != 0:
            coords = coords[:-1]

        pts = (np.array(coords).reshape(-1, 2) * np.array([img_w, img_h])).astype(np.int32)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)

        if mask.sum() > MIN_MASK_AREA:
            masks.append({'mask': mask, 'class_id': class_id})

    return masks


def load_masks_from_yolo(image_path, model, conf=None, iou=None, min_area=None):
    """
    YOLO segmentasyon modelinden maske al.
    
    Args:
        image_path: görüntü yolu
        model: YOLO model objesi
        conf: güven eşiği
        iou: NMS IoU eşiği
        min_area: minimum maske alanı
    
    Returns:
        list of dict: [{'mask': ndarray, 'class_id': int}, ...]
    """
    if conf is None:
        conf = YOLO_CONF
    if iou is None:
        iou = YOLO_IOU
    if min_area is None:
        min_area = MIN_MASK_AREA

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"  ❌ Görüntü okunamadı: {image_path}")
        return []
    h, w = img_bgr.shape[:2]

    results = model.predict(source=image_path, conf=conf, iou=iou, verbose=False)
    result = results[0]

    if result.masks is None:
        print("  ⚠️  YOLO hiç maske tahmin etmedi.")
        return []

    masks_tensor = result.masks.data.cpu().numpy()
    masks = []

    for i, mask_float in enumerate(masks_tensor):
        mask_resized = cv2.resize(mask_float, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask_resized > 0.5).astype(np.uint8)

        if mask_bin.sum() < min_area:
            continue

        cls_id = int(result.boxes.cls[i].item()) if result.boxes is not None else 0
        masks.append({'mask': mask_bin, 'class_id': cls_id})

    return masks


def classify_masks(masks):
    """
    3 segment tipini ayırt et: IP1 (dış çember), IP2 (iç çember), IP3 (kuyruklu).

    script10.py'deki classify() mantığını temel alır:
      - IoU > 0.5 olan çakışan maskeleri filtrele (duplicate temizliği)
      - IP1: en büyük bbox boyutu (dış çember)
      - IP2: kalan içinde en uzun skeleton (iç çember)
      - IP3: kalan içinde daha kısa skeleton (kuyruklu segment)

    Args:
        masks: load_masks_from_txt() veya load_masks_from_yolo() çıktısı

    Returns:
        dict: {1: mask_data, 2: mask_data, 3: mask_data}
              Eksik segment varsa dict o key'i içermez.
    """
    if not masks:
        return {}

    # Her maske için geometrik feature hesapla
    enriched = []
    for m in masks:
        mask = m['mask']
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        lc = max(cnts, key=cv2.contourArea)
        _, _, bw, bh = cv2.boundingRect(lc)
        skel = skeletonize(mask == 1).astype(np.uint8) * 255
        enriched.append({
            **m,
            'bbox_max_dim': max(bw, bh),
            'skel_len': int(np.sum(skel > 0)),
            'area': float(cv2.contourArea(lc)),
        })

    # Alana göre büyükten küçüğe sırala
    enriched.sort(key=lambda x: x['area'], reverse=True)

    # Çakışan maskeleri filtrele (IoU > 0.5 → duplicate say)
    filtered = []
    for f in enriched:
        ok = True
        for kf in filtered:
            intersection = np.logical_and(f['mask'], kf['mask']).sum()
            union = np.logical_or(f['mask'], kf['mask']).sum()
            if union > 0 and intersection / union > 0.5:
                ok = False
                break
        if ok:
            filtered.append(f)

    # IP1/IP2/IP3 ata
    filtered.sort(key=lambda x: x['bbox_max_dim'], reverse=True)
    cls = {}
    if len(filtered) >= 1:
        cls[1] = filtered[0]
    rest = filtered[1:]
    rest.sort(key=lambda x: x['skel_len'], reverse=True)
    if len(rest) >= 1:
        cls[2] = rest[0]
    if len(rest) >= 2:
        cls[3] = rest[1]

    return cls


def build_instance_features(mask_bin):
    """
    Binary maskeden temel geometrik feature'ları üret.
    Mevcut scriptlerdeki format ile uyumlu.
    
    Args:
        mask_bin: uint8 binary maske (0/1)
    
    Returns:
        dict veya None
    """
    skel = skeletonize(mask_bin == 1).astype(np.uint8) * 255

    cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    lc = max(cnts, key=cv2.contourArea)
    M = cv2.moments(lc)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
    _, _, bw, bh = cv2.boundingRect(lc)

    return {
        'mask': mask_bin,
        'skeleton_1px': skel,
        'area': float(cv2.contourArea(lc)),
        'center': (cx, cy),
        'bbox_max_dim': max(bw, bh),
        'skel_len': int(np.sum(skel > 0)),
    }
