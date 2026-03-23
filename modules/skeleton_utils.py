"""
Aşama B – Skeleton Çıkarımı
Maskeden temiz 1px skeleton çıkarma ve morfolojik temizlik.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from utils.config import MORPH_KERNEL_SIZE


def extract_skeleton(mask_bin):
    """
    Binary maskeden temiz 1px skeleton çıkar.
    Morfolojik close/open ile maske önce temizlenir,
    sonra skeletonize uygulanır.
    
    Args:
        mask_bin: uint8 binary maske (0/1)
    
    Returns:
        skel: uint8 skeleton (0/255)
    """
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    cleaned = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    skel = skeletonize(cleaned > 0).astype(np.uint8) * 255
    return skel


def find_endpoints(skeleton_1px):
    """
    Skeleton üzerinde endpoint (uç nokta) ve branchpoint (dallanma) tespiti.
    Convolution tabanlı komşuluk sayımı ile çalışır.
    
    Args:
        skeleton_1px: uint8 skeleton (0/255)
    
    Returns:
        endpoints: list of (x, y) — degree=1 noktalar
        branchpoints: list of (x, y) — degree>2 noktalar
    """
    skel = (skeleton_1px > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1],
                       [1, 10, 1],
                       [1, 1, 1]], dtype=np.float32)
    conv = cv2.filter2D(skel, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    endpoints = []
    branchpoints = []

    # f==11 → merkez piksel aktif (10) + 1 komşu → endpoint
    for y, x in zip(*np.where(conv == 11)):
        endpoints.append((int(x), int(y)))

    # f>=13 → merkez piksel aktif (10) + 3+ komşu → branchpoint
    for y, x in zip(*np.where(conv >= 13)):
        branchpoints.append((int(x), int(y)))

    return endpoints, branchpoints


def compute_skeleton_length(skeleton_1px):
    """
    Skeleton'un toplam uzunluğunu hesapla.
    8-komşuluk üzerinden Euclidean mesafe toplamı.
    
    Args:
        skeleton_1px: uint8 skeleton (0/255)
    
    Returns:
        float: toplam uzunluk (piksel)
    """
    s = (skeleton_1px > 0).astype(np.uint8)
    ys, xs = np.where(s)
    if len(xs) == 0:
        return 0.0

    tot = 0.0
    vis = np.zeros(s.shape, bool)

    for y, x in zip(ys, xs):
        vis[y, x] = True
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if 0 <= ny < s.shape[0] and 0 <= nx_ < s.shape[1]:
                    if s[ny, nx_] and not vis[ny, nx_]:
                        tot += np.sqrt(dy * dy + dx * dx)

    return round(tot, 1)
