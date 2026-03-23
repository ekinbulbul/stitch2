"""
Aşama D – Kalınlık Profili
Distance transform ile skeleton boyunca lokal yarıçap ölçümü.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_thickness_profile(mask_bin, ordered_points):
    """
    Her ordered skeleton noktasındaki lokal yarıçapı distance transform ile ölç.
    
    Distance transform, maskenin her iç pikselinin en yakın kenara
    olan mesafesini verir. Skeleton noktasındaki bu değer ≈ lokal yarıçaptır.
    
    Args:
        mask_bin: uint8 binary maske (0/1)
        ordered_points: ndarray shape (N, 2) — (x, y) sıralı koordinatlar
    
    Returns:
        radius_profile: ndarray shape (N,) — her noktadaki yarıçap
        cumulative_dist: ndarray shape (N,) — eğri boyunca kümülatif mesafe
    """
    if len(ordered_points) < 2:
        return np.array([]), np.array([])

    # Distance transform
    dist = distance_transform_edt(mask_bin > 0)

    # Her ordered noktadaki yarıçap
    radius_profile = np.zeros(len(ordered_points))
    for i, (x, y) in enumerate(ordered_points):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= iy < dist.shape[0] and 0 <= ix < dist.shape[1]:
            radius_profile[i] = dist[iy, ix]

    # Kümülatif mesafe (path boyunca)
    diffs = np.diff(ordered_points, axis=0)
    seg_lengths = np.sqrt(np.sum(diffs**2, axis=1))
    cumulative_dist = np.concatenate([[0], np.cumsum(seg_lengths)])

    return radius_profile, cumulative_dist
