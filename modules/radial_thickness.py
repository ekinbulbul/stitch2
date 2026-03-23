"""
Radyal Kalınlık Ölçümü (IP2 – Kapalı Dairesel Segment)

Yöntem:
  Skeleton'dan hesaplanan çember merkezinden her skeleton noktasına
  doğru bir ışın atılır. Bu ışın:
    - maskenin iç kenarına çarptığı nokta  → inner_hit
    - maskenin dış kenarına çarptığı nokta → outer_hit
  Kalınlık = outer_hit - inner_hit  (merkezden ölçülen mesafe farkı)

Distance transform'dan farkı:
  Distance transform her yöndeki en yakın sıfır pikseli ölçer.
  Bu yöntem sadece merkez→skeleton yönünde (radyal) ölçer —
  dairesel yapılarda gerçek et kalınlığını daha doğru verir.
"""

import numpy as np


def find_circle_center(ordered_points):
    """
    Skeleton noktalarının ağırlık merkezini çember merkezi olarak döndürür.

    Args:
        ordered_points: ndarray shape (N, 2) — (x, y)

    Returns:
        center: (cx, cy) float
    """
    return np.mean(ordered_points, axis=0)


def _cast_ray(center, direction, mask, max_dist=4000):
    """
    Merkez noktasından verilen yönde ışın gönderir.
    Maskeye giriş (iç kenar) ve çıkış (dış kenar) mesafelerini döndürür.

    Args:
        center   : (cx, cy)
        direction: (dx, dy) normalize yön vektörü
        mask     : uint8 binary maske (0/1)
        max_dist : maksimum tarama mesafesi (piksel)

    Returns:
        inner_dist: merkez → iç kenar (float veya None)
        outer_dist: merkez → dış kenar (float veya None)
    """
    cx, cy = float(center[0]), float(center[1])
    dx, dy = float(direction[0]), float(direction[1])
    h, w = mask.shape

    inner_dist = None
    outer_dist = None
    in_mask = False

    for t in range(1, max_dist):
        px = cx + dx * t
        py = cy + dy * t
        ix, iy = int(round(px)), int(round(py))
        if not (0 <= iy < h and 0 <= ix < w):
            break
        if not in_mask and mask[iy, ix] > 0:
            inner_dist = float(t)
            in_mask = True
        elif in_mask and mask[iy, ix] == 0:
            outer_dist = float(t)
            break

    return inner_dist, outer_dist


def compute_radial_thickness(mask_bin, ordered_points, center=None):
    """
    Her skeleton noktası için merkez→nokta yönünde radyal kalınlık ölçer.

    Args:
        mask_bin      : uint8 binary maske (0/1)
        ordered_points: ndarray shape (N, 2) — (x, y) sıralı koordinatlar
        center        : (cx, cy) — None ise skeleton ağırlık merkezi kullanılır

    Returns:
        thickness_profile: ndarray shape (N,) — her noktadaki et kalınlığı (piksel)
        inner_profile    : ndarray shape (N,) — merkez → iç kenar mesafesi
        outer_profile    : ndarray shape (N,) — merkez → dış kenar mesafesi
        cumulative_dist  : ndarray shape (N,) — eğri boyunca kümülatif mesafe
        center           : (cx, cy) kullanılan merkez
    """
    if len(ordered_points) < 2:
        empty = np.array([])
        return empty, empty, empty, empty, (0.0, 0.0)

    if center is None:
        center = find_circle_center(ordered_points)

    cx, cy = float(center[0]), float(center[1])
    n = len(ordered_points)

    thickness_profile = np.zeros(n)
    inner_profile = np.zeros(n)
    outer_profile = np.zeros(n)

    for i, (x, y) in enumerate(ordered_points):
        dx = x - cx
        dy = y - cy
        dist = np.sqrt(dx * dx + dy * dy)
        if dist < 1e-6:
            continue
        dx /= dist
        dy /= dist

        inner_d, outer_d = _cast_ray((cx, cy), (dx, dy), mask_bin)

        if inner_d is not None and outer_d is not None:
            thickness_profile[i] = outer_d - inner_d
            inner_profile[i] = inner_d
            outer_profile[i] = outer_d
        elif inner_d is not None:
            # Dış kenar bulunamadı — skeleton noktasındaki distance transform ile fallback
            thickness_profile[i] = 0.0
            inner_profile[i] = inner_d
            outer_profile[i] = inner_d

    # Kümülatif mesafe (path boyunca)
    diffs = np.diff(ordered_points, axis=0)
    seg_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
    cumulative_dist = np.concatenate([[0], np.cumsum(seg_lengths)])

    return thickness_profile, inner_profile, outer_profile, cumulative_dist, center
