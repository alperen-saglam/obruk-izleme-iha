"""Konya Ovası benzeri arazi yükseklik alanı ve obruk/tasman şekilleri.

Aynı fonksiyon hem Gazebo mesh'ini hem de doğrulama için 'gerçek' DEM'i üretir.
"""
import numpy as np


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _undulation(X, Y, amp, seed, n=6):
    rng = np.random.default_rng(seed)
    z = np.zeros_like(X, dtype=float)
    total = 0.0
    for _ in range(n):
        wl = rng.uniform(60.0, 250.0)       # dalga boyu [m]
        th = rng.uniform(0.0, np.pi)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        a = rng.uniform(0.5, 1.0)
        k = 2.0 * np.pi / wl
        z += a * np.sin(k * np.cos(th) * X + k * np.sin(th) * Y + ph)
        total += a
    return amp * z / total


def _feature_delta(X, Y, feat, params):
    cx, cy = feat['center']
    r = np.hypot(X - cx, Y - cy)
    t = feat['type']
    if t == 'collapse':
        R, d = params['radius'], params['depth']
        inside = r < R
        out = np.zeros_like(r)
        out[inside] = -d * (1.0 - (r[inside] / R) ** 8)
        # çevrede hafif çökme halkası
        out += -0.04 * d * np.exp(-((r - R) / (0.4 * R)) ** 2) * (r >= R)
        return out
    if t == 'subsidence':
        s, d = params['sigma'], params['depth']
        return -d * np.exp(-0.5 * (r / s) ** 2)
    if t == 'mound':
        R, h = params['radius'], params['height']
        return np.where(r < R, h * (1.0 - (r / R) ** 2), 0.0)
    raise ValueError(f'Bilinmeyen oluşum tipi: {t}')


def base_height(X, Y, scn: dict):
    """Obruksuz ova yüzeyi [m] (eğim + dalgalanma, pist çevresi düz)."""
    tc = scn['terrain']
    sx, sy = tc['slope']
    z = sx * X + sy * Y + _undulation(X, Y, tc['undulation_amp'], tc['seed'])
    r0 = np.hypot(X, Y)
    w = _smoothstep((r0 - tc['pad_radius']) / tc['pad_radius'])
    return w * z


def height(X, Y, scn: dict, epoch: str):
    """Verilen dönem (t0/t1) için arazi yüksekliği [m]."""
    z = base_height(X, Y, scn)
    for feat in scn.get('features', []):
        p = feat.get(epoch)
        if p:
            z = z + _feature_delta(X, Y, feat, p)
    return z


def grid(x_min, x_max, y_min, y_max, res, centers=False):
    """Izgara koordinatları. centers=True: hücre merkezleri (DEM ile aynı)."""
    if centers:
        nx = int(round((x_max - x_min) / res))
        ny = int(round((y_max - y_min) / res))
        xs = x_min + (np.arange(nx) + 0.5) * res
        ys = y_min + (np.arange(ny) + 0.5) * res
    else:
        xs = np.arange(x_min, x_max + 0.5 * res, res)
        ys = np.arange(y_min, y_max + 0.5 * res, res)
    return np.meshgrid(xs, ys)  # (ny, nx)


class HeightSampler:
    """Hızlı bilineer örnekleyici (sentetik LiDAR ışın izleme için)."""

    def __init__(self, scn, epoch, res=0.5, margin=40.0):
        tc = scn['terrain']
        self.x0 = tc['x_min'] - margin
        self.y0 = tc['y_min'] - margin
        self.res = res
        X, Y = grid(self.x0, tc['x_max'] + margin, self.y0, tc['y_max'] + margin, res)
        self.Z = height(X, Y, scn, epoch)
        self.ny, self.nx = self.Z.shape

    def __call__(self, x, y):
        fx = np.clip((x - self.x0) / self.res, 0, self.nx - 1.001)
        fy = np.clip((y - self.y0) / self.res, 0, self.ny - 1.001)
        ix = fx.astype(int)
        iy = fy.astype(int)
        ax = fx - ix
        ay = fy - iy
        Z = self.Z
        z00 = Z[iy, ix]
        z10 = Z[iy, ix + 1]
        z01 = Z[iy + 1, ix]
        z11 = Z[iy + 1, ix + 1]
        return (z00 * (1 - ax) * (1 - ay) + z10 * ax * (1 - ay)
                + z01 * (1 - ax) * ay + z11 * ax * ay)
