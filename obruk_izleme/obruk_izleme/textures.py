"""Konya Ovası arazi dokusu (yalnız görsel; LiDAR/DEM'i etkilemez).

Tarla parselleri (buğday anızı, sürülmüş toprak, şeker pancarı, nadas), tarla
yolları, asfalt köy yolu, KOSKİ hattı izi, obruk duvarları ve t1'de gerilme
çatlakları üretir. Görüntü satır 0 = y_max (kuzey), sütun 0 = x_min (batı).
"""
import math

import numpy as np

from obruk_izleme.terrain import base_height, height

PALETTE = {                                  # RGB 0..1
    'anız':      (0.80, 0.70, 0.46),           # buğday anızı
    'sürülmüş':  (0.50, 0.38, 0.27),           # sürülmüş toprak
    'pancar':    (0.33, 0.48, 0.22),           # şeker pancarı
    'nadas':     (0.66, 0.58, 0.42),           # nadas
    'kuru_ot':   (0.70, 0.66, 0.42),
    'yonca':     (0.42, 0.55, 0.26),
}
FIELD_WEIGHTS = {'anız': 0.32, 'sürülmüş': 0.26, 'nadas': 0.16, 'kuru_ot': 0.1,
                 'pancar': 0.1, 'yonca': 0.06}


def value_noise(ny, nx, cells, rng, octaves=3):
    """Çok oktavlı değer gürültüsü, ~[-1, 1]."""
    out = np.zeros((ny, nx))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        c = cells * 2 ** o
        g = rng.uniform(-1, 1, (c + 2, c + 2))
        ys = np.linspace(0, c, ny)
        xs = np.linspace(0, c, nx)
        iy = ys.astype(int)
        ix = xs.astype(int)
        fy = (ys - iy)[:, None]
        fx = (xs - ix)[None, :]
        fy = fy * fy * (3 - 2 * fy)
        fx = fx * fx * (3 - 2 * fx)
        a = g[np.ix_(iy, ix)]
        b = g[np.ix_(iy, ix + 1)]
        c_ = g[np.ix_(iy + 1, ix)]
        d = g[np.ix_(iy + 1, ix + 1)]
        out += amp * (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c_ * (1 - fx) * fy + d * fx * fy)
        total += amp
        amp *= 0.5
    return out / total


def _seg_dist(X, Y, pts):
    """Çoklu çizgiye uzaklık ve çizgi boyunca konum (m)."""
    best = np.full(X.shape, np.inf)
    along = np.zeros(X.shape)
    acc = 0.0
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        t = np.clip(((X - x1) * dx + (Y - y1) * dy) / (L * L), 0, 1)
        d = np.hypot(X - (x1 + t * dx), Y - (y1 + t * dy))
        m = d < best
        best = np.where(m, d, best)
        along = np.where(m, acc + t * L, along)
        acc += L
    return best, along


def _fields(X, Y, rng):
    """Hafif döndürülmüş dikdörtgen parseller. Dönüş: renk (ny,nx,3), sınır maskesi, yol maskesi."""
    ang = math.radians(7.0)
    U = X * math.cos(ang) + Y * math.sin(ang)
    V = -X * math.sin(ang) + Y * math.cos(ang)
    u0, u1 = U.min() - 5, U.max() + 5
    v0, v1 = V.min() - 5, V.max() + 5
    ucuts = [u0]
    while ucuts[-1] < u1:
        ucuts.append(ucuts[-1] + rng.uniform(28, 65))
    ucuts = np.array(ucuts)
    band = np.clip(np.searchsorted(ucuts, U) - 1, 0, len(ucuts) - 2)

    names = list(FIELD_WEIGHTS)
    probs = np.array([FIELD_WEIGHTS[n] for n in names])
    probs /= probs.sum()
    col = np.zeros(X.shape + (3,))
    edge = np.zeros(X.shape, bool)
    track = np.zeros(X.shape, bool)
    row_mod = np.ones(X.shape)
    for b in range(len(ucuts) - 1):
        m = band == b
        if not m.any():
            continue
        vcuts = [v0]
        while vcuts[-1] < v1:
            vcuts.append(vcuts[-1] + rng.uniform(70, 160))
        vcuts = np.array(vcuts)
        idx = np.clip(np.searchsorted(vcuts, V[m]) - 1, 0, len(vcuts) - 2)
        kinds = rng.choice(len(names), size=len(vcuts), p=probs)
        tint = rng.normal(0, 0.018, (len(vcuts), 1)) + rng.normal(0, 0.01, (len(vcuts), 3))
        base = np.array([PALETTE[names[k]] for k in kinds]) + tint
        col[m] = base[idx]
        # ekim/sürüm sıraları (parsel boyunca)
        period = np.array([0.0 if names[k] in ('nadas', 'kuru_ot') else rng.uniform(0.6, 1.2)
                           for k in kinds])
        p = period[idx]
        rm = np.where(p > 0, 1 + 0.07 * np.sin(2 * np.pi * U[m] / np.where(p > 0, p, 1)), 1.0)
        row_mod[m] = rm
        # parsel sınırları
        dv = np.minimum(np.abs(V[m] - vcuts[idx]), np.abs(V[m] - vcuts[idx + 1]))
        edge[m] |= dv < 0.35
    for uc in ucuts:
        edge |= np.abs(U - uc) < 0.35
    # her üç şeritte bir toprak tarla yolu (3 m)
    for k, uc in enumerate(ucuts):
        if k % 3 == 1:
            track |= np.abs(U - uc) < 1.6
    return col, edge, track, row_mod


def generate_texture(scn: dict, epoch: str, px: int = 2048, seed: int = 3):
    tc = scn['terrain']
    rng = np.random.default_rng(seed)       # her iki dönemde aynı tarla düzeni
    xs = np.linspace(tc['x_min'], tc['x_max'], px)
    ys = np.linspace(tc['y_max'], tc['y_min'], px)  # satır 0 = kuzey
    X, Y = np.meshgrid(xs, ys)
    res = (tc['x_max'] - tc['x_min']) / (px - 1)

    col, edge, track, row_mod = _fields(X, Y, rng)
    n1 = value_noise(px, px, 12, rng, 4)
    n2 = value_noise(px, px, 60, rng, 2)
    grain = rng.normal(0, 1, (px, px))
    col *= (1 + 0.10 * n1 + 0.05 * n2 + 0.025 * grain)[..., None]
    col *= row_mod[..., None]
    col[edge] *= 0.78
    dirt = np.array([0.72, 0.63, 0.48])
    col[track] = dirt * (1 + 0.06 * n2[track] + 0.03 * grain[track])[:, None]

    # KOSKİ isale hattı: kazılıp kapatılmış toprak şeridi + sarı işaret kazıkları
    for a in scn.get('assets', []):
        pts = a['points']
        d, along = _seg_dist(X, Y, pts)
        if a['type'] == 'pipeline':
            s = d < 2.5
            col[s] = col[s] * 0.55 + np.array([0.56, 0.42, 0.32]) * 0.45
            mk = (d < 0.35) & ((along % 50.0) < 0.35)
            col[mk] = (0.95, 0.80, 0.10)
        elif a['type'] == 'road':
            shoulder = (d < 5.0) & (d >= 3.5)
            asphalt = d < 3.5
            col[shoulder] = np.array([0.62, 0.59, 0.54]) * (1 + 0.05 * grain[shoulder])[:, None]
            col[asphalt] = np.array([0.24, 0.24, 0.25]) * (1 + 0.06 * n2[asphalt]
                                                            + 0.04 * grain[asphalt])[:, None]
            edge_line = (np.abs(d - 3.2) < 0.08)
            centre = (d < 0.07) & ((along % 9.0) < 3.0)
            col[edge_line | centre] = (0.92, 0.92, 0.88)

    # obruklar: çukur derinliği ve eğim
    Z = height(X, Y, scn, epoch)
    base = base_height(X, Y, scn)
    r0 = np.hypot(X, Y)
    dep = np.clip(base - Z, 0, None)
    gy, gx = np.gradient(Z, res)
    slope = np.hypot(gx, gy)
    rock = np.array([0.64, 0.59, 0.52])
    wall = np.clip((dep - 0.8) / 2.0, 0, 1) * np.clip(slope / 1.5, 0, 1)
    rock_col = rock * (0.75 + 0.25 * n2[..., None]) * (1 - 0.35 * np.clip(dep / 12, 0, 1))[..., None]
    col = col * (1 - wall[..., None]) + rock_col * wall[..., None]
    floor = np.clip((dep - 2.0) / 3.0, 0, 1) * (1 - np.clip(slope / 1.0, 0, 1))
    col = col * (1 - 0.45 * floor[..., None]) + np.array([0.36, 0.31, 0.25]) * 0.45 * floor[..., None]
    col *= (1 - 0.18 * np.clip(dep / 6.0, 0, 1))[..., None]   # çukur içi gölgesi
    # katmanlı kaya bantları (obruk duvarında tortul tabakalar)
    strata = 1 + 0.10 * np.sin(2 * np.pi * Z / 1.3) * wall
    col *= strata[..., None]

    for f in scn.get('features', []):
        p = f.get(epoch)
        if not p:
            continue
        cx, cy = f['center']
        r = np.hypot(X - cx, Y - cy)
        th = np.arctan2(Y - cy, X - cx)
        if f['type'] == 'collapse':
            # kenarda açık renkli dökülmüş toprak halkası
            R = p['radius']
            ring = np.exp(-((r - R * 1.12) / (0.12 * R)) ** 2) * (r > R)
            col = col * (1 - 0.25 * ring[..., None]) + np.array([0.80, 0.73, 0.58]) * 0.25 * ring[..., None]
        if f['type'] == 'mound':
            R = p['radius']
            m = r < R
            hay = np.array([0.86, 0.74, 0.38]) * (1 + 0.08 * np.sin(2 * np.pi * r[m] / 0.6))[:, None]
            col[m] = hay
        if p.get('cracks'):
            R = p.get('radius', 2.5 * p.get('sigma', 4.0))
            crng = np.random.default_rng(int(abs(cx * 7 + cy * 13)))
            for k in range(7):
                rc = R * crng.uniform(1.05, 1.6)
                width = crng.uniform(0.05, 0.12)
                a0 = crng.uniform(-np.pi, np.pi)
                span = crng.uniform(0.5, 1.6)
                wig = 0.25 * np.sin(th * crng.uniform(5, 11) + crng.uniform(0, 6))
                on = np.abs(r - rc - wig) < width
                dth = (th - a0 + np.pi) % (2 * np.pi) - np.pi
                on &= np.abs(dth) < span / 2
                col[on] *= 0.35

    # kalkış pisti çevresi: sıkıştırılmış toprak
    pad = r0 < 6.0
    col[pad] = col[pad] * 0.4 + np.array([0.62, 0.58, 0.50]) * 0.6
    # bozkır tozu: doygunluğu azalt, hafif sıcak ton
    gray = col.mean(axis=-1, keepdims=True)
    col = 0.78 * col + 0.22 * gray
    col *= np.array([1.02, 1.0, 0.96])
    return (np.clip(col, 0, 1) * 255).astype(np.uint8)


def save_png(img, path):
    try:
        from PIL import Image
        Image.fromarray(img).save(path, optimize=True)
    except ImportError:
        import matplotlib.pyplot as plt
        plt.imsave(path, img)
