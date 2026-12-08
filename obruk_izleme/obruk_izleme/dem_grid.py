"""Nokta bulutundan ızgara tabanlı sayısal yükseklik modeli (DEM)."""
from pathlib import Path

import numpy as np


class DemGrid:
    def __init__(self, x_min, x_max, y_min, y_max, res=1.0):
        self.x_min, self.y_min, self.res = float(x_min), float(y_min), float(res)
        self.nx = int(round((x_max - x_min) / res))
        self.ny = int(round((y_max - y_min) / res))
        self.sum = np.zeros((self.ny, self.nx))
        self.sumsq = np.zeros((self.ny, self.nx))
        self.count = np.zeros((self.ny, self.nx), dtype=np.int32)
        self.n_points = 0

    def add_points(self, pts):
        """pts: (N,3) dünya koordinatlarında noktalar."""
        if pts.size == 0:
            return 0
        ix = np.floor((pts[:, 0] - self.x_min) / self.res).astype(np.int64)
        iy = np.floor((pts[:, 1] - self.y_min) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2]
        np.add.at(self.sum, (iy, ix), z)
        np.add.at(self.sumsq, (iy, ix), z * z)
        np.add.at(self.count, (iy, ix), 1)
        self.n_points += int(ok.sum())
        return int(ok.sum())

    def dem(self, min_count=3):
        with np.errstate(invalid='ignore', divide='ignore'):
            m = self.sum / self.count
        m[self.count < min_count] = np.nan
        return m

    def std(self, min_count=3):
        with np.errstate(invalid='ignore', divide='ignore'):
            m = self.sum / self.count
            v = self.sumsq / self.count - m * m
        s = np.sqrt(np.clip(v, 0, None))
        s[self.count < min_count] = np.nan
        return s

    def coverage(self, min_count=3):
        return float((self.count >= min_count).mean())

    def save(self, path, **meta):
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, dem=self.dem().astype(np.float32),
                            std=self.std().astype(np.float32), count=self.count,
                            x_min=self.x_min, y_min=self.y_min, res=self.res, **meta)
        return path


def load_dem(path):
    d = np.load(Path(path).expanduser(), allow_pickle=False)
    out = {k: d[k] for k in d.files}
    for k in ('x_min', 'y_min', 'res'):
        out[k] = float(out[k])
    return out
