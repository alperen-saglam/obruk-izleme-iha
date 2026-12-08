"""Gazebo'suz uçtan uca doğrulama: sentetik LiDAR uçuşu -> DEM -> değişim tespiti.

Gazebo'daki gpu_lidar ile aynı ışın düzeni, aynı montaj dönüşümü ve aynı tarama
rotası kullanılır. Gerçek (simüle) poz ile ışın izlenir; DEM ise kestirilmiş
(kaymalı/gürültülü) pozla kurulur -> eş-kayıt adımı da test edilir.

  ros2 run obruk_izleme offline_demo --out ~/obruk_veri/offline
"""
import argparse
import time
from pathlib import Path

import numpy as np

from obruk_izleme.change_detection import detect, evaluate, write_outputs
from obruk_izleme.dem_grid import DemGrid, load_dem
from obruk_izleme.geometry import lidar_ray_dirs, rpy_to_rot, sensor_to_world
from obruk_izleme.mission_plan import lawnmower, path_length
from obruk_izleme.scenario import load_scenario
from obruk_izleme.terrain import HeightSampler

MOUNT_T = np.array([0.0, 0.0, -0.08])
MOUNT_R = rpy_to_rot(0.0, np.pi / 2, 0.0)   # x ekseni aşağı bakar


def trajectory(wps, speed, rate):
    """Rota boyunca sabit hızla örneklenen konum + yön (ENU yaw)."""
    pts = np.array([w[:3] for w in wps])
    seg = np.diff(pts, axis=0)
    L = np.linalg.norm(seg, axis=1)
    s_all = np.arange(0.0, L.sum(), speed / rate)
    cum = np.concatenate([[0], np.cumsum(L)])
    k = np.clip(np.searchsorted(cum, s_all, side='right') - 1, 0, len(L) - 1)
    a = (s_all - cum[k]) / L[k]
    pos = pts[k] + seg[k] * a[:, None]
    yaw = np.arctan2(seg[k, 1], seg[k, 0])
    return pos, yaw


def raycast(o, D, hfun, z_top=3.0, z_bot=-16.0, step=0.5, iters=12):
    """o (N,3) ışın başlangıcı, D (N,3) birim yön (aşağı). İlk kesişim mesafesi."""
    dz = -D[:, 2]
    t_lo = np.maximum((o[:, 2] - z_top) / dz, 0.5)
    t_hi = (o[:, 2] - z_bot) / dz
    n = int(np.ceil((t_hi - t_lo).max() / step)) + 1
    ts = t_lo[:, None] + step * np.arange(n)[None, :]
    P = o[:, None, :] + ts[..., None] * D[:, None, :]
    f = P[..., 2] - hfun(P[..., 0], P[..., 1])
    below = f < 0
    has = below.any(axis=1)
    j = np.argmax(below, axis=1)
    j = np.maximum(j, 1)
    a = ts[np.arange(len(o)), j - 1]
    b = ts[np.arange(len(o)), j]
    for _ in range(iters):
        m = 0.5 * (a + b)
        Pm = o + m[:, None] * D
        fm = Pm[:, 2] - hfun(Pm[:, 0], Pm[:, 1])
        up = fm > 0
        a = np.where(up, m, a)
        b = np.where(up, b, m)
    t = 0.5 * (a + b)
    t[~has] = np.nan
    return t


def fly(scn, epoch, cfg, rng, verbose=True):
    sv = scn['survey']
    h = HeightSampler(scn, epoch)
    wps = lawnmower(sv['x_min'], sv['x_max'], sv['y_min'], sv['y_max'],
                    cfg.spacing, cfg.altitude, cfg.overrun)
    pos, yaw = trajectory(wps, cfg.speed, cfg.rate)
    n = len(pos)
    # gerçek tutum: ileri hareketten burun aşağı + küçük salınım
    roll = np.radians(rng.normal(0, 1.0, n))
    pitch = np.radians(3.0 + rng.normal(0, 1.0, n))
    dirs_s = lidar_ray_dirs(cfg.h_samples, -cfg.h_fov / 2, cfg.h_fov / 2,
                            cfg.v_samples, -cfg.v_fov / 2, cfg.v_fov / 2)

    # kestirim hataları (EKF/barometre): sabit dikey kayma + yavaş sürüklenme + gürültü
    vbias = cfg.vbias if epoch == 't1' else 0.0
    drift = np.linspace(0, cfg.vdrift, n) if epoch == 't1' else np.zeros(n)
    hnoise = np.cumsum(rng.normal(0, 0.005, (n, 2)), axis=0)
    hnoise -= hnoise.mean(axis=0)

    grid = DemGrid(sv['x_min'], sv['x_max'], sv['y_min'], sv['y_max'], cfg.res)
    t0 = time.time()
    B = 40
    for s in range(0, n, B):
        e = min(n, s + B)
        Rb = [rpy_to_rot(roll[i], pitch[i], yaw[i]) for i in range(s, e)]
        O = np.concatenate([np.repeat((R @ MOUNT_T + pos[i])[None], len(dirs_s), 0)
                            for R, i in zip(Rb, range(s, e))])
        D = np.concatenate([dirs_s @ (R @ MOUNT_R).T for R in Rb])
        t = raycast(O, D, h)
        t = t + rng.normal(0, cfg.range_noise, t.shape)       # menzil gürültüsü
        k = 0
        for R, i in zip(Rb, range(s, e)):
            ti = t[k:k + len(dirs_s)]
            k += len(dirs_s)
            ok = np.isfinite(ti) & (ti > 1.0) & (ti < 120.0)
            p_sensor = dirs_s[ok] * ti[ok, None]
            # DEM kurucu kestirilmiş pozu kullanır
            p_est = pos[i] + np.array([hnoise[i, 0], hnoise[i, 1], vbias + drift[i]])
            R_est = rpy_to_rot(roll[i] + np.radians(rng.normal(0, 0.15)),
                               pitch[i] + np.radians(rng.normal(0, 0.15)), yaw[i])
            grid.add_points(sensor_to_world(p_sensor, MOUNT_R, MOUNT_T, R_est, p_est))
    if verbose:
        print(f'[{epoch}] rota {path_length(wps):.0f} m, {n} tarama, {grid.n_points} nokta, '
              f'kapsama %{grid.coverage() * 100:.1f}, {time.time() - t0:.1f} s')
    return grid


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='~/obruk_veri/offline')
    ap.add_argument('--scenario', default=None)
    ap.add_argument('--altitude', type=float, default=40.0)
    ap.add_argument('--spacing', type=float, default=40.0)
    ap.add_argument('--overrun', type=float, default=15.0)
    ap.add_argument('--speed', type=float, default=6.0)
    ap.add_argument('--rate', type=float, default=10.0)
    ap.add_argument('--res', type=float, default=1.0)
    ap.add_argument('--h-samples', type=int, default=64)
    ap.add_argument('--v-samples', type=int, default=4)
    ap.add_argument('--h-fov', type=float, default=1.22)
    ap.add_argument('--v-fov', type=float, default=0.2)
    ap.add_argument('--range-noise', type=float, default=0.03)
    ap.add_argument('--vbias', type=float, default=0.45, help='t1 uçuşu dikey kayma [m]')
    ap.add_argument('--vdrift', type=float, default=0.10, help='t1 uçuşu boyunca sürüklenme [m]')
    ap.add_argument('--seed', type=int, default=7)
    cfg = ap.parse_args()
    out = Path(cfg.out).expanduser()
    scn = load_scenario(cfg.scenario)
    rng = np.random.default_rng(cfg.seed)
    for ep in ('t0', 't1'):
        fly(scn, ep, cfg, rng).save(out / f'dem_{ep}.npz', epoch=ep)
    report, arrays = detect(load_dem(out / 'dem_t0.npz'), load_dem(out / 'dem_t1.npz'), scn)
    rows, fa = evaluate(report, scn)
    print()
    print(write_outputs(report, arrays, out / 'rapor', scn, rows, fa))
    print(f'\nÇıktılar: {out}')


if __name__ == '__main__':
    main()
