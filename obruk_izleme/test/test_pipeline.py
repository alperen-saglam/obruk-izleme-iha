"""Çekirdek hattın (ROS'suz) testleri:  python3 -m pytest test/  veya  colcon test."""
import argparse

import numpy as np

from obruk_izleme.change_detection import detect, evaluate
from obruk_izleme.geometry import (lidar_ray_dirs, quat_to_rot, rpy_to_rot,
                                   sensor_to_world, world_to_sensor)
from obruk_izleme.offline_demo import fly
from obruk_izleme.scenario import load_scenario


def _cfg(**kw):
    c = dict(altitude=40.0, spacing=40.0, overrun=15.0, speed=6.0, rate=10.0, res=1.0,
             h_samples=48, v_samples=3, h_fov=1.22, v_fov=0.2, range_noise=0.03,
             vbias=0.45, vdrift=0.10)
    c.update(kw)
    return argparse.Namespace(**c)


def _dem(grid, ep):
    return dict(dem=grid.dem(), x_min=grid.x_min, y_min=grid.y_min, res=grid.res, epoch=ep)


def test_mount_points_down():
    R = rpy_to_rot(0, np.pi / 2, 0)
    assert np.allclose(R @ [1, 0, 0], [0, 0, -1], atol=1e-9)   # bakış ekseni aşağı
    assert np.allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-9)    # yatay tarama gövde-x etrafında


def test_transform_roundtrip():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(100, 3))
    Rm, tm = rpy_to_rot(0.1, 1.4, -0.2), np.array([0.1, 0, -0.08])
    Rb, tb = rpy_to_rot(0.05, -0.03, 2.0), np.array([5.0, -3.0, 40.0])
    assert np.allclose(world_to_sensor(sensor_to_world(p, Rm, tm, Rb, tb), Rm, tm, Rb, tb), p)


def test_quat_matches_rpy():
    yaw = 0.7
    assert np.allclose(quat_to_rot(0, 0, np.sin(yaw / 2), np.cos(yaw / 2)), rpy_to_rot(0, 0, yaw))


def test_ray_dirs_unit():
    d = lidar_ray_dirs(16, -0.6, 0.6, 4, -0.1, 0.1)
    assert d.shape == (64, 3) and np.allclose(np.linalg.norm(d, axis=1), 1)


def test_detects_all_features():
    scn = load_scenario()
    for seed, vb in ((1, 0.45), (2, -1.2), (3, 2.0)):
        rng = np.random.default_rng(seed)
        cfg = _cfg(vbias=vb)
        rep, _ = detect(_dem(fly(scn, 't0', cfg, rng, False), 't0'),
                        _dem(fly(scn, 't1', cfg, rng, False), 't1'), scn)
        rows, fa = evaluate(rep, scn)
        assert all(r[2] == 'OK' for r in rows), (seed, rows)
        assert not fa, (seed, fa)
        assert abs(rep['eskayit']['dikey_kayma_m'] - vb) < 0.15


def test_no_change_no_alarm():
    scn = load_scenario()
    rng = np.random.default_rng(11)
    cfg = _cfg()
    a = fly(scn, 't0', cfg, rng, False)
    cfg.vbias = 0.0
    b = fly(scn, 't0', _cfg(vbias=0.0), rng, False)
    # ikinci t0 uçuşuna yapay kayma: aynı arazi, farklı poz hatası
    dem_b = _dem(b, 't0b')
    dem_b['dem'] = dem_b['dem'] + 0.8
    rep, _ = detect(_dem(a, 't0'), dem_b, scn)
    assert rep['tespitler'] == [], rep['tespitler']


if __name__ == '__main__':
    import sys
    import time
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            t = time.time()
            fn()
            print(f'OK  {name}  ({time.time() - t:.1f} s)')
    sys.exit(0)
