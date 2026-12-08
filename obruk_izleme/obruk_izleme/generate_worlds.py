"""Senaryodan Gazebo arazi modellerini, dünya dosyalarını ve gerçek DEM'leri üretir.

Kullanım:
  ros2 run obruk_izleme generate_worlds --out ~/obruk_ws/src/obruk_izleme
  (ardından: colcon build --packages-select obruk_izleme)
"""
import argparse
import io
import math
from pathlib import Path

import numpy as np

from obruk_izleme.scenario import load_scenario, share_dir
from obruk_izleme.terrain import base_height, grid, height

EPOCHS = ('t0', 't1')


# ---------------------------------------------------------------- mesh
def write_obj(path: Path, X, Y, Z, mtl_name='arazi.mtl'):
    ny, nx = Z.shape
    dzdy, dzdx = np.gradient(Z, Y[:, 0], X[0, :])
    n = np.stack([-dzdx, -dzdy, np.ones_like(Z)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    v = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    vn = n.reshape(-1, 3)
    # UV: u doğuya, v kuzeye (OBJ standardı: v=0 görüntünün altı = güney)
    u_ = (X - X.min()) / (X.max() - X.min())
    v_ = (Y - Y.min()) / (Y.max() - Y.min())
    vt = np.stack([u_.ravel(), v_.ravel()], axis=1)
    idx = np.arange(nx * ny).reshape(ny, nx) + 1  # OBJ 1 tabanlı
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

    buf = io.StringIO()
    buf.write('# Konya Ovasi obruk izleme arazisi (otomatik uretildi)\n')
    buf.write(f'mtllib {mtl_name}\n')
    np.savetxt(buf, v, fmt='v %.3f %.3f %.3f')
    np.savetxt(buf, vt, fmt='vt %.5f %.5f')
    np.savetxt(buf, vn, fmt='vn %.4f %.4f %.4f')
    buf.write('usemtl arazi\n')
    ff = np.repeat(faces, 3, axis=1)  # a a a b b b c c c -> a/a/a ...
    np.savetxt(buf, ff, fmt='f %d/%d/%d %d/%d/%d %d/%d/%d')
    path.write_text(buf.getvalue())
    (path.parent / mtl_name).write_text(
        'newmtl arazi\nKa 1 1 1\nKd 1 1 1\nKs 0.03 0.03 0.03\nNs 5\nmap_Kd arazi.png\n')
    return len(v), len(faces)


# ---------------------------------------------------------------- SDF parçaları
def _mat(rgb, spec=0.05, emissive=None):
    r, g, b = rgb
    e = '' if emissive is None else f'<emissive>{emissive[0]} {emissive[1]} {emissive[2]} 1</emissive>'
    return (f'<material><ambient>{r * 0.8:.3f} {g * 0.8:.3f} {b * 0.8:.3f} 1</ambient>'
            f'<diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>'
            f'<specular>{spec} {spec} {spec} 1</specular>{e}</material>')


def _vis(name, pose, geom, rgb, spec=0.05):
    x, y, z, rr, pp, yy = pose
    return (f'      <visual name="{name}"><pose>{x:.3f} {y:.3f} {z:.3f} {rr:.4f} {pp:.4f} {yy:.4f}</pose>'
            f'<geometry>{geom}</geometry>{_mat(rgb, spec)}</visual>\n')


def _box(sx, sy, sz):
    return f'<box><size>{sx} {sy} {sz}</size></box>'


def _cyl(r, L):
    return f'<cylinder><radius>{r}</radius><length>{L}</length></cylinder>'


def _ell(a, b, c):
    return f'<ellipsoid><radii>{a} {b} {c}</radii></ellipsoid>'


def _sph(r):
    return f'<sphere><radius>{r}</radius></sphere>'


TERRAIN_MODEL = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <!-- Sadece görsel: LiDAR (gpu_lidar) görselleri algılar. Çarpışma yok,
           böylece büyük mesh fizik adımını yavaşlatmaz. -->
      <visual name="visual">
        <geometry>
          <mesh><uri>model://{name}/meshes/arazi.obj</uri></mesh>
        </geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0.03 0.03 0.03 1</specular>
          <pbr>
            <metal>
              <albedo_map>model://{name}/meshes/arazi.png</albedo_map>
              <roughness>0.95</roughness>
              <metalness>0.0</metalness>
            </metal>
          </pbr>
        </material>
      </visual>
{water}    </link>
  </model>
</sdf>
"""

MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{desc}</description>
</model>
"""

WORLD = """<?xml version="1.0"?>
<!-- Otomatik üretildi: obruk_izleme generate_worlds ({epoch}) -->
<sdf version="1.9">
  <world name="obruk_{epoch}">
    <physics name="1ms" type="ignore">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>

    <scene>
      <ambient>0.55 0.55 0.58 1</ambient>
      <background>0.70 0.80 0.93 1</background>
      <grid>false</grid>
      <shadows>true</shadows>
      <sky></sky>
    </scene>

    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>{lat}</latitude_deg>
      <longitude_deg>{lon}</longitude_deg>
      <elevation>{alt}</elevation>
      <heading_deg>0</heading_deg>
    </spherical_coordinates>

    <!-- Öğleden sonra güneşi: obruk duvarlarında belirgin gölge -->
    <light type="directional" name="gunes">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 150 0 0 0</pose>
      <diffuse>1.0 0.96 0.88 1</diffuse>
      <specular>0.25 0.25 0.22 1</specular>
      <direction>-0.55 0.35 -0.75</direction>
    </light>

    <!-- Güvenlik zemini: arazi çarpışmasız olduğu için pist dışına inişte
         aracın sonsuza düşmesini engeller. -->
    <model name="guvenlik_zemini">
      <static>true</static>
      <pose>0 0 -2.0 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry></collision>
      </link>
    </model>

    <model name="kalkis_pisti">
      <static>true</static>
      <pose>0 0 0 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>6 6 0.04</size></box></geometry></collision>
        <visual name="v">
          <geometry><box><size>6 6 0.04</size></box></geometry>
          <material><ambient>0.45 0.45 0.45 1</ambient><diffuse>0.55 0.55 0.53 1</diffuse></material>
        </visual>
        <visual name="h1"><pose>-0.7 0 0.021 0 0 0</pose><geometry><box><size>0.3 2.4 0.002</size></box></geometry>
          <material><ambient>0.9 0.9 0.9 1</ambient><diffuse>0.95 0.95 0.95 1</diffuse></material></visual>
        <visual name="h2"><pose>0.7 0 0.021 0 0 0</pose><geometry><box><size>0.3 2.4 0.002</size></box></geometry>
          <material><ambient>0.9 0.9 0.9 1</ambient><diffuse>0.95 0.95 0.95 1</diffuse></material></visual>
        <visual name="h3"><pose>0 0 0.021 0 0 0</pose><geometry><box><size>1.1 0.3 0.002</size></box></geometry>
          <material><ambient>0.9 0.9 0.9 1</ambient><diffuse>0.95 0.95 0.95 1</diffuse></material></visual>
      </link>
    </model>

    <include>
      <uri>model://konya_arazi_{epoch}</uri>
      <name>arazi</name>
      <pose>0 0 0 0 0 0</pose>
    </include>

    <include>
      <uri>model://konya_cevre</uri>
      <name>cevre</name>
      <pose>0 0 0 0 0 0</pose>
    </include>

    <include>
      <uri>model://iris_obruk</uri>
      <name>iris</name>
      <pose degrees="true">0 0 0.215 0 0 90</pose>
    </include>
  </world>
</sdf>
"""


def water_visuals(scn, epoch):
    """Göllü obruklar için su yüzeyi (LiDAR su yüzeyini görür; her iki dönemde aynı)."""
    out = ''
    for f in scn.get('features', []):
        p = f.get(epoch)
        if not p or f['type'] != 'collapse' or not p.get('water'):
            continue
        cx, cy = f['center']
        R, d, wfrac = p['radius'], p['depth'], p['water']
        z_surf = float(base_height(np.array(cx), np.array(cy), scn))
        z_w = z_surf - wfrac * d
        r_w = R * (1 - wfrac) ** 0.125 + 0.3
        out += (f'      <visual name="su_{f["name"]}"><pose>{cx} {cy} {z_w:.3f} 0 0 0</pose>'
                f'<geometry>{_cyl(round(r_w, 2), 0.05)}</geometry>'
                '<material><ambient>0.10 0.22 0.26 1</ambient><diffuse>0.14 0.32 0.37 1</diffuse>'
                '<specular>0.6 0.6 0.6 1</specular>'
                '<pbr><metal><roughness>0.12</roughness><metalness>0.3</metalness></metal></pbr>'
                '</material></visual>\n')
    return out


def decor_model(scn, rng):
    """Tarama (DEM) alanı dışında çevre: kavaklar, direkler, çiftlik, AFAD çiti.

    DEM alanının içine nesne konmaz; konursa iki uçuşta farklı örneklenip
    sahte değişim üretebilir.
    """
    sv = scn['survey']
    margin = 4.0

    def outside(x, y):
        return (x < sv['x_min'] - margin or x > sv['x_max'] + margin
                or y < sv['y_min'] - margin or y > sv['y_max'] + margin)

    def zb(x, y):
        return float(base_height(np.array(x), np.array(y), scn))

    tc = scn['terrain']
    V = ''
    k = 0

    def add(name, pose, geom, rgb, spec=0.05):
        nonlocal V, k
        k += 1
        V += _vis(f'{name}_{k}', pose, geom, rgb, spec)

    road = next((a for a in scn.get('assets', []) if a['type'] == 'road'), None)
    if road:
        (x1, y1), (x2, y2) = road['points'][0], road['points'][-1]
        yaw = math.atan2(y2 - y1, x2 - x1)

        def road_y(x):
            return y1 + (y2 - y1) * (x - x1) / (x2 - x1)
        # kavak sıraları (yolun iki yanı)
        for x in np.arange(tc['x_min'] + 3, tc['x_max'] - 2, 6.5):
            for side in (-8.0, 8.0):
                xx = x + rng.uniform(-0.6, 0.6)
                yy = road_y(xx) + side + rng.uniform(-0.4, 0.4)
                if not outside(xx, yy):
                    continue
                z = zb(xx, yy)
                h = rng.uniform(9, 13)
                add('govde', (xx, yy, z + 1.6, 0, 0, 0), _cyl(0.18, 3.2), (0.42, 0.38, 0.33))
                g = rng.uniform(0.85, 1.1)
                add('kavak', (xx, yy, z + 2.5 + h / 2, 0, 0, 0),
                    _ell(1.3, 1.3, h / 2), (0.24 * g, 0.38 * g, 0.17 * g), 0.02)
        # elektrik direkleri
        for x in np.arange(tc['x_min'] + 5, tc['x_max'], 38.0):
            yy = road_y(x) - 13.0
            if not outside(x, yy):
                continue
            z = zb(x, yy)
            add('direk', (x, yy, z + 4.5, 0, 0, 0), _cyl(0.14, 9.0), (0.55, 0.52, 0.48))
            add('travers', (x, yy, z + 8.6, 0, 0, yaw + math.pi / 2), _box(0.12, 1.8, 0.12),
                (0.35, 0.32, 0.30))

    # çiftlik (doğu kenarı, alan dışı)
    fx, fy = 117.0, 30.0
    if outside(fx, fy):
        z = zb(fx, fy)
        add('ev', (fx, fy, z + 1.5, 0, 0, 0.1), _box(7, 10, 3), (0.88, 0.84, 0.74))
        for s in (-1, 1):
            add('cati', (fx + s * 1.75 * math.cos(0.1), fy + s * 1.75 * math.sin(0.1), z + 3.65,
                         0, -s * 0.52, 0.1), _box(4.2, 10.6, 0.15), (0.62, 0.22, 0.16))
        add('kapi', (fx - 3.52, fy, z + 1.0, 0, 0, 0.1), _box(0.05, 1.0, 2.0), (0.35, 0.24, 0.16))
        bx, by = 117.0, 2.0
        z2 = zb(bx, by)
        add('ahir', (bx, by, z2 + 2.5, 0, 0, 0.1), _box(9, 14, 5), (0.70, 0.71, 0.72), 0.3)
        add('ahir_cati', (bx, by, z2 + 5.15, 0, 0, 0.1), _box(9.6, 14.6, 0.3), (0.45, 0.47, 0.50), 0.3)
        tx, ty = 108.0, 48.0
        z3 = zb(tx, ty)
        add('depo', (tx, ty, z3 + 2.0, 0, 0, 0), _cyl(1.8, 4.0), (0.80, 0.80, 0.78), 0.4)
        for _ in range(6):
            ax = fx + rng.uniform(-8, 10)
            ay = fy + rng.uniform(8, 18)
            if outside(ax, ay):
                za = zb(ax, ay)
                rr = rng.uniform(2.0, 3.2)
                add('govde', (ax, ay, za + 1.2, 0, 0, 0), _cyl(0.22, 2.4), (0.40, 0.33, 0.26))
                add('agac', (ax, ay, za + 2.4 + rr * 0.8, 0, 0, 0), _sph(rr), (0.30, 0.44, 0.20), 0.02)

    # alan dışındaki obruk(lar) etrafında AFAD güvenlik çiti
    for f in scn.get('features', []):
        p = f.get('t0') or f.get('t1')
        if not p or f['type'] != 'collapse':
            continue
        cx, cy = f['center']
        if not outside(cx, cy):
            continue
        Rf = p['radius'] * 1.6
        n = 18
        for i in range(n):
            a0 = 2 * math.pi * i / n
            px_, py_ = cx + Rf * math.cos(a0), cy + Rf * math.sin(a0)
            zp = zb(px_, py_)
            add('cit_direk', (px_, py_, zp + 0.6, 0, 0, 0), _cyl(0.04, 1.2), (0.85, 0.85, 0.85))
            a1 = 2 * math.pi * (i + 0.5) / n
            seg = 2 * Rf * math.sin(math.pi / n)
            mx, my = cx + Rf * math.cos(a1) * math.cos(math.pi / n), cy + Rf * math.sin(a1) * math.cos(math.pi / n)
            col = (0.85, 0.12, 0.10) if i % 2 == 0 else (0.95, 0.95, 0.95)
            add('cit_serit', (mx, my, zb(mx, my) + 1.0, 0, 0, a1 + math.pi / 2),
                _box(seg, 0.02, 0.12), col)

    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="konya_cevre">
    <static>true</static>
    <link name="link">
{V}    </link>
  </model>
</sdf>
"""


def generate(scn: dict, out: Path, verbose=True, tex_px=2048):
    from obruk_izleme.textures import generate_texture, save_png
    tc = scn['terrain']
    sv = scn['survey']
    o = scn['origin']
    (out / 'worlds').mkdir(parents=True, exist_ok=True)
    (out / 'truth').mkdir(parents=True, exist_ok=True)

    X, Y = grid(tc['x_min'], tc['x_max'], tc['y_min'], tc['y_max'], tc['resolution'])
    for ep in EPOCHS:
        name = f'konya_arazi_{ep}'
        mdir = out / 'models' / name
        (mdir / 'meshes').mkdir(parents=True, exist_ok=True)
        Z = height(X, Y, scn, ep)
        nv, nf = write_obj(mdir / 'meshes' / 'arazi.obj', X, Y, Z)
        save_png(generate_texture(scn, ep, tex_px), mdir / 'meshes' / 'arazi.png')
        (mdir / 'model.sdf').write_text(TERRAIN_MODEL.format(name=name, water=water_visuals(scn, ep)))
        (mdir / 'model.config').write_text(MODEL_CONFIG.format(
            name=name, desc=f'Konya Ovası obruk senaryosu, dönem {ep}'))
        (out / 'worlds' / f'obruk_{ep}.sdf').write_text(
            WORLD.format(epoch=ep, lat=o['lat'], lon=o['lon'], alt=o['alt']))

        # Doğrulama için gerçek DEM (DEM ızgarasıyla aynı hücre merkezleri, 1 m)
        res = 1.0
        Xc, Yc = grid(sv['x_min'], sv['x_max'], sv['y_min'], sv['y_max'], res, centers=True)
        np.savez_compressed(out / 'truth' / f'truth_{ep}.npz',
                            dem=height(Xc, Yc, scn, ep).astype(np.float32),
                            x_min=sv['x_min'], y_min=sv['y_min'], res=res, epoch=ep)
        if verbose:
            print(f'[{ep}] {name}: {nv} köşe, {nf} üçgen, doku {tex_px}px -> {mdir}')

    cdir = out / 'models' / 'konya_cevre'
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / 'model.sdf').write_text(decor_model(scn, np.random.default_rng(5)))
    (cdir / 'model.config').write_text(MODEL_CONFIG.format(
        name='konya_cevre', desc='Tarama alanı dışı çevre: kavaklar, direkler, çiftlik, AFAD çiti'))
    if verbose:
        print(f'Çevre modeli: {cdir}\nDünyalar: {out / "worlds"}  Gerçek DEM: {out / "truth"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default=None, help='senaryo yaml (varsayılan: paket config)')
    ap.add_argument('--out', default=None, help='çıktı kökü (varsayılan: paket dizini)')
    ap.add_argument('--doku', type=int, default=2048, help='doku çözünürlüğü (piksel)')
    a = ap.parse_args()
    out = Path(a.out).expanduser() if a.out else share_dir()
    generate(load_scenario(a.scenario), out, tex_px=a.doku)


if __name__ == '__main__':
    main()
