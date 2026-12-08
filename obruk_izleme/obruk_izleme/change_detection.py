"""İki dönem DEM'inden obruk / tasman tespiti.

Adımlar:
 1. Ortak geçerli hücrelerde fark: d = DEM_t1 - DEM_t0
 2. Eş-kayıt (co-registration): sağlam (robust) düzlem uydurma ile dikey kayma ve
    eğim giderilir (barometre kayması, farklı EKF orijini vb.). Gerçekte RTK/GCP
    ile küçültülür ama tamamen yok olmaz.
 3. 3x3 yumuşatma, gürültü (sigma) tahmini ve hücre bazlı tespit eşiği (LoD):
    LoD = max(min_drop, k * sqrt(sigma^2 + (egim_t0 * h_sigma)^2))
    Dik obruk duvarlarında küçük yatay hatalar büyük sahte fark üretir; eğim terimi
    bunu bastırır, düz ovada hassasiyet korunur.
 4. Bağlantılı bileşenler -> alan / derinlik / hacim
 4b. Yakın parçalar birleştirilir (merge_dist)
 5. Sınıflandırma: yeni obruk, mevcut obruk büyümesi, erken uyarı (tasman)
 6. Altyapıya (yol, isale hattı) yakınlığa göre risk seviyesi
"""
import json
import math
from pathlib import Path

import numpy as np

from obruk_izleme.geo import dist_point_polyline, enu_to_latlon

DEFAULTS = dict(
    min_drop=0.15,        # [m] bundan küçük çökme yok sayılır
    k_sigma=4.0,          # gürültü katı
    min_area_m2=6.0,      # [m2] küçük lekeleri at
    collapse_drop=1.0,    # [m] bunun üstü: göçük (obruk)
    existing_depth=1.5,   # [m] t0'da arazi düzleminden bu kadar derin = mevcut obruk
    overlap_dilate=3,     # [hücre] mevcut obruk maskesi genişletme
    asset_buffer=30.0,    # [m] altyapıya bu mesafeden yakınsa risk +1
    min_rise=0.5,         # [m] pozitif değişim (dolgu/nesne) raporlama eşiği
    merge_dist=5.0,       # [m] birbirine bu kadar yakın parçalar tek oluşum sayılır
    h_sigma=0.25,         # [m] yatay konum belirsizliği; dik yamaçlarda eşiği büyütür
)
RISK = ['DÜŞÜK', 'ORTA', 'YÜKSEK', 'KRİTİK']
CLASS_TR = {
    'yeni_obruk': 'Yeni obruk (göçük)',
    'obruk_buyumesi': 'Mevcut obrukta büyüme',
    'erken_uyari_tasman': 'Erken uyarı: yüzey tasmanı',
}


# ---------------------------------------------------------------- yardımcılar
def _cell_centers(meta, shape):
    ny, nx = shape
    xs = meta['x_min'] + (np.arange(nx) + 0.5) * meta['res']
    ys = meta['y_min'] + (np.arange(ny) + 0.5) * meta['res']
    return np.meshgrid(xs, ys)


def robust_plane(X, Y, d, iters=8, k=3.0, floor=0.03):
    """d ~ a + b*x + c*y; aykırı değerler (çökmeler) dışarıda bırakılır."""
    m = np.isfinite(d)
    inl = m.copy()
    coef = np.zeros(3)
    for _ in range(iters):
        A = np.stack([np.ones(inl.sum()), X[inl], Y[inl]], axis=1)
        coef, *_ = np.linalg.lstsq(A, d[inl], rcond=None)
        r = d - (coef[0] + coef[1] * X + coef[2] * Y)
        rr = r[inl]
        mad = 1.4826 * np.median(np.abs(rr - np.median(rr)))
        new = m & (np.abs(r) < max(k * mad, floor))
        if np.array_equal(new, inl):
            break
        inl = new
    r = d - (coef[0] + coef[1] * X + coef[2] * Y)
    sigma = 1.4826 * np.median(np.abs(r[inl]))
    return coef, r, float(sigma), inl


def nan_box(a, k=1):
    """(2k+1)x(2k+1) NaN-duyarlı ortalama."""
    f = np.isfinite(a)
    v = np.where(f, a, 0.0)
    w = f.astype(float)
    vp = np.pad(v, k)
    wp = np.pad(w, k)
    S = np.zeros_like(v)
    W = np.zeros_like(w)
    n = 2 * k + 1
    for dy in range(n):
        for dx in range(n):
            S += vp[dy:dy + a.shape[0], dx:dx + a.shape[1]]
            W += wp[dy:dy + a.shape[0], dx:dx + a.shape[1]]
    with np.errstate(invalid='ignore', divide='ignore'):
        out = S / W
    out[~f] = np.nan
    return out


def label(mask):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
        return lab, n
    except ImportError:
        lab = np.zeros(mask.shape, int)
        n = 0
        ny, nx = mask.shape
        for sy, sx in zip(*np.nonzero(mask)):
            if lab[sy, sx]:
                continue
            n += 1
            stack = [(sy, sx)]
            lab[sy, sx] = n
            while stack:
                y, x = stack.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < ny and 0 <= xx < nx and mask[yy, xx] and not lab[yy, xx]:
                            lab[yy, xx] = n
                            stack.append((yy, xx))
        return lab, n


def dilate(mask, k):
    out = mask.copy()
    for _ in range(k):
        p = np.pad(out, 1)
        out = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
               | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return out


def _fill(a):
    """NaN hücreleri 3x3 komşu ortalamasıyla doldurur (yalnız görüntü için)."""
    f = np.isfinite(a)
    v = np.pad(np.where(f, a, 0.0), 1)
    w = np.pad(f.astype(float), 1)
    S = sum(v[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3))
    W = sum(w[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3))
    with np.errstate(invalid='ignore', divide='ignore'):
        m = S / W
    return np.where(f, a, m)


def max_filter(a, k=1):
    p = np.pad(a, k, mode='edge')
    out = np.full_like(a, -np.inf)
    n = 2 * k + 1
    for dy in range(n):
        for dx in range(n):
            out = np.maximum(out, p[dy:dy + a.shape[0], dx:dx + a.shape[1]])
    return out


def convex_hull(points):
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


# ---------------------------------------------------------------- ana analiz
def detect(dem0: dict, dem1: dict, scn: dict = None, **params):
    P = dict(DEFAULTS, **{k: v for k, v in params.items() if v is not None})
    z0, z1 = dem0['dem'].astype(float), dem1['dem'].astype(float)
    if z0.shape != z1.shape or abs(dem0['x_min'] - dem1['x_min']) > 1e-6 \
            or abs(dem0['y_min'] - dem1['y_min']) > 1e-6 or abs(dem0['res'] - dem1['res']) > 1e-9:
        raise ValueError('DEM ızgaraları farklı: iki uçuşta aynı dem_builder parametreleri kullanılmalı.')
    res = dem0['res']
    X, Y = _cell_centers(dem0, z0.shape)
    both = np.isfinite(z0) & np.isfinite(z1)

    # 1-2) fark + eş-kayıt
    d = np.where(both, z1 - z0, np.nan)
    coef, dc, _, _ = robust_plane(X, Y, d)
    # 3) yumuşatma + gürültü
    ds = nan_box(dc, 1)
    _, _, sigma, _ = robust_plane(X, Y, ds)
    thr = max(P['min_drop'], P['k_sigma'] * sigma)
    # eğime bağlı hücre eşiği (referans dönem t0 eğimi)
    z0s = nan_box(z0, 1)
    gy, gx = np.gradient(np.where(np.isfinite(z0s), z0s, np.nanmedian(z0s)), res)
    slope0 = max_filter(np.hypot(gx, gy), 1)
    lod = np.maximum(P['min_drop'],
                     P['k_sigma'] * np.sqrt(sigma ** 2 + (slope0 * P['h_sigma']) ** 2))

    # mevcut obruklar (t0'da arazi düzleminin çok altında kalan hücreler)
    _, r0, _, _ = robust_plane(X, Y, np.where(np.isfinite(z0), z0, np.nan))
    existing = np.nan_to_num(r0, nan=0.0) < -P['existing_depth']
    existing_d = dilate(existing, P['overlap_dilate'])

    assets = (scn or {}).get('assets', [])
    origin = (scn or {}).get('origin', {'lat': 0.0, 'lon': 0.0})

    def summarize(lab, idx, sign):
        cells = lab == idx
        area = float(cells.sum()) * res * res
        vals = ds[cells] * sign
        w = np.clip(vals, 1e-6, None)
        cx = float((X[cells] * w).sum() / w.sum())
        cy = float((Y[cells] * w).sum() / w.sum())
        lat, lon = enu_to_latlon(cx, cy, origin['lat'], origin['lon'])
        hull = convex_hull(np.stack([X[cells], Y[cells]], 1).round(2).tolist())
        return cells, dict(
            x=round(cx, 2), y=round(cy, 2), lat=round(lat, 7), lon=round(lon, 7),
            alan_m2=round(area, 1), esdeger_cap_m=round(2 * math.sqrt(area / math.pi), 1),
            maks_degisim_m=round(float(vals.max()), 3),
            hacim_m3=round(float(np.clip(vals, 0, None).sum() * res * res), 1),
            sinir_enu=[[round(a, 2), round(b, 2)] for a, b in hull],
        )

    # 4-6) çökmeler
    drop_mask = np.nan_to_num(ds, nan=0.0) < -lod
    k_merge = max(0, int(round(P['merge_dist'] / res)))
    lab, n = label(dilate(drop_mask, k_merge) if k_merge else drop_mask)
    lab = lab * drop_mask     # istatistikler yalnız gerçek çökme hücrelerinden
    dets = []
    for i in range(1, n + 1):
        cells, s = summarize(lab, i, -1.0)
        if s['alan_m2'] < P['min_area_m2']:
            continue
        overlap = float((cells & existing_d).sum()) / max(1, int(cells.sum()))
        if overlap > 0.2:
            cls, risk = 'obruk_buyumesi', 2
        elif s['maks_degisim_m'] >= P['collapse_drop']:
            cls, risk = 'yeni_obruk', 3
        else:
            cls, risk = 'erken_uyari_tasman', 1
        near = []
        for a in assets:
            dist = dist_point_polyline(s['x'], s['y'], a['points']) - s['esdeger_cap_m'] / 2
            if dist <= P['asset_buffer']:
                near.append({'ad': a['name'], 'tip': a['type'], 'mesafe_m': round(max(dist, 0.0), 1)})
        if near:
            risk = min(3, risk + 1)
        s.update(sinif=cls, sinif_tr=CLASS_TR[cls], risk=RISK[risk],
                 mevcut_obruk_ortusme=round(overlap, 2), yakin_altyapi=near)
        dets.append(s)
    order = {r: i for i, r in enumerate(RISK)}
    dets.sort(key=lambda s: (-order[s['risk']], -s['hacim_m3']))
    for k, s in enumerate(dets, 1):
        s['id'] = f'T{k:02d}'

    # pozitif değişimler (bilgi amaçlı)
    labp, npos = label(np.nan_to_num(ds, nan=0.0) > np.maximum(P['min_rise'], lod))
    rises = []
    for i in range(1, npos + 1):
        _, s = summarize(labp, i, +1.0)
        if s['alan_m2'] >= P['min_area_m2']:
            s.pop('sinir_enu')
            rises.append(s)

    report = dict(
        donemler=[str(dem0.get('epoch', 't0')), str(dem1.get('epoch', 't1'))],
        izgara=dict(x_min=dem0['x_min'], y_min=dem0['y_min'], res=res, boyut=list(z0.shape)),
        ortak_kapsama=round(float(both.mean()), 3),
        eskayit=dict(dikey_kayma_m=round(float(coef[0]), 3),
                     egim_x_mm_per_m=round(float(coef[1]) * 1e3, 3),
                     egim_y_mm_per_m=round(float(coef[2]) * 1e3, 3)),
        gurultu_sigma_m=round(sigma, 4), esik_m=round(thr, 3),
        dik_yamac_hucre_orani=round(float((lod > thr + 1e-9).mean()), 3), parametreler=P,
        tespitler=dets, yukselmeler=rises,
    )
    return report, dict(diff=ds, existing=existing, X=X, Y=Y, z0=z0, z1=z1)


# ---------------------------------------------------------------- doğrulama
def evaluate(report, scn):
    """Senaryodaki gerçek oluşumlarla karşılaştırma (yalnız simülasyon).

    Değişen oluşumlar doğru sınıfla bulunmalı; stabil (t0 == t1) oluşumlar ve
    yükselmeler alarm üretmemeli. Hiçbir değişen oluşuma ait olmayan tespit = yanlış alarm.
    """
    rows = []
    dets = report['tespitler']
    rises = report['yukselmeler']
    g = report['izgara']
    x0, y0 = g['x_min'], g['y_min']
    x1, y1 = x0 + g['boyut'][1] * g['res'], y0 + g['boyut'][0] * g['res']

    def geom(f):
        p1 = f.get('t1') or f.get('t0') or {}
        size = p1.get('radius', 2 * p1.get('sigma', 0))
        return f['center'][0], f['center'][1], size + 5.0

    def near(lst, cx, cy, tol):
        return [d for d in lst if math.hypot(d['x'] - cx, d['y'] - cy) <= tol]

    matched = set()
    for f in scn.get('features', []):
        cx, cy, tol = geom(f)
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue                                   # tarama alanı dışında
        p0, p1 = f.get('t0'), f.get('t1')
        hit = near(dets, cx, cy, tol)
        if f['type'] == 'mound':
            ok = not hit and bool(near(rises, cx, cy, tol))
            rows.append((f['name'], 'alarm yok (yükselme)', 'OK' if ok else 'HATA',
                         'yükselme olarak raporlandı' if ok else f'{len(hit)} yanlış alarm'))
            continue
        if p0 == p1:
            rows.append((f['name'], 'stabil: alarm yok', 'OK' if not hit else 'YANLIŞ ALARM',
                         '-' if not hit else ', '.join(d['id'] for d in hit)))
            continue
        expect = {'collapse': 'yeni_obruk' if not p0 else 'obruk_buyumesi',
                  'subsidence': 'erken_uyari_tasman'}[f['type']]
        if hit:
            matched.update(d['id'] for d in hit)
            best = min(hit, key=lambda d: math.hypot(d['x'] - cx, d['y'] - cy))
            ok = best['sinif'] == expect
            rows.append((f['name'], expect, 'OK' if ok else 'SINIF HATASI',
                         f"{best['id']} {best['sinif']} {best['risk']} "
                         f"d={best['maks_degisim_m']}m A={best['alan_m2']}m2"))
        else:
            rows.append((f['name'], expect, 'KAÇIRILDI', '-'))
    false_alarms = [d['id'] for d in dets if d['id'] not in matched]
    return rows, false_alarms


# ---------------------------------------------------------------- çıktılar
def write_outputs(report, arrays, out_dir, scn=None, eval_rows=None, false_alarms=None):
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rapor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    origin = (scn or {}).get('origin', {'lat': 0.0, 'lon': 0.0})
    feats = []
    for d in report['tespitler']:
        ring = [list(enu_to_latlon(x, y, origin['lat'], origin['lon']))[::-1] for x, y in d['sinir_enu']]
        if len(ring) >= 3:
            ring.append(ring[0])
            geom = {'type': 'Polygon', 'coordinates': [ring]}
        else:
            geom = {'type': 'Point', 'coordinates': [d['lon'], d['lat']]}
        props = {k: v for k, v in d.items() if k != 'sinir_enu'}
        feats.append({'type': 'Feature', 'geometry': geom, 'properties': props})
    (out / 'tespitler.geojson').write_text(json.dumps(
        {'type': 'FeatureCollection', 'features': feats}, ensure_ascii=False, indent=1))

    lines = [f"Obruk izleme değişim raporu ({report['donemler'][0]} -> {report['donemler'][1]})",
             f"Ortak kapsama: %{report['ortak_kapsama'] * 100:.1f}   "
             f"gürültü σ={report['gurultu_sigma_m']} m   eşik={report['esik_m']} m",
             f"Eş-kayıt: dikey kayma {report['eskayit']['dikey_kayma_m']} m giderildi", '']
    if not report['tespitler']:
        lines.append('Çökme tespit edilmedi.')
    for d in report['tespitler']:
        near = ', '.join(f"{a['ad']} ({a['mesafe_m']} m)" for a in d['yakin_altyapi']) or '-'
        lines.append(f"[{d['risk']:7s}] {d['id']} {d['sinif_tr']}: ({d['x']}, {d['y']}) "
                     f"lat {d['lat']} lon {d['lon']} | alan {d['alan_m2']} m2, "
                     f"maks {d['maks_degisim_m']} m, hacim {d['hacim_m3']} m3 | yakın: {near}")
    for r in report['yukselmeler']:
        lines.append(f"[BİLGİ  ] Yükselme (dolgu/nesne?): ({r['x']}, {r['y']}) "
                     f"alan {r['alan_m2']} m2, +{r['maks_degisim_m']} m")
    if eval_rows is not None:
        lines += ['', 'Senaryo doğrulaması (gerçek oluşumlar):']
        for name, exp, status, info in eval_rows:
            lines.append(f'  {name:9s} beklenen={exp:22s} {status:12s} {info}')
        lines.append(f'  Yanlış alarm: {false_alarms if false_alarms else "yok"}')
    txt = '\n'.join(lines)
    (out / 'ozet.txt').write_text(txt + '\n')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        X, Y, ds, z1 = arrays['X'], arrays['Y'], arrays['diff'], arrays['z1']
        # görüntü için küçük kapsama boşluklarını komşu ortalamasıyla doldur
        z1f, dsf = z1.copy(), ds.copy()
        for _ in range(3):
            z1f = _fill(z1f)
            dsf = _fill(dsf)
        ds = dsf
        ext = [X.min() - 0.5, X.max() + 0.5, Y.min() - 0.5, Y.max() + 0.5]
        fig, ax = plt.subplots(1, 2, figsize=(14, 6.4))
        gy, gx = np.gradient(np.nan_to_num(z1f, nan=np.nanmedian(z1)))
        shade = np.clip(0.6 - 0.9 * gx + 0.6 * gy, 0, 1)
        ax[0].imshow(shade, origin='lower', extent=ext, cmap='gray')
        ax[0].set_title(f"{report['donemler'][1]} DEM (gölgelendirme) + tespitler")
        im = ax[1].imshow(np.clip(ds, -1.0, 1.0), origin='lower', extent=ext, cmap='RdBu')
        ax[1].set_title(f"Yükseklik farkı (eş-kayıtlı) [m], eşik ±{report['esik_m']} m")
        fig.colorbar(im, ax=ax[1], shrink=0.85)
        colors = {'KRİTİK': 'red', 'YÜKSEK': 'orangered', 'ORTA': 'gold', 'DÜŞÜK': 'yellowgreen'}
        for a in ax:
            for asset in (scn or {}).get('assets', []):
                p = np.array(asset['points'], dtype=float)
                a.plot(p[:, 0], p[:, 1], '--', color='k', lw=1)
                s_ = np.linspace(0, 1, 400)[:, None]
                q = np.concatenate([p[i] + s_ * (p[i + 1] - p[i]) for i in range(len(p) - 1)])
                q = q[(q[:, 0] > ext[0] + 3) & (q[:, 0] < ext[1] - 3)
                      & (q[:, 1] > ext[2] + 3) & (q[:, 1] < ext[3] - 3)]
                if len(q):
                    a.text(q[-1, 0], q[-1, 1], asset['name'], fontsize=7, ha='right',
                           va='bottom', bbox=dict(fc='white', alpha=0.6, lw=0))
            for d in report['tespitler']:
                h = np.array(d['sinir_enu'] + d['sinir_enu'][:1])
                if len(h) > 2:
                    a.plot(h[:, 0], h[:, 1], color=colors[d['risk']], lw=2)
                a.annotate(f"{d['id']} {d['risk']}", (d['x'], d['y']), color=colors[d['risk']],
                           fontsize=9, fontweight='bold', xytext=(6, 6), textcoords='offset points')
            a.set_xlim(ext[0], ext[1])
            a.set_ylim(ext[2], ext[3])
            a.set_xlabel('Doğu [m]')
            a.set_ylabel('Kuzey [m]')
        fig.tight_layout()
        fig.savefig(out / 'degisim_haritasi.png', dpi=130)
        plt.close(fig)
    except ImportError:
        pass
    return txt


def main():
    import argparse

    from obruk_izleme.dem_grid import load_dem
    from obruk_izleme.scenario import load_scenario
    ap = argparse.ArgumentParser(description='İki DEM arasında obruk/tasman tespiti')
    ap.add_argument('--t0', required=True, help='ilk uçuş DEM (.npz)')
    ap.add_argument('--t1', required=True, help='sonraki uçuş DEM (.npz)')
    ap.add_argument('--out', default='~/obruk_veri/rapor', help='çıktı dizini')
    ap.add_argument('--scenario', default=None, help='senaryo yaml (altyapı katmanı/orijin)')
    ap.add_argument('--dogrula', action='store_true',
                    help='simülasyon: senaryodaki gerçek oluşumlarla karşılaştır')
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-'), type=type(v), default=None, help=f'varsayılan {v}')
    a = ap.parse_args()
    scn = load_scenario(a.scenario)
    params = {k: getattr(a, k) for k in DEFAULTS}
    report, arrays = detect(load_dem(a.t0), load_dem(a.t1), scn, **params)
    rows, fa = evaluate(report, scn) if a.dogrula else (None, None)
    print(write_outputs(report, arrays, a.out, scn, rows, fa))
    print(f'\nÇıktılar: {Path(a.out).expanduser()}')


if __name__ == '__main__':
    main()
