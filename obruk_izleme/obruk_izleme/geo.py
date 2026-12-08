"""Yerel ENU <-> WGS84 (küçük alanlar için eşdikdörtgen yaklaşım, ~km ölçeğinde cm hassasiyet)."""
import math

R_EARTH = 6378137.0


def enu_to_latlon(x, y, lat0, lon0):
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def dist_point_polyline(px, py, pts):
    best = float('inf')
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        best = min(best, math.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))
    return best
