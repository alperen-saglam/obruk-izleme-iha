"""Biçerdöver (lawnmower) tarama rotası üretimi (ROS'tan bağımsız)."""
import math


def lawnmower(x_min, x_max, y_min, y_max, spacing, altitude, overrun=15.0, fixed_yaw=True):
    """Kuzey-güney şeritler; her şerit sonunda doğuya kayar.

    Dönüş: [(x, y, z, yaw_rad), ...] yerel ENU. yaw: ENU (0 = doğu, pi/2 = kuzey).
    overrun: şerit uçlarında taşma; dönüşlerde alan kenarı eksik kalmasın diye.
    fixed_yaw: True ise araç hep kuzeye bakar (dönüş şeritlerinde geri uçar).
      Şerit sonlarında 180° dönüş yapılmaz; dönerken LiDAR şeridi alan kenarını
      süpürüp hatalı nokta üretmez (Gazebo testinde kenar yanlış alarmlarının kaynağı).
    """
    n = max(1, int(math.ceil((x_max - x_min) / spacing)))
    xs = [x_min + i * (x_max - x_min) / n for i in range(n + 1)]
    wps = []
    for i, x in enumerate(xs):
        if i % 2 == 0:
            y0, y1, yaw = y_min - overrun, y_max + overrun, math.pi / 2
        else:
            y0, y1, yaw = y_max + overrun, y_min - overrun, (math.pi / 2 if fixed_yaw else -math.pi / 2)
        wps.append((x, y0, altitude, yaw))
        wps.append((x, y1, altitude, yaw))
    return wps


def path_length(wps):
    return sum(math.dist(a[:3], b[:3]) for a, b in zip(wps[:-1], wps[1:]))
