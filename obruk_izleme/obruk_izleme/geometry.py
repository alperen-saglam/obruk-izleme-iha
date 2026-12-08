"""Dönüşümler: LiDAR sensör çerçevesi -> gövde (FLU) -> yerel ENU dünya."""
import numpy as np


def quat_to_rot(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rpy_to_rot(roll, pitch, yaw):
    """SDF/ROS sabit eksen RPY (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def tilt_deg(R_body):
    """Gövde z ekseninin dikeyden sapması [derece]."""
    return float(np.degrees(np.arccos(np.clip(R_body[2, 2], -1.0, 1.0))))


def sensor_to_world(pts_sensor, R_mount, t_mount, R_body, t_body):
    """pts_sensor (N,3) -> dünya (N,3)."""
    R = R_body @ R_mount
    t = R_body @ t_mount + t_body
    return pts_sensor @ R.T + t


def world_to_sensor(pts_world, R_mount, t_mount, R_body, t_body):
    R = R_body @ R_mount
    t = R_body @ t_mount + t_body
    return (pts_world - t) @ R


def lidar_ray_dirs(h_samples, h_min, h_max, v_samples, v_min, v_max):
    """gz gpu_lidar ışın yönleri (sensör çerçevesi, x = bakış ekseni)."""
    az = np.linspace(h_min, h_max, h_samples)
    el = np.linspace(v_min, v_max, v_samples) if v_samples > 1 else np.array([0.0])
    A, E = np.meshgrid(az, el)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1)
    return d.reshape(-1, 3)
