"""LiDAR nokta bulutu + araç pozu -> DEM (yerel ENU ızgara).

Abonelikler:
  cloud_topic (sensor_msgs/PointCloud2)  : sensör çerçevesinde noktalar (gz gpu_lidar)
  pose_topic  (geometry_msgs/PoseStamped): MAVROS yerel ENU poz (base_link FLU)
  recording_topic (std_msgs/Bool)        : tarama görevi kayıt aç/kapa
Servis:
  ~/save (std_srvs/Trigger)              : DEM'i output_dir/dem_<epoch>.npz olarak kaydet
"""
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from obruk_izleme.dem_grid import DemGrid
from obruk_izleme.geometry import quat_to_rot, rpy_to_rot, sensor_to_world, tilt_deg
from obruk_izleme.pc2 import xyz_from_cloud


def _t(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class DemBuilder(Node):
    def __init__(self):
        super().__init__('dem_builder')
        p = self.declare_parameter
        p('epoch', 't0')
        p('output_dir', '~/obruk_veri')
        p('resolution', 1.0)
        p('x_min', -100.0)
        p('x_max', 100.0)
        p('y_min', 0.0)
        p('y_max', 200.0)
        p('mount_xyz', [0.0, 0.0, -0.08])
        p('mount_rpy', [0.0, 1.5707963, 0.0])
        p('min_range', 1.0)
        p('max_range', 120.0)
        p('max_tilt_deg', 15.0)
        p('max_yaw_rate_dps', 20.0)
        p('pose_tolerance', 0.10)
        p('record_always', False)
        p('cloud_topic', '/obruk/lidar/points')
        p('pose_topic', '/mavros/local_position/pose')
        p('recording_topic', '/obruk/recording')
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.epoch = g('epoch')
        self.out_dir = Path(g('output_dir')).expanduser()
        self.grid = DemGrid(g('x_min'), g('x_max'), g('y_min'), g('y_max'), g('resolution'))
        self.R_m = rpy_to_rot(*g('mount_rpy'))
        self.t_m = np.array(g('mount_xyz'), dtype=float)
        self.rmin, self.rmax = g('min_range'), g('max_range')
        self.max_tilt = g('max_tilt_deg')
        self.max_yaw_rate = g('max_yaw_rate_dps')
        self.tol = g('pose_tolerance')
        self.recording = bool(g('record_always'))
        self.poses = deque(maxlen=400)
        self.n_clouds = 0
        self.n_skipped = 0
        self.warned_sync = False
        self.saved = False

        self.create_subscription(PoseStamped, g('pose_topic'), self.on_pose, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, g('cloud_topic'), self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Bool, g('recording_topic'), self.on_rec, 10)
        self.create_service(Trigger, '~/save', self.on_save)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'DEM kurucu hazır: dönem={self.epoch}, ızgara {self.grid.nx}x{self.grid.ny} '
            f'@ {self.grid.res} m, çıktı={self.out_dir}')

    def on_rec(self, msg):
        if msg.data != self.recording:
            self.get_logger().info('Kayıt ' + ('BAŞLADI' if msg.data else 'DURDU'))
        self.recording = msg.data

    def on_pose(self, msg):
        q = msg.pose.orientation
        pos = msg.pose.position
        self.poses.append((_t(msg.header.stamp), np.array([pos.x, pos.y, pos.z]),
                           quat_to_rot(q.x, q.y, q.z, q.w)))

    def _pose_at(self, t):
        if not self.poses:
            return None
        ts = np.fromiter((p[0] for p in self.poses), float, len(self.poses))
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) <= self.tol:
            return self.poses[i]
        # zaman tabanları uyuşmuyorsa (sim_time / sistem saati) en son pozu kullan
        if not self.warned_sync:
            self.get_logger().warn(
                f'Bulut/poz zaman damgası farkı {abs(ts[i] - t):.2f} s > {self.tol} s; '
                'en son poz kullanılacak. Tüm düğümlerde use_sim_time aynı olmalı.')
            self.warned_sync = True
        return self.poses[-1]

    def _yaw_rate(self, window=0.5):
        """Son 'window' saniyedeki ortalama yaw hızı [derece/s]."""
        if len(self.poses) < 2:
            return 0.0
        t1, _, R1 = self.poses[-1]
        for t0, _, R0 in reversed(self.poses):
            if t1 - t0 >= window:
                break
        dt = t1 - t0
        if dt <= 0:
            return 0.0
        y0 = np.arctan2(R0[1, 0], R0[0, 0])
        y1 = np.arctan2(R1[1, 0], R1[0, 0])
        d = (y1 - y0 + np.pi) % (2 * np.pi) - np.pi
        return float(np.degrees(abs(d)) / dt)

    def on_cloud(self, msg):
        if not self.recording:
            return
        pose = self._pose_at(_t(msg.header.stamp))
        if pose is None:
            return
        _, t_b, R_b = pose
        if tilt_deg(R_b) > self.max_tilt or self._yaw_rate() > self.max_yaw_rate:
            self.n_skipped += 1          # keskin manevrada poz hatası büyür: ölçümü atla
            return
        pts = xyz_from_cloud(msg)
        r = np.linalg.norm(pts, axis=1)
        pts = pts[(r > self.rmin) & (r < self.rmax)]
        self.grid.add_points(sensor_to_world(pts, self.R_m, self.t_m, R_b, t_b))
        self.n_clouds += 1

    def report(self):
        if self.n_clouds:
            self.get_logger().info(
                f'{self.n_clouds} tarama, {self.grid.n_points} nokta, '
                f'kapsama %{self.grid.coverage() * 100:.1f} (atlanan {self.n_skipped})')

    def save(self):
        path = self.grid.save(self.out_dir / f'dem_{self.epoch}.npz', epoch=self.epoch)
        self.saved = True
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 6))
            g = self.grid
            ext = [g.x_min, g.x_min + g.nx * g.res, g.y_min, g.y_min + g.ny * g.res]
            im = ax.imshow(g.dem(), origin='lower', extent=ext, cmap='terrain')
            fig.colorbar(im, ax=ax, label='yükseklik [m]')
            ax.set_title(f'DEM {self.epoch}  kapsama %{g.coverage() * 100:.1f}')
            fig.savefig(path.with_suffix('.png'), dpi=110)
            plt.close(fig)
        except Exception as e:  # görselleştirme isteğe bağlı
            self.get_logger().warn(f'PNG kaydedilemedi: {e}')
        return path

    def on_save(self, req, resp):
        if self.grid.n_points == 0:
            resp.success, resp.message = False, 'Hiç nokta yok (kayıt açık mıydı? LiDAR köprüsü?)'
            return resp
        path = self.save()
        resp.success = True
        resp.message = f'{path} (kapsama %{self.grid.coverage() * 100:.1f})'
        self.get_logger().info('DEM kaydedildi: ' + resp.message)
        return resp


def main():
    rclpy.init()
    node = DemBuilder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.saved and node.grid.n_points > 0:
            p = node.save()
            node.get_logger().info(f'Kapanışta DEM kaydedildi: {p}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
