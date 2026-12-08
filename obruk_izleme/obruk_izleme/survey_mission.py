"""Otonom obruk tarama görevi (ArduCopter + MAVROS, GUIDED mod).

Akış: FCU bağlantısı -> GUIDED -> ARM -> KALKIŞ -> ilk noktaya geçiş ->
      biçerdöver tarama (kayıt açık) -> DEM kaydet -> RTL

Güvenlik:
  * Geofence / batarya failsafe ArduPilot'ta (config/obruk.parm). FC modu GUIDED
    dışına çıkarsa (failsafe, pilot müdahalesi) görev kendini durdurur, komut
    göndermez ve o ana kadarki DEM'i 'kısmi' olarak kaydettirir.
  * Her nokta için zaman aşımı -> RTL.
"""
import math
from enum import Enum, auto

import rclpy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import HomePosition, State
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from obruk_izleme.mission_plan import lawnmower, path_length


class S(Enum):
    FCU_BEKLE = auto()
    GUIDED = auto()
    ARM = auto()
    KALKIS = auto()
    KALKIS_BEKLE = auto()
    GECIS = auto()
    TARAMA = auto()
    KAYDET = auto()
    RTL = auto()
    BITTI = auto()
    IPTAL = auto()


class SurveyMission(Node):
    def __init__(self):
        super().__init__('survey_mission')
        p = self.declare_parameter
        p('altitude', 40.0)
        p('lane_spacing', 40.0)
        p('overrun', 15.0)
        p('x_min', -100.0)
        p('x_max', 100.0)
        p('y_min', 0.0)
        p('y_max', 200.0)
        p('acceptance_radius', 2.0)
        p('wp_timeout', 120.0)
        p('auto_start', True)
        p('save_service', '/dem_builder/save')
        p('ready_settle', 5.0)      # [s] ev konumu belirlendikten sonra bekleme
        p('takeoff_timeout', 120.0) # [s]
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.alt = g('altitude')
        self.acc = g('acceptance_radius')
        self.wp_timeout = g('wp_timeout')
        self.settle = g('ready_settle')
        self.takeoff_timeout = g('takeoff_timeout')
        self.home_set = False
        self.t_home = None
        self.t_takeoff = None
        # Yerel z (EKF orijinine göre) ile ev konumu farklı olabilir: zemin seviyesini
        # ARM anında ölç, tüm irtifaları ona göre ver (kalkış = ev konumuna göre).
        self.z0 = 0.0
        self.z_hist = []
        self.wps = lawnmower(g('x_min'), g('x_max'), g('y_min'), g('y_max'),
                             g('lane_spacing'), self.alt, g('overrun'))
        self.get_logger().info(
            f'Tarama rotası: {len(self.wps)} nokta, {path_length(self.wps):.0f} m, '
            f'irtifa {self.alt} m, şerit aralığı {g("lane_spacing")} m')

        self.state = State()
        self.pose = None
        self.s = S.FCU_BEKLE
        self.wp_i = 0
        self.t_state = self.now()
        self.pending = None
        self.partial = False
        self.fc_abort = False
        self.last_try = -1e9

        self.create_subscription(State, '/mavros/state', self.on_state, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.on_pose,
                                 qos_profile_sensor_data)
        # ArduPilot ev konumunu ancak EKF GPS ile konum kestirimine başlayınca belirler.
        self.create_subscription(HomePosition, '/mavros/home_position/home', self.on_home,
                                 qos_profile_sensor_data)
        self.sp_pub = self.create_publisher(PoseStamped, '/mavros/setpoint_position/local', 10)
        self.rec_pub = self.create_publisher(Bool, '/obruk/recording', 10)
        self.cli_mode = self.create_client(SetMode, '/mavros/set_mode')
        self.cli_arm = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.cli_tol = self.create_client(CommandTOL, '/mavros/cmd/takeoff')
        self.cli_save = self.create_client(Trigger, g('save_service'))
        self.started = bool(g('auto_start'))
        self.create_service(Trigger, '~/start', self.on_start)
        self.create_timer(0.1, self.step)

    # ------------------------------------------------------------ yardımcılar
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def go(self, s):
        self.get_logger().info(f'Durum: {self.s.name} -> {s.name}')
        self.s = s
        self.t_state = self.now()
        self.pending = None
        self.last_try = -1e9

    def elapsed(self):
        return self.now() - self.t_state

    def on_state(self, m):
        self.state = m

    def on_pose(self, m):
        self.pose = m

    def on_home(self, m):
        if not self.home_set:
            self.get_logger().info('Ev konumu belirlendi (EKF GPS kullanıyor)')
            self.t_home = self.now()
        self.home_set = True

    def on_start(self, req, resp):
        self.started = True
        resp.success, resp.message = True, 'Görev başlatıldı'
        return resp

    def rec(self, on):
        self.rec_pub.publish(Bool(data=on))

    def call(self, client, req):
        """Tek seferlik asenkron çağrı; sonuç self.pending'de beklenir."""
        if self.pending is None:
            if not client.service_is_ready():
                return None
            self.pending = client.call_async(req)
            return None
        if not self.pending.done():
            return None
        res = self.pending.result()
        self.pending = None
        return res if res is not None else False

    def retry(self, client, req, what, period=2.0):
        """Servisi en fazla 'period' saniyede bir çağırır. Başarılıysa yanıtı döndürür."""
        if self.pending is None:
            if self.now() - self.last_try < period:
                return None
            self.last_try = self.now()
        r = self.call(client, req)
        if r is None:
            return None
        ok = bool(r) and bool(getattr(r, 'success', getattr(r, 'mode_sent', False)))
        if not ok:
            self.get_logger().warn(f'{what} reddedildi, tekrar denenecek', throttle_duration_sec=5.0)
            return None
        return r

    def send_setpoint(self, x, y, z, yaw):
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z + self.z0
        m.pose.orientation.z = math.sin(yaw / 2)
        m.pose.orientation.w = math.cos(yaw / 2)
        self.sp_pub.publish(m)

    def dist_to(self, x, y, z):
        p = self.pose.pose.position
        return math.hypot(p.x - x, p.y - y), abs(p.z - self.z0 - z)

    def flying_phase(self):
        return self.s in (S.KALKIS_BEKLE, S.GECIS, S.TARAMA)

    # ------------------------------------------------------------ durum makinesi
    def step(self):
        st = self.state
        # FC kendi başına GUIDED'dan çıktıysa (failsafe/fence/pilot) -> iptal
        if self.flying_phase() and st.connected and st.mode != 'GUIDED':
            self.get_logger().error(f'FC modu {st.mode}: failsafe veya pilot müdahalesi. Görev iptal.')
            self.rec(False)
            self.partial = True
            self.fc_abort = True
            self.go(S.KAYDET)
            return

        if self.s == S.FCU_BEKLE:
            if not (st.connected and self.pose is not None and self.started):
                return
            if not self.home_set:
                self.get_logger().info('EKF/GPS hazır bekleniyor (ev konumu yok)...',
                                       throttle_duration_sec=10.0)
                return
            if self.now() - self.t_home >= self.settle:
                self.go(S.GUIDED)

        elif self.s == S.GUIDED:
            if st.mode == 'GUIDED':
                self.go(S.ARM)
            else:
                self.retry(self.cli_mode, SetMode.Request(custom_mode='GUIDED'), 'GUIDED')

        elif self.s == S.ARM:
            if st.armed:
                self.z0 = self.pose.pose.position.z
                self.get_logger().info(f'Zemin seviyesi (yerel z): {self.z0:.2f} m')
                self.go(S.KALKIS)
            else:
                # EKF/GPS hazır olana dek ön kontroller reddedebilir; 2 s'de bir dene
                self.retry(self.cli_arm, CommandBool.Request(value=True), 'ARM')

        elif self.s == S.KALKIS:
            if not st.armed and self.elapsed() > 3.0:
                self.get_logger().warn('Araç disarm oldu, yeniden ARM')
                self.go(S.ARM)
                return
            r = self.retry(self.cli_tol, CommandTOL.Request(altitude=float(self.alt)), 'KALKIŞ')
            if r:
                if self.t_takeoff is None:
                    self.t_takeoff = self.now()
                self.go(S.KALKIS_BEKLE)

        elif self.s == S.KALKIS_BEKLE:
            z = self.pose.pose.position.z - self.z0
            t = self.now()
            self.z_hist = [(tt, zz) for tt, zz in self.z_hist if t - tt < 4.0] + [(t, z)]
            stable = (len(self.z_hist) > 10 and t - self.z_hist[0][0] > 3.5
                      and max(zz for _, zz in self.z_hist) - min(zz for _, zz in self.z_hist) < 0.3)
            self.get_logger().info(f'Kalkış: zeminden {z:.1f} / {self.alt:.0f} m',
                                   throttle_duration_sec=5.0)
            if z > 0.92 * self.alt or (stable and z > 0.5 * self.alt):
                if z <= 0.92 * self.alt:
                    self.get_logger().warn(
                        f'Tırmanış {z:.1f} m\'de durdu (FC kalkışı bitirdi); tarama irtifasına '
                        'setpoint ile çıkılacak')
                self.wp_i = 0
                self.go(S.GECIS)
            elif t - self.t_takeoff > self.takeoff_timeout:
                self.get_logger().error('Kalkış zaman aşımı')
                self.go(S.RTL)
            elif self.elapsed() > 15.0 and z < 2.0:
                # komut kabul edildi ama araç yerden kalkmadı -> tekrar dene
                self.get_logger().warn('Araç yerden kalkmadı, kalkış komutu yeniden gönderiliyor')
                self.go(S.ARM if not st.armed else S.KALKIS)

        elif self.s in (S.GECIS, S.TARAMA):
            x, y, z, yaw = self.wps[self.wp_i]
            self.send_setpoint(x, y, z, yaw)
            dh, dz = self.dist_to(x, y, z)
            if dh < self.acc and dz < 1.5:
                if self.s == S.GECIS:
                    self.get_logger().info('Tarama başlıyor, kayıt açık')
                    self.rec(True)
                    self.wp_i = 1
                    self.go(S.TARAMA)
                else:
                    self.get_logger().info(f'Nokta {self.wp_i + 1}/{len(self.wps)} tamam')
                    self.wp_i += 1
                    self.t_state = self.now()
                    if self.wp_i >= len(self.wps):
                        self.rec(False)
                        self.go(S.KAYDET)
            elif self.elapsed() > self.wp_timeout:
                self.get_logger().error(f'Nokta {self.wp_i} zaman aşımı -> RTL')
                self.rec(False)
                self.partial = True
                self.go(S.KAYDET)
            if self.s == S.TARAMA:
                # Yalnız şerit boyunca kaydet (tek indeks = şerit sonu hedefi);
                # şeritler arası geçişte kayıt kapalı.
                self.rec(self.wp_i % 2 == 1)

        elif self.s == S.KAYDET:
            if not self.cli_save.service_is_ready() and self.elapsed() > 5.0:
                self.get_logger().error('DEM kayıt servisi yok; dem_builder çalışıyor mu?')
                self.go(S.RTL)
                return
            r = self.call(self.cli_save, Trigger.Request())
            if r is not None:
                msg = r.message if r else 'yanıt yok'
                tag = ' (KISMİ)' if self.partial else ''
                self.get_logger().info(f'DEM kayıt{tag}: {msg}')
                if self.fc_abort:
                    # FC'nin failsafe kararına (RTL/LAND) dokunma
                    self.get_logger().warn(f'FC kontrolde ({st.mode}); komut gönderilmiyor.')
                    self.go(S.BITTI)
                else:
                    self.go(S.RTL)

        elif self.s == S.RTL:
            if st.mode == 'RTL':
                self.get_logger().info('RTL aktif. Görev bitti.')
                self.go(S.BITTI)
            else:
                self.retry(self.cli_mode, SetMode.Request(custom_mode='RTL'), 'RTL')


def main():
    rclpy.init()
    node = SurveyMission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
