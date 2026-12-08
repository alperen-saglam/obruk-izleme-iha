

<img width="1149" height="1042" alt="Obruk_İzleme_Gazebo_t0" src="https://github.com/user-attachments/assets/0428337b-ba16-4377-8a8c-628f959bcf74" />



<img width="1265" height="1049" alt="Obruk_İzleme_Gazebo_t1" src="https://github.com/user-attachments/assets/34524d68-a3fc-4b67-ba15-7fb47c353ddc" />


[README.md](https://github.com/user-attachments/files/36059686/README.md)
# obruk_izleme: Konya Ovası Obruk İzleme (ROS 2 Humble + Gazebo + ArduPilot SITL)

Bir İHA, Konya Ovası'nda riskli bir alanı (yol, isale hattı, yerleşim çevresi) **otonom olarak** periyodik tarar. Aşağı bakan LiDAR'la her uçuşta 1 m çözünürlüklü bir **yükseklik modeli (DEM)** üretir. İki uçuşu karşılaştırarak şunları tespit eder ve **risk seviyesiyle** raporlar:

| Sınıf | Örnek | Risk |
|---|---|---|
| Yeni obruk (göçük) | İki uçuş arasında açılan 9 m çaplı çukur | KRİTİK |
| Mevcut obrukta büyüme | Bilinen obruğun çapının genişlemesi | YÜKSEK (altyapıya yakınsa KRİTİK) |
| Erken uyarı: yüzey tasmanı | Henüz göçmemiş, 0,35 m'lik yavaş çökme | ORTA (yakınsa YÜKSEK) |
| Yükselme (dolgu, saman balyası) | Pozitif değişim | Yalnız bilgi, alarm yok |

Çıktılar AFAD ve belediye CBS'sine doğrudan aktarılabilir: `rapor.json`, `tespitler.geojson` (WGS84 poligonlar) ve `degisim_haritasi.png`.



<img width="1820" height="832" alt="degisim_haritasi" src="https://github.com/user-attachments/assets/2198f401-e72a-4703-bb89-165cb569efb1" />



## Mimari

```mermaid
flowchart LR
  subgraph Gazebo
    A[konya_arazi_t0 / t1<br/>arazi mesh] --- L[iris_obruk<br/>gpu_lidar aşağı]
  end
  L -- /lidar/points --> B[ros_gz_bridge]
  B -- /obruk/lidar/points --> D[dem_builder]
  S[ArduCopter SITL] <-- JSON --> L
  S <-- MAVLink 14551 --> M[MAVROS]
  M -- local_position/pose --> D
  T[survey_mission] -- setpoint, arm, takeoff, RTL --> M
  T -- /obruk/recording --> D
  T -- /dem_builder/save --> D
  D -- dem_t0.npz / dem_t1.npz --> C[change_detector]
  C --> R[rapor.json · tespitler.geojson · degisim_haritasi.png]
```

- **survey_mission:** GUIDED → ARM → kalkış → biçerdöver (lawnmower) tarama (40 m irtifa, 40 m şerit aralığı, 6 m/s) → DEM kaydı → RTL. FC failsafe ile GUIDED'dan çıkarsa (geofence, batarya, pilot) komut göndermeyi keser ve kısmi DEM'i kaydettirir.
- **dem_builder:** LiDAR noktalarını, zaman damgasına en yakın MAVROS pozuyla dünya (ENU) çerçevesine dönüştürür ve ızgaraya işler. Dönüşlerde araç 15°'den fazla yatıksa ölçümü atlar.
- **change_detector:** İki DEM'in farkını alır. Sağlam (robust) düzlem uydurmayla barometre kaymasını ve eğimi giderir (eş-kayıt). Eğime bağlı tespit eşiği (LoD) uygular, yakın parçaları birleştirir, sınıflandırır ve altyapıya yakınlığa göre riski yükseltir.

## Kurulum (Ubuntu 22.04, ROS 2 Humble)

Gerekenler: ArduPilot (SITL, `sim_vehicle.py` PATH'te), Gazebo Harmonic (veya Garden), [ardupilot_gazebo](https://github.com/ArduPilot/ardupilot_gazebo) eklentisi.

```bash
sudo apt install ros-humble-mavros ros-humble-mavros-extras \
                 python3-numpy python3-scipy python3-matplotlib python3-yaml
sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh
# Gazebo Harmonic + Humble köprüsü (OSRF deposu):
sudo apt install ros-humble-ros-gzharmonic      # Garden kullanıyorsanız: ros-humble-ros-gzgarden

# ardupilot_gazebo ortam değişkenleri (~/.bashrc), kendi yolunuza göre:
export GZ_SIM_SYSTEM_PLUGIN_PATH=$HOME/ardupilot_gazebo/build:$GZ_SIM_SYSTEM_PLUGIN_PATH
export GZ_SIM_RESOURCE_PATH=$HOME/ardupilot_gazebo/models:$HOME/ardupilot_gazebo/worlds:$GZ_SIM_RESOURCE_PATH
```

Paket:
```bash
mkdir -p ~/obruk_ws/src && cd ~/obruk_ws/src
tar xzf ~/Downloads/obruk_izleme.tar.gz
cd ~/obruk_ws && colcon build --packages-select obruk_izleme --symlink-install
source install/setup.bash
```

## 1) Hızlı test: Gazebo'suz (30 saniye)

Algoritmayı önce simülatörsüz doğrulayın. Gazebo'daki LiDAR ışın düzeni, aynı montaj dönüşümü ve aynı rota kullanılır. Poz kestirimine kasıtlı olarak barometre kayması ve gürültü eklenir:

```bash
ros2 run obruk_izleme offline_demo --out ~/obruk_veri/offline
```
Beklenen çıktı: 4/4 senaryo oluşumu `OK`, yanlış alarm yok. Kaymalı veriyle kontrol için `--vbias 2.0` deneyin.

## 2) Gazebo + SITL simülasyonu

**Uçuş t0 (referans):**
```bash
# Terminal 1: Gazebo + köprü + MAVROS + dem_builder + görev
ros2 launch obruk_izleme obruk_sim.launch.py epoch:=t0
# Terminal 2: ArduCopter SITL (Karapınar ev konumu)
ros2 run obruk_izleme run_sitl.sh          # ilk seferde parametreler için: ... run_sitl.sh -w
```
Görev kendiliğinden başlar (~5 dk). Bitince `~/obruk_veri/dem_t0.npz` ve `.png` oluşur, araç RTL ile döner. Her iki terminali kapatın.

**Uçuş t1 (aylar sonra; obruk B açılmış, C'de tasman başlamış, A büyümüş):**
```bash
ros2 launch obruk_izleme obruk_sim.launch.py epoch:=t1
ros2 run obruk_izleme run_sitl.sh
```

**Değişim analizi:**
```bash
ros2 run obruk_izleme change_detector \
  --t0 ~/obruk_veri/dem_t0.npz --t1 ~/obruk_veri/dem_t1.npz \
  --out ~/obruk_veri/rapor --dogrula
```
`--dogrula` yalnız simülasyonda anlamlıdır; senaryodaki gerçek oluşumlarla karşılaştırır.

Faydalı argümanlar: `gui:=false` (başsız), `mission:=false` (QGC ile elle uç; `dem_builder` için `ros2 topic pub /obruk/recording std_msgs/msg/Bool "{data: true}"`).

## Senaryo (varsayılan)

| Oluşum | t0 | t1 | Beklenen |
|---|---|---|---|
| obruk_A | R=15 m | R=16,5 m, kenarda çatlaklar | Büyüme (KRİTİK) |
| obruk_B | yok | R=4,5 m göçük | Yeni obruk (KRİTİK) |
| cokme_C | yok | 0,35 m tasman + çatlaklar | Erken uyarı (ORTA) |
| dolgu_D | yok | 1,5 m saman yığını | Alarm yok (yükselme) |
| obruk_E | göllü eski obruk | aynı | Alarm yok (stabil) |
| obruk_F | kuru eski obruk | aynı | Alarm yok (stabil) |
| obruk_G | alan dışında, AFAD çitli | aynı | Yalnız görsel |

Görseller: tarla parselleri (anız, sürülmüş, pancar, nadas), tarla yolları, asfalt köy yolu,
KOSKİ hattı izi ve sarı işaret kazıkları, obruk duvarında kaya katmanları, göl yüzeyleri;
alan dışında kavak sıraları, elektrik direkleri, çiftlik evi/ahır/su deposu. Çevre nesneleri
bilerek DEM alanının dışına konur (iki uçuşta farklı örneklenip sahte değişim üretmesinler).

## Senaryoyu değiştirmek

`config/scenario.yaml`: obruk konumu, boyutu, yeni oluşumlar, altyapı katmanı (yol, isale hattı) ve orijin. Değiştirdikten sonra (~20 s; `--doku 4096` daha keskin doku):
```bash
ros2 run obruk_izleme generate_worlds --out ~/obruk_ws/src/obruk_izleme
colcon build --packages-select obruk_izleme
```
Tarama alanını değiştirirseniz `config/obruk_params.yaml` içindeki iki düğümün `x_min..y_max` değerleri de aynı olmalı.

## Ayar notları

| Parametre | Nerede | Etki |
|---|---|---|
| `altitude`, `lane_spacing` | obruk_params.yaml | Şerit genişliği ≈ 2·irtifa·tan(35°). Bindirme ≥ %20 olmalı |
| `WPNAV_SPEED` | obruk.parm | Hız ↑ → nokta yoğunluğu ↓ (hücre başına ≥ 3 nokta gerekir) |
| `min_drop` | change_detector | Hassasiyet tabanı (varsayılan 0,15 m) |
| `h_sigma` | change_detector | Yatay konum belirsizliği. Dik obruk duvarlarında sahte alarmı bastırır |
| `asset_buffer` | change_detector | Altyapıya yakınlık eşiği (30 m) → risk +1 |

## İlk çalıştırmada olası sorunlar

Gazebo/SITL tarafı bu ortamda çalıştırılamadı; çekirdek algoritma `offline_demo` ve `test/` ile doğrulandı. Gerçek simülasyonda en olası sorunlar:

- **`iris_with_ardupilot` bulunamadı:** `GZ_SIM_RESOURCE_PATH` içinde `ardupilot_gazebo/models` yok.
- **`merge` include hatası** (eski sdformat): `models/iris_obruk/model.sdf` yerine ardupilot_gazebo'daki `iris_with_gimbal` modelini kopyalayın, gimbal yerine `lidar_link` ekleyin.
- **`/obruk/lidar/points` boş:** `gz topic -l | grep lidar` ile kontrol edin. Dünyada `gz-sim-sensors-system` (ogre2) var; başsız modda GPU/EGL gerekir.
- **"zaman damgası farkı" uyarısı:** MAVROS sistem saatinde çalışıyor olabilir. dem_builder en son pozu kullanır (6 m/s'de ≤ 0,3 m hata). Çözüm: tüm düğümlerde `use_sim_time:=true`.
- **ARM reddediliyor:** SITL'de EKF/GPS hazır olana dek normaldir; düğüm 2 s'de bir tekrar dener.
- **Arazi dokusu ters (yollar obruklarla uyuşmuyor) görünürse:** Gazebo sürümünüz UV'yi farklı yorumluyor olabilir; bana bildirin.
- **Arazi mesh'i çarpışmasızdır** (performans için). İniş yalnız pistte yapılmalı; pist dışında araç 2 m aşağıdaki güvenlik zeminine iner.

## Gerçek sahaya geçiş

- **Konum doğruluğu:** Eş-kayıt dikey kaymayı giderir, ama yatay hata dik yamaçlarda eşiği büyütür. RTK GNSS (ör. Here4 + RTK base) ve sabit yer kontrol noktaları (GCP) ile `h_sigma` 0,05 m'ye inebilir.
- **Sensör:** LiDAR yerine fotogrametri (RGB + SfM) de aynı `change_detector`'a DEM sağlar. LiDAR bitki örtüsü altında daha iyidir; fotogrametri daha ucuzdur.
- **Mevzuat:** Otonom ve görüş hattı ötesi (BVLOS) uçuşlar SHT-İHA kapsamında P2 lisansı ve izin gerektirir. Konya'da saha testinden önce Valilik ve SHGM izinleri kontrol edilmelidir.
- **Doğrulama ortağı:** KTÜN Obruk Uygulama ve Araştırma Merkezi'nin envanter ve duyarlılık haritası, risk katmanı ve gerçek tasman verisi için kullanılabilir.

## Dosya yapısı

```
obruk_izleme/
├── obruk_izleme/
│   ├── survey_mission.py     # MAVROS görev durum makinesi
│   ├── dem_builder.py        # bulut + poz -> DEM (ROS düğümü)
│   ├── change_detection.py   # eş-kayıt, LoD, sınıflandırma, rapor (CLI: change_detector)
│   ├── dem_grid.py, geometry.py, geo.py, mission_plan.py, pc2.py
│   ├── terrain.py, generate_worlds.py, scenario.py
│   └── offline_demo.py       # Gazebo'suz uçtan uca test
├── config/  scenario.yaml · obruk_params.yaml · bridge.yaml · obruk.parm
├── launch/obruk_sim.launch.py
├── models/  iris_obruk · konya_arazi_t0 · konya_arazi_t1
├── worlds/  obruk_t0.sdf · obruk_t1.sdf
├── truth/   gerçek DEM'ler (doğrulama)
├── scripts/run_sitl.sh
└── test/test_pipeline.py     # python3 -m pytest test/
```
