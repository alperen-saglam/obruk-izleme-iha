#!/usr/bin/env bash
# ArduCopter SITL'i Gazebo iris (JSON) modeliyle, Karapınar ev konumunda başlatır.
# Önce Gazebo tarafını açın:  ros2 launch obruk_izleme obruk_sim.launch.py epoch:=t0
# Ek argümanlar sim_vehicle.py'ye aktarılır (ör. -w parametreleri sıfırlar).
set -e

if ! command -v sim_vehicle.py >/dev/null 2>&1; then
  echo "sim_vehicle.py bulunamadı. ArduPilot/Tools/autotest dizinini PATH'e ekleyin." >&2
  exit 1
fi

PKG_SHARE="$(ros2 pkg prefix obruk_izleme)/share/obruk_izleme"
LAT=37.7150; LON=33.5500; ALT=1000   # config/scenario.yaml 'origin' ile aynı olmalı

sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON \
  --add-param-file="${PKG_SHARE}/config/obruk.parm" \
  -l "${LAT},${LON},${ALT},0" \
  --out=udp:127.0.0.1:14551 \
  --console --map "$@"
