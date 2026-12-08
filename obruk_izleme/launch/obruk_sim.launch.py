"""Obruk izleme simülasyonu: Gazebo + köprü + MAVROS + DEM kurucu + tarama görevi.

  ros2 launch obruk_izleme obruk_sim.launch.py epoch:=t0
  (ayrı terminalde)  ros2 run obruk_izleme run_sitl.sh   veya  scripts/run_sitl.sh

Argümanlar:
  epoch:=t0|t1      hangi dönem dünyası ve DEM dosya adı
  gui:=true|false   Gazebo arayüzü (false: başsız render)
  mission:=true     tarama görevini başlat (false: elle QGC ile uçur)
  mavros:=true      MAVROS'u bu launch içinden başlat
  fcu_url:=udp://:14551@
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            ExecuteProcess, OpaqueFunction)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = 'obruk_izleme'


def _gazebo(context):
    share = get_package_share_directory(PKG)
    epoch = LaunchConfiguration('epoch').perform(context)
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    world = os.path.join(share, 'worlds', f'obruk_{epoch}.sdf')
    cmd = ['gz', 'sim', '-r', '-v', '3', world]
    if not gui:
        cmd = ['gz', 'sim', '-r', '-s', '--headless-rendering', '-v', '3', world]
    return [ExecuteProcess(cmd=cmd, output='screen')]


def generate_launch_description():
    share = get_package_share_directory(PKG)
    params = os.path.join(share, 'config', 'obruk_params.yaml')
    use_sim_time = {'use_sim_time': True}

    # MAVROS: apm.launch ile aynı eklenti listesi/ayarlar, ama use_sim_time=true
    # (LiDAR bulutu ile poz zaman damgaları aynı saat tabanında olsun diye)
    mavros_params = []
    try:
        ms = get_package_share_directory('mavros')
        for f in ('apm_pluginlists.yaml', 'apm_config.yaml'):
            path = os.path.join(ms, 'launch', f)
            if os.path.exists(path):
                mavros_params.append(path)
        have_mavros = True
    except Exception:
        have_mavros = False

    ld = LaunchDescription([
        DeclareLaunchArgument('epoch', default_value='t0'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('mavros', default_value='true'),
        DeclareLaunchArgument('fcu_url', default_value='udp://:14551@'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(share, 'models')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(share, 'worlds')),
        OpaqueFunction(function=_gazebo),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='obruk_bridge',
             parameters=[{'config_file': os.path.join(share, 'config', 'bridge.yaml')}],
             output='screen'),
        Node(package=PKG, executable='dem_builder', name='dem_builder',
             parameters=[params, use_sim_time, {'epoch': LaunchConfiguration('epoch')}],
             output='screen'),
        Node(package=PKG, executable='survey_mission', name='survey_mission',
             parameters=[params, use_sim_time], output='screen',
             condition=IfCondition(LaunchConfiguration('mission'))),
    ])
    if have_mavros:
        ld.add_action(Node(
            package='mavros', executable='mavros_node', namespace='mavros', output='screen',
            parameters=mavros_params + [{
                'fcu_url': LaunchConfiguration('fcu_url'), 'gcs_url': '',
                'tgt_system': 1, 'tgt_component': 1, 'fcu_protocol': 'v2.0',
                'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('mavros'))))
    return ld
