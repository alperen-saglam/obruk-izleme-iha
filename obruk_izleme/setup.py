import os
from glob import glob

from setuptools import setup

package_name = 'obruk_izleme'


def tree(src):
    """src altındaki tüm dosyaları share/<pkg>/src/... olarak kur."""
    out = {}
    for root, _, files in os.walk(src):
        if files:
            out.setdefault(os.path.join('share', package_name, root), []).extend(
                os.path.join(root, f) for f in files)
    return list(out.items())


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
        ('share/' + package_name + '/truth', glob('truth/*.npz')),
        ('lib/' + package_name, ['scripts/run_sitl.sh']),
    ] + tree('models'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='alperen-saglam',
    maintainer_email='alperensaglam134@gmail.com',
    description='Konya Ovası obruk izleme (ArduPilot SITL + Gazebo + ROS 2)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'dem_builder = obruk_izleme.dem_builder:main',
            'survey_mission = obruk_izleme.survey_mission:main',
            'change_detector = obruk_izleme.change_detection:main',
            'generate_worlds = obruk_izleme.generate_worlds:main',
            'offline_demo = obruk_izleme.offline_demo:main',
        ],
    },
)
