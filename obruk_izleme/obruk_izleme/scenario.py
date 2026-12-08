"""Senaryo dosyası ve paket içi dosya yolları (ROS'tan bağımsız)."""
from pathlib import Path

import yaml

PKG = 'obruk_izleme'


def share_dir() -> Path:
    """Kurulu paylaşım dizini; ROS yoksa kaynak ağacı."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(PKG))
    except Exception:
        return Path(__file__).resolve().parent.parent


def default_scenario_path() -> Path:
    return share_dir() / 'config' / 'scenario.yaml'


def load_scenario(path=None) -> dict:
    p = Path(path) if path else default_scenario_path()
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
