"""Ayar dosyasını (configs/*.yaml) okur ve proje köküne göre yolları çözer."""

from __future__ import annotations

from pathlib import Path

import yaml

# src/uavgeo/config.py -> proje kökü iki üst klasör
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """YAML ayarını okur. Yol verilmezse configs/default.yaml kullanılır."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str | Path) -> Path:
    """Ayar dosyasındaki göreli yolu (ör. data/reference/x.tif) proje köküne göre mutlak yola çevirir."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
