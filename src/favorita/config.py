from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from favorita.paths import project_root, resolve_path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    path = resolve_path(root, config_path or "configs/base.yaml")
    with path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    config["project_root"] = root
    path_keys = [
        "raw_dir",
        "processed_dir",
        "results_dir",
        "models_dir",
        "metrics_dir",
        "submissions_dir",
    ]
    config.setdefault("paths", {})
    for key in path_keys:
        if key in config["paths"]:
            config["paths"][key] = resolve_path(root, config["paths"][key])
    return config
