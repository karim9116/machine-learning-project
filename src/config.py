"""Read config.yaml once and share it with every module."""
import os
from functools import lru_cache

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@lru_cache(maxsize=1)
def get_config(path=os.path.join(ROOT, "config.yaml")):
    with open(path) as f:
        return yaml.safe_load(f)


def path(key):
    """Absolute path of a folder from the `paths` section; created if missing."""
    p = os.path.join(ROOT, get_config()["paths"][key])
    os.makedirs(p, exist_ok=True)
    return p
