"""Small, dependency-free helpers for versioning generated datasets."""

from __future__ import annotations

import hashlib
import json


DATASET_SCHEMA_VERSION = 2


def config_digest(config: dict) -> str:
    """Return a stable digest for the complete generation configuration."""

    encoded = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
