"""Resolve the pinned target's model class without allocating its weight tensors."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from mlx_lm.utils import _get_classes

config = Path(sys.argv[1]).read_bytes()
model = json.loads(config)
print(f"mlx-lm={version('mlx-lm')}")
print(f"config_sha256={hashlib.sha256(config).hexdigest()}")
print(f"model_type={model['model_type']}")
try:
    model_class, _ = _get_classes(model)
except ValueError as error:
    print(f"resolver={type(error).__name__}: {error}")
else:
    print(f"resolver={model_class.__module__}.{model_class.__name__}")
