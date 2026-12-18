import importlib

import docedit


def test_version_is_set():
    assert docedit.__version__ == "0.1.0"


def test_subpackages_import():
    for name in ("data", "damage", "models", "serve"):
        importlib.import_module(f"docedit.{name}")
