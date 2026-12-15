"""Vercel WSGI entrypoint for the Kisan AI Flask application."""

import importlib.util
import os
import sys
import traceback

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "app")
APP_FILE = os.path.join(APP_DIR, "app.py")

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

try:
    spec = importlib.util.spec_from_file_location("kisan_ai_flask_app", APP_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Flask app spec from {APP_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["kisan_ai_flask_app"] = module
    spec.loader.exec_module(module)
    app = module.app
except Exception:
    traceback.print_exc(file=sys.stderr)
    raise
