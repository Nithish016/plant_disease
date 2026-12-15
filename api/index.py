"""Vercel WSGI entrypoint for the Kisan AI Flask application."""

import importlib.util
import os
import sys
import traceback

from flask import Flask, jsonify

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
except Exception as exc:
    startup_trace = traceback.format_exc()
    print(startup_trace, file=sys.stderr)
    _fallback = Flask(__name__)

    @_fallback.route("/", defaults={"path": ""})
    @_fallback.route("/<path:path>")
    def _startup_error(path):
        return jsonify({
            "status": "startup_error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "app_dir_exists": os.path.isdir(APP_DIR),
            "app_file_exists": os.path.isfile(APP_FILE),
            "root_entries": sorted(os.listdir(ROOT_DIR)) if os.path.isdir(ROOT_DIR) else [],
            "traceback": startup_trace,
        }), 500

    app = _fallback
