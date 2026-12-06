#!/usr/bin/env python3
"""
longtune: phone-friendly longitudinal tuning page for a comma device running sunnypilot.

  - Serves index.html and a small JSON API on the LAN (default port 8088).
  - Only the settings listed in SETTINGS can be read or written; each has a type and a range.
  - Every API request needs the access token (stored in /data/longtune/token, created on first run).
    Open http://<device-ip>:8088/?token=<token> once on the phone; the page keeps it in browser storage.
  - "param" settings are sunnypilot's own params (same ones the device UI changes).
    "file" settings live in /data/longtune/tune.json and are read by the Stop Assist planner hook.

Standard library only. Uses openpilot's Params when importable. It never opens openpilot
messaging sockets: the live driving view was removed on 2026-11-16 because a "take over
immediately" alert went away when the page was closed. Driving state comes only from the small
file the Stop Assist hook writes (/dev/shm/longtune_state.json).
For local testing set LONGTUNE_PARAMS_DIR (each key is a text file) and LONGTUNE_DIR.
"""

import hashlib
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("LONGTUNE_PORT", "8088"))
DATA_DIR = Path(os.environ.get("LONGTUNE_DIR", "/data/longtune"))
TOKEN_PATH = DATA_DIR / "token"
TUNE_PATH = DATA_DIR / "tune.json"
STATE_PATH = Path(os.environ.get("LONGTUNE_STATE", "/dev/shm/longtune_state.json"))
OPENPILOT_DIR = Path(os.environ.get("LONGTUNE_OPENPILOT", "/data/openpilot"))
PLANNER_PATH = OPENPILOT_DIR / "selfdrive/controls/lib/longitudinal_planner.py"
HOOK_MARKER = "longtune stop assist hook"

# type: bool | int | float | enum (options = {value: label})
# store: "param" (sunnypilot param) or "file" (tune.json, read by the planner hook)
# offroad_only: refuse changes while the car is on
# applies: when the change takes effect (shown on the page)
SETTINGS = [
  # --- Driving mode ---
  {"group": "Driving mode", "key": "ExperimentalMode", "type": "bool", "default": False,
   "label": "Experimental mode", "applies": "now",
   "help": "Lets the driving model control speed, including stops for red lights and stop signs. Off = plain adaptive cruise (never stops for lights)."},
  {"group": "Driving mode", "key": "DynamicExperimentalControl", "type": "bool", "default": False,
   "label": "Dynamic experimental control", "applies": "about 1 s",
   "help": "Switches between adaptive cruise and the driving model automatically. Needs Experimental mode on. Off = the model drives all the time."},

  # --- Stop Assist (planner hook) ---
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistEnabled", "type": "bool", "default": False,
   "label": "Stop Assist", "applies": "about 2 s",
   "help": "When the driving model plans a stop and no car is ahead, start braking early on a steady profile to that stop point, "
           "without waiting for the automatic mode switch. Only ever adds braking. Needs Experimental mode on."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistStartDecel", "type": "float",
   "min": 0.4, "max": 1.6, "step": 0.1, "default": 0.8, "unit": "m/s²",
   "label": "Start braking when a steady stop needs", "applies": "about 2 s",
   "help": "Lower = starts braking earlier and more gently, but never before the driving model's plan contains the stop "
           "(in your drives that was typically 4 to 7 s before the stop)."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistMaxDecel", "type": "float",
   "min": 1.5, "max": 3.5, "step": 0.1, "default": 2.5, "unit": "m/s²",
   "label": "Hardest braking Stop Assist may ask for", "applies": "about 2 s",
   "help": "A cap on Stop Assist only. The model and the lead-car logic can still brake harder on their own."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistGapM", "type": "float",
   "min": 0.0, "max": 8.0, "step": 0.5, "default": 3.0, "unit": "m",
   "label": "Stop this far before the model's stop point", "applies": "about 2 s",
   "help": "0 = aim for the model's own stop point. In your recorded drives that point was typically 3 to 4 m past where you stopped."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistConfirmS", "type": "float",
   "min": 0.2, "max": 1.2, "step": 0.1, "default": 0.5, "unit": "s",
   "label": "Evidence needed before braking", "applies": "about 2 s",
   "help": "How much agreeing stop prediction (within the last 1.5 s) the model must give before Stop Assist acts. Longer = fewer false starts, slightly later braking."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistHoldS", "type": "float",
   "min": 0.5, "max": 4.0, "step": 0.5, "default": 1.5, "unit": "s",
   "label": "Keep the stop after the model drops it for", "applies": "about 2 s",
   "help": "The model's plan flickers between stop and go. Longer = holds the stop through the flicker; shorter = lets go sooner when a light turns green. The gas pedal always cancels at once."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistEarly", "type": "bool", "default": False,
   "label": "Early red-light detection (StarPilot rule)", "applies": "about 2 s",
   "help": "Starts braking gently when the model's 10 s path gets short and it plans to slow to under half your speed, "
           "before its plan holds a full stop. Not used with a car within the distance below, with a blinker on, while steering, "
           "or with a curve or turn ahead. Replayed on your recorded drives (small sample): braking began about 9 s before the stop "
           "instead of 3 to 6 s, at the cost of roughly 3 to 7 more short false brakings per hour, mostly gentle. Needs Stop Assist on."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistEarlyDecel", "type": "float",
   "min": 0.3, "max": 1.2, "step": 0.05, "default": 0.65, "unit": "m/s²",
   "label": "Early braking limit", "applies": "about 2 s",
   "help": "Hardest braking while only the early rule sees the stop (StarPilot uses 0.65). Once the model's own stop point appears, the limit above applies."},
  {"group": "Stop Assist (red lights, no car ahead)", "store": "file", "key": "StopAssistEarlyLeadM", "type": "float",
   "min": 40.0, "max": 150.0, "step": 10.0, "default": 90.0, "unit": "m",
   "label": "Early rule ignores stops with a car closer than", "applies": "about 2 s",
   "help": "With a car ahead the model is often slowing for that car, not for a light. StarPilot uses 90 m."},

  # --- Following ---
  {"group": "Following distance", "key": "LongitudinalPersonality", "type": "enum", "default": 1,
   "options": {0: "Aggressive (about 1.25 s gap)", 1: "Standard (about 1.45 s gap)", 2: "Relaxed (about 1.75 s gap)"},
   "label": "Driving personality", "applies": "now",
   "help": "Time gap kept behind a car ahead. Aggressive also allows quicker changes in acceleration."},
  {"group": "Following distance", "store": "file", "key": "FollowTuneEnabled", "type": "bool", "default": False,
   "label": "Use my own gap and stop distance", "applies": "about 2 s",
   "help": "Off = the personality above decides (stock). On = the two values below replace it. Needs the planner hook installed."},
  {"group": "Following distance", "store": "file", "key": "FollowGapS", "type": "float",
   "min": 1.0, "max": 2.5, "step": 0.05, "default": 1.45, "unit": "s",
   "label": "Time gap behind a moving car", "applies": "about 2 s",
   "help": "Stock: 1.25 aggressive, 1.45 standard, 1.75 relaxed. Smaller = closer following."},
  {"group": "Following distance", "store": "file", "key": "StopDistanceM", "type": "float",
   "min": 4.0, "max": 8.0, "step": 0.5, "default": 6.0, "unit": "m",
   "label": "Distance kept behind a stopped car", "applies": "about 2 s",
   "help": "Stock is 6 m. Also adds to the gap at speed. Below 6 m the planner's hard-braking margin shrinks a little more than the "
           "distance itself (0.5 m extra at 4 m). The car ahead is seen by camera only on this car, so keep a margin."},

  # --- Car ---
  {"group": "Hyundai", "key": "HyundaiLongitudinalTuning", "type": "enum", "default": 0, "offroad_only": True,
   "options": {0: "Off (stock)", 1: "Dynamic", 2: "Predictive"},
   "label": "Custom longitudinal tuning", "applies": "next drive",
   "help": "How gas and brake commands are smoothed before they go to the car. Can only be changed with the car off."},

  # --- Speed ---
  {"group": "Speed", "key": "SmartCruiseControlVision", "type": "bool", "default": False,
   "label": "Slow for curves (camera)", "applies": "a few seconds"},
  {"group": "Speed", "key": "SmartCruiseControlMap", "type": "bool", "default": False,
   "label": "Slow for curves (map data)", "applies": "a few seconds"},
  {"group": "Speed", "key": "SpeedLimitMode", "type": "enum", "default": 1,
   "options": {0: "Off", 1: "Show only", 2: "Warn", 3: "Assist (adjusts speed)"},
   "label": "Speed limit mode", "applies": "a few seconds"},
  {"group": "Speed", "key": "SpeedLimitPolicy", "type": "enum", "default": 3,
   "options": {0: "Car only", 1: "Map only", 2: "Car first", 3: "Map first", 4: "Combined"},
   "label": "Speed limit source", "applies": "a few seconds"},
  {"group": "Speed", "key": "SpeedLimitOffsetType", "type": "enum", "default": 0,
   "options": {0: "No offset", 1: "Fixed", 2: "Percent"},
   "label": "Speed limit offset type", "applies": "a few seconds"},
  {"group": "Speed", "key": "SpeedLimitValueOffset", "type": "int", "min": -30, "max": 30, "step": 1, "default": 0,
   "label": "Speed limit offset value", "applies": "a few seconds"},
  {"group": "Speed", "key": "CustomAccIncrementsEnabled", "type": "bool", "default": False,
   "label": "Custom set-speed steps", "applies": "a few seconds"},
  {"group": "Speed", "key": "CustomAccShortPressIncrement", "type": "int", "min": 1, "max": 10, "step": 1, "default": 1,
   "label": "Short press step", "applies": "a few seconds"},
  {"group": "Speed", "key": "CustomAccLongPressIncrement", "type": "enum", "default": 5,
   "options": {1: "1", 5: "5", 10: "10"},
   "label": "Long press step", "applies": "a few seconds"},

  # --- Alerts ---
  {"group": "Alerts", "key": "GreenLightAlert", "type": "bool", "default": False,
   "label": "Green light alert", "applies": "a few seconds"},
  {"group": "Alerts", "key": "LeadDepartAlert", "type": "bool", "default": False,
   "label": "Lead car departed alert", "applies": "a few seconds"},
]

SPEC = {s["key"]: s for s in SETTINGS}


class ParamStore:
  """sunnypilot params. Typed API when openpilot is importable; plain files for local tests."""

  def __init__(self):
    self._dir = os.environ.get("LONGTUNE_PARAMS_DIR")
    self._params = None
    if not self._dir:
      from openpilot.common.params import Params
      self._params = Params()

  def has(self, key) -> bool:
    if self._params is None:
      return True
    try:
      self._params.check_key(key)
      return True
    except Exception:
      return False

  def get(self, spec):
    key = spec["key"]
    if self._params is not None:
      if spec["type"] == "bool":
        return bool(self._params.get_bool(key))
      v = self._params.get(key, return_default=True)
      return spec["default"] if v is None else v
    path = Path(self._dir) / key
    if not path.exists():
      return spec["default"]
    raw = path.read_text(encoding="utf-8").strip()
    if spec["type"] == "bool":
      return raw == "1"
    return float(raw) if spec["type"] == "float" else int(float(raw))

  def get_raw(self, key, default=None):
    if self._params is not None:
      try:
        v = self._params.get(key)
      except Exception:
        return default
      return default if v is None else v
    path = Path(self._dir) / key
    return path.read_text(encoding="utf-8").strip() if path.exists() else default

  def get_flag(self, key) -> bool:
    if self._params is not None:
      try:
        return bool(self._params.get_bool(key))
      except Exception:
        return False
    return self.get_raw(key, "0") == "1"

  def put(self, spec, value):
    key = spec["key"]
    if self._params is not None:
      if spec["type"] == "bool":
        self._params.put_bool(key, bool(value))
      else:
        self._params.put(key, value)
      return
    Path(self._dir).mkdir(parents=True, exist_ok=True)
    text = ("1" if value else "0") if spec["type"] == "bool" else str(value)
    tmp = Path(self._dir) / (key + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, Path(self._dir) / key)


class FileStore:
  """Tunables for the planner hook, one JSON object in tune.json."""

  def __init__(self, path=TUNE_PATH):
    self.path = Path(path)
    self.lock = threading.Lock()

  def _load(self):
    try:
      data = json.loads(self.path.read_text(encoding="utf-8"))
      return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
      return {}

  def get(self, spec):
    v = self._load().get(spec["key"], spec["default"])
    try:
      if spec["type"] == "bool":
        return bool(v)
      return float(v) if spec["type"] == "float" else int(v)
    except (TypeError, ValueError):
      return spec["default"]

  def put(self, spec, value):
    with self.lock:
      data = self._load()
      data[spec["key"]] = value
      self.path.parent.mkdir(parents=True, exist_ok=True)
      tmp = self.path.with_suffix(".tmp")
      tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
      os.replace(tmp, self.path)


def hook_status():
  """Is the Stop Assist hook present in the planner, and what did it last report?"""
  out = {"installed": False, "module": (HERE / "stop_assist.py").exists(), "state": None, "state_age": None}
  try:
    out["installed"] = HOOK_MARKER in PLANNER_PATH.read_text(encoding="utf-8")
  except OSError:
    pass
  try:
    st = STATE_PATH.stat()
    out["state_age"] = round(time.time() - st.st_mtime, 1)
    out["state"] = json.loads(STATE_PATH.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    pass
  return out


def load_token() -> str:
  env_tok = os.environ.get("LONGTUNE_TOKEN")
  if env_tok:
    return env_tok
  try:
    tok = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if tok:
      return tok
  except OSError:
    pass
  tok = secrets.token_urlsafe(9)
  TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
  TOKEN_PATH.write_text(tok + "\n", encoding="utf-8")
  os.chmod(TOKEN_PATH, 0o600)
  return tok


def validate(spec, value):
  """Return the typed value to store, or raise ValueError."""
  t = spec["type"]
  if t == "bool":
    if not isinstance(value, bool):
      raise ValueError("expected true or false")
    return value
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError("expected a number")
  if t == "enum":
    v = int(value)
    if v != value or v not in spec["options"]:
      raise ValueError("unknown option")
    return v
  if t == "int":
    v = int(value)
    if v != value:
      raise ValueError("expected a whole number")
  else:
    v = round(float(value), 3)
  if not spec["min"] <= v <= spec["max"]:
    raise ValueError(f"must be between {spec['min']} and {spec['max']}")
  return v


class App:
  def __init__(self):
    self.params = ParamStore()
    self.files = FileStore()
    self.settings = [s for s in SETTINGS if s.get("store") == "file" or self.params.has(s["key"])]
    self.skipped = [s["key"] for s in SETTINGS if s not in self.settings]

  def store(self, spec):
    return self.files if spec.get("store") == "file" else self.params

  def onroad(self) -> bool:
    return self.params.get_flag("IsOnroad")

  def list_settings(self):
    onroad = self.onroad()
    items = []
    for spec in self.settings:
      item = {k: v for k, v in spec.items() if k not in ("default", "store")}
      item["value"] = self.store(spec).get(spec)
      item["locked"] = bool(spec.get("offroad_only") and onroad)
      items.append(item)
    return items

  def status(self):
    model = None
    raw = self.params.get_raw("ModelManager_ActiveBundle")
    if isinstance(raw, dict):
      model = raw.get("displayName")
    elif isinstance(raw, (str, bytes)):
      try:
        model = json.loads(raw).get("displayName")
      except (ValueError, AttributeError):
        model = None
    return {
      "version": self.params.get_raw("Version"), "branch": self.params.get_raw("GitBranch"),
      "model": model or "default model",
      "onroad": self.onroad(), "engaged": self.params.get_flag("IsEngaged"),
      "hook": hook_status(), "skipped": self.skipped,
    }

  def save(self, body):
    if not isinstance(body, dict) or not body:
      raise ValueError("body must be an object")
    known = {s["key"]: s for s in self.settings}
    onroad = self.onroad()
    todo = []
    for key, value in body.items():
      if key not in known:
        raise ValueError(f"{key} is not an allowed setting")
      spec = known[key]
      if spec.get("offroad_only") and onroad:
        raise ValueError(f"{spec['label']} can only be changed with the car off")
      todo.append((spec, validate(spec, value)))
    for spec, value in todo:
      self.store(spec).put(spec, value)
    return [spec["key"] for spec, _ in todo]


def make_handler(app: App, token: str):
  bad = {"n": 0, "t": 0.0}

  class Handler(BaseHTTPRequestHandler):
    server_version = "longtune"

    def log_message(self, fmt, *args):
      if "/api/status" not in (args[0] if args else ""):
        sys.stderr.write("longtune: " + (fmt % args) + "\n")

    def _send(self, code, body: bytes, ctype: str):
      self.send_response(code)
      self.send_header("Content-Type", ctype)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.send_header("X-Content-Type-Options", "nosniff")
      self.send_header("Referrer-Policy", "no-referrer")
      self.end_headers()
      self.wfile.write(body)

    def _json(self, code, obj):
      self._send(code, json.dumps(obj).encode(), "application/json")

    def _authorized(self) -> bool:
      sent = self.headers.get("X-Token") or ""
      ok = secrets.compare_digest(hashlib.sha256(sent.encode()).digest(), hashlib.sha256(token.encode()).digest())
      if not ok:
        now = time.monotonic()
        bad["n"] = bad["n"] + 1 if now - bad["t"] < 60 else 1
        bad["t"] = now
        time.sleep(min(2.0, 0.2 * bad["n"]))  # slow down guessing
      return ok

    def do_GET(self):
      url = urlparse(self.path)
      if url.path == "/":
        # the page holds no data; every API call still needs the token
        return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
      if url.path not in ("/api/settings", "/api/status"):
        return self._json(404, {"error": "not found"})
      if not self._authorized():
        return self._json(401, {"error": "bad token"})
      try:
        if url.path == "/api/settings":
          return self._json(200, {"settings": app.list_settings(), "status": app.status()})
        return self._json(200, app.status())
      except Exception as e:
        return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
      url = urlparse(self.path)
      if url.path != "/api/settings":
        return self._json(404, {"error": "not found"})
      if not self._authorized():
        return self._json(401, {"error": "bad token"})
      try:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 4096:
          return self._json(400, {"error": "bad body size"})
        saved = app.save(json.loads(self.rfile.read(length).decode("utf-8")))
      except (ValueError, json.JSONDecodeError) as e:
        return self._json(400, {"error": str(e)})
      except Exception as e:
        return self._json(500, {"error": f"{type(e).__name__}: {e}"})
      return self._json(200, {"saved": saved})

  return Handler


def main():
  app = App()
  token = load_token()
  httpd = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(app, token))
  httpd.daemon_threads = True
  sys.stderr.write(f"longtune listening on port {PORT}; settings={len(app.settings)} skipped={app.skipped}\n")
  try:
    httpd.serve_forever()
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
