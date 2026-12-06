#!/usr/bin/env python3
"""
Local end-to-end test of the longtune server (no comma needed).

  python test_server.py

Uses a temporary folder for params and settings, starts the server on a free local port,
and checks: token handling, typed validation, the offroad-only lock, that settings land in the
right store, and that the Stop Assist module reads what the page wrote.
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
tmp = tempfile.mkdtemp(prefix="longtune_test_")
os.makedirs(os.path.join(tmp, "params"))
os.makedirs(os.path.join(tmp, "op", "selfdrive", "controls", "lib"))
open(os.path.join(tmp, "op", "selfdrive", "controls", "lib", "longitudinal_planner.py"), "w").write("# stock\n")
os.environ.update({
  "LONGTUNE_PARAMS_DIR": os.path.join(tmp, "params"), "LONGTUNE_DIR": tmp, "LONGTUNE_TOKEN": "testtok123",
  "LONGTUNE_STATE": os.path.join(tmp, "state.json"), "LONGTUNE_OPENPILOT": os.path.join(tmp, "op"),
})


def load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


srv = load("server", os.path.join(ROOT, "server.py"))
sa = load("stop_assist", os.path.join(ROOT, "stop_assist.py"))
SERVER_SRC = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
app = srv.App()
httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(app, "testtok123"))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{httpd.server_address[1]}"


def req(path, body=None, token="testtok123"):
  data = json.dumps(body).encode() if body is not None else None
  r = urllib.request.Request(BASE + path, data=data, method="POST" if body is not None else "GET")
  if token:
    r.add_header("X-Token", token)
  if data:
    r.add_header("Content-Type", "application/json")
  try:
    with urllib.request.urlopen(r) as resp:
      return resp.status, json.loads(resp.read().decode())
  except urllib.error.HTTPError as e:
    return e.code, json.loads(e.read().decode())


failed = []


def check(cond, msg):
  print(("PASS " if cond else "FAIL ") + msg)
  if not cond:
    failed.append(msg)


P = os.path.join(tmp, "params")
check("cereal" not in SERVER_SRC and "SubMaster" not in SERVER_SRC and "messaging" not in SERVER_SRC.replace("messaging sockets", ""),
      "server.py does not use openpilot messaging (no live view)")
check(urllib.request.urlopen(BASE + "/").status == 200, "page is served without a token (it holds no data)")
check(req("/api/settings", token=None)[0] == 401, "API refuses a request without a token")
check(req("/api/settings", token="wrong")[0] == 401, "API refuses a wrong token")
code, body = req("/api/settings")
check(code == 200 and len(body["settings"]) == len(srv.SETTINGS), f"all settings listed ({len(body['settings'])})")
check(body["status"]["hook"]["installed"] is False, "hook reported as not installed for a stock planner")
check(req("/api/settings", {"StopAssistEnabled": True, "StopAssistGapM": 4.5})[0] == 200, "Stop Assist settings saved")
check(json.load(open(os.path.join(tmp, "tune.json"))) == {"StopAssistEnabled": True, "StopAssistGapM": 4.5}, "they landed in tune.json")
check(req("/api/settings", {"LongitudinalPersonality": 0, "ExperimentalMode": False})[0] == 200, "sunnypilot params saved")
check(open(os.path.join(P, "LongitudinalPersonality")).read() == "0" and open(os.path.join(P, "ExperimentalMode")).read() == "0", "they landed in the params store")
check(req("/api/settings", {"StopAssistGapM": 99})[0] == 400, "out-of-range value rejected")
check(req("/api/settings", {"LongitudinalPersonality": 7})[0] == 400, "unknown option rejected")
check(req("/api/settings", {"StopAssistEnabled": 1})[0] == 400, "number rejected for a switch")
check(req("/api/settings", {"SpeedLimitValueOffset": 2.5})[0] == 400, "fraction rejected for a whole-number setting")
check(req("/api/settings", {"DoUninstall": True})[0] == 400, "param that is not on the list rejected")
check(req("/api/settings", {"ExperimentalMode": True, "DoUninstall": True})[0] == 400 and open(os.path.join(P, "ExperimentalMode")).read() == "0",
      "a request with one bad key changes nothing")
check(req("/api/settings", {"CustomAccLongPressIncrement": 5})[0] == 200, "option list with gaps accepted")
open(os.path.join(P, "IsOnroad"), "w").write("1")
c, b = req("/api/settings", {"HyundaiLongitudinalTuning": 2})
check(c == 400 and "car off" in b["error"], "car-off-only setting refused while the car is on")
code, body = req("/api/settings")
check(next(s for s in body["settings"] if s["key"] == "HyundaiLongitudinalTuning")["locked"] is True, "and shown as locked")
open(os.path.join(P, "IsOnroad"), "w").write("0")
check(req("/api/settings", {"HyundaiLongitudinalTuning": 2})[0] == 200, "accepted once the car is off")
code, body = req("/api/settings")
vals = {s["key"]: s["value"] for s in body["settings"]}
check(vals["StopAssistGapM"] == 4.5 and vals["StopAssistEnabled"] is True and vals["LongitudinalPersonality"] == 0 and vals["HyundaiLongitudinalTuning"] == 2,
      "values read back correctly")
m = sa.StopAssist(tune_path=os.path.join(tmp, "tune.json"), state_path=os.path.join(tmp, "state.json"))
for _ in range(10):  # the module reports its state every tenth frame while enabled
  m.update(10.0, None, False, 0.0, True, True, False, True, 0.0, False)
check(m.cfg.enabled is True and m.cfg.gap_m == 4.5, f"Stop Assist module picked up the page's values (gap {m.cfg.gap_m} m)")
code, st = req("/api/status")
check(code == 200 and st["hook"]["state"] is not None and st["hook"]["state"]["enabled"] is True, "status shows what the module last reported")
check("live" not in st, "status carries no live driving data")
c, _ = req("/api/settings", {"StopAssistEarly": True, "StopAssistEarlyDecel": 0.65, "StopAssistEarlyLeadM": 90.0,
                             "FollowTuneEnabled": True, "FollowGapS": 1.2, "StopDistanceM": 5.0})
check(c == 200, "early-rule and following settings saved")
for key, bad in (("FollowGapS", 0.9), ("FollowGapS", 2.6), ("StopDistanceM", 3.5), ("StopDistanceM", 8.5),
                 ("StopAssistEarlyDecel", 1.3), ("StopAssistEarlyLeadM", 30.0)):
  check(req("/api/settings", {key: bad})[0] == 400, f"{key}={bad} rejected")
for spec in srv.SETTINGS:
  if spec.get("store") == "file" and spec["type"] == "float":
    lo = sa.Config().apply({spec["key"]: -1e9})
    hi = sa.Config().apply({spec["key"]: 1e9})
    attr = {"StopAssistStartDecel": "start_decel", "StopAssistMaxDecel": "max_decel", "StopAssistGapM": "gap_m",
            "StopAssistConfirmS": "confirm_s", "StopAssistHoldS": "hold_s", "StopAssistEarlyDecel": "early_decel",
            "StopAssistEarlyLeadM": "early_lead_m", "FollowGapS": "follow_gap_s", "StopDistanceM": "stop_distance_m"}[spec["key"]]
    check(getattr(lo, attr) == spec["min"] and getattr(hi, attr) == spec["max"],
          f"{spec['key']}: page range {spec['min']}..{spec['max']} matches the module's clamp {getattr(lo, attr)}..{getattr(hi, attr)}")
m3 = sa.StopAssist(tune_path=os.path.join(tmp, "tune.json"), state_path=None)
m3.update(10.0, None, False, 0.0, True, True, False, True, 0.0, False)
check(m3.cfg.early_enabled is True and m3.cfg.follow_enabled is True and m3.cfg.follow_gap_s == 1.2 and m3.cfg.stop_distance_m == 5.0,
      "Stop Assist module picked up the early-rule and following values")
open(os.path.join(tmp, "tune.json"), "w").write("{not json")
m2 = sa.StopAssist(tune_path=os.path.join(tmp, "tune.json"), state_path=None)
m2.update(10.0, 30.0, False, 0.0, True, True, False, True, 0.0, False)
check(m2.cfg.enabled is False, "a damaged tune.json leaves Stop Assist off")
httpd.shutdown()
httpd.server_close()
print("\nRESULT:", "ALL PASSED" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
