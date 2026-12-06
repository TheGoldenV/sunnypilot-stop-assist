#!/usr/bin/env python3
"""
Read-only: extract compact 20 Hz features from rlogs, one .npz per segment.

Each row is one modelV2 frame (the planner runs once per model frame) with the
latest value of every other signal at that time. Used offline to replay
candidate planner logic over real drives.

Usage (on the device):
  cd /data/openpilot && PYTHONPATH=/data/openpilot nice -n 19 python3 extract_features.py OUT_DIR [seg_list.json]
"""
import json
import os
import sys
import time

import numpy as np

from openpilot.tools.lib.logreader import LogReader

ROOT = "/data/media/0/realdata"
V_STOP = 0.5

COLS = ["t", "v_ego", "a_ego", "brake", "gas", "standstill", "v_cruise",
        "d_stop", "x_end", "v_m0", "v_end", "a_e2e", "should_stop_e2e",
        "lead", "lead_d", "lead_v", "lead_prob",
        "exp", "enabled", "long_active", "a_cmd", "long_state",
        "dec_blended", "dec_active", "a_target", "plan_src", "should_stop",
        "x_t2", "x_t4", "x_t6", "v_t2", "v_t4", "v_t6",
        "steer", "blinker", "curv", "a_lat_max", "t_curve", "y_end"]
SRC = {"cruise": 0, "lead0": 1, "lead1": 2, "lead2": 3, "e2e": 4}
LSTATE = {"off": 0, "pid": 1, "stopping": 2, "starting": 3}


def model_stop(xs, vs):
  for i in range(len(vs)):
    if vs[i] < V_STOP:
      if i == 0:
        return float(xs[0])
      v0, v1 = vs[i - 1], vs[i]
      f = (v0 - V_STOP) / (v0 - v1) if v0 != v1 else 0.0
      return float(xs[i - 1] + f * (xs[i] - xs[i - 1]))
  return float("nan")


def extract(path):
  cur = dict.fromkeys(COLS, float("nan"))
  for k in ("brake", "gas", "standstill", "lead", "exp", "enabled", "long_active", "dec_blended", "dec_active", "should_stop", "should_stop_e2e"):
    cur[k] = 0.0
  rows = []
  for m in LogReader(path, sort_by_time=True):
    try:
      w = m.which()
    except Exception:
      continue
    if w == "carState":
      c = m.carState
      cur["v_ego"], cur["a_ego"] = c.vEgo, c.aEgo
      cur["brake"], cur["gas"], cur["standstill"] = float(c.brakePressed), float(c.gasPressed), float(c.standstill)
      cur["v_cruise"] = c.vCruise
      cur["steer"] = c.steeringAngleDeg
      cur["blinker"] = float(c.leftBlinker or c.rightBlinker)
    elif w == "radarState":
      l = m.radarState.leadOne
      cur["lead"], cur["lead_d"], cur["lead_v"], cur["lead_prob"] = float(l.status), l.dRel, l.vLead, l.modelProb
    elif w == "selfdriveState":
      s = m.selfdriveState
      cur["exp"], cur["enabled"] = float(s.experimentalMode), float(s.enabled)
    elif w == "carControl":
      c = m.carControl
      cur["long_active"], cur["a_cmd"] = float(c.longActive), c.actuators.accel
      cur["long_state"] = LSTATE.get(str(c.actuators.longControlState), -1)
    elif w == "longitudinalPlanSP":
      p = m.longitudinalPlanSP
      cur["dec_blended"], cur["dec_active"] = float(str(p.dec.state) == "blended"), float(p.dec.active)
    elif w == "longitudinalPlan":
      p = m.longitudinalPlan
      cur["a_target"], cur["should_stop"] = p.aTarget, float(p.shouldStop)
      cur["plan_src"] = SRC.get(str(p.longitudinalPlanSource), -1)
    elif w == "modelV2":
      md = m.modelV2
      xs, vs = md.position.x, md.velocity.x
      if len(xs) < 33 or len(vs) < 33:
        continue
      xs, vs = list(xs), list(vs)
      cur["t"] = m.logMonoTime * 1e-9
      cur["d_stop"], cur["x_end"], cur["v_m0"], cur["v_end"] = model_stop(xs, vs), xs[32], vs[0], vs[32]
      cur["a_e2e"], cur["should_stop_e2e"] = md.action.desiredAcceleration, float(md.action.shouldStop)
      # model plan at roughly 2 s, 4 s, 6 s (T_IDXS = 10*(i/32)^2 -> i=14: 1.9 s, i=20: 3.9 s, i=25: 6.1 s)
      cur["x_t2"], cur["x_t4"], cur["x_t6"] = xs[14], xs[20], xs[25]
      cur["v_t2"], cur["v_t4"], cur["v_t6"] = vs[14], vs[20], vs[25]
      # StarPilot's road curvature: largest predicted lateral accel over the plan, divided by speed squared
      try:
        rate = np.array(md.orientationRate.z)
        vel = np.array(vs)
        if len(rate) == len(vel):
          lat = rate * vel
          k = int(np.argmax(np.abs(lat)))
          cur["a_lat_max"] = float(lat[k])
          cur["curv"] = float(lat[k]) / max(cur["v_ego"] if cur["v_ego"] == cur["v_ego"] else 1.0, 1.0) ** 2
          cur["t_curve"] = float(md.orientationRate.t[k]) if len(md.orientationRate.t) == len(rate) else float("nan")
        cur["y_end"] = float(md.position.y[32]) if len(md.position.y) >= 33 else float("nan")
      except Exception:
        pass
      rows.append([cur[k] for k in COLS])
  return np.array(rows, dtype=np.float64)


def main():
  out_dir = sys.argv[1]
  os.makedirs(out_dir, exist_ok=True)
  if len(sys.argv) > 2:
    names = json.load(open(sys.argv[2]))
  else:
    names = sorted(n for n in os.listdir(ROOT) if n.rpartition("--")[2].isdigit())
  t0 = time.time()
  done = 0
  for n, name in enumerate(names):
    out = os.path.join(out_dir, name + ".npz")
    path = os.path.join(ROOT, name, "rlog.zst")
    if os.path.exists(out) or not os.path.exists(path):
      continue
    try:
      arr = extract(path)
    except Exception as e:
      print(f"ERR {name}: {type(e).__name__}: {e}", flush=True)
      continue
    np.savez_compressed(out + ".tmp.npz", a=arr.astype(np.float32), t0=np.array([arr[0, 0] if len(arr) else 0.0]))
    os.replace(out + ".tmp.npz", out)
    done += 1
    if done % 10 == 0 or n == len(names) - 1:
      print(f"[{n + 1}/{len(names)}] {name} rows={len(arr)} elapsed={time.time() - t0:.0f}s", flush=True)
  with open(os.path.join(out_dir, "cols.json"), "w") as f:
    json.dump(COLS, f)
  print("done", flush=True)


if __name__ == "__main__":
  main()
