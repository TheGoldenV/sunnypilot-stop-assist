#!/usr/bin/env python3
"""
Replays 117 real stops from recorded drives through stop_assist.py and checks its safety rules.

  python test/test_replay_safety.py

Data: test/data/stops.npz holds 50 s around every stop found in 15 drives of a 2021 Hyundai Elantra
(CN7, EU) on sunnypilot release-mici, November 2026: the model's stop point, speed, lead car, the
planner's own accel target and so on, one row per model frame (20 Hz). No GPS, no video.

The replay is open loop (the recorded car does not react to Stop Assist), so it cannot say how a stop
would have felt. It checks what must hold on every single frame, whatever the car does:
  1. Stop Assist never raises the planner's accel target (output <= input).
  2. It never asks for more braking than StopAssistMaxDecel on its own.
  3. Its braking builds up gradually (bounded jerk) and is let go gradually.
  4. With StopAssistEnabled false, or with the gas pressed, it changes nothing.
It also reports how many no-lead stops it started braking for, as a sanity check that it does act.
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("stop_assist", os.path.join(ROOT, "stop_assist.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

DT = 0.05
TUNE = {"StopAssistEnabled": True, "StopAssistStartDecel": 1.3, "StopAssistMaxDecel": 2.5, "StopAssistGapM": 7.5,
        "StopAssistConfirmS": 0.7, "StopAssistHoldS": 2.5, "StopAssistEarly": True, "StopAssistEarlyDecel": 1.15}
MAX_JERK_DOWN = 3.0   # m/s^3, the steepest build-up stop_assist.py allows
EPS = 1e-6

z = np.load(os.path.join(HERE, "data", "stops.npz"))
COLS = [str(c) for c in z["cols"]]
C = {c: i for i, c in enumerate(COLS)}
meta = json.load(open(os.path.join(HERE, "data", "stops_meta.json")))["stops"]
windows = np.split(z["data"].astype(np.float64), np.cumsum(z["lens"])[:-1])

failed = []


def check(cond, msg):
  print(("PASS " if cond else "FAIL ") + msg)
  if not cond:
    failed.append(msg)


def f(x, default):
  return float(x) if math.isfinite(x) else default


def replay(w, tune, gas_override=None):
  cfg = sa.Config().apply(tune)
  m = sa.StopAssist(dt=DT, state_path=None, cfg=cfg)
  rows = []
  for r in w:
    v = max(0.0, f(r[C["v_ego"]], 0.0))
    d_stop = r[C["d_stop"]]
    d_stop = float(d_stop) if math.isfinite(d_stop) else None
    lead = r[C["lead"]] > 0.5
    lead_d = f(r[C["lead_d"]], 200.0)
    d_early, _ = sa.early_candidate(v, f(r[C["x_end"]], 1e3), f(r[C["y_end"]], 0.0), f(r[C["v_end"]], v),
                                    abs(f(r[C["a_lat_max"]], 0.0)), f(r[C["steer"]], 0.0), r[C["blinker"]] > 0.5,
                                    lead, lead_d, cfg)
    a_in = f(r[C["a_target"]], 0.0)
    gas = (r[C["gas"]] > 0.5) if gas_override is None else gas_override
    a_out, stop = m.update(v, d_stop, lead, lead_d, True, True, gas, r[C["dec_blended"]] > 0.5, a_in, False, d_early=d_early)
    rows.append((a_in, a_out, stop, m.state, m.a_cmd))
  return rows


raised = too_hard = jerk_bad = changed_off = changed_gas = 0
frames = acted = no_lead = 0
for w, info in zip(windows, meta):
  rows = replay(w, TUNE)
  frames += len(rows)
  prev = None
  braked = False
  for a_in, a_out, stop, state, a_cmd in rows:
    if a_out > a_in + EPS:
      raised += 1
    if a_out < min(a_in, -TUNE["StopAssistMaxDecel"]) - EPS:
      too_hard += 1
    if state == sa.ACTING and a_cmd is not None:
      braked = True
      if prev is not None and a_cmd < prev - MAX_JERK_DOWN * DT - EPS:
        jerk_bad += 1
      prev = a_cmd
    else:
      prev = None
  if not info["lead_at_stop"] and info["v_max"] > 5.0:
    no_lead += 1
    acted += braked
  off = replay(w, dict(TUNE, StopAssistEnabled=False))
  changed_off += sum(1 for a_in, a_out, stop, *_ in off if a_out != a_in or stop)
  gas = replay(w, TUNE, gas_override=True)
  changed_gas += sum(1 for a_in, a_out, stop, *_ in gas if a_out != a_in or stop)

print(f"{len(windows)} stops, {frames} frames ({frames * DT / 60:.0f} min) replayed")
check(raised == 0, f"never raises the accel target ({raised} frames did)")
check(too_hard == 0, f"never brakes harder than {TUNE['StopAssistMaxDecel']} m/s^2 on its own ({too_hard} frames did)")
check(jerk_bad == 0, f"braking builds up no faster than {MAX_JERK_DOWN} m/s^3 ({jerk_bad} frames did)")
check(changed_off == 0, f"switched off, it changes nothing ({changed_off} frames changed)")
check(changed_gas == 0, f"with the gas pressed, it changes nothing ({changed_gas} frames changed)")
check(acted > 0, f"it does act: braked for {acted} of {no_lead} no-lead stops")

print("\nRESULT: " + ("ALL PASSED" if not failed else f"{len(failed)} FAILED"))
sys.exit(1 if failed else 0)
