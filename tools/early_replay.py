#!/usr/bin/env python3
"""
Offline replay of stop_assist.py (the real file) over recorded drives, open loop.

Feeds every recorded model frame (analysis/feat2/*.npz from extract_features.py) through
StopAssist.update as if openpilot longitudinal were active the whole time, and measures:
  - no-lead stops (from stops_all.json): did Stop Assist start braking before the stop, how many
    seconds / metres before, and was that before the driver's first brake press;
  - false brakings: braking episodes (state "acting") after which the car did not stop within 25 s.

Runs on any PC with numpy:  python analysis/early_replay.py [--sweep]
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stop_assist as sa  # noqa: E402

COLS = ["t", "v_ego", "a_ego", "brake", "gas", "standstill", "v_cruise",
        "d_stop", "x_end", "v_m0", "v_end", "a_e2e", "should_stop_e2e",
        "lead", "lead_d", "lead_v", "lead_prob",
        "exp", "enabled", "long_active", "a_cmd", "long_state",
        "dec_blended", "dec_active", "a_target", "plan_src", "should_stop",
        "x_t2", "x_t4", "x_t6", "v_t2", "v_t4", "v_t6",
        "steer", "blinker", "curv", "a_lat_max", "t_curve", "y_end"]
C = {c: i for i, c in enumerate(COLS)}
DT = 0.05

# the settings the user had in tune.json on 2026-11-16
USER_TUNE = {"StopAssistEnabled": True, "StopAssistStartDecel": 1.3, "StopAssistMaxDecel": 2.5,
             "StopAssistGapM": 3.5, "StopAssistConfirmS": 0.7, "StopAssistHoldS": 2.5}


def load(root=os.environ.get("REPLAY_DATA", HERE)):
  ev = json.load(open(os.path.join(root, "stops_all.json")))["events"]
  by = {}
  for f in glob.glob(os.path.join(root, "feat2", "*.npz")):
    r, s = os.path.basename(f)[:-4].rsplit("--", 1)
    by.setdefault(r, []).append((int(s), f))
  routes = {}
  for r, segs in by.items():
    parts = [np.load(f)["a"] for _, f in sorted(segs)]
    parts = [p for p in parts if p.ndim == 2 and len(p)]
    if parts:
      routes[r] = np.concatenate(parts).astype(np.float64)
  stops = [e for e in ev if e["route"] in routes and routes[e["route"]][0, 0] + 30 <= e["t"] <= routes[e["route"]][-1, 0]]
  return routes, stops


def run_route(a, cfg):
  m = sa.StopAssist(dt=DT, state_path=None, cfg=cfg)
  n = len(a)
  acting = np.zeros(n, bool)
  early_src = np.zeros(n, bool)
  a_out = np.zeros(n)
  why = []
  for i in range(n):
    r = a[i]
    v = float(r[C["v_ego"]])
    if not np.isfinite(v):
      v = 0.0
    d_stop = float(r[C["d_stop"]])
    d_stop = d_stop if np.isfinite(d_stop) else None
    lead = bool(r[C["lead"]] > 0.5)
    lead_d = float(r[C["lead_d"]]) if np.isfinite(r[C["lead_d"]]) else 200.0
    a_lat = abs(float(r[C["a_lat_max"]])) if np.isfinite(r[C["a_lat_max"]]) else 0.0
    d_early, w = sa.early_candidate(v, float(r[C["x_end"]]), float(r[C["y_end"]]), float(r[C["v_end"]]), a_lat, float(r[C["steer"]]),
                                    bool(r[C["blinker"]] > 0.5), lead, lead_d, cfg)
    why.append(w)
    a_t = float(r[C["a_target"]]) if np.isfinite(r[C["a_target"]]) else 0.0
    out, _ = m.update(v, d_stop, lead, lead_d, True, True, bool(r[C["gas"]] > 0.5), bool(r[C["dec_blended"]] > 0.5),
                      a_t, False, d_early=d_early)
    acting[i] = m.state == sa.ACTING
    early_src[i] = acting[i] and m._source() == "early"
    a_out[i] = m.a_cmd if (acting[i] and m.a_cmd is not None) else np.nan  # Stop Assist's own request only
  return acting, early_src, a_out, why


MERGE_GAP_S = 2.0      # braking episodes this close together count as one
STOP_AFTER_S = 5.0     # an episode is "for a stop" if the car stops while it runs or within this after it ends
AT_STOP_S = 1.0        # a stop is credited only if Stop Assist was braking within this before the stop


def episodes(acting):
  """(start, end) index pairs of braking episodes, merging ones separated by short gaps."""
  out = []
  k, n = 0, len(acting)
  gap = int(MERGE_GAP_S / DT)
  while k < n:
    if not acting[k]:
      k += 1
      continue
    s0 = k
    while k < n and acting[k]:
      k += 1
    if out and s0 - out[-1][1] <= gap:
      out[-1] = (out[-1][0], k)
    else:
      out.append((s0, k))
  return out


def evaluate(routes, stops, cfg, stop_after=None):
  stop_after = STOP_AFTER_S if stop_after is None else stop_after
  res = {"stops": [], "false": [], "drive_h": 0.0}
  per_route = {}
  for r, a in routes.items():
    acting, early_src, a_out, why = run_route(a, cfg)
    eps = episodes(acting)
    per_route[r] = (acting, early_src, a_out, eps)
    t, v = a[:, C["t"]], a[:, C["v_ego"]]
    res["drive_h"] += float(np.sum(v > 5.0)) * DT / 3600.0
    for k, end in eps:
      if v[k] < 3.0:
        continue
      j = int(np.searchsorted(t, t[end - 1] + stop_after))
      if not np.any(v[k:j] < 0.5):
        res["false"].append({"route": r, "t": float(t[k]), "v": float(v[k]), "dur": float((end - k) * DT),
                             "early": bool(early_src[k]), "min_a": float(np.nanmin(a_out[k:end]))})
  for e in stops:
    if (e.get("lead_at_stop") or {}).get("status") or e["v_max"] <= 5.0:
      continue
    a = routes[e["route"]]
    acting, early_src, _, eps = per_route[e["route"]]
    t, v = a[:, C["t"]], a[:, C["v_ego"]]
    k_stop = int(np.searchsorted(t, e["t"]))
    item = {"route": e["route"], "t": e["t"], "v_max": e["v_max"], "first_brake_rel": e.get("first_brake_rel")}
    # the episode that was running when the car came to a stop (or ended just before it)
    run = [(k, end) for k, end in eps if k < k_stop and t[min(end, len(t)) - 1] >= e["t"] - AT_STOP_S]
    if run:
      k = run[-1][0]
      item.update({"lead_s": float(e["t"] - t[k]), "v_at_start": float(v[k]), "early": bool(early_src[k])})
      fb = e.get("first_brake_rel")
      item["before_driver"] = fb is None or (t[k] - e["t"]) < fb
    res["stops"].append(item)
  return res


def summary(res):
  st = res["stops"]
  caught = [s for s in st if "lead_s" in s]
  fl = res["false"]
  out = {
    "no_lead_stops": len(st), "caught": len(caught),
    "before_driver_brake": sum(1 for s in caught if s["before_driver"]),
    "median_lead_s": round(float(np.median([s["lead_s"] for s in caught])), 1) if caught else None,
    "early_first": sum(1 for s in caught if s["early"]),
    "false_n": len(fl), "false_per_h": round(len(fl) / max(res["drive_h"], 1e-6), 1),
    "false_early": sum(1 for f in fl if f["early"]),
    "false_worst_a": round(min([f["min_a"] for f in fl]), 2) if fl else None,
    "false_early_worst_a": round(min([f["min_a"] for f in fl if f["early"]]), 2) if any(f["early"] for f in fl) else None,
    "false_s_total": round(sum(f["dur"] for f in fl), 1),
    "drive_h_v5": round(res["drive_h"], 2),
  }
  return out


def make_cfg(early, **kw):
  cfg = sa.Config().apply(dict(USER_TUNE, StopAssistEarly=early))
  for k, v in kw.items():
    setattr(cfg, k, v)
  return cfg


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sweep", action="store_true")
  ap.add_argument("--detail", action="store_true")
  args = ap.parse_args()
  routes, stops = load()
  print(f"{len(routes)} routes, {sum(len(a) for a in routes.values()) * DT / 3600:.2f} h recorded, {len(stops)} stops in range")
  base = evaluate(routes, stops, make_cfg(False))
  print("without early rule :", summary(base))
  early = evaluate(routes, stops, make_cfg(True))
  print("with early rule    :", summary(early))
  # open loop, the driver's own braking cuts episodes short, so a strict "false braking" count overstates;
  # the loose count (no stop within 20 s after the episode) understates. The truth is in between.
  for label, early_on in (("loose, without early", False), ("loose, with early   ", True)):
    s_ = summary(evaluate(routes, stops, make_cfg(early_on), stop_after=20.0))
    print(f"{label}: false/h {s_['false_per_h']} (early-sourced {s_['false_early']}, total {s_['false_s_total']} s)")
  if args.detail:
    for b, e in zip(base["stops"], early["stops"]):
      print(f"  {e['route']} v_max {e['v_max']:5.1f}  driver brake {e['first_brake_rel']}  "
            f"base lead {b.get('lead_s')}  early lead {e.get('lead_s')} early_src {e.get('early')}")
    for f in early["false"]:
      print("  false:", f)
  if args.sweep:
    grid = itertools.product([15.0, 30.0], [0.7, 1.0, 1.5], [10.0, 20.0], [90.0], [1.0, 0.5, 0.3])
    rows = []
    for steer, alat, yend, lead, vend in grid:
      cfg = make_cfg(True, early_steer_deg=steer, early_a_lat=alat, early_y_end=yend, early_lead_m=lead, early_v_end_frac=vend)
      s = summary(evaluate(routes, stops, cfg))
      rows.append((steer, alat, yend, lead, vend, s))
      print(f"steer {steer:4.0f} alat {alat:3.1f} y_end {yend:4.0f} lead {lead:4.0f} v_end {vend:3.1f} -> caught {s['caught']}/{s['no_lead_stops']} "
            f"early_first {s['early_first']} median_lead {s['median_lead_s']} s  false/h {s['false_per_h']} (early {s['false_early']})", flush=True)


if __name__ == "__main__":
  main()
