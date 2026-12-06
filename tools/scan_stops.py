#!/usr/bin/env python3
"""
Read-only scan of the drive logs on the comma (qlogs) for every stop event.

For each time the car comes to a stop after driving at speed, record what was
going on in the 25 s before and 12 s after: engaged or not, lead car or not,
driver brake/gas, the deceleration profile, the dynamic-experimental-control
(DEC) mode, and the longitudinal plan. Writes one JSON file.

Usage (on the device):
  cd /data/openpilot && PYTHONPATH=/data/openpilot nice -n 19 python3 scan_stops.py OUT.json [max_routes]
"""
import json
import os
import sys
import time

import numpy as np

from openpilot.tools.lib.logreader import LogReader

ROOT = "/data/media/0/realdata"
PRE_S = 25.0
POST_S = 12.0


def list_routes():
  routes = {}
  for name in os.listdir(ROOT):
    if "--" not in name:
      continue
    route, _, seg = name.rpartition("--")
    if not seg.isdigit():
      continue
    routes.setdefault(route, []).append(int(seg))
  return {r: sorted(s) for r, s in sorted(routes.items())}


class Series:
  def __init__(self, fields):
    self.t = []
    self.d = {f: [] for f in fields}

  def add(self, t, **kw):
    self.t.append(t)
    for k, v in kw.items():
      self.d[k].append(v)

  def finish(self):
    self.t = np.array(self.t, dtype=float)
    order = np.argsort(self.t, kind="stable")
    self.t = self.t[order]
    for k in self.d:
      arr = np.array(self.d[k])
      self.d[k] = arr[order] if len(arr) else arr

  def win(self, t0, t1):
    i0, i1 = np.searchsorted(self.t, [t0, t1])
    return slice(i0, i1)

  def last_before(self, t):
    i = np.searchsorted(self.t, t) - 1
    return i if i >= 0 else None


def read_route(route, segs):
  cs = Series(["v", "a", "standstill", "brake", "gas"])
  ss = Series(["enabled", "exp"])
  cc = Series(["long_active"])
  rs = Series(["status", "d_rel", "v_lead", "prob"])
  lp = Series(["a_target", "should_stop", "source", "has_lead"])
  sp = Series(["dec_blended", "dec_active", "sp_source"])
  meta = {}
  for seg in segs:
    path = os.path.join(ROOT, f"{route}--{seg}", "qlog.zst")
    if not os.path.exists(path):
      continue
    if "mtime" not in meta:
      meta["mtime"] = os.path.getmtime(path)
    try:
      msgs = list(LogReader(path))
    except Exception as e:  # truncated or corrupt segment
      meta.setdefault("errors", []).append(f"{seg}: {type(e).__name__}")
      continue
    for m in msgs:
      try:
        w = m.which()
      except Exception:
        continue
      t = m.logMonoTime * 1e-9
      if w == "carState":
        c = m.carState
        cs.add(t, v=c.vEgo, a=c.aEgo, standstill=c.standstill, brake=c.brakePressed, gas=c.gasPressed)
      elif w == "selfdriveState":
        s = m.selfdriveState
        ss.add(t, enabled=s.enabled, exp=s.experimentalMode)
      elif w == "carControl":
        cc.add(t, long_active=m.carControl.longActive)
      elif w == "radarState":
        l = m.radarState.leadOne
        rs.add(t, status=l.status, d_rel=l.dRel, v_lead=l.vLead, prob=l.modelProb)
      elif w == "longitudinalPlan":
        p = m.longitudinalPlan
        lp.add(t, a_target=p.aTarget, should_stop=p.shouldStop, source=str(p.longitudinalPlanSource), has_lead=p.hasLead)
      elif w == "longitudinalPlanSP":
        p = m.longitudinalPlanSP
        sp.add(t, dec_blended=(str(p.dec.state) == "blended"), dec_active=p.dec.active, sp_source=str(p.longitudinalPlanSource))
      elif w == "carParams" and "car" not in meta:
        cp = m.carParams
        meta["car"] = {
          "fingerprint": cp.carFingerprint,
          "op_long": cp.openpilotLongitudinalControl,
          "radar_unavailable": cp.radarUnavailable,
          "v_ego_stopping": cp.vEgoStopping,
          "v_ego_starting": cp.vEgoStarting,
          "stop_accel": cp.stopAccel,
          "stopping_decel_rate": cp.stoppingDecelRate,
          "start_accel": cp.startAccel,
          "starting_state": cp.startingState,
          "long_actuator_delay": cp.longitudinalActuatorDelay,
          "kp": list(cp.longitudinalTuning.kpV), "ki": list(cp.longitudinalTuning.kiV),
        }
  for s in (cs, ss, cc, rs, lp, sp):
    s.finish()
  return cs, ss, cc, rs, lp, sp, meta


def frac(arr):
  return float(np.mean(arr)) if len(arr) else None


def analyze_route(route, segs):
  cs, ss, cc, rs, lp, sp, meta = read_route(route, segs)
  events = []
  if len(cs.t) < 50:
    return meta, events, 0.0, 0.0
  v = cs.d["v"].astype(float)
  t = cs.t
  dt = np.diff(t, prepend=t[0])
  dt = np.clip(dt, 0, 0.5)
  drive_s = float(np.sum(dt))
  ssl_all = ss.d["enabled"].astype(float) if len(ss.t) else np.array([])
  engaged_s = float(np.mean(ssl_all) * drive_s) if len(ssl_all) else 0.0

  stopped = v < 0.3
  falls = np.nonzero(stopped[1:] & ~stopped[:-1])[0] + 1
  last_ts = -1e9
  for i in falls:
    ts = t[i]
    if ts - last_ts < 5.0:
      continue
    pre = cs.win(ts - PRE_S, ts)
    if pre.stop - pre.start < 20:
      continue
    v_pre = v[pre]
    if v_pre.max() < 4.0:
      continue
    last_ts = ts
    t_pre = t[pre]
    a_pre = cs.d["a"][pre].astype(float)

    # braking onset: last time the speed was within 0.5 m/s of the approach maximum
    i_on = int(np.nonzero(v_pre >= v_pre.max() - 0.5)[0][-1])
    t_on = t_pre[i_on]
    seg_dt = np.clip(np.diff(t_pre[i_on:], prepend=t_pre[i_on]), 0, 0.5)
    dist = float(np.sum(v_pre[i_on:] * seg_dt))
    v_on = float(v_pre[i_on])
    k = 5
    a_s = np.convolve(a_pre, np.ones(k) / k, mode="same") if len(a_pre) >= k else a_pre
    a_peak = float(a_s[i_on:].min()) if len(a_s[i_on:]) else None
    last2 = cs.win(ts - 2.0, ts)
    last1 = cs.win(ts - 1.0, ts)

    e8 = ss.win(ts - 8.0, ts - 0.5)
    c8 = cc.win(ts - 8.0, ts - 0.5)
    c20 = cc.win(ts - 20.0, ts)
    r8 = rs.win(ts - 8.0, ts)
    r3 = rs.win(ts - 3.0, ts + 0.5)
    b10 = cs.win(ts - 12.0, ts + 0.3)

    brake = cs.d["brake"][b10]
    gas = cs.d["gas"][b10]
    t_b = t[b10]
    first_brake_rel = float(t_b[np.nonzero(brake)[0][0]] - ts) if brake.any() else None
    v_b = v[b10]
    v_at_first_brake = float(v_b[np.nonzero(brake)[0][0]]) if brake.any() else None

    # long active timeline: did it drop before the stop (driver took over)?
    la = cc.d["long_active"][c20].astype(bool) if len(cc.t) else np.array([], dtype=bool)
    la_t = cc.t[c20] - ts if len(cc.t) else np.array([])
    la_drop_rel = None
    if len(la) and la.any() and not la[-1]:
      la_drop_rel = float(la_t[np.nonzero(la)[0][-1]])

    il = rs.last_before(ts + 0.2)
    lead_at_stop = None
    if il is not None:
      lead_at_stop = {"status": bool(rs.d["status"][il]), "d_rel": float(rs.d["d_rel"][il]),
                      "v_lead": float(rs.d["v_lead"][il]), "prob": float(rs.d["prob"][il])}

    # after the stop
    post = cs.win(ts, ts + POST_S)
    v_post = v[post]
    t_post = t[post]
    moving = np.nonzero(v_post > 0.5)[0]
    stop_dur = float(t_post[moving[0]] - ts) if len(moving) else None
    gas_post = cs.d["gas"][post]
    brake_post = cs.d["brake"][post]
    post_dt = np.clip(np.diff(t_post, prepend=t_post[0] if len(t_post) else 0), 0, 0.5)
    creep_dist_6s = float(np.sum((v_post * post_dt)[t_post < ts + 6.0])) if len(t_post) else None

    def series(S, keys, t0, t1, step=1):
      w = S.win(t0, t1)
      out = {"t": [round(float(x - ts), 2) for x in S.t[w][::step]]}
      for kk in keys:
        vals = S.d[kk][w][::step]
        out[kk] = [x if isinstance(x, str) else (bool(x) if isinstance(x, (bool, np.bool_)) else round(float(x), 3)) for x in vals.tolist()]
      return out

    ev = {
      "route": route, "t": round(float(ts), 2),
      "wall": meta.get("mtime"),
      "v_max": round(float(v_pre.max()), 2),
      "v_on": round(v_on, 2), "t_on_rel": round(float(t_on - ts), 2), "dist": round(dist, 1),
      "a_const": round(v_on ** 2 / (2 * dist), 3) if dist > 0.5 else None,
      "a_peak": a_peak,
      "a_last2": frac(cs.d["a"][last2].astype(float)),
      "a_last1": frac(cs.d["a"][last1].astype(float)),
      "engaged8": frac(ss.d["enabled"][e8].astype(float)) if len(ss.t) else None,
      "exp8": frac(ss.d["exp"][e8].astype(float)) if len(ss.t) else None,
      "long_active8": frac(cc.d["long_active"][c8].astype(float)) if len(cc.t) else None,
      "long_active_drop_rel": la_drop_rel,
      "lead_frac8": frac(rs.d["status"][r8].astype(float)) if len(rs.t) else None,
      "lead_frac3": frac(rs.d["status"][r3].astype(float)) if len(rs.t) else None,
      "lead_at_stop": lead_at_stop,
      "brake_pre": bool(brake.any()), "first_brake_rel": first_brake_rel, "v_at_first_brake": v_at_first_brake,
      "gas_pre": bool(gas.any()),
      "stop_dur": stop_dur,
      "gas_post": bool(gas_post.any()), "brake_post": bool(brake_post.any()),
      "creep_dist_6s": creep_dist_6s,
      "cs": series(cs, ["v", "a", "brake", "gas"], ts - PRE_S, ts + POST_S, step=2),
      "rs": series(rs, ["status", "d_rel", "v_lead"], ts - PRE_S, ts + POST_S),
      "lp": series(lp, ["a_target", "should_stop", "source"], ts - PRE_S, ts + POST_S),
      "sp": series(sp, ["dec_blended", "dec_active", "sp_source"], ts - PRE_S, ts + POST_S),
      "la": series(cc, ["long_active"], ts - PRE_S, ts + POST_S, step=2),
    }
    events.append(ev)
  return meta, events, drive_s, engaged_s


def main():
  out_path = sys.argv[1]
  max_routes = int(sys.argv[2]) if len(sys.argv) > 2 else None
  routes = list_routes()
  names = list(routes)
  if max_routes:
    names = names[-max_routes:]
  result = {"routes": {}, "events": []}
  t0 = time.time()
  for n, route in enumerate(names):
    try:
      meta, events, drive_s, engaged_s = analyze_route(route, routes[route])
    except Exception as e:
      result["routes"][route] = {"error": f"{type(e).__name__}: {e}"}
      continue
    meta.update({"segments": len(routes[route]), "drive_s": round(drive_s, 1), "engaged_s": round(engaged_s, 1), "stops": len(events)})
    result["routes"][route] = meta
    result["events"].extend(events)
    print(f"[{n + 1}/{len(names)}] {route} segs={len(routes[route])} stops={len(events)} elapsed={time.time() - t0:.0f}s", flush=True)
    with open(out_path + ".tmp", "w") as f:
      json.dump(result, f)
    os.replace(out_path + ".tmp", out_path)
  print("done", len(result["events"]), "events", flush=True)


if __name__ == "__main__":
  main()
