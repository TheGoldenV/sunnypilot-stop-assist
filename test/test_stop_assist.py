#!/usr/bin/env python3
"""
Unit tests for stop_assist.py that run on any PC (no openpilot needed).

  python test/test_stop_assist.py

Covers the early red-light rule (each veto), how Stop Assist brakes on early-only stop points,
and the following-distance override against a stand-in for openpilot's long_mpc module.
"""
import importlib.util
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("stop_assist", os.path.join(ROOT, "stop_assist.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

failed = []


def check(cond, msg):
  print(("PASS " if cond else "FAIL ") + msg)
  if not cond:
    failed.append(msg)


def cfg(**kw):
  c = sa.Config().apply(dict({"StopAssistEnabled": True, "StopAssistEarly": True, "StopAssistStartDecel": 1.3,
                              "StopAssistMaxDecel": 2.5, "StopAssistGapM": 3.5, "StopAssistConfirmS": 0.7,
                              "StopAssistHoldS": 2.5}, **kw))
  return c


# --- early rule ---------------------------------------------------------------
V = 14.0  # 50 km/h
good = dict(v_ego=V, x_end=80.0, y_end=2.0, v_end=3.0, a_lat_max=0.3, steer_deg=3.0, blinker=False, lead_status=False, lead_d=200.0)


def early(**over):
  args = dict(good, **over)
  return sa.early_candidate(args["v_ego"], args["x_end"], args["y_end"], args["v_end"], args["a_lat_max"], args["steer_deg"],
                            args["blinker"], args["lead_status"], args["lead_d"], cfg())


d, why = early()
check(why is None and abs(d - math.hypot(80.0, 2.0)) < 1e-9, f"fires on a straight road with a short, slowing plan (d={d})")
for label, over, expect in [
    ("early rule off", None, "off"),
    ("below 18 km/h", dict(v_ego=4.0, x_end=20.0, v_end=0.5), "slow"),
    ("path not short", dict(x_end=V * 7.8), "path long"),
    ("plan keeps half the speed", dict(v_end=0.6 * V), "not stopping"),
    ("blinker", dict(blinker=True), "blinker"),
    ("steering", dict(steer_deg=-25.0), "steering"),
    ("curve ahead", dict(a_lat_max=1.2), "curve"),
    ("path bends sideways", dict(y_end=-25.0), "path bends"),
    ("car within 90 m", dict(lead_status=True, lead_d=60.0), "lead"),
    ("NaN input", dict(x_end=float("nan")), "bad input")]:
  if over is None:
    c = cfg(StopAssistEarly=False)
    r = sa.early_candidate(*[good[k] for k in ("v_ego", "x_end", "y_end", "v_end", "a_lat_max", "steer_deg", "blinker", "lead_status", "lead_d")], c)
  else:
    r = early(**over)
  check(r[0] is None and r[1] == expect, f"veto: {label} -> {r[1]}")
r = early(lead_status=True, lead_d=120.0)
check(r[1] is None, "a car beyond 90 m does not veto")
r = early(lead_status=False, lead_d=30.0)
check(r[1] is None, "lead distance is ignored when no lead is detected")
check(sa.max_lateral_accel([0.0, 0.1, -0.2], [10.0, 10.0, 10.0]) == 2.0, "max lateral accel uses |yaw rate x speed|")


# --- braking on early-only stop points -----------------------------------------
def drive(m, v0, stop_line, frames, early_fn, model_fn=None, a_target=0.3):
  """Closed loop: the car follows Stop Assist's output exactly. Returns rows (v, s, a_out, state, source)."""
  v, s, rows = v0, 0.0, []
  for i in range(frames):
    d_line = stop_line - s
    d_early = early_fn(i, v, d_line)
    d_model = model_fn(i, v, d_line) if model_fn else None
    out, stop = m.update(v, d_model, False, 200.0, True, True, False, False, a_target, False, d_early=d_early)
    a = -1.0 if stop and out > -1.0 else out
    v = max(0.0, v + a * m.dt)
    s += v * m.dt
    rows.append((v, s, out, m.state, m._source(), m.a_cmd))
  return rows


m = sa.StopAssist(state_path=None, cfg=cfg())
rows = drive(m, 14.0, 120.0, 200, lambda i, v, d: d)
acting = [r for r in rows if r[3] == sa.ACTING]
check(len(acting) > 0, "acts on a steady early-only stop point")
check(all(r[4] == "early" for r in acting), "source reported as early")
check(min(r[5] for r in acting) >= -0.65 - 1e-9, f"early-only braking stays within 0.65 m/s2 (min {min(r[5] for r in acting):.3f})")

m = sa.StopAssist(state_path=None, cfg=cfg(StopAssistEarly=False))
rows = drive(m, 14.0, 120.0, 200, lambda i, v, d: d)
check(all(r[3] in (sa.IDLE,) for r in rows), "early candidates are ignored with the early rule off")

m = sa.StopAssist(state_path=None, cfg=cfg(StopAssistEnabled=False))
rows = drive(m, 14.0, 120.0, 200, lambda i, v, d: d)
check(all(r[3] == sa.IDLE and r[2] == 0.3 for r in rows), "nothing happens with Stop Assist off")

# early first, then the model's own stop point appears 40 m out: the full limit applies
m = sa.StopAssist(state_path=None, cfg=cfg(StopAssistEarlyDecel=0.3))
rows = drive(m, 14.0, 110.0, 400, lambda i, v, d: d, lambda i, v, d: d if d < 40.0 else None)
src = [r[4] for r in rows if r[3] == sa.ACTING]
check("early" in src and "model" in src and src.index("model") > src.index("early"), "hands over from early to the model's stop point")
model_rows = [r for r in rows if r[3] == sa.ACTING and r[4] == "model"]
check(min(r[5] for r in model_rows) < -0.31, f"after the hand-over braking may exceed the early limit (min {min(r[5] for r in model_rows):.2f})")
stopped = next((r for r in rows if r[0] < 0.05), None)
check(stopped is not None and 110.0 - 3.5 - 4.0 <= stopped[1] <= 110.0, f"stops before the line (at {None if stopped is None else round(stopped[1], 1)} m, line at 110, gap 3.5)")

# early candidate disappears (false alarm): must let go
m = sa.StopAssist(state_path=None, cfg=cfg())
rows = drive(m, 14.0, 100.0, 260, lambda i, v, d: d if i < 60 else None)
was = any(r[3] == sa.ACTING for r in rows[:60])
after = rows[60 + int(2.5 / 0.05) + 40:]
check(was and all(r[3] == sa.IDLE for r in after), "releases after the early candidate goes away (hold time + ramp)")
rel = rows[61:]
jerk = max(abs(b[2] - a[2]) / 0.05 for a, b in zip(rel, rel[1:]))
check(jerk <= sa.RELEASE_JERK + 1e-6, f"braking is let go at the release rate (max {jerk:.2f} m/s3)")
outs = [r[2] for r in rows]
check(all(o <= 0.3 + 1e-9 for o in outs), "never asks for more than the planner's own target")


# review finding: one stray model frame (rejected as an outlier) must not lift the early cap
m = sa.StopAssist(state_path=None, cfg=cfg())
rows = drive(m, 20.0, 400.0, 300, lambda i, v, d: 100.0, lambda i, v, d: 400.0 if i == 100 else None)
acting = [r for r in rows if r[3] == sa.ACTING]
check(len(acting) > 0 and min(r[5] for r in acting) >= -0.65 - 1e-9,
      f"a single far model frame does not lift the 0.65 cap (min {min([r[5] for r in acting] or [0]):.2f})")
check(all(r[4] != "model" for r in rows), "and the source stays 'early'")

# review finding: a closer model stop point alternating with far early points must still take over
m = sa.StopAssist(state_path=None, cfg=cfg())
seen = []


def alt_model(i, v, d):
  return (56.0 - 0.0 * i) if (i >= 60 and i % 2 == 0) else None


rows = drive(m, 14.0, 1000.0, 120, lambda i, v, d: 120.0, alt_model)
take = next((i for i, r in enumerate(rows) if i >= 60 and r[4] == "model"), None)
check(take is not None and take - 60 <= 8, f"model's closer stop point takes over within a few frames (frame {take})")

# with the early rule off nothing changes from the old tracker: model-only behaviour
m_new = sa.StopAssist(state_path=None, cfg=cfg(StopAssistEarly=False))
rows_new = drive(m_new, 14.0, 120.0, 400, lambda i, v, d: None, lambda i, v, d: d if (d < 80 and i % 3) else None)
stopped = next((r for r in rows_new if r[0] < 0.05), None)
check(stopped is not None and 120.0 - 3.5 - 4.0 <= stopped[1] <= 120.0, f"model-only stop still lands before the line ({None if stopped is None else round(stopped[1], 1)} m)")


# --- following distance override ---------------------------------------------
fake = types.ModuleType("fake_long_mpc")
fake.STOP_DISTANCE = 6.0
fake.get_T_FOLLOW = lambda personality=1: {0: 1.25, 1: 1.45, 2: 1.75}[personality]
fake.get_stopped_equivalence_factor = lambda v_lead: (v_lead ** 2) / 5.0


class FakeMpc:
  boom = False

  def update(self, radarstate, v_cruise, personality=1):
    # uses the module globals exactly like LongitudinalMpc.update
    self.t_follow = fake.get_T_FOLLOW(personality)
    self.obstacle = 20.0 + fake.get_stopped_equivalence_factor(5.0)
    if self.boom:
      raise RuntimeError("solver")


FakeMpc.__module__ = "fake_long_mpc"
sys.modules["fake_long_mpc"] = fake
planner = types.SimpleNamespace(mpc=FakeMpc())
other = types.SimpleNamespace(mpc=FakeMpc())   # a second planner without Stop Assist (stock)

m = sa.StopAssist(state_path=None, cfg=cfg())
check(m.attach(planner) is True, "attaches to a planner whose MPC module has the expected functions")


def frame(mm, p, personality=1):
  p.mpc.update(None, 10.0, personality)
  mm.update(10.0, None, False, 200.0, True, True, False, False, 0.0, False)
  return p.mpc.t_follow, p.mpc.obstacle


t, ob = frame(m, planner)
check(t == 1.45 and ob == 25.0, f"follow tuning off: stock values ({t}, {ob})")
m.cfg = cfg(FollowTuneEnabled=True, FollowGapS=1.1, StopDistanceM=4.5)
frame(m, planner)
t, ob = frame(m, planner, personality=2)
check(abs(t - 1.1) < 1e-9 and abs(ob - (25.0 + 1.5)) < 1e-9, f"follow tuning on: 1.1 s gap and lead obstacle moved 1.5 m out ({t}, {ob})")
other.mpc.update(None, 10.0, 1)
check(other.mpc.t_follow == 1.45 and other.mpc.obstacle == 25.0, "a planner without Stop Assist still gets stock values")
check(fake.get_T_FOLLOW(2) == 1.75 and fake.get_stopped_equivalence_factor(5.0) == 5.0, "calls outside an MPC update get stock values")
m.cfg = cfg(FollowTuneEnabled=True, FollowGapS=0.2, StopDistanceM=1.0)
frame(m, planner)
t, ob = frame(m, planner)
check(t == sa.FOLLOW_GAP_MIN and abs(ob - (25.0 + 6.0 - sa.STOP_DIST_MIN)) < 1e-9, f"values clamped to 1.0 s / 4 m even if set lower ({t}, {ob})")
m.cfg = cfg(FollowTuneEnabled=True, FollowGapS=1.1, StopDistanceM=4.5)
frame(m, planner)
planner.mpc.update(None, 10.0, 1)   # hook did not run in between: treat it as dead
planner.mpc.update(None, 10.0, 1)
check(planner.mpc.t_follow == 1.45 and planner.mpc.obstacle == 25.0, "when the hook stops running, the next MPC call is stock")
planner.mpc.boom = True
try:
  planner.mpc.update(None, 10.0, 1)
except RuntimeError:
  pass
planner.mpc.boom = False
check(sa._FOLLOW_CTX == [], "an exception inside the MPC leaves no override behind")
m2 = sa.StopAssist(state_path=None, cfg=cfg(FollowTuneEnabled=True, FollowGapS=1.1, StopDistanceM=4.5))
p2 = types.SimpleNamespace(mpc=FakeMpc())
m2.attach(p2)
frame(m2, p2)
t, ob = frame(m2, p2)
check(abs(t - 1.1) < 1e-9 and abs(ob - 26.5) < 1e-9 and not hasattr(fake.get_T_FOLLOW.longtune_orig, "longtune_orig")
      and not hasattr(fake.get_stopped_equivalence_factor.longtune_orig, "longtune_orig"),
      f"module wrapped once even with two attached planners (obstacle moved {ob - 25.0:.1f} m, not doubled)")
bad_mod = types.ModuleType("bad_mpc")
Bad = type("Bad", (), {"update": lambda self, *a: None})
Bad.__module__ = "bad_mpc"
sys.modules["bad_mpc"] = bad_mod
check(sa.StopAssist(state_path=None).attach(types.SimpleNamespace(mpc=Bad())) is False, "does not attach to an unknown MPC module")

c = sa.Config().apply({"FollowTuneEnabled": "yes", "FollowGapS": "nan", "StopDistanceM": 99})
check(c.follow_enabled is False and c.follow_gap_s == 1.45 and c.stop_distance_m == sa.STOP_DIST_MAX, "settings file values are type-checked and clamped")

print("\nRESULT:", "ALL PASSED" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
