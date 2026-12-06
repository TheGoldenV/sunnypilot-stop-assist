#!/usr/bin/env python3
"""
Sandbox test of the patched longitudinal planner, run ON the comma.

Safe to run while openpilot is running:
  - opens no messaging sockets (messages are built in memory and passed to the planner directly)
  - uses an isolated params store (OPENPILOT_PREFIX), so the car's settings are not touched
  - loads the patched planner from this folder, not from /data/openpilot

It runs the real planner code (MPC, dynamic experimental control, sunnypilot extensions) in closed
loop against a simple car model and a synthetic driving-model plan.

Usage: cd /data/openpilot && PYTHONPATH=/data/openpilot python3 /data/longtune/test/sim_test.py   (needs a comma or a full sunnypilot checkout)
"""
import importlib.util
import json
import os
import sys
import time

PREFIX = "longtune_test"
os.environ["OPENPILOT_PREFIX"] = PREFIX
HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = os.path.join(HERE, "tune_test.json")
os.environ["LONGTUNE_TUNE"] = TUNE
os.environ["LONGTUNE_STATE"] = os.path.join(HERE, "state_test.json")

import numpy as np  # noqa: E402

from cereal import car, custom, log  # noqa: E402
import cereal.messaging as messaging  # noqa: E402
from openpilot.common.params import Params  # noqa: E402
from openpilot.common.realtime import DT_MDL  # noqa: E402
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState  # noqa: E402
from openpilot.selfdrive.modeld.constants import ModelConstants  # noqa: E402
from openpilot.selfdrive.controls.radard import _LEAD_ACCEL_TAU  # noqa: E402

T_IDXS = np.array(ModelConstants.T_IDXS)
REAL_PARAMS = "/data/params/d"


def load_patched():
  spec = importlib.util.spec_from_file_location("lt_patched_planner", os.path.join(HERE, "..", "patch", "longitudinal_planner.py"))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod.LongitudinalPlanner


def load_stock():
  # the baseline is the stored stock planner, not /data/openpilot's file (which is the hooked one once installed)
  path = os.path.join(HERE, "..", "patch", "longitudinal_planner.py.stock")
  if "longtune stop assist hook" in open(path).read():
    raise SystemExit("stock copy contains the hook")
  import importlib.machinery
  spec = importlib.util.spec_from_file_location("lt_stock_planner", path,
                                                loader=importlib.machinery.SourceFileLoader("lt_stock_planner", path))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod.LongitudinalPlanner


StockPlanner = load_stock()


def car_params():
  with open(os.path.join(REAL_PARAMS, "CarParamsPersistent"), "rb") as f:
    CP = messaging.log_from_bytes(f.read(), car.CarParams)
  with open(os.path.join(REAL_PARAMS, "CarParamsSPPersistent"), "rb") as f:
    CP_SP = messaging.log_from_bytes(f.read(), custom.CarParamsSP)
  return CP, CP_SP


def write_tune(**kw):
  with open(TUNE, "w") as f:
    json.dump(kw, f)
  # make sure the mtime changes between scenarios
  os.utime(TUNE, (time.time(), time.time() + write_tune.n))
  write_tune.n += 1


write_tune.n = 1


class Scenario:
  """Synthetic world: an optional stop line, an optional lead, and how the 'driving model' behaves."""

  def __init__(self, v0=13.9, stop_at=None, see_stop_s=6.0, soft=0.5, flicker=0.0, green_at=None,
               lead_at=None, lead_speed=4.0, gas_at=None, model_bias_m=0.0, duration=30.0, dec=True, v_cruise=None, seed=1,
               early_s=0.0, lead_gap0=25.0):
    self.v0 = v0
    self.stop_at = stop_at          # world position of the stop line, m
    self.see_stop_s = see_stop_s    # model starts planning the stop this many seconds (at current speed) ahead
    self.soft = soft                # model's own accel request as a fraction of what a steady stop needs
    self.flicker = flicker          # fraction of frames where the model's plan flips back to "go"
    self.green_at = green_at        # time when the light turns green (model stops planning a stop)
    self.lead_at = lead_at          # time when a slower lead appears 25 m ahead
    self.lead_speed = lead_speed
    self.gas_at = gas_at            # time when the driver presses the gas for 1 s
    self.model_bias_m = model_bias_m
    self.duration = duration
    self.dec = dec
    self.v_cruise = v_cruise or v0
    self.rng = np.random.RandomState(seed)
    self.early_s = early_s          # before the full stop shows, the plan slows to 0.3 x speed this many seconds earlier
    self.lead_gap0 = lead_gap0      # where the lead appears, m ahead


class Sim:
  def __init__(self, planner_cls, CP, CP_SP, sc: Scenario, lag=0.0):
    self.sc = sc
    self.planner = planner_cls(CP, CP_SP, init_v=sc.v0)
    self.dist = 0.0
    self.speed = sc.v0
    self.accel = 0.0
    self.a_model = 0.0
    self.t = 0.0
    self.lag = lag
    self.lead_d = None
    self.rows = []

  def model_plan(self):
    sc, v, s = self.sc, self.speed, self.dist
    stop = None
    slowing = False
    if sc.stop_at is not None and (sc.green_at is None or self.t < sc.green_at):
      d = sc.stop_at + sc.model_bias_m - s
      if d < max(v, 3.0) * sc.see_stop_s and self.sc.rng.rand() >= sc.flicker:
        stop = max(d, 0.0)
      elif sc.early_s > 0 and d < max(v, 3.0) * (sc.see_stop_s + sc.early_s):
        slowing = True
    if slowing:
      # slowing for something ahead without a full stop yet: speed falls to 0.3 x v over the 10 s plan
      a = 0.7 * v / 10.0
      vs = np.maximum(v - a * T_IDXS, 0.0)
      xs = v * T_IDXS - 0.5 * a * T_IDXS * T_IDXS
      a_req = -0.3
    elif stop is None:
      vs = np.full(len(T_IDXS), v + 0.5)
      vs[0] = v
      xs = (v + 0.5) * T_IDXS
      a_req = self.accel + 0.1
    else:
      a = v * v / (2 * max(stop, 0.5))
      vs = np.maximum(v - a * T_IDXS, 0.0)
      t_stop = v / max(a, 1e-3)
      tt = np.minimum(T_IDXS, t_stop)
      xs = v * tt - 0.5 * a * tt * tt
      a_req = -sc.soft * a
    # the real model's accel output is smoothed
    self.a_model += 0.15 * (a_req - self.a_model)
    return xs, vs, self.a_model

  def step(self):
    sc = self.sc
    radar = messaging.new_message('radarState')
    control = messaging.new_message('controlsState')
    ss = messaging.new_message('selfdriveState')
    car_state = messaging.new_message('carState')
    lp = messaging.new_message('liveParameters')
    car_control = messaging.new_message('carControl')
    model = messaging.new_message('modelV2')
    car_state_sp = messaging.new_message('carStateSP')
    live_map_data_sp = messaging.new_message('liveMapDataSP')
    gps_data = messaging.new_message('gpsLocation')
    gps_ext = messaging.new_message('gpsLocationExternal')
    ss_sp = messaging.new_message('selfdriveStateSP')

    # lead
    if sc.lead_at is not None and self.t >= sc.lead_at:
      if self.lead_d is None:
        self.lead_d = self.dist + sc.lead_gap0
      v_lead = sc.lead_speed
      self.lead_d += v_lead * DT_MDL
      d_rel, status, prob = self.lead_d - self.dist, True, 1.0
    else:
      d_rel, v_lead, status, prob = 200.0, 0.0, False, 0.0
    lead = log.RadarState.LeadData.new_message()
    lead.dRel, lead.vRel, lead.vLead, lead.vLeadK = float(d_rel), float(v_lead - self.speed), float(v_lead), float(v_lead)
    lead.aLeadK, lead.aLeadTau, lead.status, lead.modelProb = 0.0, float(_LEAD_ACCEL_TAU), status, float(prob)
    radar.radarState.leadOne = lead
    radar.radarState.leadTwo = lead

    xs, vs, a_model = self.model_plan()
    zeros = [0.0] * len(T_IDXS)
    for name, arr in (("position", xs), ("velocity", vs), ("acceleration", zeros), ("orientation", zeros), ("orientationRate", zeros)):
      d = log.XYZTData.new_message()
      d.x = [float(x) for x in arr]
      d.y = zeros
      d.z = zeros
      d.t = [float(x) for x in T_IDXS]
      setattr(model.modelV2, name, d)
    model.modelV2.action.desiredAcceleration = float(a_model)
    model.modelV2.action.shouldStop = bool(self.speed < 0.3 and a_model < 0.1)
    model.modelV2.meta.disengagePredictions.gasPressProbs = [1.0] * 6

    gas = sc.gas_at is not None and sc.gas_at <= self.t < sc.gas_at + 1.0
    control.controlsState.longControlState = LongCtrlState.pid
    ss.selfdriveState.experimentalMode = True
    ss.selfdriveState.enabled = True
    ss.selfdriveState.personality = 1
    car_state.carState.vEgo = float(self.speed)
    car_state.carState.aEgo = float(self.accel)
    car_state.carState.standstill = bool(self.speed < 0.01)
    car_state.carState.vCruise = float(sc.v_cruise * 3.6)
    car_state.carState.vCruiseCluster = float(sc.v_cruise * 3.6)
    car_state.carState.gasPressed = bool(gas)
    car_control.carControl.orientationNED = [0., 0., 0.]
    car_control.carControl.longActive = True
    car_control.carControl.enabled = True

    sm = {'radarState': radar.radarState, 'carState': car_state.carState, 'carControl': car_control.carControl,
          'controlsState': control.controlsState, 'selfdriveState': ss.selfdriveState, 'liveParameters': lp.liveParameters,
          'modelV2': model.modelV2, 'carStateSP': car_state_sp.carStateSP, 'liveMapDataSP': live_map_data_sp.liveMapDataSP,
          'gpsLocation': gps_data.gpsLocation, 'gpsLocationExternal': gps_ext.gpsLocationExternal,
          'selfdriveStateSP': ss_sp.selfdriveStateSP}
    t0 = time.perf_counter()
    self.planner.update(sm)
    dt_plan = time.perf_counter() - t0

    a_cmd = float(self.planner.output_a_target)
    if self.planner.output_should_stop:
      a_cmd = min(-0.5, a_cmd)
    if gas:
      a_cmd = max(a_cmd, 0.8)
    if self.lag > 0:
      self.accel += (DT_MDL / self.lag) * (a_cmd - self.accel)
    else:
      self.accel = a_cmd
    self.speed = max(0.0, self.speed + self.accel * DT_MDL)
    if self.speed <= 0:
      self.accel = 0.0
    self.dist += self.speed * DT_MDL
    self.t += DT_MDL
    lt = getattr(self.planner, "longtune", None)
    self.rows.append((self.t, self.dist, self.speed, self.accel, float(self.planner.output_a_target), bool(self.planner.output_should_stop),
                      self.planner.dec.mode(), lt.state if lt is not None else "-", dt_plan))

  def run(self):
    for _ in range(int(self.sc.duration / DT_MDL)):
      self.step()
    return self


def summarize(name, sim, stop_at=None):
  r = np.array([(a[0], a[1], a[2], a[3], a[4]) for a in sim.rows])
  states = [a[7] for a in sim.rows]
  modes = [a[6] for a in sim.rows]
  stopped = np.nonzero(r[:, 2] < 0.05)[0]
  out = {"name": name, "min_accel": round(float(r[:, 3].min()), 2), "final_speed": round(float(r[-1, 2]), 2),
         "final_dist": round(float(r[-1, 1]), 1)}
  if len(stopped):
    k = stopped[0]
    out["stop_t"] = round(float(r[k, 0]), 1)
    out["stop_pos"] = round(float(r[k, 1]), 1)
    if stop_at is not None:
      out["stop_minus_line"] = round(float(r[k, 1] - stop_at), 1)
  first_act = next((i for i, s in enumerate(states) if s == "acting"), None)
  if first_act is not None:
    out["assist_start_t"] = round(float(r[first_act, 0]), 1)
    out["assist_start_speed"] = round(float(r[first_act, 2]), 1)
    if stop_at is not None:
      out["assist_start_dist_to_line"] = round(float(stop_at - r[first_act, 1]), 1)
  first_bl = next((i for i, m in enumerate(modes) if m == "blended"), None)
  if first_bl is not None:
    out["dec_blended_t"] = round(float(r[first_bl, 0]), 1)
  jerk = np.abs(np.diff(r[:, 3])) / DT_MDL
  out["max_jerk"] = round(float(jerk.max()), 1)
  out["plan_ms_avg"] = round(float(np.mean([a[8] for a in sim.rows]) * 1000), 2)
  return out


def main():
  failures = []

  def check(cond, msg):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
      failures.append(msg)

  params = Params()
  params.put_bool("DynamicExperimentalControl", True)
  params.put_bool("ExperimentalMode", True)
  CP, CP_SP = car_params()
  print("car:", CP.carFingerprint, "radarUnavailable:", CP.radarUnavailable, "| params prefix:", PREFIX)
  Patched = load_patched()
  USER = dict(StopAssistEnabled=True, StopAssistStartDecel=1.3, StopAssistMaxDecel=2.5, StopAssistGapM=3.5,
              StopAssistConfirmS=0.7, StopAssistHoldS=2.5)

  # 1. disabled = identical to stock, frame by frame
  print("\n[1] hook installed but Stop Assist OFF must equal the stock planner exactly")
  write_tune(StopAssistEnabled=False)
  for label, kw in [("cruise", dict(duration=12.0)),
                    ("stop line, soft model", dict(stop_at=160.0, duration=28.0)),
                    ("stop line, flicker", dict(stop_at=160.0, flicker=0.5, duration=28.0)),
                    ("lead appears", dict(lead_at=3.0, duration=20.0))]:
    a = Sim(StockPlanner, CP, CP_SP, Scenario(**kw)).run()
    b = Sim(Patched, CP, CP_SP, Scenario(**kw)).run()
    da = max(abs(x[4] - y[4]) for x, y in zip(a.rows, b.rows))
    ds = sum(1 for x, y in zip(a.rows, b.rows) if x[5] != y[5])
    check(b.planner.longtune is not None, f"{label}: hook loaded")
    check(da == 0.0 and ds == 0, f"{label}: max accel-target difference {da:.6f}, shouldStop mismatches {ds}")
    print("   ", summarize("stock", a, kw.get("stop_at")))

  # 2. enabled: stop line with a soft, late model
  print("\n[2] Stop Assist ON: red light 160 m ahead at 50 km/h, model asks for half the braking it needs")
  write_tune(StopAssistEnabled=True, StopAssistStartDecel=0.8, StopAssistMaxDecel=2.5, StopAssistGapM=0.0)
  base = Sim(StockPlanner, CP, CP_SP, Scenario(stop_at=160.0, duration=30.0)).run()
  on = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, duration=30.0)).run()
  sb, so = summarize("stock", base, 160.0), summarize("assist", on, 160.0)
  print("   ", sb)
  print("   ", so)
  check("stop_pos" in so and abs(so["stop_minus_line"]) <= 3.0, f"assist stops within 3 m of the line ({so.get('stop_minus_line')})")
  check(so["min_accel"] >= -2.6, f"assist peak braking within the cap ({so['min_accel']})")
  first = next(i for i, a in enumerate(on.rows) if a[7] == "acting")
  check(all(abs(x[4] - y[4]) < 1e-9 for x, y in zip(base.rows[:first], on.rows[:first])), "identical to stock until Stop Assist first acts")
  check(all(y[4] <= x[4] + 1e-6 for x, y in zip(base.rows[first:first + 1], on.rows[first:first + 1])), "its first action only lowers the target")

  print("\n[2b] same with a 0.3 s actuator lag")
  on_lag = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, duration=30.0), lag=0.3).run()
  sl = summarize("assist+lag", on_lag, 160.0)
  print("   ", sl)
  check("stop_pos" in sl and -3.0 <= sl["stop_minus_line"] <= 4.0, f"with lag stops near the line ({sl.get('stop_minus_line')})")

  print("\n[2c] gap setting: stop 5 m before the model's stop point")
  write_tune(StopAssistEnabled=True, StopAssistGapM=5.0)
  g = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, duration=30.0)).run()
  sg = summarize("assist gap 5", g, 160.0)
  print("   ", sg)
  check("stop_pos" in sg and -8.0 <= sg["stop_minus_line"] <= -2.0, f"stops about 5 m short of the line ({sg.get('stop_minus_line')})")

  # 3. flicker
  print("\n[3] model plan flips back to 'go' on half the frames")
  write_tune(StopAssistEnabled=True)
  bf = Sim(StockPlanner, CP, CP_SP, Scenario(stop_at=160.0, flicker=0.5, duration=30.0)).run()
  f = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, flicker=0.5, duration=30.0)).run()
  sbf, sf = summarize("stock", bf, 160.0), summarize("assist", f, 160.0)
  print("   ", sbf)
  print("   ", sf)
  check("stop_pos" in sf and abs(sf["stop_minus_line"]) <= 4.0, f"assist still stops near the line ({sf.get('stop_minus_line')})")

  # 4. light turns green during the approach
  print("\n[4] light turns green 3 s after braking starts: must release and drive on")
  gr = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, green_at=8.0, duration=30.0)).run()
  sgr = summarize("assist", gr, 160.0)
  print("   ", sgr)
  rel = next((a[0] for a in gr.rows if a[0] > 8.0 and a[7] != "acting"), None)
  check(rel is not None and rel - 8.0 <= 2.0, f"released {None if rel is None else round(rel - 8.0, 2)} s after green")
  rel_rows = [a for a in gr.rows if 8.0 < a[0] < 13.0]
  rel_jerk = max(abs(y[3] - x[3]) / DT_MDL for x, y in zip(rel_rows, rel_rows[1:]))
  check(rel_jerk <= 4.0, f"braking is let go smoothly after the release (max jerk {rel_jerk:.1f} m/s3)")
  check(sgr["final_dist"] > 200.0 and sgr["final_speed"] > 5.0, f"drove on past the line (dist {sgr['final_dist']}, speed {sgr['final_speed']})")

  # 5. a lead car appears before the stop point
  print("\n[5] a slower car appears 25 m ahead during the approach: normal following must take over")
  ld = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, lead_at=7.5, lead_speed=3.0, duration=13.0)).run()
  st_after = [a[7] for a in ld.rows if 8.6 < a[0] < 12.0]
  check("acting" not in st_after and "hold" not in st_after, f"Stop Assist stays out while the lead is before the stop point (states: {sorted(set(st_after))})")
  check(any(a[7] == "acting" for a in ld.rows if a[0] < 7.5), "it was braking before the lead appeared")
  print("   ", summarize("assist", ld))

  # 6. gas press
  print("\n[6] driver presses the gas while Stop Assist is braking: must let go at once")
  gs = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, gas_at=7.0, duration=10.0)).run()
  during = [a[7] for a in gs.rows if 7.05 <= a[0] < 8.0]
  check(all(s == "idle" for s in during), f"idle during the gas press (states seen: {sorted(set(during))})")

  # 7. errors inside the module must not take the planner down
  print("\n[7] an error inside Stop Assist must leave the planner running stock")
  e = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, duration=6.0))
  for _ in range(40):
    e.step()

  def boom(*a, **k):
    raise RuntimeError("injected failure")
  e.planner.longtune.update_from_sm = boom
  try:
    for _ in range(40):
      e.step()
    check(e.planner.longtune is None, "hook disabled itself after the error, planner kept running")
  except Exception as ex:
    check(False, f"planner raised: {ex!r}")

  print("\n[8] missing module must leave the planner running stock")
  saved = sys.modules.pop("stop_assist", None)
  sys.modules["stop_assist"] = None  # makes 'from stop_assist import ...' fail
  try:
    m = Sim(Patched, CP, CP_SP, Scenario(duration=2.0)).run()
    check(m.planner.longtune is None, "planner constructed and ran without the module")
  except Exception as ex:
    check(False, f"planner raised: {ex!r}")
  finally:
    del sys.modules["stop_assist"]
    if saved is not None:
      sys.modules["stop_assist"] = saved

  # 10. early red-light rule in closed loop
  print("\n[10] early rule: the plan slows (no full stop yet) 6 s before the stop shows")
  write_tune(**dict(USER, StopAssistEarly=False))
  ne = Sim(Patched, CP, CP_SP, Scenario(stop_at=200.0, early_s=6.0, duration=35.0)).run()
  write_tune(**dict(USER, StopAssistEarly=True))
  ye = Sim(Patched, CP, CP_SP, Scenario(stop_at=200.0, early_s=6.0, duration=35.0)).run()
  sne, sye = summarize("assist, early off", ne, 200.0), summarize("assist, early on", ye, 200.0)
  print("   ", sne)
  print("   ", sye)
  check(sye.get("assist_start_dist_to_line", 0) > sne.get("assist_start_dist_to_line", 0) + 10,
        f"early rule starts braking further from the line ({sye.get('assist_start_dist_to_line')} m vs {sne.get('assist_start_dist_to_line')} m)")
  pre = [a for a in ye.rows if (200.0 - a[1]) >= max(a[2], 3.0) * 6.0]
  pre_acting = [a for a in pre if a[7] == "acting"]
  check(len(pre_acting) > 0 and min(a[4] for a in pre_acting) >= -0.70,
        f"while only the early rule sees it, braking stays near 0.65 (min {min([a[4] for a in pre_acting] or [0]):.2f})")
  check("stop_pos" in sye and -6.0 <= sye["stop_minus_line"] <= 1.0, f"still stops at the line ({sye.get('stop_minus_line')})")
  write_tune(**dict(USER, StopAssistEarly=True))
  bend = Sim(Patched, CP, CP_SP, Scenario(stop_at=200.0, early_s=6.0, lead_at=0.0, lead_speed=13.9, lead_gap0=70.0, duration=8.0)).run()
  check(all(a[7] != "acting" for a in bend.rows), "early rule held back by a car 70 m ahead")

  # 11. following distance
  print("\n[11] own following gap and stop distance (real MPC)")

  def gap_after(planner_cls, **kw):
    sim = Sim(planner_cls, CP, CP_SP, Scenario(**kw)).run()
    return round(sim.lead_d - sim.dist, 2), sim
  write_tune(StopAssistEnabled=False, FollowTuneEnabled=False)
  g_stock, _ = gap_after(StockPlanner, v0=10.0, v_cruise=16.0, lead_at=0.0, lead_speed=10.0, duration=45.0)
  g_off, _ = gap_after(Patched, v0=10.0, v_cruise=16.0, lead_at=0.0, lead_speed=10.0, duration=45.0)
  check(g_off == g_stock, f"tuning off: same gap as stock behind a car at 36 km/h ({g_off} m vs {g_stock} m)")
  write_tune(StopAssistEnabled=False, FollowTuneEnabled=True, FollowGapS=1.1, StopDistanceM=4.5)
  g_on, sim_on = gap_after(Patched, v0=10.0, v_cruise=16.0, lead_at=0.0, lead_speed=10.0, duration=45.0)
  print(f"    gap at 36 km/h: stock {g_stock} m, tuned {g_on} m (expected about {1.1 * 10 + 4.5:.1f})")
  check(abs(g_on - (1.1 * 10.0 + 4.5)) < 1.5 and g_stock > g_on + 3.0, f"1.1 s + 4.5 m gives about 15.5 m at 36 km/h ({g_on} m)")
  check(abs(float(sim_on.planner.mpc.params[0, 4]) - 1.1) < 1e-9, "the MPC used t_follow 1.1")
  g_stock2, _ = gap_after(StockPlanner, v0=10.0, v_cruise=16.0, lead_at=0.0, lead_speed=10.0, duration=45.0)
  check(g_stock2 == g_stock, "a stock planner in the same process is not affected")
  s_stock, _ = gap_after(StockPlanner, v0=6.0, lead_at=0.0, lead_speed=0.0, lead_gap0=40.0, duration=25.0)
  s_on, _ = gap_after(Patched, v0=6.0, lead_at=0.0, lead_speed=0.0, lead_gap0=40.0, duration=25.0)
  print(f"    stopped behind a parked car: stock {s_stock} m, tuned {s_on} m")
  check(abs(s_on - 4.5) < 1.0 and s_stock > s_on + 1.0, f"stops about 4.5 m behind a stopped car ({s_on} m, stock {s_stock} m)")
  e2 = Sim(Patched, CP, CP_SP, Scenario(v0=10.0, lead_at=0.0, lead_speed=10.0, duration=4.0))
  for _ in range(40):
    e2.step()

  def boom2(*a, **k):
    raise RuntimeError("injected failure")
  e2.planner.longtune.update_from_sm = boom2
  for _ in range(5):
    e2.step()
  check(e2.planner.longtune is None and abs(float(e2.planner.mpc.params[0, 4]) - 1.45) < 1e-9,
        f"after a Stop Assist error the MPC is back on the stock gap (t_follow {float(e2.planner.mpc.params[0, 4])})")

  # 9. cost
  print("\n[9] cost of the hook per planner frame (timed directly)")
  write_tune(StopAssistEnabled=True, StopAssistEarly=True, FollowTuneEnabled=True, FollowGapS=1.2)
  b = Sim(Patched, CP, CP_SP, Scenario(stop_at=160.0, early_s=6.0, duration=20.0))
  inner = b.planner.longtune.update_from_sm
  spent = []

  def timed(*a, **k):
    t0 = time.perf_counter()
    out = inner(*a, **k)
    spent.append(time.perf_counter() - t0)
    return out
  b.planner.longtune.update_from_sm = timed
  b.run()
  avg_ms, max_ms = np.mean(spent) * 1000, np.max(spent) * 1000
  plan_ms = np.mean([x[8] for x in b.rows]) * 1000
  print(f"    hook: avg {avg_ms:.3f} ms, worst {max_ms:.3f} ms; whole planner frame avg {plan_ms:.1f} ms (budget 50 ms)")
  check(avg_ms < 0.5 and max_ms < 5.0, f"hook costs {avg_ms:.3f} ms per frame on average (worst {max_ms:.2f} ms)")

  print("\nRESULT:", "ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())
