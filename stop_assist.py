"""
Stop Assist: earlier, steadier braking for stops with no car ahead (red lights, stop signs).

Why: with Dynamic Experimental Control, sunnypilot only follows the driving model's braking
after an internal mode switch, and the model itself ramps its braking up late. On this car that
gives late, soft braking at red lights and the driver ends up braking hard.

What it does: every planner frame it looks at the driving model's speed plan. When the plan
reaches a stop at a consistent point ahead and no car is in between, it brakes on a steady
(constant-deceleration) profile to that point. It does not wait for the mode switch.

Early detection (optional, StopAssistEarly): StarPilot's red-light rule. When the model's 10 s
path is shorter than speed x 7.7 s, the model is slowing for something ahead, usually before its
plan contains a full stop. With no car within StopAssistEarlyLeadM, no blinker, little steering
and no curve ahead, that path end is treated as a provisional stop point and Stop Assist brakes
gently toward it (at most StopAssistEarlyDecel) until the model's own stop point appears.

Safety properties of the braking part:
  - It can only LOWER the planner's acceleration target and only SET shouldStop. The planner
    hook applies min() / or, so this part cannot add throttle or cancel a stop.
  - It is off unless StopAssistEnabled is true in the tune file, Experimental mode is on,
    openpilot longitudinal is active and the driver is not on the gas.
  - It releases when the model stops predicting the stop (light turned green), when a car
    appears before the stop point (normal following takes over), or on any gas press.

Following distance (optional, FollowTuneEnabled): replaces the personality's time gap and the
6 m standstill distance behind a car. Unlike the braking part this can make following closer,
so it is clamped (gap >= 1.0 s, standstill distance >= 4 m) and runs stock whenever it is off,
whenever the settings cannot be read, and whenever the hook stops running.

No openpilot imports: the same file is replayed offline against recorded drives.
"""

import json
import math
import os
import sys
import time
from collections import deque

TUNE_PATH = os.environ.get("LONGTUNE_TUNE", "/data/longtune/tune.json")
STATE_PATH = os.environ.get("LONGTUNE_STATE", "/dev/shm/longtune_state.json")

V_PLAN_STOP = 0.5        # m/s: model plan speed below this counts as stopped
V_MIN_START = 2.0        # m/s: do not start below this speed
V_STANDSTILL = 0.3       # m/s: hand over to the stopping state below this speed
D_FLOOR = 1.0            # m: never plan a stop closer than this
D_START_MIN = 3.0        # m: do not start braking for a stop point closer than this
TRACK_ALPHA = 0.25       # low-pass on the tracked stop point
JUMP_FRAMES = 3          # consecutive outliers needed before the stop point may jump
LEAD_BLOCK_S = 0.5       # a car before the stop point must be seen this long to suspend
LEAD_MARGIN_M = 8.0      # car counts as "before the stop point" if closer than stop + margin
VOTE_WINDOW_S = 1.5      # stop points seen within this window vote for a stop
HANDOVER_S = 0.5         # at standstill, hold until the model has owned the stop this long
HOLD_MAX_S = 6.0         # never hold a standstill longer than this on our own

IDLE, TRACKING, ACTING, HOLD, RELEASING = "idle", "tracking", "acting", "hold", "releasing"
RELEASE_JERK = 2.0       # m/s^3: how fast braking is let go after a release

# early detection (StarPilot's rule plus vetoes)
EARLY_TIME_S = 7.7       # path at 10 s shorter than speed x this = slowing for something ahead
EARLY_V_MIN = 5.0        # m/s: only above this speed (below it every path is short)

# following distance limits
FOLLOW_GAP_MIN, FOLLOW_GAP_MAX = 1.0, 2.5      # s
STOP_DIST_MIN, STOP_DIST_MAX = 4.0, 8.0        # m


def clamp(x, lo, hi):
  return lo if x < lo else hi if x > hi else x


def interp(x, x0, x1, y0, y1):
  if x <= x0:
    return y0
  if x >= x1:
    return y1
  return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def model_stop_distance(xs, vs, v_stop=V_PLAN_STOP):
  """Distance along the model plan where planned speed first drops below v_stop, or None."""
  n = min(len(xs), len(vs))
  for i in range(n):
    if vs[i] < v_stop:
      if i == 0:
        return float(xs[0])
      v0, v1 = vs[i - 1], vs[i]
      f = (v0 - v_stop) / (v0 - v1) if v0 != v1 else 0.0
      return float(xs[i - 1] + f * (xs[i] - xs[i - 1]))
  return None


def max_lateral_accel(rate_z, vs):
  """Largest predicted lateral acceleration over the plan (yaw rate x planned speed), m/s^2."""
  n = min(len(rate_z), len(vs))
  best = 0.0
  for i in range(n):
    a = abs(rate_z[i] * vs[i])
    if a > best:
      best = a
  return best


def early_candidate(v_ego, x_end, y_end, v_end, a_lat_max, steer_deg, blinker, lead_status, lead_d, cfg):
  """
  StarPilot-style early stop detection. Returns (distance to the provisional stop point, None)
  when it fires, or (None, reason) when it does not. Pure function: replayed offline as is.
  x_end, y_end, v_end: the model plan's position and speed at its last point (10 s).
  """
  if not cfg.early_enabled:
    return None, "off"
  vals = (v_ego, x_end, y_end, v_end, a_lat_max, steer_deg, lead_d)
  if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals):
    return None, "bad input"
  if v_ego < EARLY_V_MIN:
    return None, "slow"
  path = math.hypot(x_end, y_end)
  if path >= v_ego * EARLY_TIME_S:
    return None, "path long"
  if v_end > cfg.early_v_end_frac * v_ego:
    return None, "not stopping"
  if blinker:
    return None, "blinker"
  if abs(steer_deg) > cfg.early_steer_deg:
    return None, "steering"
  if a_lat_max > cfg.early_a_lat:
    return None, "curve"
  if abs(y_end) > cfg.early_y_end:
    return None, "path bends"
  if lead_status and lead_d < cfg.early_lead_m:
    return None, "lead"
  return path, None


class Config:
  def __init__(self):
    self.enabled = False
    self.start_decel = 0.8   # m/s^2: begin braking when a steady stop needs this much
    self.max_decel = 2.5     # m/s^2: hardest braking Stop Assist asks for
    self.gap_m = 3.0         # m: stop this far before the model's stop point
    self.confirm_s = 0.5     # s: worth of frames (within VOTE_WINDOW_S) that must agree on a stop point
    self.hold_s = 1.5        # s: keep a confirmed stop this long after the model stops predicting it
    # early detection
    self.early_enabled = False
    self.early_decel = 0.65  # m/s^2: braking cap while only the early rule sees the stop
    self.early_lead_m = 90.0  # m: veto when a car is closer than this
    self.early_steer_deg = 20.0   # deg: veto above this steering wheel angle
    self.early_a_lat = 1.0   # m/s^2: veto when the plan has a curve with more lateral accel than this
    self.early_y_end = 20.0  # m: veto when the 10 s path ends this far to the side (a turn)
    self.early_v_end_frac = 0.5   # veto unless the plan's speed at 10 s is below this fraction of current speed
    # following distance
    self.follow_enabled = False
    self.follow_gap_s = 1.45
    self.stop_distance_m = 6.0

  def apply(self, data):
    def num(key, cur, lo, hi):
      try:
        v = float(data.get(key, cur))
      except (TypeError, ValueError):
        return cur
      return clamp(v, lo, hi) if math.isfinite(v) else cur
    self.enabled = data.get("StopAssistEnabled", self.enabled) is True
    self.start_decel = num("StopAssistStartDecel", self.start_decel, 0.4, 1.6)
    self.max_decel = num("StopAssistMaxDecel", self.max_decel, 1.5, 3.5)
    self.gap_m = num("StopAssistGapM", self.gap_m, 0.0, 8.0)
    self.confirm_s = num("StopAssistConfirmS", self.confirm_s, 0.2, 1.2)
    self.hold_s = num("StopAssistHoldS", self.hold_s, 0.5, 4.0)
    self.early_enabled = data.get("StopAssistEarly", self.early_enabled) is True
    self.early_decel = num("StopAssistEarlyDecel", self.early_decel, 0.3, 1.2)
    self.early_lead_m = num("StopAssistEarlyLeadM", self.early_lead_m, 40.0, 150.0)
    self.follow_enabled = data.get("FollowTuneEnabled", self.follow_enabled) is True
    self.follow_gap_s = num("FollowGapS", self.follow_gap_s, FOLLOW_GAP_MIN, FOLLOW_GAP_MAX)
    self.stop_distance_m = num("StopDistanceM", self.stop_distance_m, STOP_DIST_MIN, STOP_DIST_MAX)
    return self


# --- following distance --------------------------------------------------------
# LongitudinalMpc.update() looks up get_T_FOLLOW and get_stopped_equivalence_factor as module
# globals on every call. The module-level wrappers below only change their result while an
# attached planner's mpc.update() is running AND that planner's Stop Assist asked for it
# (_FOLLOW_CTX holds the override for the call in progress). Everything else gets stock values.
_FOLLOW_CTX = []
_MPC_WRAPPED = {}


def _wrap_mpc_module(mod):
  key = id(mod)
  if key in _MPC_WRAPPED:
    return _MPC_WRAPPED[key]
  orig_t, orig_sef = mod.get_T_FOLLOW, mod.get_stopped_equivalence_factor
  stock_stop = float(mod.STOP_DISTANCE)

  def get_T_FOLLOW(*args, **kwargs):
    t = orig_t(*args, **kwargs)
    ov = _FOLLOW_CTX[-1] if _FOLLOW_CTX else None
    return t if ov is None else ov[0]

  def get_stopped_equivalence_factor(v_lead):
    base = orig_sef(v_lead)
    ov = _FOLLOW_CTX[-1] if _FOLLOW_CTX else None
    # the compiled MPC cost keeps STOP_DISTANCE; moving the lead obstacle by the difference
    # makes the car stop (and follow) stop_distance_m behind it instead
    return base if ov is None else base + (stock_stop - ov[1])

  get_T_FOLLOW.longtune_orig = orig_t
  get_stopped_equivalence_factor.longtune_orig = orig_sef
  mod.get_T_FOLLOW = get_T_FOLLOW
  mod.get_stopped_equivalence_factor = get_stopped_equivalence_factor
  _MPC_WRAPPED[key] = stock_stop
  return stock_stop


class StopAssist:
  def __init__(self, dt=0.05, tune_path=TUNE_PATH, state_path=STATE_PATH, cfg=None):
    self.dt = dt
    self.tune_path = tune_path
    self.state_path = state_path
    self.cfg = cfg or Config()
    self._fixed_cfg = cfg is not None
    self._tune_mtime = None
    self.frame = 0
    self.s = 0.0             # odometer, m
    self.follow_attached = False
    self.follow_active = None   # (gap s, standstill m) used in the last MPC call, or None = stock
    self._mpc_mark = -1
    self.reset()

  def reset(self):
    self.state = IDLE
    self.s_stop = None       # confirmed stop point in odometer coordinates
    self.hist = deque()      # (frame, stop point) for recent frames whose plan contains a stop
    self.last_seen = 0       # last frame whose plan agreed with the confirmed stop point
    self.jump = 0            # consecutive outlier frames
    self.jump_z = None
    self.lead_frames = 0
    self.a_last = 0.0
    self.hold_frames = 0
    self.e2e_frames = 0
    self.d_rem = None
    self.a_req = 0.0
    self.a_cmd = None
    self.model_frame = -10 ** 9   # last frame whose plan had the model's own stop point
    self.early_why = None

  # --- configuration -------------------------------------------------------
  def _reload(self):
    if self._fixed_cfg or self.frame % int(2.0 / self.dt) != 0:
      return
    try:
      mtime = os.stat(self.tune_path).st_mtime
    except OSError:
      if self._tune_mtime is not None:
        self.cfg = Config()
        self._tune_mtime = None
      return
    if mtime == self._tune_mtime:
      return
    self._tune_mtime = mtime
    try:
      with open(self.tune_path, encoding="utf-8") as f:
        data = json.load(f)
      self.cfg = Config().apply(data if isinstance(data, dict) else {})
    except (OSError, ValueError):
      self.cfg = Config()

  def _publish(self):
    # twice a second while enabled, every 2 s while off
    on = self.cfg.enabled or self.cfg.follow_enabled
    if self.state_path is None or self.frame % (10 if on else 40) != 0:
      return
    try:
      tmp = self.state_path + ".tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"enabled": self.cfg.enabled, "early": self.cfg.early_enabled, "state": self.state,
                   "tracking": self.state in (TRACKING, ACTING), "acting": self.state in (ACTING, HOLD),
                   "source": self._source(),
                   "early_veto": self.early_why if self.early_why not in ("off", "path long", "slow") else None,
                   "d_rem": None if self.d_rem is None else round(self.d_rem, 1),
                   "a_req": round(self.a_req, 2), "a_cmd": None if self.a_cmd is None else round(self.a_cmd, 2),
                   "follow": None if self.follow_active is None else [round(self.follow_active[0], 2), round(self.follow_active[1], 1)],
                   "follow_attached": self.follow_attached,
                   "t": round(time.time(), 1)}, f)
      os.replace(tmp, self.state_path)
    except OSError:
      pass

  # --- following distance --------------------------------------------------
  def attach(self, planner):
    """Called once by the planner hook. Lets the follow settings reach this planner's MPC."""
    mpc = planner.mpc
    mod = sys.modules.get(type(mpc).__module__)
    if mod is None or not all(hasattr(mod, n) for n in ("get_T_FOLLOW", "get_stopped_equivalence_factor", "STOP_DISTANCE")):
      return False
    _wrap_mpc_module(mod)
    orig_update = mpc.update

    def update(*args, **kwargs):
      ov = self._follow_override()
      self.follow_active = ov
      _FOLLOW_CTX.append(ov)
      try:
        return orig_update(*args, **kwargs)
      finally:
        _FOLLOW_CTX.pop()

    mpc.update = update
    self.follow_attached = True
    return True

  def _follow_override(self):
    try:
      # the hook runs after the MPC in every planner frame; if it did not run since the last
      # MPC call, the hook has stopped (an error disables it), so fall back to stock
      alive = self.frame != self._mpc_mark
      self._mpc_mark = self.frame
      cfg = self.cfg
      if not (alive and cfg.follow_enabled):
        return None
      gap = clamp(float(cfg.follow_gap_s), FOLLOW_GAP_MIN, FOLLOW_GAP_MAX)
      stop = clamp(float(cfg.stop_distance_m), STOP_DIST_MIN, STOP_DIST_MAX)
      if not (math.isfinite(gap) and math.isfinite(stop)):
        return None
      return gap, stop
    except Exception:
      return None

  # --- tracking ------------------------------------------------------------
  def _source(self):
    if self.s_stop is None:
      return None
    return "model" if (self.frame - self.model_frame) * self.dt <= self.cfg.hold_s else "early"

  def _track(self, d_stop, is_model=True):
    """
    Update the stop point from this frame's candidate. Returns True while a stop is confirmed.

    The model's plan can flicker between "stop" and "go" from frame to frame, so a stop is
    confirmed by a vote: enough recent frames must agree on (roughly) the same point. Once
    confirmed it is kept, by dead reckoning, until no candidate has agreed with it for hold_s.

    is_model: the candidate is the model's own stop point (False = the early rule's provisional
    point). Only accepted model points count as "the model sees this stop" (model_frame), and
    early points never reset or advance the outlier counter, so the model's own stop point can
    still take over from a provisional one after JUMP_FRAMES consistent model frames.
    """
    cfg = self.cfg
    has = d_stop is not None and math.isfinite(d_stop) and d_stop >= 0.0
    z = self.s + d_stop if has else None
    window = int(VOTE_WINDOW_S / self.dt)
    if has:
      self.hist.append((self.frame, z, is_model))
    while self.hist and self.frame - self.hist[0][0] > window:
      self.hist.popleft()

    if self.s_stop is None:
      need = max(2, int(round(cfg.confirm_s / self.dt)))
      if len(self.hist) < need:
        return False
      zs = sorted(h[1] for h in self.hist)
      med = zs[len(zs) // 2]
      tol = max(4.0, 0.25 * max(med - self.s, 0.0))
      agree = [h for h in self.hist if abs(h[1] - med) <= tol]
      if len(agree) < need:
        return False
      self.s_stop = sum(h[1] for h in agree) / len(agree)
      model_agree = [h[0] for h in agree if h[2]]
      if model_agree:
        self.model_frame = max(model_agree)
      self.last_seen = self.frame
      self.jump, self.jump_z = 0, None
      return True

    if has:
      err = z - self.s_stop
      tol = max(4.0, 0.25 * d_stop)
      if abs(err) <= tol:
        self.s_stop += TRACK_ALPHA * err
        self.last_seen = self.frame
        if is_model:
          self.model_frame = self.frame
          self.jump, self.jump_z = 0, None
      elif is_model:
        # outlier: only accept after a few consecutive model frames that agree with each other
        self.jump = self.jump + 1 if (self.jump_z is not None and abs(z - self.jump_z) <= tol) else 1
        self.jump_z = z
        if self.jump >= JUMP_FRAMES:
          self.s_stop = z
          self.last_seen = self.frame
          self.model_frame = self.frame
          self.jump, self.jump_z = 0, None

    if (self.frame - self.last_seen) * self.dt > cfg.hold_s:
      self.s_stop = None
      self.hist.clear()
      return False
    return True

  # --- main ----------------------------------------------------------------
  def update(self, v_ego, d_stop, lead_status, lead_d, experimental, long_active, gas_pressed,
             e2e_active, a_target, should_stop, d_early=None):
    """
    One planner frame. Returns (a_target_out, should_stop_out); the caller must still apply
    min(a_target, a_target_out) and (should_stop or should_stop_out).

    d_stop: the model's own stop point this frame (or None). d_early: the early rule's provisional
    stop point (or None); only used when the model has no stop point this frame.
    """
    self._reload()
    self.frame += 1
    self.s += max(0.0, v_ego) * self.dt
    cfg = self.cfg

    armed = cfg.enabled and experimental and long_active and not gas_pressed
    if not armed:
      if self.state != IDLE or self.s_stop is not None or self.hist:
        self.reset()
      self._publish()
      return a_target, should_stop

    # hold at standstill until the model owns the stop
    if self.state == HOLD:
      self.hold_frames += 1
      self.e2e_frames = self.e2e_frames + 1 if e2e_active else 0
      moving = v_ego > 1.0
      if self.e2e_frames * self.dt >= HANDOVER_S or self.hold_frames * self.dt >= HOLD_MAX_S or moving:
        self.reset()
        self._publish()
        return a_target, should_stop
      self.a_cmd = 0.0
      self._publish()
      return min(a_target, 0.0), True

    # below crawl speed there is nothing to do unless we are already braking for a stop
    if self.state != ACTING and v_ego < V_MIN_START:
      if self.state != IDLE or self.s_stop is not None or self.hist:
        self.reset()
      self._publish()
      return a_target, should_stop

    model_has = d_stop is not None and math.isfinite(d_stop) and d_stop >= 0.0
    if model_has:
      cand, is_model = d_stop, True
    elif cfg.early_enabled and d_early is not None:
      cand, is_model = d_early, False
    else:
      cand, is_model = None, True
    confirmed = self._track(cand, is_model)
    if not confirmed:
      if self.state == ACTING:
        # the model no longer wants this stop (for example the light turned green): let go smoothly
        a_keep = self.a_last
        self.reset()
        self.state, self.a_last = RELEASING, a_keep
      elif self.state != RELEASING:
        self.state = IDLE
        self.d_rem, self.a_cmd = None, None
      return self._release_step(a_target, should_stop)

    early_only = self._source() == "early"
    start_decel = min(cfg.start_decel, cfg.early_decel) if early_only else cfg.start_decel
    cap = min(cfg.max_decel, cfg.early_decel) if early_only else cfg.max_decel

    self.d_rem = self.s_stop - self.s - cfg.gap_m
    self.a_req = v_ego * v_ego / (2.0 * max(self.d_rem, D_FLOOR))

    # a car before the stop point: normal following handles it
    lead_before = bool(lead_status) and lead_d < self.d_rem + cfg.gap_m + LEAD_MARGIN_M
    self.lead_frames = self.lead_frames + 1 if lead_before else 0
    lead_block = self.lead_frames * self.dt >= LEAD_BLOCK_S

    if self.state in (IDLE, TRACKING, RELEASING):
      if not lead_block and self.d_rem > D_START_MIN and self.a_req >= start_decel:
        if self.state != RELEASING:
          self.a_last = min(a_target, 0.0)
        self.state = ACTING
      elif self.state == RELEASING:
        return self._release_step(a_target, should_stop)
      else:
        self.state = TRACKING
        self.a_cmd = None
        self._publish()
        return a_target, should_stop

    # ACTING
    if lead_block:
      # suspend: keep tracking in the background, let the normal following logic drive
      self.state = RELEASING
      return self._release_step(a_target, should_stop)

    a_raw = -min(self.a_req, cap)
    jerk_down = interp(self.a_req, 1.0, 2.5, 1.2, 3.0)
    a_cmd = max(a_raw, self.a_last - jerk_down * self.dt)
    a_cmd = min(a_cmd, self.a_last + 1.5 * self.dt) if a_cmd > self.a_last else a_cmd
    a_cmd = min(a_cmd, 0.0)
    self.a_last = a_cmd
    self.a_cmd = a_cmd

    stop_now = False
    if v_ego < V_STANDSTILL:
      stop_now = True
      self.state = HOLD
      self.hold_frames = 0
      self.e2e_frames = 0

    self._publish()
    return min(a_target, a_cmd), (should_stop or stop_now)

  def _release_step(self, a_target, should_stop):
    """After a release, let the braking go at a limited rate instead of in one step."""
    if self.state == RELEASING:
      self.a_last += RELEASE_JERK * self.dt
      if self.a_last >= a_target:
        self.state = IDLE
        self.a_cmd = None
      else:
        self.a_cmd = self.a_last
        self._publish()
        return min(a_target, self.a_last), should_stop
    self._publish()
    return a_target, should_stop

  def update_from_sm(self, sm, v_ego, e2e_active, a_target, should_stop):
    """
    Planner hook entry point. Reads what it needs from the planner's messages (SubMaster or a dict),
    so this module can change what it looks at without the planner file changing again.
    """
    md = sm['modelV2']
    cs = sm['carState']
    lead = sm['radarState'].leadOne
    early = None
    if self.cfg.enabled and self.cfg.early_enabled:
      early = (md.position.x, md.position.y, md.velocity.x, md.orientationRate.z,
               float(cs.steeringAngleDeg), bool(cs.leftBlinker or cs.rightBlinker))
    return self.update_from_model(v_ego, md.position.x, md.velocity.x, bool(lead.status), float(lead.dRel),
                                  bool(sm['selfdriveState'].experimentalMode), bool(sm['carControl'].longActive),
                                  bool(cs.gasPressed), e2e_active, a_target, should_stop, early=early)

  def update_from_model(self, v_ego, model_x, model_v, lead_status, lead_d, experimental, long_active,
                        gas_pressed, e2e_active, a_target, should_stop, early=None):
    # the plan is only read while enabled; update() still re-reads the settings file on schedule
    d_stop = model_stop_distance(list(model_x), list(model_v)) if self.cfg.enabled else None
    d_early = None
    if early is not None and self.cfg.enabled and self.cfg.early_enabled:
      xs, ys, vs, rz, steer, blinker = early
      xs, ys, vs, rz = list(xs), list(ys), list(vs), list(rz)
      if xs and ys and vs:
        d_early, self.early_why = early_candidate(v_ego, xs[-1], ys[-1], vs[-1], max_lateral_accel(rz, vs), steer, blinker,
                                                  lead_status, lead_d, self.cfg)
    else:
      self.early_why = None
    return self.update(v_ego, d_stop, lead_status, lead_d, experimental,
                       long_active, gas_pressed, e2e_active, a_target, should_stop, d_early=d_early)
