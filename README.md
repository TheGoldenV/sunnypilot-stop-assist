# Stop Assist for sunnypilot

> [!WARNING]
> **Experimental. Tested on one car:** a 2021 Hyundai Elantra (CN7, EU spec) with a comma four on
> sunnypilot `release-mici` v2026.002.002. It changes how the car brakes. Use it only if you can read
> the code, you watch the road the whole time, and you are ready to brake yourself. No warranty.

Stop Assist is a small hook in sunnypilot's longitudinal planner for **stops with no car ahead**:
red lights and stop signs.

On this car, with Experimental mode and Dynamic Experimental Control, openpilot only follows the
driving model's braking after an internal mode switch, and the model ramps its braking up late.
The result is late, soft braking at red lights, then the driver brakes hard. Stop Assist watches the
model's own speed plan. When the plan settles on a stop point and no car is in between, it brakes on a
steady, constant-deceleration profile to that point, without waiting for the mode switch.

![Replay of a recorded stop](docs/replay_example.png)

## What it can and can't do

Stop Assist **can only add braking**. The hook applies `min(stock, stop_assist)` to the accel target and
`or` to the stop request, so it can't add throttle or cancel a stop that openpilot wants.

- Off unless `StopAssistEnabled` is true. Also off unless Experimental mode is on, openpilot
  longitudinal is active and your foot is off the gas.
- Never asks for more than `StopAssistMaxDecel` (default 2.5 m/s²) on its own.
- Builds braking up at most 3 m/s³, and lets it go smoothly when the light turns green or a car
  appears in front of the stop point. Normal following takes over then.
- If the module fails to load or throws, the planner logs it and runs stock until the next drive.

There is also an optional following-distance override (`FollowTuneEnabled`, off by default). Unlike the
braking part it can make following closer, so it is clamped: a time gap of at least 1.0 s and a stopping
distance of at least 4 m.

## Testing

GitHub can't drive the car, so the tests run the real `stop_assist.py` against recorded data. They
run on every push ([.github/workflows/tests.yml](.github/workflows/tests.yml)) and on any PC with numpy:

```bash
pip install numpy
python test/test_stop_assist.py      # logic: early red-light rule, each veto, following override
python test/test_server.py           # settings page: token, validation, ranges
python test/test_replay_safety.py    # 117 real stops, 97 minutes of driving, frame by frame
```

`test_replay_safety.py` replays 50 s around each of 117 stops from 15 drives (November 2026). On every
frame it checks that Stop Assist never raises the accel target, never brakes harder than its limit on
its own, never builds braking up faster than 3 m/s³, and changes nothing when switched off or when the
gas is pressed. The data has speed, the model's stop point, the lead car and the planner's own
target; there is no GPS or video in it.

The replay is open loop: the recorded car doesn't react to Stop Assist, so the replay can prove the
safety rules but not how a stop feels. That part was checked on the road: on a drive on 2026-12-05,
Stop Assist shaped the first red-light stop. It braked up to 1.9 m/s² more than stock and stopped
about 9 m after it started braking, against the model's own stop point about 18 m out.

`test/sim_test.py` runs the full patched planner (MPC, Dynamic Experimental Control) in closed loop
against a simple car model. It needs a comma or a full sunnypilot checkout.

## Install

You need SSH access to your comma ([how to enable it](https://docs.comma.ai/how-to/connect-to-comma/)).
On the comma:

```bash
git clone https://github.com/TheGoldenV/sunnypilot-stop-assist /data/longtune
cd /data/longtune
bash install.sh status         # checks the planner is the exact stock file this was made for
bash install.sh hook-install   # adds the hook to longitudinal_planner.py (refuses if the file differs)
bash install.sh autostart      # optional: starts the settings page on every boot
```

The hook takes effect the next time the car starts. Stop Assist stays **off** until you switch it on.
The settings page runs on your home Wi-Fi at `http://<comma-ip>:8088`. `install.sh status` prints the link
with its access token, which is created on first run and stored only on the comma. You can also copy
`tune.example.json` to `tune.json` and set `"StopAssistEnabled": true`.

`hook-install` only touches the planner if it matches the stock file's SHA-256 in `install.sh`, so it
won't patch a sunnypilot version it wasn't made for. **A sunnypilot update replaces the planner and
removes the hook.** Run `install.sh status` after any update. To keep the hook, turn off automatic
updates.

## Remove

```bash
cd /data/longtune
bash install.sh hook-remove    # puts the stock planner back (checks its SHA-256 first)
bash install.sh uninstall      # stops the page and removes the boot line
```

Then reboot. `rm -rf /data/longtune` removes everything else.

## Files

| Path | What it is |
|---|---|
| `stop_assist.py` | The logic. No openpilot imports, so the same file runs in the planner and in the tests. |
| `patch/stop_assist_hook.diff` | The 2 hunks added to `selfdrive/controls/lib/longitudinal_planner.py`. |
| `patch/longitudinal_planner.py[.stock]` | The patched and the stock planner, sunnypilot `release-mici` @ `6a17f75`. |
| `install.sh`, `boot.sh` | Install, remove and status, plus the boot runner for the settings page. |
| `server.py`, `index.html` | Phone-friendly settings page (standard library only, token protected, LAN only). |
| `test/` | Unit tests, replay safety test and data, closed-loop sim. |
| `tools/` | Scripts that built the replay data from the comma's own logs (`/data/media/0/realdata`). |

## License

MIT. `patch/` contains sunnypilot code, also MIT. Not affiliated with comma.ai or sunnypilot.
