#!/bin/bash
# Runs ON the comma. Manages the longtune settings page and the Stop Assist planner hook.
#
#   install.sh start         (re)start the settings page now
#   install.sh autostart     also start it on every boot (adds one line to /data/continue.sh)
#   install.sh stop          stop the page (autostart stays)
#   install.sh uninstall     stop the page and remove the autostart line
#   install.sh hook-install  put the Stop Assist hook into the planner (only if the planner file is the known stock one)
#   install.sh hook-remove   restore the stock planner
#   install.sh status        show what is installed and running
#
# The planner hook takes effect the next time the car is started. Stop Assist itself stays OFF
# until it is switched on from the page (/data/longtune/tune.json).
DIR=/data/longtune
CONT=/data/continue.sh
HOOK='[ -x /data/longtune/boot.sh ] && (setsid /data/longtune/boot.sh boot >/dev/null 2>&1 &)   # longtune-autostart'
PLANNER=/data/openpilot/selfdrive/controls/lib/longitudinal_planner.py
STOCK_SHA=f447a572595ed31eaa29b7476591947c3be9b940d4f44b6733ce753e3b1d8ce3
OLD_HOOK_SHA=5ef582b6d03abcc4d44e7d6c97f128ab08d9b1c41b132f339ef178206bd01c23   # hook version before 2026-11-16 (no follow settings)
PATCHED=$DIR/patch/longitudinal_planner.py
STOCK=$DIR/patch/longitudinal_planner.py.stock

sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
stop() { pkill -f "longtune/boot.sh"; pkill -f "longtune/server.py"; rm -f /tmp/longtune_boot.pid; sleep 0.5; }
start() { stop; setsid nohup $DIR/boot.sh >/dev/null 2>&1 & sleep 3; tail -n 2 $DIR/server.log; }

status() {
  echo "page server : $(pgrep -f 'longtune/server.py' >/dev/null && echo running || echo stopped)"
  echo "autostart   : $(grep -q 'longtune-autostart' "$CONT" && echo yes || echo no)"
  cur=$(sha "$PLANNER")
  if [ "$cur" = "$STOCK_SHA" ]; then echo "planner     : stock (hook not installed)"
  elif [ "$cur" = "$(sha "$PATCHED")" ]; then echo "planner     : Stop Assist hook installed"
  elif [ "$cur" = "$OLD_HOOK_SHA" ]; then echo "planner     : OLD hook version installed (run hook-install to update)"
  else echo "planner     : different from both known files (sunnypilot was probably updated; the hook needs re-porting)"; fi
  echo "stop assist : $(grep -o '"StopAssistEnabled": *[a-z]*' $DIR/tune.json 2>/dev/null || echo 'no tune.json (off)')"
  echo "addresses   : $(ip -4 -o addr show | awk '$2 != "lo" {print $2, $4}' | tr '\n' ' ')"
  echo "page        : http://<address>:8088/?token=$(cat $DIR/token 2>/dev/null)"
}

case "$1" in
  start) start ;;
  stop) stop; echo stopped ;;
  autostart)
    if ! grep -q 'longtune-autostart' "$CONT"; then
      [ -f "$CONT.bak-longtune" ] || cp -p "$CONT" "$CONT.bak-longtune"
      sed -i "/^exec .*launch_openpilot.sh/i $HOOK" "$CONT"
    fi
    grep -q 'longtune-autostart' "$CONT" && echo "autostart line present in $CONT" || { echo "could not add the line, see $CONT"; exit 1; }
    bash -n "$CONT" || { echo "continue.sh has a syntax error, restoring backup"; cp -p "$CONT.bak-longtune" "$CONT"; exit 1; }
    start ;;
  uninstall)
    stop
    [ -f "$CONT" ] && sed -i '/longtune-autostart/d' "$CONT"
    echo "autostart removed" ;;
  hook-install)
    cur=$(sha "$PLANNER")
    if [ "$cur" = "$(sha "$PATCHED")" ]; then echo "hook already installed"; exit 0; fi
    if [ "$cur" != "$STOCK_SHA" ] && [ "$cur" != "$OLD_HOOK_SHA" ]; then
      echo "planner file is not the stock file this hook was made for (sha $cur). Not touching it."; exit 1
    fi
    /usr/local/venv/bin/python3 -m py_compile "$PATCHED" || { echo "patched file does not compile"; exit 1; }
    [ "$cur" = "$STOCK_SHA" ] && cp -p "$PLANNER" "$STOCK.device-copy"
    cp "$PATCHED" "$PLANNER.longtune-new" && mv "$PLANNER.longtune-new" "$PLANNER"
    [ "$(sha "$PLANNER")" = "$(sha "$PATCHED")" ] && echo "hook installed; takes effect the next time the car is started" || { echo "install failed, restoring"; cp "$STOCK" "$PLANNER"; exit 1; } ;;
  hook-remove)
    if [ "$(sha "$STOCK")" != "$STOCK_SHA" ]; then echo "stock copy in $DIR/patch is damaged, not touching the planner"; exit 1; fi
    cp "$STOCK" "$PLANNER.longtune-new" && mv "$PLANNER.longtune-new" "$PLANNER"
    [ "$(sha "$PLANNER")" = "$STOCK_SHA" ] && echo "stock planner restored; takes effect the next time the car is started" ;;
  status|"") status ;;
  *) echo "unknown command: $1"; exit 1 ;;
esac
