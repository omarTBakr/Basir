#!/usr/bin/env bash
# The robot screen (docs/59, docs/61): the laptop's /robot/ page full screen in Chromium, in the cage Wayland kiosk,
# trusting the laptop's self-signed certificate by its key, the same one the robot program paired with.
# Started from ~/.bash_profile on tty1 (autologin, robot/setup/install.sh). Waits until the robot is paired.
VENV="$HOME/basir-venv"
until line=$("$VENV/bin/python" -m basir_robot.kiosk_pin 2>/tmp/basir-kiosk.err); do
  clear
  echo "Basir robot screen: waiting for the robot to be paired with the laptop."
  cat /tmp/basir-kiosk.err
  sleep 10
done
server=${line% *}
pin=${line#* }
exec cage -s -- snap run chromium \
  --kiosk --noerrdialogs --disable-infobars --no-first-run --disable-session-crashed-bubble \
  --autoplay-policy=no-user-gesture-required --overscroll-history-navigation=0 \
  --ignore-certificate-errors-spki-list="$pin" \
  --ozone-platform=wayland --enable-features=OverlayScrollbar \
  "$server/robot/"
