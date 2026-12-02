#!/bin/bash
# Repite la entrega N veces (handover_real.sh corriendo). Se detiene si una aborta o el robot queda en error.
#   handover_loop.sh [N=3] [pausa_s=5]
source /ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
N=${1:-3}; PAUSE=${2:-5}; LOG=/tmp/handover.log
ok=0
for i in $(seq "$N"); do
  echo "=== entrega $i/$N ==="
  n=$(wc -l < "$LOG")
  ros2 service call /handover/deliver std_srvs/srv/Trigger >/dev/null 2>&1
  t0=$(date +%s)
  until tail -n +$((n + 1)) "$LOG" | grep -qE "ABORTADO|entregado:|devuelta|error inesperado"; do
    sleep 1
    [ $(( $(date +%s) - t0 )) -gt 240 ] && { echo "sin final en 240 s"; break; }
  done
  tail -n +$((n + 1)) "$LOG" | sed -E 's/^\[[A-Z]+\] \[[0-9.]+\] \[handover\]: /  /'
  echo "  duración: $(( $(date +%s) - t0 )) s"
  st=$(timeout 6 ros2 topic echo --once --no-daemon /ufactory/robot_states xarm_msgs/msg/RobotMsg 2>&1 \
       | grep -E '^(state|mode|err):' | tr '\n' ' ')
  echo "  robot: $st"
  if tail -n +$((n + 1)) "$LOG" | grep -q "entregado:" && [[ "$st" == *"err: 0"* ]]; then
    ok=$((ok + 1))
  else
    echo "=== detenido en la entrega $i ==="; break
  fi
  [ "$i" -lt "$N" ] && sleep "$PAUSE"
done
echo "=== resultado: $ok/$N entregas completas ==="
