#!/bin/bash
# Entrega a la persona en el robot real: person_tracker (el mismo de pt_real.sh, valores ajustados) +
# nodo handover. El tracker arranca en pausa y sin ir a la pose de vigilancia: solo se mueve cuando el
# nodo handover lo activa con la pieza ya levantada.
#   handover_real.sh            # deja ambos nodos corriendo (Ctrl+C los detiene)
#   ros2 service call /handover/deliver std_srvs/srv/Trigger    # lanza una entrega
#   ros2 topic echo /handover/state                              # qué está haciendo
source /ws/install/setup.bash
export ROS_DOMAIN_ID=42
DIR="$(cd "$(dirname "$0")" && pwd)"
pids=()
cleanup() { for p in "${pids[@]}"; do pkill -INT -P "$p" 2>/dev/null; kill -INT "$p" 2>/dev/null; done; wait; }
trap cleanup EXIT INT TERM

bash "$DIR/pt_real.sh" true 1.5 -p move_to_watch_on_start:=false -p tracking_enabled:=false \
  -p auto_select_target:=true > /tmp/person_tracker.log 2>&1 &
pids+=($!)
python3 -m lite6_handeye.handover_node --ros-args -r __node:=handover 2>&1 | tee /tmp/handover.log &
pids+=($!)
wait
