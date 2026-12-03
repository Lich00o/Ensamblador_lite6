#!/bin/bash
# Entrega a la persona en el robot real: person_tracker (el mismo de pt_real.sh, valores ajustados) +
# nodo handover. El tracker arranca en pausa y sin ir a la pose de vigilancia: solo se mueve cuando el
# nodo handover lo activa con la pieza ya levantada.
#   handover_real.sh            # deja ambos nodos corriendo (no arranca si ya hay otros: handover_stop.sh)
#   ros2 service call /handover/deliver std_srvs/srv/Trigger    # lanza una entrega
#   ros2 topic echo /handover/state                              # qué está haciendo
source /ws/install/setup.bash
export ROS_DOMAIN_ID=42
DIR="$(cd "$(dirname "$0")" && pwd)"
if pgrep -f 'lite6_handeye[.]handover_node|lib/lite6_handeye/person_tracke[r]' >/dev/null; then
  echo "ya hay un person_tracker/handover corriendo: detenerlos antes con handover_stop.sh" >&2
  exit 1
fi
pids=()
cleanup() { for p in "${pids[@]}"; do pkill -INT -P "$p" 2>/dev/null; kill -INT "$p" 2>/dev/null; done; wait; }
trap cleanup EXIT INT TERM

# camera_roll_180: la cámara mira girada 180° (J6 + 180°) para que el conector del cable de la ventosa no
# choque con el antebrazo al mirar hacia arriba (err 31 / 22 y sobrecalentamiento de J5 en la prueba real).
# Girada, con la cámara a 0.30 m J5 llega a -120° (límite ±124°); a 0.46 m queda en -75..-95° como el modo normal.
ROLL=${ROLL:-true}
bash "$DIR/pt_real.sh" true 1.5 -p move_to_watch_on_start:=false -p tracking_enabled:=false \
  -p auto_select_target:=true -p camera_roll_180:=$ROLL \
  -p cam_z_nom:=${CAM_Z:-0.46} -p "cam_z_range_m:=[0.36, 0.50]" > /tmp/person_tracker.log 2>&1 &
pids+=($!)
python3 -m lite6_handeye.handover_node --ros-args -r __node:=handover -p camera_roll_180:=$ROLL 2>&1 | tee /tmp/handover.log &
pids+=($!)
wait
