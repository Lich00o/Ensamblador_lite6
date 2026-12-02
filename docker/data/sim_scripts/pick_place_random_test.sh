#!/bin/bash
# Prueba del pick & place con visión ante piezas al azar (simulación, mundo pick_place).
# En cada prueba mueve los cubos (N_PIECES, 1 por defecto) a posiciones y giros aleatorios dentro de la zona de recogida
# (servicio set_pose de Gazebo) y corre una ronda de /pick_place (que tiene que estar corriendo con
# pick_place_sim.yaml). Si una prueba falla sigue con la próxima (cada prueba reacomoda los cubos).
# Uso (en lite6_gpu, ROS_DOMAIN_ID de la sim):
#   pick_place_random_test.sh 5          # 5 pruebas
#   pick_place_random_test.sh 09:00      # hasta esa hora del contenedor (UTC)
#   pick_place_random_test.sh @$(date -d "tomorrow 09:00" +%s)   # hora del host (calculada afuera)
source /ws/install/setup.bash
if [[ "$1" == @* ]]; then
  END=${1#@}; N=1000000
elif [[ "$1" == *:* ]]; then
  END=$(date -d "$1" +%s); [ "$END" -le "$(date +%s)" ] && END=$(date -d "tomorrow $1" +%s); N=1000000
else
  END=0; N=${1:-5}
fi
CFG=/ws/src/lite6_handeye/config
for t in $(seq 1 "$N"); do
  [ "$END" -gt 0 ] && [ "$(date +%s)" -ge "$END" ] && break
  # si el nodo se cayó, relanzarlo (log en /tmp/pp.log, el anterior queda en /tmp/pp.log.<hora>)
  if ! pgrep -f "[p]ick_place --ros-args" >/dev/null; then
    [ -f /tmp/pp.log ] && mv /tmp/pp.log "/tmp/pp.log.$(date +%H%M%S)"
    echo "== $(date +%T) relanzando pick_place"
    setsid ros2 run lite6_handeye pick_place --ros-args --params-file $CFG/lite6_handeye.yaml \
      --params-file $CFG/pick_place_sim.yaml -p rounds:=1 > /tmp/pp.log 2>&1 < /dev/null &
    sleep 8
  fi
  # N_PIECES cubos (cube_1..) al azar dentro del interior del marco de recogida (centro (0.270, 0.2375),
  # 84 x 109 mm): el centro del cubo queda a <= 25 / 37 mm del centro, separados >= 45 mm
  read -r -a P < <(python3 - "${N_PIECES:-1}" <<'EOF2'
import sys, numpy as np
n = int(sys.argv[1]); rng = np.random.default_rng()
while True:
    xy = rng.uniform([-0.025, -0.037], [0.025, 0.037], (n, 2))
    if n < 2 or min(np.linalg.norm(xy[i] - xy[j]) for i in range(n) for j in range(i + 1, n)) >= 0.045:
        break
yaw = rng.uniform(-np.pi, np.pi, n)
print(' '.join(f'{0.270 + x:.4f} {0.2375 + y:.4f} {np.sin(a / 2):.5f} {np.cos(a / 2):.5f}' for (x, y), a in zip(xy, yaw)))
EOF2
)
  for i in $(seq 0 $(( ${N_PIECES:-1} - 1 ))); do
    gz service -s /world/pick_place/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 2000 \
      --req "name: \"cube_$((i + 1))\", position: {x: ${P[$((4 * i))]}, y: ${P[$((4 * i + 1))]}, z: 0.0155}, orientation: {z: ${P[$((4 * i + 2))]}, w: ${P[$((4 * i + 3))]}}" >/dev/null
  done
  sleep 2
  echo "== $(date +%T) prueba $t: $(timeout 600 ros2 service call /pick_place/run std_srvs/srv/Trigger | grep -oE "message='[^']*" | cut -c10-)"
done
