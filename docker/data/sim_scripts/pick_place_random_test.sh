#!/bin/bash
# Prueba del pick & place con visión ante piezas al azar (simulación, mundo pick_place).
# En cada prueba mueve los cubos a posiciones y giros aleatorios dentro de la zona de recogida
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
for t in $(seq 1 "$N"); do
  [ "$END" -gt 0 ] && [ "$(date +%s)" -ge "$END" ] && break
  # 3 posiciones separadas >= 45 mm, a <= 40 mm del centro de la zona (0.28, 0): los cubos quedan dentro
  read -r -a P < <(python3 - <<'EOF'
import numpy as np
rng = np.random.default_rng()
while True:
    xy = rng.uniform(-0.040, 0.040, (3, 2))
    if min(np.linalg.norm(xy[i] - xy[j]) for i in range(3) for j in range(i + 1, 3)) >= 0.045:
        break
yaw = rng.uniform(-np.pi, np.pi, 3)
print(' '.join(f'{0.28 + x:.4f} {y:.4f} {np.sin(a / 2):.5f} {np.cos(a / 2):.5f}' for (x, y), a in zip(xy, yaw)))
EOF
)
  for i in 0 1 2; do
    gz service -s /world/pick_place/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 2000 \
      --req "name: \"cube_$((i + 1))\", position: {x: ${P[$((4 * i))]}, y: ${P[$((4 * i + 1))]}, z: 0.0155}, orientation: {z: ${P[$((4 * i + 2))]}, w: ${P[$((4 * i + 3))]}}" >/dev/null
  done
  sleep 2
  echo "== $(date +%T) prueba $t: $(timeout 600 ros2 service call /pick_place/run std_srvs/srv/Trigger | grep -oE "message='[^']*" | cut -c10-)"
done
