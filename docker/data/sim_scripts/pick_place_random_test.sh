#!/bin/bash
# Prueba del pick & place con visión ante piezas al azar (simulación, mundo pick_place).
# En cada prueba mueve los cubos a posiciones y giros aleatorios dentro de la zona de recogida
# (servicio set_pose de Gazebo) y corre una ronda de /pick_place (que tiene que estar corriendo con
# pick_place_sim.yaml). Uso (en lite6_gpu, ROS_DOMAIN_ID de la sim): pick_place_random_test.sh [pruebas]
source /ws/install/setup.bash
N=${1:-5}
for t in $(seq 1 "$N"); do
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
  echo "== prueba $t: $(ros2 service call /pick_place/run std_srvs/srv/Trigger | grep -oE "message='[^']*" | cut -c10-)"
done
