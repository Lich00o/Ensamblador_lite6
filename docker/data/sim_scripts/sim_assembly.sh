#!/bin/bash
# Lanza la simulación Gazebo (pick_place.sdf) y ejecuta un ensamble USD en modo simulación (dominio 43).
# Uso (dentro de lite6_gpu):
#   bash /home/ubuntu/.ros/lite6_handeye/sim_scripts/sim_assembly.sh \
#       /home/ubuntu/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda
# (docker/data/ensambles en el host; copiar ahí los .usda de cad/)
set -e
USD=${1:-/home/ubuntu/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda}
[ -f "$USD" ] || { echo "no existe $USD"; exit 1; }
ORIGIN=${2:-[0.30, -0.10]}
DOM=${3:-43}
DIR="$(cd "$(dirname "$0")" && pwd)"

bash "$DIR/sim_start.sh" "$DOM"
source /ws/install/setup.bash
export ROS_DOMAIN_ID=$DOM

python3 -m lite6_handeye.assembly_executor_node --ros-args \
  -p usd_path:="$USD" \
  -p "assembly_origin_xy:=$ORIGIN" > /tmp/assembly_sim.log 2>&1 &
EXEC_PID=$!
trap 'kill $EXEC_PID 2>/dev/null || true' EXIT

for _ in $(seq 30); do
  grep -q "listo: llamar" /tmp/assembly_sim.log 2>/dev/null && break
  sleep 0.5
done

echo "Disparando ensamble simulado: $USD (origen $ORIGIN)"
ros2 service call /assembly_executor/assemble std_srvs/srv/Trigger {}
tail -f /tmp/assembly_sim.log
