#!/bin/bash
# Levanta la simulación de pick & place (sin GUI) con la cámara del robot real, después de detener
# cualquier simulación anterior del mismo dominio. Log en /tmp/sim.log.
# Uso (en lite6_gpu): sim_start.sh [dominio]
DOM=${1:-43}
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$DIR/sim_stop.sh" "$DOM"
source /ws/install/setup.bash
export ROS_DOMAIN_ID=$DOM
setsid ros2 launch lite6_handeye sim_gazebo.launch.py world:=pick_place.sdf gui:=false rviz:=false \
  person_usd:=none camera_x:=/home/ubuntu/.ros/lite6_handeye/lite6_zed_calib.yaml \
  camera_intrinsics:=/home/ubuntu/.ros/lite6_handeye/orbbec_intrinsics.yaml > /tmp/sim.log 2>&1 < /dev/null &
for _ in $(seq 1 90); do
  grep -q "Goal finished with status: SUCCEEDED" /tmp/sim.log 2>/dev/null && { echo "simulación lista (dominio $DOM)"; exit 0; }
  sleep 1
done
echo "la simulación no llegó a la pose inicial en 90 s: ver /tmp/sim.log"; exit 1
