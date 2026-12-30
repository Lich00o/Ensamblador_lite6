#!/bin/bash
# Dentro del contenedor lite6_app (docker/start_app_zed.sh): bringup del robot real, ejecutor y web con la ZED 2i.
# Al arrancar habilita el robot sin moverlo; solo se mueve cuando se pide desde la web. Todo queda en /logs.
D=/home/ubuntu/.ros/lite6_handeye; S=$D/sim_scripts; Z=/zed/zed_node
source /opt/ros/jazzy/setup.bash; cd /ws
rm -rf build/lite6_handeye install/lite6_handeye
colcon build --symlink-install --packages-select lite6_handeye > /logs/build.log 2>&1 || { tail -20 /logs/build.log; exit 1; }
source install/setup.bash
BAG=
cerrar() {                                     # docker stop solo avisa a este script: cerrar el bag antes de salir
  trap - TERM INT
  if [ -n "$BAG" ] && kill -TERM "$BAG" 2>/dev/null; then
    for _ in $(seq 50); do kill -0 "$BAG" 2>/dev/null || break; sleep 0.2; done
  fi
  exit "${1:-0}"
}
trap 'cerrar 0' TERM INT
ln -sf $D/xarm_user_params.yaml install/xarm_api/share/xarm_api/config/xarm_user_params.yaml
ros2 launch lite6_handeye bringup.launch.py robot_ip:=192.168.1.153 camera:=zed start_camera:=false start_detector:=false \
  rviz:=false tool_mesh:=/ws/src/lite6_handeye/sim/meshes/zed2i_colision.stl calibration_file:=$D/zed2i_calib.yaml > /logs/bringup.log 2>&1 &
for _ in $(seq 60); do
  grep -q "You can start planning now" /logs/bringup.log && grep -q "activated lite6_traj_controller" /logs/bringup.log && break; sleep 1
done
grep -q "activated lite6_traj_controller" /logs/bringup.log || { echo "el bringup no arrancó"; tail -20 /logs/bringup.log; exit 1; }
# modelo del robot para el chequeo de choque del ejecutor (check_links): sin él, el ejecutor no arranca
rm -f $D/twin_robot_description.urdf
timeout 30 python3 - $D/twin_robot_description.urdf <<'P'
import sys, rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
rclpy.init(); n = rclpy.create_node('guardar_urdf'); got = []
n.create_subscription(String, '/robot_description', lambda m: got.append(m.data), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
while not got: rclpy.spin_once(n, timeout_sec=0.2)
open(sys.argv[1], 'w').write(got[0])
P
[ -s $D/twin_robot_description.urdf ] || { echo "no llegó /robot_description: sin modelo de choque no abro la app"; exit 1; }
sleep 2; bash $S/jtc_streaming.sh
TOL=$(ros2 param get --no-daemon --spin-time 5 /lite6_traj_controller constraints.joint1.trajectory)
echo "tope de atraso J1: $TOL"
echo "$TOL" | grep -q "0.03" || { echo "el controlador no tomó el tope de atraso: no abro la app"; exit 1; }
call() { ros2 service call /ufactory/$1 $2 "$3" 2>&1 | grep -q 'ret=0' || echo "  $1 falló"; }
call motion_enable xarm_msgs/srv/SetInt16ById '{id: 8, data: 1}'
call set_mode xarm_msgs/srv/SetInt16 '{data: 1}'
call set_state xarm_msgs/srv/SetInt16 '{data: 0}'
ros2 bag record -o /logs/bag /ufactory/joint_states /ufactory/robot_states /assembly_executor/state /assembly_executor/twin \
  /lite6_traj_controller/controller_state > /logs/bag.log 2>&1 &
BAG=$!
ros2 run lite6_handeye assembly_executor --ros-args -p data_dir:=$D/ -p usd_path:="$USD" -p calib_file:=zed2i_calib.yaml \
  -p image_topic:=$Z/rgb/color/rect/image -p camera_info_topic:=$Z/rgb/color/rect/camera_info -p depth_topic:=$Z/depth/depth_registered \
  -p "camera_box_center:=[0.0, -0.070, -0.001]" -p "camera_box_size:=[0.183, 0.038, 0.088]" \
  -p "assembly_origin_xy:=[$ORIGEN]" -p release_gap_m:=-0.002 -p joint_vel:=${VEL:-0.15} -p check_links:=true -p record_dir:=/logs/datos > /logs/executor.log 2>&1 &
TWIN_CAMERA=zed2i python3 -u -m lite6_handeye.assembly_sim_web --live --host 127.0.0.1 --port 8085 --usd "$USD" --data-dir $D \
  --image-topic $Z/rgb/color/rect/image --info-topic $Z/rgb/color/rect/camera_info > /logs/web.log 2>&1 &
( mkdir -p /logs/fotos; while sleep 0.3; do for f in /tmp/assembly_*.jpg; do       # cada foto analizada, con su hora
    [ -f "$f" ] || continue; t=$(stat -c %.Y "$f"); b=$(basename "$f" .jpg); [ -e "/logs/fotos/${t}_$b.jpg" ] || cp "$f" "/logs/fotos/${t}_$b.jpg"
  done; done ) &
LISTA=
for _ in $(seq 60); do
  grep -q "vistas cubren" /logs/executor.log && grep -q "listo en" /logs/web.log && { LISTA=1; break; }; sleep 1
done
if [ -z "$LISTA" ]; then
  echo "la app no arrancó (¿lite6_zed2i en marcha?). Ejecutor:"; tail -15 /logs/executor.log; echo "Web:"; tail -5 /logs/web.log
  cerrar 1
fi
# Al habilitar el robot, su driver apaga y vuelve a encender el controlador; a veces queda apagado (2026-12-30) y
# rechaza toda trayectoria. Encenderlo no mueve el brazo: mantiene la posición.
JTC=
for _ in 1 2 3 4; do
  ros2 service call /controller_manager/list_controllers controller_manager_msgs/srv/ListControllers 2>&1 \
    | grep -qE "name='lite6_traj_controller', state='active'" && { JTC=1; break; }
  echo "controlador de trayectorias apagado: lo enciendo"
  ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController \
    "{activate_controllers: [lite6_traj_controller], strictness: 2}" >/dev/null 2>&1
  sleep 2
done
[ -n "$JTC" ] || { echo "el controlador de trayectorias no enciende: no abro la app"; cerrar 1; }
echo "app lista"
wait
