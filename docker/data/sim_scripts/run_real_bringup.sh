#!/bin/bash
set -e
source /opt/ros/jazzy/setup.bash
rm -rf /ws/build/lite6_handeye/sim/models/person_target/meshes
cd /ws
colcon build --symlink-install --packages-select lite6_handeye
source /ws/install/setup.bash

# Detener lo que corra en el dominio del robot real (ROS_DOMAIN_ID del contenedor, 42) sin tocar la
# simulación (43): viven en el mismo contenedor con procesos del mismo nombre, y un pkill por nombre
# mataba también la sim. sim_stop.sh identifica los procesos por su ROS_DOMAIN_ID.
bash "$(dirname "$0")/sim_stop.sh" "${ROS_DOMAIN_ID:-42}"
# el daemon de ros2 guarda los nodos recién matados: "ros2 param get" respondería "Node not found"
ros2 daemon stop >/dev/null 2>&1 || true
sleep 2
# pkill -9 deja puertos y segmentos de memoria compartida de Fast DDS en /dev/shm (con --ipc host es
# el del host y sobrevive al contenedor): el discovery de los nodos nuevos se vuelve lento o falla
fastdds shm clean >/dev/null 2>&1 || true

# servicios extra del driver (ventosa, E/S de la herramienta): docker/data/xarm_user_params.yaml
ln -sf /home/ubuntu/.ros/lite6_handeye/xarm_user_params.yaml \
    /ws/install/xarm_api/share/xarm_api/config/xarm_user_params.yaml

echo "=== Lanzando bringup.launch.py con Lite 6 real (192.168.1.153) + Cámara Orbbec ==="
# DETECTOR=true activa charuco_detector (solo para calibrar: consume ~1 núcleo).
# RVIZ=true abre RViz; requiere display X accesible desde el contenedor. Sin display, rviz2
# muere y el launch de xArm baja todo el bringup con él.
# setsid: sesión propia, así un Ctrl+C en la terminal del tracker no mata el bringup
nohup setsid ros2 launch lite6_handeye bringup.launch.py \
    robot_ip:=192.168.1.153 \
    camera:=orbbec \
    start_detector:=${DETECTOR:-false} \
    rviz:=${RVIZ:-false} \
    calibration_file:=/home/ubuntu/.ros/lite6_handeye/lite6_zed_calib.yaml \
    > /tmp/real_bringup.log 2>&1 &

for i in $(seq 1 30); do
    # move_group listo (con o sin RViz) y el controlador activo: jtc_streaming.sh lo recarga
    if grep -q "You can start planning now" /tmp/real_bringup.log 2>/dev/null &&
       grep -q "Configured and activated lite6_traj_controller" /tmp/real_bringup.log 2>/dev/null; then
        break
    fi
    sleep 1
done
sleep 3
# controlador apto para la referencia en tramos del person_tracker (interpolate_from_desired_state)
bash "$(dirname "$0")/jtc_streaming.sh"

python3 - << 'EOF'
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Image
import cv2
import numpy as np

rclpy.init()
node = Node('probe_real_bringup')
res = {}
node.create_subscription(JointState, '/joint_states', lambda m: res.setdefault('js', m), 5)
node.create_subscription(Image, '/camera/color/image_raw', lambda m: res.setdefault('img', m), 2)
node.create_subscription(Image, '/charuco_detector/debug_image', lambda m: res.setdefault('dbg', m), 2)

t0 = time.time()
while time.time() - t0 < 5.0 and len(res) < 3:
    rclpy.spin_once(node, timeout_sec=0.1)

if 'js' in res:
    js = res['js']
    pairs = [f"{n}={p:.4f} rad ({np.degrees(p):.1f} deg)" for n, p in zip(js.name, js.position)]
    print("JOINT_STATES OK:", ", ".join(pairs))
else:
    print("JOINT_STATES: sin mensaje")

if 'img' in res:
    im = res['img']
    print(f"CAMERA RGB OK: {im.width}x{im.height} encoding={im.encoding} frame_id={im.header.frame_id}")
else:
    print("CAMERA RGB: sin mensaje")

if 'dbg' in res:
    dbg = res['dbg']
    arr = np.frombuffer(dbg.data, np.uint8).reshape(dbg.height, dbg.width, -1)
    cv2.imwrite('/home/ubuntu/.ros/lite6_handeye/real_charuco_dbg.png', arr)
    print(f"CHARUCO DETECTOR OK: {dbg.width}x{dbg.height} -> guardado real_charuco_dbg.png")

node.destroy_node()
rclpy.try_shutdown()
EOF
