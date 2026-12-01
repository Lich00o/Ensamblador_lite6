#!/bin/bash
# Crea (o recrea) el contenedor persistente lite6_gpu: robot real + Orbbec + tracker con GPU NVIDIA.
# Mismo entorno que el servicio sim-nvidia de compose.yaml, pero de larga vida (sleep infinity) para
# entrar con docker exec. Uso (en el host, desde cualquier carpeta): docker/create_container.sh
#
# - La Orbbec entra directa (--device): orbbec_uvc la abre por V4L2 y ya no hace falta camera_bridge.sh.
#   Si la cámara no está enchufada al crear el contenedor, se omite y orbbec_uvc usa el puente por archivo.
# - --init: reaper de procesos; los pkill -9 de run_real_bringup.sh dejan zombis con sleep como PID 1.
# - Recrearlo corta el bringup y el tracker que estén corriendo: el robot queda quieto.
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CAM=()
for d in /dev/video0 /dev/video1; do [ -e "$d" ] && CAM+=(--device "$d"); done
[ ${#CAM[@]} -gt 0 ] && CAM+=(--group-add "$(getent group video | cut -d: -f3)")

docker rm -f lite6_gpu 2>/dev/null || true
docker run -d --name lite6_gpu --restart unless-stopped --init \
  --runtime nvidia --network host --ipc host \
  -e ROS_DOMAIN_ID=42 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e DISPLAY="${DISPLAY:-:0}" -e QT_QPA_PLATFORM=xcb \
  "${CAM[@]}" \
  -v "$REPO/src/lite6_handeye:/ws/src/lite6_handeye" \
  -v "$REPO/boards:/ws/boards:ro" \
  -v "$REPO/docker/data:/home/ubuntu/.ros/lite6_handeye" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  lite6_zed:jazzy sleep infinity
echo "lite6_gpu creado (cámara: ${CAM[*]:-sin cámara, usar camera_bridge.sh})"
