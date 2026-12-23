#!/bin/bash
# Crea el contenedor lite6_zed2i y lanza el driver de la ZED 2i (en el host donde está la cámara, lab4-0).
#   docker/zed2i/start_zed2i.sh        # (re)inicia el driver; log: docker logs -f lite6_zed2i
#   docker/zed2i/start_zed2i.sh stop
# No mueve el robot ni publica odom->zed_camera_link: ese TF lo pone la calibración hand-eye.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
C=lite6_zed2i
docker rm -f $C >/dev/null 2>&1 || true
[ "$1" = stop ] && { echo "$C detenido"; exit; }
lsusb -d 2b03:f880 >/dev/null || { echo "ZED 2i no conectada"; exit 1; }

# --user 1000:0: mismo uid que lite6_gpu. Con otro usuario la memoria compartida de Fast DDS (/dev/shm)
# descarta los mensajes entre contenedores sin avisar. El grupo root (0) da acceso a /dev/bus/usb.
docker run --rm -v zed2i_settings:/s -v zed2i_resources:/r --entrypoint chown lite6_zed2i:jazzy -R 1000:0 /s /r
docker run -d --name $C --init --runtime nvidia --network host --ipc host --privileged \
  --user 1000:0 --group-add video --group-add zed -e HOME=/tmp \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -v /dev:/dev \
  -v zed2i_settings:/usr/local/zed/settings \
  -v zed2i_resources:/usr/local/zed/resources \
  -v "$DIR/params.yaml:/params.yaml:ro" \
  lite6_zed2i:jazzy bash -c "source /opt/ros/jazzy/setup.bash && source /zed_ws/install/setup.bash && \
    exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i camera_name:=zed \
    publish_tf:=false publish_map_tf:=false publish_urdf:=true ros_params_override_path:=/params.yaml"
echo "$C lanzado. La primera vez descarga y optimiza el modelo de profundidad (varios minutos)."
