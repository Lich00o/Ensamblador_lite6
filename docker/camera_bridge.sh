#!/bin/bash
# Puente de la Orbbec hacia el contenedor: ffmpeg reescribe docker/data/.live_cam.jpg
# (montado como ~/.ros/lite6_handeye/) y orbbec_uvc lo publica en ROS.
#
# Dos fuentes (CAM_SRC):
#   - URL MJPEG (por defecto): la cámara cuelga de la Raspberry Pi (Interface-robot), que
#     la sirve con ffmpeg en http://192.168.50.1:8090 (ver docker/pi_cam_server.sh). Se usa
#     esto porque exportar el USB crudo por usbip sobre WiFi falla (STREAMON Protocol error /
#     urb -104): el stream UVC isocrono no sobrevive; el MJPEG comprimido sobre TCP si.
#   - Dispositivo v4l2 local: solo si la camara esta enchufada por USB al host.
#
# Uso:  docker/camera_bridge.sh                              (fuente de red, por defecto)
#       CAM_SRC=/dev/video0 docker/camera_bridge.sh          (camara local)
#       CAM_SRC=http://IP:PUERTO docker/camera_bridge.sh
# Detener: Ctrl+C
cd "$(dirname "$0")"
CAM_SRC=${CAM_SRC:-http://192.168.50.1:8090}
trap 'exit 0' INT TERM

is_url() { case "$1" in http://*|https://*) return 0;; *) return 1;; esac; }

while true; do
  if is_url "$CAM_SRC"; then
    echo "$(date +%T) fuente de red: $CAM_SRC"
    ffmpeg -loglevel error -i "$CAM_SRC" -q:v 3 -update 1 -y data/.live_cam.jpg
    echo "$(date +%T) pull cortado; reintentando..."
  else
    DEV=$CAM_SRC
    [ -e "$DEV" ] || DEV=/dev/video0
    until [ -e "$DEV" ]; do sleep 0.5; done
    echo "$(date +%T) camara local: $DEV"
    ffmpeg -loglevel error -f v4l2 -input_format mjpeg -video_size 1280x720 -framerate 30 \
      -i "$DEV" -q:v 3 -update 1 -y data/.live_cam.jpg
    echo "$(date +%T) ffmpeg termino (camara desconectada?); reintentando..."
  fi
  sleep 1
done
