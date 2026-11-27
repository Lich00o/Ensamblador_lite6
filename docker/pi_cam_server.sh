#!/bin/bash
# Servidor MJPEG de la Orbbec en la Raspberry Pi (Interface-robot, 192.168.50.1).
# La Pi captura la camara USB-local y la sirve ya comprimida por TCP; el host la lee con
# docker/camera_bridge.sh (CAM_SRC=http://192.168.50.1:8090). Reemplaza a usbip, que sobre
# WiFi falla con el stream UVC isocrono (STREAMON Protocol error / urb -104).
#
# Requisitos en la Pi:
#   - ffmpeg instalado (sudo apt-get install -y ffmpeg).
#   - La camara NO bindeada a usbip: sudo usbip unbind -b 1-1.2.2 (y 1-1.2.1 el depth).
#     Asi /dev/video0 (by-id Sonix index0) queda libre para v4l2 local.
#   - El usuario en el grupo video (no necesita sudo para abrir la camara ni el puerto 8090).
#
# Uso en la Pi (dejar corriendo, p.ej. detachado):
#   setsid /tmp/pi_cam_server.sh >/dev/null 2>&1 </dev/null &
# ffmpeg -listen 1 sirve un cliente a la vez; el bucle lo relanza al desconectarse.
DEV=${CAM_DEV:-$(ls /dev/v4l/by-id/*Camera*index0 2>/dev/null | head -1)}
[ -e "$DEV" ] || DEV=/dev/video0
PORT=${PORT:-8090}
while true; do
  ffmpeg -loglevel error -f v4l2 -input_format mjpeg -video_size 1280x720 -framerate 30 \
    -i "$DEV" -c copy -f mpjpeg -listen 1 "http://0.0.0.0:$PORT"
  echo "$(date +%T) ffmpeg salio, reintentando"
  sleep 1
done
