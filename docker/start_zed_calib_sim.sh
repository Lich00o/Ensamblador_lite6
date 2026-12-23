#!/bin/bash
# Calibración hand-eye simulada de la ZED 2i en bucle hasta una hora, en un contenedor aislado
# (lite6_calib_sim): red propia y carpeta propia, no toca el robot ni las calibraciones reales.
# Uso (en el host): docker/start_zed_calib_sim.sh "tomorrow 09:00" [opciones de zed_calib_night.py]
#                   docker/start_zed_calib_sim.sh stop
# Resultados: docker/data_zed_calib_sim/{resumen.md,resultados.csv,estado.json,noche.log}
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/docker/data_zed_calib_sim"
docker rm -f lite6_calib_sim >/dev/null 2>&1 || true
[ "$1" = stop ] && { echo "detenido"; exit 0; }
UNTIL=$(date -d "${1:?falta la hora límite}" +%s); shift
mkdir -p "$OUT"
# Render en CPU (por defecto): contenedor sin GPU, porque si la ve, EGL la elige. Su temperatura la
# escribe este vigilante del host, que termina con el contenedor.
GPU=(--runtime runc)
[[ " $* " == *" --render gpu "* ]] && GPU=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all)
docker run -d --name lite6_calib_sim --init "${GPU[@]}" --cpus 10 --memory 10g --shm-size 1g \
  -e TZ="$(cat /etc/timezone 2>/dev/null || echo UTC)" \
  -v "$REPO/src/lite6_handeye:/ws/src/lite6_handeye" \
  -v "$REPO/docker/data/sim_scripts:/sim_scripts:ro" \
  -v "$OUT:/home/ubuntu/.ros/lite6_handeye" \
  lite6_zed:jazzy bash -c 'cd /ws && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select lite6_handeye >/tmp/build.log 2>&1 || { cat /tmp/build.log; exit 1; }
    source /ws/install/setup.bash; exec nice -n 10 python3 -u /sim_scripts/zed_calib_night.py "$@" >> ~/.ros/lite6_handeye/noche.log 2>&1' _ --until "$UNTIL" "$@"
nohup setsid bash -c 'while [ "$(docker inspect -f "{{.State.Running}}" lite6_calib_sim 2>/dev/null)" = true ]; do
  timeout 10 nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits > "$1/.gpu.tmp" 2>/dev/null || echo perdida > "$1/.gpu.tmp"
  mv "$1/.gpu.tmp" "$1/gpu.txt"; sleep 3; done' _ "$OUT" >/dev/null 2>&1 < /dev/null &
echo "corriendo hasta $(date -d @$UNTIL)"
