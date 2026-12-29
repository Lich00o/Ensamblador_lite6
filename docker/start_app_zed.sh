#!/bin/bash
# App web de armado con el robot REAL y la ZED 2i (en lab4-0): http://127.0.0.1:8085. No mueve el robot al abrir.
#   docker/start_app_zed.sh [stop]        # logs, fotos y bag de cada sesión: docker/data_app_zed/logs/<fecha>/
# Variables: VEL=0.15 (rad/s de los traslados), USD=/ws/docker/data/ensambles/x.usda, ORIGEN="0.27, -0.20" (zona de armado, m)
# No usar a la vez que start_politica_sombra.sh ir|agarre: los dos mandan al robot. stop deja el robot quieto donde esté.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; C=lite6_app; A="$ROOT/docker/data_app_zed"; D="$ROOT/docker/data"
if [ "$1" = stop ]; then docker stop -t 15 $C; docker rm $C >/dev/null; exit 0; fi
[ -z "$(docker ps -q --filter "name=^$C\$")" ] || { echo "ya está abierta: http://127.0.0.1:8085"; exit 1; }
[ -z "$(docker ps -q --filter "name=^lite6_mueve\$")" ] || { echo "start_politica_sombra.sh está moviendo el robot (contenedor lite6_mueve): esperar a que termine"; exit 1; }
docker rm $C >/dev/null 2>&1 || true
[ -f "$D/zed2i_calib.yaml" ] || { echo "falta $D/zed2i_calib.yaml"; exit 1; }
L="$A/logs/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$L" "$A/data"; ln -sfn "$(basename "$L")" "$A/logs/ultimo"
cp "$D"/{zed2i_calib,xarm_user_params}.yaml "$A/data/"
cp "$D/jtc_armado.yaml" "$A/data/jtc_streaming.yaml"          # el nombre que carga jtc_streaming.sh
cp "$D/zed2i_calib.yaml" "$A/data/lite6_zed_calib.yaml"     # nombre fijo en la web; copia aparte: no toca la de la Orbbec
docker run -d --name $C --init --network host --ipc host --cap-add SYS_NICE -e ROS_DOMAIN_ID=42 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -e VEL="${VEL:-0.15}" -e USD="${USD:-/ws/docker/data/ensambles/demo2_torre.usda}" -e ORIGEN="${ORIGEN:-0.27, -0.20}" \
  -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye" -v "$A/data:/home/ubuntu/.ros/lite6_handeye" \
  -v "$D/sim_scripts:/home/ubuntu/.ros/lite6_handeye/sim_scripts:ro" -v "$D/ensambles:/ws/docker/data/ensambles:ro" -v "$L:/logs" \
  lite6_zed:jazzy bash /home/ubuntu/.ros/lite6_handeye/sim_scripts/app_zed_real.sh >/dev/null
# conexiones con el robot cada 0.1 s (retransmisiones, rto) y ping con hora: para explicar los cortes de comunicación
( while [ -n "$(docker ps -q --filter "name=^$C\$")" ]; do for _ in $(seq 50); do echo "@$(date +%s.%N)"; ss -tinHO dst 192.168.1.153; sleep 0.1; done; done > "$L/red_tcp.log" 2>&1 ) </dev/null >/dev/null 2>&1 &
( while [ -n "$(docker ps -q --filter "name=^$C\$")" ]; do ping -D -i 0.2 -c 25 192.168.1.153; done > "$L/red_ping.log" 2>&1 ) </dev/null >/dev/null 2>&1 &
for _ in $(seq 240); do
  docker logs $C 2>&1 | grep -q "app lista" && { docker logs $C 2>&1 | tail -8; echo "http://127.0.0.1:8085  logs: $L"; exit 0; }
  [ -n "$(docker ps -q --filter "name=^$C\$")" ] || break; sleep 1
done
docker logs --tail 30 $C; echo "no arrancó; logs: $L"
docker stop -t 15 $C >/dev/null 2>&1 || true; exit 1
