#!/bin/bash
# App web de armado conectada a un robot SIMULADO en Genesis (gemelo digital), con la ZED 2i y la lámpara lateral.
#   docker/start_app_genesis.sh          # abre la ventana de Genesis y la app en http://127.0.0.1:8099
#   docker/start_app_genesis.sh stop
# Variables: PORT, GUI=false (sin ventana), CUBES='cube_1:rojo,...', POSES='cube_1:x,y,giro;...', LAMP='x y z'|no
# Las configuraciones de la app son los .usda de cad/piramide_3_cubos. Está en una red de Docker aparte, con el
# dominio ROS 50 y solo localhost: no puede ver ni mover el robot real.
set -e
NAME=lite6_app_genesis; PORT=${PORT:-8099}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$1" = stop ]; then docker rm -f $NAME; exit 0; fi
[ -z "$(docker ps -q --filter "name=^$NAME\$")" ] || { echo "ya está abierta: http://127.0.0.1:$PORT"; exit 1; }
docker rm $NAME >/dev/null 2>&1 || true
CUBES=${CUBES:-cube_1:cian,cube_2:naranja,cube_3:amarillo,cube_4:blanco,cube_5:negro,cube_6:gris,cube_7:verde,cube_8:rojo}
POSES=${POSES:-cube_1:0.27,0.2375,0.3;cube_2:0.15,0.22,-0.2;cube_3:0.14,-0.22,0.5;cube_4:0.22,-0.22,0.2;cube_5:0.08,-0.30,0.7;cube_6:0.10,0.31,0.1;cube_7:0.20,0.30,-0.6;cube_8:0.20,0.15,0.9}
R=/home/ubuntu/.ros/lite6_handeye
mkdir -p "$HOME/.cache/genesis"
docker run -d --name $NAME --init --runtime nvidia --ipc host --cpus 6 --memory 6g -p 127.0.0.1:$PORT:8085 \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
  -e DISPLAY="${DISPLAY:-:0}" -v /tmp/.X11-unix:/tmp/.X11-unix -e PYTHONDONTWRITEBYTECODE=1 \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GUI="${GUI:-true}" -e APP_ONLY=1 -e CUBES="$CUBES" -e POSES="$POSES" -e LAMP="$LAMP" \
  -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$ROOT/docker/data/sim_scripts:$R/sim_scripts:ro" \
  -v "$ROOT/cad/piramide_3_cubos:$R/ensambles:ro" -v "$HOME/.cache/genesis:/home/ubuntu/.cache" lite6_genesis:jazzy \
  bash $R/sim_scripts/genesis_test.sh survey $R/ensambles/piramide_3_cubos_h1.5mm.usda >/dev/null
echo "Abriendo la simulación (~1 min)..."
for _ in $(seq 90); do
  docker logs $NAME 2>&1 | grep -q "app lista" && { echo "Lista: http://127.0.0.1:$PORT"; exit 0; }
  [ -n "$(docker ps -q --filter "name=^$NAME\$")" ] || break
  sleep 2
done
docker logs --tail 20 $NAME; exit 1
