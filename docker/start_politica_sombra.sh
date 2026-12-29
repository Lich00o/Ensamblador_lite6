#!/bin/bash
# Prueba la red entrenada en Genesis con la ZED 2i y las articulaciones reales, SIN mover el robot (modo sombra).
#   docker/start_politica_sombra.sh                       # brazo quieto, ventosa vertical, J6 cerca de 90°, cámara a 30-43.5 cm,
#                                                         # un cubo verde, uno rojo y uno amarillo a la vista
#   docker/start_politica_sombra.sh --npz /datos/diag/torre.npz   # con una captura guardada en docker/data
#   docker/start_politica_sombra.sh ver | ver-stop        # cámara en http://127.0.0.1:8091 para acomodar los cubos (solo lee)
#   docker/start_politica_sombra.sh ir [--vista 1] [--go] # MUEVE EL ROBOT con --go: vista N del barrido. Sin --go, solo el plan
#   docker/start_politica_sombra.sh agarre --color rojo [--go]   # MUEVE EL ROBOT con --go: toma un cubo y lo devuelve
#   docker/start_politica_sombra.sh contacto medir | ir N --go | subir --go | error N A B | ajuste   # exactitud con el ChArUco
#   docker/start_politica_sombra.sh estereo plan | tomar --go | resolver   # calibración mano-ojo con las dos lentes
#   docker/start_politica_sombra.sh juego plan | tomar --go | resolver     # juego de cada articulación
# Necesita: lite6_zed2i en marcha, la imagen lite6_politica:jazzy (docker/Dockerfile.politica) y la red en
# docker/data_train_zed_sin_marcos/best.pt (docs/SIM_GENESIS.md). DATOS=... para usar otra carpeta en /datos.
# Resultados: docker/data_politica_sombra/
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/docker/data_politica_sombra"; NET="$ROOT/docker/data_train_zed_sin_marcos/best.pt"
[ -f "$NET" ] || { echo "falta la red: $NET"; exit 1; }
mkdir -p "$OUT"
SCRIPT=politica_sombra.py; MODO=(--rm)
case "$1" in
  ver) shift; SCRIPT=ver_zona.py; docker rm -f lite6_ver_zona >/dev/null 2>&1 || true; MODO=(-d --name lite6_ver_zona) ;;
  ver-stop) docker rm -f lite6_ver_zona; exit 0 ;;
  ir) shift; SCRIPT=ir_barrido.py ;;
  agarre) shift; SCRIPT=agarre_prueba.py ;;
  contacto) shift; SCRIPT=contacto_charuco.py ;;
  estereo) shift; SCRIPT=calib_estereo.py ;;
  juego) shift; SCRIPT=juego_articular.py ;;
esac
if [[ " $* " == *" --go "* ]] && [ -n "$(docker ps -q --filter "name=^lite6_app$")" ]; then
  echo "la app de armado está abierta y también manda al robot: primero docker/start_app_zed.sh stop"; exit 1
fi
[[ " $* " == *" --go "* ]] && MODO=(--rm --name lite6_mueve)     # nombre fijo: uno solo a la vez, y start_app_zed.sh lo ve
exec docker run "${MODO[@]}" --init --network host --ipc host --cpus 4 --memory 4g -e PYTHONDONTWRITEBYTECODE=1 \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e PYTHONPATH=/codigo \
  -v "$ROOT/src/lite6_handeye:/codigo:ro" -v "$ROOT/docker/data/sim_scripts:/scripts:ro" -v "$NET:/red/best.pt:ro" \
  -v "$ROOT/docker/data/zed2i_camera.yaml:/home/ubuntu/.ros/lite6_handeye/zed2i_camera.yaml:ro" \
  -v "${DATOS:-$ROOT/docker/data}:/datos:ro" -v "$OUT:/salida" lite6_politica:jazzy \
  bash -c 'SCRIPT=$1; shift; source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash; export PYTHONPATH=/codigo:$PYTHONPATH
           exec python3 -u /scripts/$SCRIPT "$@"' _ $SCRIPT "$@"
