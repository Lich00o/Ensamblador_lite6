#!/bin/bash
# Entrena en Genesis la política de la ZED 2i hasta una hora dada (sim_scripts/genesis_train_zed.py).
#   docker/start_train_zed_sim.sh "12:00"             # o "tomorrow 12:00", "+2 hours"
#   docker/start_train_zed_sim.sh "12:00" --envs 128  # menos copias, si falta memoria de GPU
#   docker/start_train_zed_sim.sh view [N] [--piece-colors verde:cian,rojo:naranja]   # ventana 3D con N robots (4) y lo último aprendido
#   docker/start_train_zed_sim.sh measure             # dónde apoya la ventosa sobre el cubo: centrado_*.png y .csv
#   docker/start_train_zed_sim.sh pick --piece-colors verde:cian,rojo:naranja [--recolor] [--view]  # toma cubos de otros colores
#   docker/start_train_zed_sim.sh fine [opciones]     # ajuste fino con dos fotos: genesis_fine_center.py (--help)
#   docker/start_train_zed_sim.sh camera [opciones]   # óptica y montaje de la ZED: supuestos o reales (--help)
#   docker/start_train_zed_sim.sh status | stop       # stop guarda antes de salir
# Reanuda desde last.pt si ya hay uno en la carpeta de salida. Para empezar de cero, usar otra: OUT=... al lanzar.
# El contenedor no tiene red (--network none): no puede ver ni mover el robot real.
set -e
NAME=lite6_train_zed
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT=${OUT:-$ROOT/docker/data_train_zed_sin_marcos}
DATA="$ROOT/docker/data"
# parámetros de la ZED (reales en docker/data/zed2i_camera.yaml; ideales si falta): lite6_handeye.zed_camera
CAM=(); [ -f "$DATA/zed2i_camera.yaml" ] && CAM=(-v "$DATA/zed2i_camera.yaml:/home/ubuntu/.ros/lite6_handeye/zed2i_camera.yaml:ro")
case ${1:-status} in
  camera) shift
     exec docker run --rm --init --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/aqui:ro" -w /aqui \
       -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$DATA:/home/ubuntu/.ros/lite6_handeye" lite6_genesis:jazzy \
       bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
                exec python3 -m lite6_handeye.zed_camera "$@"' _ "$@" ;;
  fine) shift
     docker run --rm --init --runtime nvidia --network none --cpus 4 --memory 6g -e PYTHONDONTWRITEBYTECODE=1 \
       -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
       -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$DATA/sim_scripts:/scripts:ro" "${CAM[@]}" \
       -v "$HOME/.cache/genesis:/home/ubuntu/.cache" -v "$OUT:/data" lite6_genesis:jazzy \
       bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
                exec python3 -u /scripts/genesis_fine_center.py --out /data "$@"' _ "$@" 2>&1 | grep --line-buffered -E "MEDIDA|Error|error|usage|--"
     exit 0 ;;
  status) docker ps -a --filter "name=^$NAME\$" --format '{{.Names}}: {{.Status}}'
          docker logs --tail 5 $NAME 2>&1 || true; cat "$OUT/resumen.md" 2>/dev/null || true; exit 0 ;;
  measure) # con las imágenes del visor (distintas a las del entrenamiento) y con las del entrenamiento
     shift; for M in visor entrenamiento; do
       docker run --rm --init --runtime nvidia --network none --cpus 4 --memory 6g -e PYTHONDONTWRITEBYTECODE=1 \
         -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
         -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$ROOT/docker/data/sim_scripts:/scripts:ro" \
         -v "$HOME/.cache/genesis:/home/ubuntu/.cache" -v "$OUT:/data" "${CAM[@]}" lite6_genesis:jazzy \
         bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
                  exec python3 -u /scripts/genesis_train_zed.py --out /data --measure "$@"' _ $M "$@" 2>&1 | grep -E "MEDIDA|Error"
     done; exit 0 ;;
  pick) shift
     exec docker run --rm --init --runtime nvidia --network none --ipc host --cpus 4 --memory 6g \
       -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
       -e DISPLAY="${DISPLAY:-:0}" -e PYTHONDONTWRITEBYTECODE=1 -v /tmp/.X11-unix:/tmp/.X11-unix \
       -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$ROOT/docker/data/sim_scripts:/scripts:ro" \
       -v "$HOME/.cache/genesis:/home/ubuntu/.cache" -v "$OUT:/data:ro" "${CAM[@]}" lite6_genesis:jazzy \
       bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
                exec python3 -u /scripts/genesis_pick_test.py --out /data "$@"' _ "$@" ;;
  view) # proceso aparte: cerrar la ventana no afecta al entrenamiento
     exec docker run --rm --name ${NAME}_view --init --runtime nvidia --network none --ipc host --cpus 4 --memory 6g \
       -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
       -e DISPLAY="${DISPLAY:-:0}" -e PYTHONDONTWRITEBYTECODE=1 -v /tmp/.X11-unix:/tmp/.X11-unix \
       -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$ROOT/docker/data/sim_scripts:/scripts:ro" \
       -v "$HOME/.cache/genesis:/home/ubuntu/.cache" -v "$OUT:/data:ro" "${CAM[@]}" lite6_genesis:jazzy \
       bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
                exec python3 -u /scripts/genesis_train_zed.py --out /data --view "$@"' _ "${2:-4}" "${@:3}" ;;
  stop) docker stop -t 90 $NAME; exit 0 ;;
esac
UNTIL=$(date -d "$1" +%s); shift
[ "$UNTIL" -gt "$(date +%s)" ] || { echo "esa hora ya pasó: $(date -d @"$UNTIL")"; exit 1; }
[ -z "$(docker ps -q --filter "name=^$NAME\$")" ] || { echo "ya hay un entrenamiento en marcha"; exit 1; }
mkdir -p "$OUT" "$HOME/.cache/genesis"
docker rm $NAME >/dev/null 2>&1 || true
# Si falla (p. ej. otro programa ocupó la memoria de la GPU), reinicia y sigue desde last.pt
docker run -d --name $NAME --init --restart on-failure:20 --runtime nvidia --network none --shm-size 1g \
  --cpus 10 --memory 12g -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$ROOT/src/lite6_handeye:/ws/src/lite6_handeye:ro" -v "$ROOT/docker/data/sim_scripts:/scripts:ro" \
  -v "$HOME/.cache/genesis:/home/ubuntu/.cache" -v "$OUT:/data" "${CAM[@]}" lite6_genesis:jazzy \
  bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
           exec python3 -u /scripts/genesis_train_zed.py --out /data "$@"' _ --until "$UNTIL" "$@" >/dev/null
echo "Entrenando hasta $(date -d @"$UNTIL"). Resultados en $OUT"
