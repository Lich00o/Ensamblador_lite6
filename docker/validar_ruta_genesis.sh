#!/bin/bash
# Comprueba en Genesis (GPU) que un plan de docker/data_politica_sombra no choca. NO mueve el robot.
#   docker/validar_ruta_genesis.sh estereo_plan.json | juego_plan.json     termina con 1 si algo choca
# Necesita la imagen lite6_genesis:jazzy (docs/SIM_GENESIS.md). La primera vez tarda unos 80 s.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec timeout 240 docker run --rm --init --network none --gpus all -v genesis_cache:/home/ubuntu/.cache \
  -v "$ROOT/docker/data/sim_scripts:/scripts:ro" -v "$ROOT/docker/data/zed2i_camera.yaml:/datos/zed2i_camera.yaml:ro" \
  -v "$ROOT/docker/data_politica_sombra:/salida:ro" -v "$ROOT/src/lite6_handeye:/codigo:ro" -e ZED_YAML=/datos/zed2i_camera.yaml \
  lite6_genesis:jazzy bash -c 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash; export PYTHONPATH=/codigo:$PYTHONPATH
  exec python3 /scripts/choque_genesis.py "/salida/$1"' _ "${1:?falta el plan}"
