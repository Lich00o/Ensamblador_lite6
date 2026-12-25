#!/bin/bash
# Pruebas del simulador Genesis de punta a punta. Dentro del contenedor (docker compose run --rm sim-genesis):
#   bash ~/.ros/lite6_handeye/sim_scripts/genesis_test.sh check       control, ventosa y cámara (fases 3-5)
#   bash ~/.ros/lite6_handeye/sim_scripts/genesis_test.sh calib       calibración mano-ojo vs X verdadero
#   bash ~/.ros/lite6_handeye/sim_scripts/genesis_test.sh assembly [archivo.usda]   pirámide de 3 cubos
#   bash ~/.ros/lite6_handeye/sim_scripts/genesis_test.sh survey      barrido desde la app web (KEEP=1: queda abierta)
# Cada prueba levanta y cierra su propia simulación en el dominio $DOM (50 por defecto). Todo se escribe en
# $OUT (/tmp/genesis_<prueba>): no toca las calibraciones del robot real que están en ~/.ros/lite6_handeye.
TEST=${1:-check}
export ROS_DOMAIN_ID=${DOM:-50}
OUT=${OUT:-/tmp/genesis_$TEST}
DIR="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
mkdir -p "$OUT"
export SIM_GT=$OUT/sim_ground_truth.yaml
SIM_ARGS=(gui:="${GUI:-false}" rviz:=false ground_truth_file:="$SIM_GT")
PIDS=()
stop() { for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done; sleep 3
         for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done; }
trap stop EXIT
bg() { local log=$1; shift; setsid "$@" > "$log" 2>&1 < /dev/null & PIDS+=($!); }
# espera (s) patrón archivo [patrón de error]
wait_log() { for _ in $(seq $(($1 * 2))); do grep -qE "$2" "$3" 2>/dev/null && return 0
             [ -n "$4" ] && grep -qE "$4" "$3" 2>/dev/null && return 1; sleep 0.5; done; return 1; }
sim() { bg "$OUT/sim.log" ros2 launch lite6_handeye sim_genesis.launch.py "${SIM_ARGS[@]}" "$@"
        wait_log 240 "simulación Genesis lista" "$OUT/sim.log" "process has died" \
          || { echo "la simulación no arrancó:"; tail -30 "$OUT/sim.log"; exit 1; }; }

# POSES='cube_4:0.2,0.1,0.3;...' (x, y, giro) coloca cubos; con la ZED se detecta por la profundidad (COLOR_ONLY=1: por color)
# survey y assembly: ZED 2i montada según el CAD; CAMERA=astra_pro_plus para la Orbbec
export CAMERA=${CAMERA:-zed2i}
CAM=(camera_model:="$CAMERA"); [ "$CAMERA" = zed2i ] && CAM+=(cam_error:="0 0 0 0 0 0")
[ -n "$POSES" ] && CAM+=(piece_poses:="$POSES")          # ros2 launch no acepta argumentos vacíos
[ -n "$LAMP" ] && CAM+=(lamp:="$LAMP")                    # "x y z" | no
[ "$TEST" = assembly ] && [ -n "$CUBES" ] && CAM+=(piece_colors:="$CUBES")

case $TEST in
check)
  sim world:=pick_place.sdf pieces:=cube_1,cube_2,cube_3
  python3 "$DIR/genesis_check.py" "${@:2}" ;;
calib)
  # mismos parámetros, pero con el resultado en $OUT en vez de la calibración real
  python3 - "$OUT" <<'PY'
import sys, yaml
from ament_index_python import get_package_share_directory as sh
p = yaml.safe_load(open(sh('lite6_handeye') + '/config/lite6_handeye.yaml'))
p['handeye_auto_calibrator']['ros__parameters']['output_dir'] = sys.argv[1]
yaml.safe_dump(p, open(sys.argv[1] + '/params.yaml', 'w'))
PY
  sim params_file:="$OUT/params.yaml"
  wait_log 60 "You can start planning now" "$OUT/sim.log" || { echo "move_group no arrancó"; exit 1; }
  bg "$OUT/calib.log" ros2 launch lite6_handeye auto_calibrate.launch.py camera:=sim \
     params_file:="$OUT/params.yaml" n_poses:="${N_POSES:-20}"
  wait_log 30 "Listo" "$OUT/calib.log"
  ros2 service call /handeye_auto_calibrator/start std_srvs/srv/Trigger > /dev/null
  wait_log 900 "RESULTADO" "$OUT/calib.log" "sin resultado|calibración abortada|abortando" \
    || { tail -30 "$OUT/calib.log"; exit 1; }
  sleep 1; grep -E "RESULTADO|muestras usadas|consistencia" "$OUT/calib.log"
  ros2 run lite6_handeye compare_gt "$OUT/lite6_zed_calib.yaml" --gt "$SIM_GT"
  python3 - "$OUT/lite6_zed_calib.yaml" "$SIM_GT" <<'PY'
import sys
from lite6_handeye import calib_io
e = calib_io.compare(*map(calib_io.load_result, sys.argv[1:3]))['eef_to_optical']
ok = e['trans_mm'] < 3 and e['rot_deg'] < 1
print(('OK' if ok else 'FALLA') + f": {e['trans_mm']:.2f} mm, {e['rot_deg']:.3f}° (meta < 3 mm y < 1°)")
sys.exit(not ok)
PY
  ;;
assembly)
  USD=${2:-$HOME/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda}
  [ -f "$USD" ] || { echo "no existe $USD (copiarlo desde cad/ a docker/data/ensambles)"; exit 1; }
  sim world:=pick_place.sdf pieces:=cube_1,cube_2,cube_3 "${CAM[@]}"
  python3 "$DIR/genesis_assembly.py" "$USD" "$OUT" ;;
survey)
  USD=${2:-$HOME/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda}
  [ -f "$USD" ] || { echo "no existe $USD"; exit 1; }
  export CUBES=${CUBES:-cube_1:verde,cube_2:rojo,cube_3:amarillo}
  sim world:=pick_place.sdf pieces:="$(sed 's/:[^,]*//g' <<< "$CUBES")" piece_colors:="$CUBES" "${CAM[@]}"
  python3 "$DIR/genesis_survey.py" "$USD" "$OUT" ;;
*) echo "prueba desconocida: $TEST"; exit 2 ;;
esac
