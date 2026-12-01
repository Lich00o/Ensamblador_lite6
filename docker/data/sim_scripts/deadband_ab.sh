#!/bin/bash
# Prueba A/B de la zona muerta del person_tracker siguiendo a la persona más cercana.
# Uso (en lite6_gpu, con el tracker corriendo y enable_motion=true):
#   deadband_ab.sh [espera_s] [duración_s]   -> log en /tmp/deadband_ab.log
# Espera a que la persona se ubique, activa "Más cercana" + seguimiento (MUEVE EL ROBOT), mide con
# 5/2 y con 2/0.5, y deja la zona muerta en 5/2 con el seguimiento activo.
# Lanzar con docker exec -d: si se corta el SSH la prueba sigue y no deja parámetros a medias.
source /ws/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
WAIT=${1:-40}; DUR=${2:-45}
M="$(dirname "$0")/measure_deadband.py"
PS="ros2 param set --no-daemon --spin-time 4 /person_tracker"
PG="ros2 param get --no-daemon --spin-time 4 /person_tracker"
val() { $PG "$1" | grep -oE '[0-9.]+$|True|False'; }

echo "$(date +%T) esperando ${WAIT} s a que la persona se ubique"
sleep "$WAIT"
$PS auto_select_target true | grep -q successful || { echo "falló auto_select_target"; exit 1; }
ros2 service call /person_tracker/set_tracking std_srvs/srv/SetBool "{data: true}" | grep -q "success=True" \
  || { echo "falló set_tracking"; exit 1; }
echo "$(date +%T) seguimiento ACTIVO (más cercana)"
sleep 5
for pair in "5.0 2.0" "2.0 0.5"; do
  set -- $pair
  $PS deadband_enter_deg "$1" >/dev/null; $PS deadband_exit_deg "$2" >/dev/null
  e=$(val deadband_enter_deg); x=$(val deadband_exit_deg)
  echo; echo "===== $(date +%T) zona muerta verificada: $e / $x ====="
  if [ "$e" = "$1" ] && [ "$x" = "$2" ]; then python3 "$M" "$DUR"; else echo "NO COINCIDE, salto"; fi
done
$PS deadband_enter_deg 5.0 >/dev/null; $PS deadband_exit_deg 2.0 >/dev/null
echo; echo "$(date +%T) fin: zona muerta $(val deadband_enter_deg)/$(val deadband_exit_deg)," \
  "más cercana $(val auto_select_target), seguimiento activo"
