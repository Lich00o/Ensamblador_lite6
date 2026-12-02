#!/bin/bash
# Detiene TODO lo que corre en un dominio ROS (por defecto 43, la sim) dentro de lite6_gpu, sin tocar
# los otros dominios (robot real 42 / sim 43), que corren en el mismo contenedor con procesos del mismo nombre
# (move_group, robot_state_publisher...). Identifica los procesos por ROS_DOMAIN_ID en su entorno.
# Sin esto quedaban huérfanos (p. ej. un parameter_bridge) que duplicaban /clock: el reloj saltaba
# hacia atrás y el controlador abortaba trayectorias.
# Uso (en lite6_gpu): sim_stop.sh [dominio]
DOM=${1:-43}
# este script y quienes lo llamaron (pueden tener el mismo ROS_DOMAIN_ID): no matarlos
SELF=" "; p=$$
while [ "$p" -gt 1 ]; do SELF+="$p "; p=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null || echo 1); done
# ¿p desciende de este script? (subshells y comandos propios heredan el mismo ROS_DOMAIN_ID)
mine() {
  local q=$1
  while [ "$q" -gt 1 ]; do
    [ "$q" = "$$" ] && return 0
    q=$(awk '{print $4}' "/proc/$q/stat" 2>/dev/null || echo 1)
  done
  return 1
}
pids() {
  for p in $(pgrep -u "$(id -u)" .); do
    [[ "$SELF" == *" $p "* ]] && continue
    { tr '\0' '\n' < "/proc/$p/environ"; } 2>/dev/null | grep -qx "ROS_DOMAIN_ID=$DOM" || continue
    # solo ROS, Gazebo y nuestros scripts: no una terminal (docker exec -it ... bash) del mismo dominio
    { tr '\0' ' ' < "/proc/$p/cmdline"; } 2>/dev/null \
      | grep -qE '/opt/ros/|/ws/install/|ros2 |gz sim|ruby|_bridge|sim_scripts/' || continue
    mine "$p" || echo "$p"
  done
}
P=$(pids)
[ -z "$P" ] && { echo "nada corriendo en el dominio $DOM"; exit 0; }
kill -INT $P 2>/dev/null
for _ in $(seq 1 20); do [ -z "$(pids)" ] && break; sleep 0.5; done
P=$(pids)
[ -n "$P" ] && kill -9 $P 2>/dev/null && sleep 0.5
echo "dominio $DOM: quedan $(pids | wc -w) procesos"
