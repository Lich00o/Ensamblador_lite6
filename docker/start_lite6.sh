#!/bin/bash
# Levanta todo el proyecto en lab4-0 con una instrucción (en el host, fuera del contenedor):
#   ~/Projects/lite6_zed/docker/start_lite6.sh          # arranca (o deja como está lo que ya corre)
#   ~/Projects/lite6_zed/docker/start_lite6.sh stop     # detiene tracker + handover (el bringup sigue)
# Pasos: contenedor lite6_gpu -> bringup del robot real (si no corre) -> habilitar robot (no lo mueve) ->
# person_tracker + handover + app web en el puerto 8081 (una sola instancia de cada uno).
# Antes: robot encendido y nadie en su alcance. Después, entrega: handover_loop.sh 1 (ver al final).
C=lite6_gpu
S=/home/ubuntu/.ros/lite6_handeye/sim_scripts
ROS="source /ws/install/setup.bash; export ROS_DOMAIN_ID=42"

if [ "$1" = stop ]; then
  docker exec $C bash $S/handover_stop.sh
  exit
fi

ping -c1 -W2 192.168.1.153 >/dev/null || { echo "el robot (192.168.1.153) no responde: ¿está encendido?"; exit 1; }
docker start $C >/dev/null || exit 1
nvidia-smi -L >/dev/null 2>&1 || echo "AVISO: la GPU no responde (detector en CPU, más lento). Reiniciar lab4-0 la recupera."

if docker exec $C bash -c "$ROS; ros2 node list --no-daemon --spin-time 3 2>/dev/null | grep -q '^/ufactory_driver$'"; then
  echo "bringup: ya corre"
else
  echo "bringup: lanzando (~1 min)..."
  docker exec $C bash $S/run_real_bringup.sh 2>&1 | grep -E "OK|ERROR|error" | tail -4
fi

echo "robot: habilitando (no se mueve)"
docker exec $C bash -c "$ROS
for s in 'clean_error xarm_msgs/srv/Call {}' 'motion_enable xarm_msgs/srv/SetInt16ById {id: 8, data: 1}' \
         'set_mode xarm_msgs/srv/SetInt16 {data: 1}' 'set_state xarm_msgs/srv/SetInt16 {data: 0}'; do
  set -- \$s; n=\$1; t=\$2; shift 2
  ros2 service call /ufactory/\$n \$t \"\$*\" 2>&1 | grep -q 'ret=0' || echo \"  \$n falló\"
done
sleep 1
timeout 6 ros2 topic echo --once --no-daemon /ufactory/robot_states xarm_msgs/msg/RobotMsg 2>&1 \
  | grep -E '^(state|mode|err):' | tr '\n' ' '; echo"

echo "tracker + handover: reiniciando (una sola instancia)"
docker exec $C bash $S/handover_stop.sh >/dev/null
docker exec -d -e WEB_PORT=8081 $C bash -c "exec bash $S/handover_real.sh > /tmp/handover_real.out 2>&1"
for i in $(seq 30); do
  sleep 2
  docker exec $C grep -q "listo: llamar" /tmp/handover.log 2>/dev/null \
    && docker exec $C grep -q "person_tracker listo" /tmp/person_tracker.log 2>/dev/null && break
done
docker exec $C bash -c "$ROS; sleep 2; L=\$(ros2 node list --no-daemon --spin-time 4 2>/dev/null)
echo \"  nodos: person_tracker=\$(echo \"\$L\" | grep -c '^/person_tracker$') handover=\$(echo \"\$L\" | grep -c '^/handover$') web=\$(echo \"\$L\" | grep -c tracker_web)\""

cat <<MSG

Listo. Desde la notebook: ssh -f -N -L 8081:localhost:8081 lab4-0  ->  http://localhost:8081
Entrega (cubo cerca del ArUco, nadie en el alcance del brazo):
  docker exec $C bash $S/handover_loop.sh 1
Detener tracker + handover: $0 stop
MSG
