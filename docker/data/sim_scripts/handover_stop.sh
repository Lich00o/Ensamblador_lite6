#!/bin/bash
# Detiene todas las instancias de handover_real.sh, person_tracker y el nodo handover (SIGINT no alcanza:
# deja nodos duplicados con el mismo nombre). La app web y el bringup siguen corriendo.
PATS=("sim_scripts/handover_rea[l].sh" "sim_scripts/pt_rea[l].sh" "lite6_handeye[.]handover_node"
      "lib/lite6_handeye/person_tracke[r]")
for p in "${PATS[@]}"; do pkill -TERM -f "$p"; done
sleep 3
for p in "${PATS[@]}"; do pkill -KILL -f "$p"; done
sleep 1
echo "quedan: $(pgrep -fc 'lite6_handeye[.]handover_node|lib/lite6_handeye/person_tracke[r]')"
