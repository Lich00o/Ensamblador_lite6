# Pick & place con ventosa (Etapa 1)

Estado al 2026-12-01: **validado en simulación**. Falta detectar las piezas con la cámara y pasar al
robot real.

## Mesa y zonas

Mesa de 80 × 80 cm con el Lite 6 en el centro, sobre una placa metálica de 5 mm: la superficie de
la mesa queda en z = −0.005 m de `link_base` (`table.z`). Marco de la mesa = `link_base`; +X es el
lado de la persona. Las coordenadas están en `config/lite6_handeye.yaml` (sección `pick_place`) y en el mundo
`sim/worlds/pick_place.sdf`.

| Zona | Centro (m) | Tamaño | Color en la sim |
|---|---|---|---|
| Recogida | (0.28, 0.00) | 12 × 12 cm | verde |
| Armado | (0.00, 0.28) | 12 × 12 cm | azul |
| Descarte | (0.00, −0.28) | 10 × 10 cm | rojo |

Alcance con la ventosa vertical: radio de 0.10 a 0.425 m (IK). Las esquinas de la mesa quedan fuera.

## Ventosa

Vacuum Gripper Lite sobre el disco de 10 mm del soporte de cámara: la punta (TCP) está a **71 mm** de
`link_eef`. El nodo usa los servicios del driver xArm, que en la simulación imita `sim_vacuum`:

- `/ufactory/set_vacuum_gripper` (`xarm_msgs/srv/VacuumGripperCtrl`)
- `/ufactory/get_vacuum_gripper` (`xarm_msgs/srv/GetInt16`, `data = 1` si sostiene una pieza)

En la simulación, la ventosa solo agarra la pieza cuya cara superior toca la punta.

## Correrlo en simulación (lab4-0)

La simulación usa `ROS_DOMAIN_ID=43` para no cruzarse con el robot real (42).

```bash
# 1. Simulación sin GUI (ventosa y piezas se activan con el mundo pick_place)
docker exec -d -e ROS_DOMAIN_ID=43 lite6_gpu bash -c "source /ws/install/setup.bash; \
  exec ros2 launch lite6_handeye sim_gazebo.launch.py world:=pick_place.sdf gui:=false rviz:=false person_usd:=none > /tmp/sim.log 2>&1"

# 2. Nodo de pick & place (espera órdenes en ~/run)
docker exec -d -e ROS_DOMAIN_ID=43 lite6_gpu bash -c "source /ws/install/setup.bash; \
  exec ros2 run lite6_handeye pick_place --ros-args --params-file /ws/src/lite6_handeye/config/lite6_handeye.yaml \
  -p use_sim_time:=true > /tmp/pp.log 2>&1"

# 3. N rondas: cada una apila las 3 piezas en armado y las devuelve en fila a recogida
docker exec -e ROS_DOMAIN_ID=43 lite6_gpu bash -c "source /ws/install/setup.bash; \
  ros2 param set /pick_place rounds 4; ros2 service call /pick_place/run std_srvs/srv/Trigger"
```

Cada colocación se publica en `/pick_place/results` (JSON) y la respuesta de `~/run` trae el resumen.

## Simulación con la cámara del robot real

Para que la simulación vea como el robot real, lanzarla con la calibración y los intrínsecos reales:

```bash
ros2 launch lite6_handeye sim_gazebo.launch.py world:=pick_place.sdf gui:=false rviz:=false person_usd:=none \
  camera_x:=/home/ubuntu/.ros/lite6_handeye/lite6_zed_calib.yaml \
  camera_intrinsics:=/home/ubuntu/.ros/lite6_handeye/orbbec_intrinsics.yaml
```

El soporte (cuna v3 + tapa) y la ventosa sobre el disco de 10 mm ya son los del adaptador real.
Gazebo renderiza con fx, fy, cx y cy reales (verificado: la detección da 0.12–0.15 mm). La distorsión
(`camera_distortion:=true`) **no** se usa: gz la aplica con otra convención que OpenCV, y la
detección empeora a 0.3–1 mm en los bordes por ese desajuste, que no existe en el robot real.

## Resultados

| Prueba | Transferencias | Error XY | Reintentos | Tiempo |
|---|---|---|---|---|
| Sim, 1 + 4 rondas (torre de 3 y vuelta) | 30/30 ≤ 3 mm | medio 0.01 mm, máx 0.07 mm | 0 | ~12 s por transferencia |

El error es casi cero porque la simulación conoce la pose exacta de cada pieza. En el robot real el
error va a venir de la calibración hand-eye (hoy 1.93 mm) y de la detección por cámara.

## Pendiente

1. Detectar las piezas en la zona de recogida con la cámara (`piece_source` distinto de `sim`).
2. Robot real: habilitar `set_vacuum_gripper` / `get_vacuum_gripper` en el driver (vienen en `false` en
   `xarm_api/config/xarm_params.yaml`), recalibrar hand-eye y fijar el marco de la mesa con un ChArUco.
