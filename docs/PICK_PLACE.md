# Pick & place con ventosa (Etapa 1)

Estado al 2026-12-01: **validado en simulación**. Falta detectar las piezas con la cámara y pasar al
robot real.

## Mesa y zonas

Mesa de 80 × 80 cm con el Lite 6 en el centro, cubierta por la placa metálica de 5 mm sobre la que
apoya la base: la superficie de trabajo es la cara de la placa, **z = 0 en `link_base`** (verificado con
el ChArUco). +X es el lado de la persona y por ahora se trabaja solo en el frente. Las zonas son los
marcos de cinta de la mesa real, medidos el 2026-12-02 con un barrido de la cámara (mapa a escala en
`docker/data/mapa_mesa.png`). Están en `config/lite6_handeye.yaml` (sección `pick_place`) y en el mundo
`sim/worlds/pick_place.sdf`.

| Elemento | Centro (mm) | Marco exterior | Zona de trabajo (interior) |
|---|---|---|---|
| Recogida (cinta verde) | (270, 237.5) | x 210–330, y 165–310 | 84 × 109 mm |
| Armado (cinta clara) | (265, −230) | x 210–320, y −300…−160 | 74 × 104 mm |
| ChArUco 5×7 de 30 mm (fijo) | (296, −4), giro 0.7° | x 220–373, y −107…102 | — |

Alcance con la ventosa vertical: radio de 0.10 a 0.425 m (IK). En la simulación hay un cubo verde de
30 mm en la zona de recogida.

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

## Robot real (2026-12-02)

| Paso | Resultado |
|---|---|
| Ventosa | `set_vacuum_gripper` con `sync=False` (con `sync=True` la orden queda en la cola de movimientos y no se ejecuta con el robot quieto). `get_vacuum_gripper` devuelve `ret=10` y, junto con `get_tgpio_digital`, disparó el error C19: no se usa (`verify_grasp: none`) |
| Hand-eye | Recalibrado: 23/25 poses, 2.42 mm / 0.48° RMS. La calibración del 16/11 da 7.7 mm sobre las muestras nuevas: la cámara se había movido en el soporte |
| Exactitud cámara → ventosa | `touch_test.py` sobre el ChArUco: 1.5–3.3 mm sin corrección, ≤ 0.35 mm con `xy_correction.yaml` (afín, 4 puntos, validada en un 5.º). Fuera de esa zona sin validar |
| Zona de recogida | ArUco DICT_4X4_50 id 5 de 40 mm fijo, centro (276.2, 276.2) mm, con foto de referencia vacía (`zone_learn.py`, `zonas.yaml`) |
| Detección del cubo verde | Diferencia con la foto vacía + ajuste de silueta: mejor con lado 29 mm (residuo ~4–5 px) |
| Primer pick | `real_pick_test.py`: lo levantó 10 cm y lo devolvió a 0.3 mm de donde estaba |
| Entrega a la persona | `handover_test.py`: persona más cercana a 0.7 m, giro hacia ella, tirón detectado con 5.07 N·m sobre la base de J1–J3 (umbral 1.5), vacío apagado y retirada |

### Entrega con el nodo `handover` (2026-12-02)

`handover_real.sh` lanza el `person_tracker` (sin cambios, en pausa, sin ir a vigilancia al inicio) y el
nodo `handover`; `ros2 service call /handover/deliver std_srvs/srv/Trigger` lanza una entrega y
`handover_loop.sh N` la repite. Estado en `/handover/state`.

| Hallazgo en el robot real | Solución |
|---|---|
| Al mirar hacia arriba, el conector del cable de la ventosa chocaba con el antebrazo: err 31 (colisión), err 22 y J5 sobrecalentada (err 15, hubo que dejarla enfriar) | `camera_roll_180` en el tracker: cámara girada 180° (J6 + 180°) como cámara virtual (imagen rotada, X con giro en z, K reflejada). Cámara a 0.46 m en la entrega para que J5 no llegue a su límite |
| La ventosa no sujeta para tirar: la persona aprieta la pieza contra ella | Contacto = desvío de par J1-J3 > 1.5 N·m o desplazamiento > 0.2° con el tracker sin comandos (topic y acción del controlador); suelta al instante si el par pasa 3 N·m. Según el intento avisa el par o solo el desplazamiento |
| Bordes del ArUco y piezas que lo tocan se fusionaban en la detección por diferencia | Filtro de saturación (S > 70): mesa, cinta y ArUco S <= 30, cubos S >= 147 |
| El ArUco es solo referencia | Se busca en toda la vista y se toma la pieza alcanzable (radio 420 mm) más cercana al ArUco |

Validación: 6 entregas completas sin error del robot con la cámara girada (cubos rojo, verde y azul),
45-57 s cada una. Sensibilidad de colisión del robot en 2 (en tiempo de ejecución, vuelve a 3 al apagarlo).

### Altura de la pieza y pilas (2026-12-02)

Con el lado conocido (29 mm), el ajuste de silueta con alto libre (`fit_height`, prisma apoyado en la mesa)
estima la altura: la cara de arriba se ve más grande cuanto más cerca está de la cámara.

| Vista | Pila de 2 (58 mm) | Cubos (redondeo) |
|---|---|---|
| Observación, cámara a 0.20 m, en diagonal | 54.6 mm | 2 ✅ |
| Cámara a 0.30 m | 43.0 mm | 1 ❌ (de lejos la escala casi no cambia) |
| Cerca, cámara a 0.18 m justo encima | 54.3-55.5 mm | 2 ✅ |

Siempre ~3.5 mm (6 %) de menos: error sistemático (probablemente la z de la calibración). Por eso se agarra a
`n cubos x lado`. Flujo en `handover`: vista amplia (ubica piezas, tolera 2x residuo) -> cámara a
`near_view_m` (0.18) justo encima -> alto con solo el tono del centro (`dominant_hue`, ±15; el cubo de arriba
de una pila de colores algo corrida) y `min_sat` 120 (sin foto de referencia) -> agarre a n x 29 mm.

- `stack_pick_test.py`: agarró el cubo de arriba de una pila (azul sobre verde), lo levantó y lo devolvió
  (la pila se movió 0.5 mm).
- `height_test.py [--altura h] [--cerca h]`: mide alturas sin agarrar.
- Entregas desde la pila con `handover`: cubo azul (54.5 mm -> 2) y rojo (55.5 mm -> 2), ambas completas.

**Pendiente (2026-12-02):** la entrega siguiente abortó ("de cerca no veo la pieza"): el cubo verde estaba
pegado a la cinta verde del marco (mismo tono ~80, S > 120) y de cerca la mancha los une (residuo 23 px).
Opciones: quitar/cambiar esa cinta, o al medir de cerca quedarse con la componente que contiene el centro y
recortarla con la silueta esperada. La foto de referencia de la vista amplia sí descarta la cinta.

