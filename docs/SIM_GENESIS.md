# Simulador Genesis World

Alternativa a Gazebo (`sim_gazebo.launch.py`) con las mismas interfaces ROS 2: los demás nodos no
distinguen uno de otro. Necesita GPU NVIDIA. Gazebo sigue igual y es el que hay que usar para el
seguimiento de personas (ver [Diferencias](#diferencias-con-gazebo)).

## Instalar en otra computadora y abrir la app

Necesita Linux con escritorio, GPU NVIDIA y Docker con acceso a ella (NVIDIA Container Toolkit). Las dos imágenes
ocupan unos 26 GB. Estos pasos no se han probado todavía desde cero en otro equipo.

```bash
git clone -b genesis-zed2i https://github.com/Lich00o/Ensamblador_lite6.git
cd Ensamblador_lite6
docker compose -f docker/compose.yaml build sim
docker compose -f docker/compose.yaml build sim-genesis
docker/start_app_genesis.sh          # ventana de Genesis y app en http://127.0.0.1:8099
docker/start_app_genesis.sh stop
```

El armado no usa ninguna red entrenada. La política de la ZED 2i es aparte y opcional; pesa 33 MB y no está en git:

```bash
mkdir -p docker/data_train_zed_sin_marcos
curl -fL -o docker/data_train_zed_sin_marcos/best.pt \
  https://github.com/Lich00o/Ensamblador_lite6/releases/download/red-zed2i-sim-v1/politica_zed2i_sin_marcos.pt
docker/start_train_zed_sim.sh view 1        # verla mover el robot
docker/start_train_zed_sim.sh pick --view   # verla tomar y levantar cubos (verde, rojo y amarillo)
```

**No usar esa red en el robot real:** sus recorridos pasan la cámara a unos 3 mm del antebrazo.

## Uso

```bash
# en el host, desde la raíz del repo (la 2.ª imagen parte de la 1.ª; ~10 GB más de descarga e instalación)
docker compose -f docker/compose.yaml build sim
docker compose -f docker/compose.yaml build sim-genesis
mkdir -p ~/.cache/genesis          # si no existe, Docker la crea como root y no se puede escribir
docker compose -f docker/compose.yaml run --rm sim-genesis

# dentro del contenedor (la 1.ª vez, para registrar el ejecutable y el launch nuevos)
colcon build --symlink-install --packages-select lite6_handeye && source install/setup.bash
ros2 launch lite6_handeye sim_genesis.launch.py                                  # calibración
ros2 launch lite6_handeye sim_genesis.launch.py world:=pick_place.sdf \
    pieces:=cube_1,cube_2,cube_3 gui:=false rviz:=false                          # pick & place / ensamble
```

La primera ejecución compila los kernels de la GPU (más de un minuto); quedan en `~/.cache/genesis`.

| Argumento | Defecto | Uso |
|---|---|---|
| `gui`, `rviz` | `true` | visor de Genesis, RViz |
| `world` | `handeye_table.sdf` | los mismos `.sdf` de `sim/worlds/` que usa Gazebo |
| `vacuum`, `pieces` | `auto`, `cube_1` | como en Gazebo; las piezas que no están en el mundo se agregan (`cube_2` rojo y `cube_3` amarillo tienen pose por defecto) |
| `piece_colors`, `piece_poses` | `''` | `cube_1:azul,cube_2:rojo` / `"cube_2:0.15,0.22,0.1;cube_3:0.14,-0.22"` (x, y[, yaw]) |
| `camera_model`, `cam_error`, `camera_x`, `camera_rate`, `depth_rate`, `image_noise`, `ready`, `ground_truth_file` | igual que en Gazebo | |
| `lamp`, `lamp_level` | `5 0 3`, 1.0 | lámpara lateral (m) que apunta a la mesa y proyecta sombras en tiempo real; `lamp:=no` la quita |
| `cloud_min_range` | 0.6 (ZED: 0.3) | más cerca la nube no tiene puntos, como el sensor real |
| `backend`, `real_time_factor` | `gpu`, 1.0 | `cpu`; 0 = tan rápido como se pueda |

## Cómo está hecho

| Archivo | Qué hace |
|---|---|
| `genesis_scene.py` | lee el `.sdf`, arma la escena y la expone como `GenesisSim` (sin ROS). `python3 -m lite6_handeye.genesis_scene --headless` la prueba sola |
| `joint_trajectory.py` | interpolación de trayectorias como `joint_trajectory_controller` (lineal, cúbica o quíntica) |
| `genesis_sim_node.py` | nodo ROS 2: reloj, articulaciones, acción, ventosa, cámara |
| `sim_genesis.launch.py` | nodo + `robot_state_publisher` + MoveIt + detector ChArUco |

- **Ventosa:** `sim_vacuum.piece_in_contact` decide qué pieza se agarra (igual que en Gazebo) y se une a
  `link_eef` con una restricción rígida de Genesis.
- **Cámara:** `K` lleva el centro en `((W-1)/2, (H-1)/2)`, que es donde queda con la convención de píxeles de
  OpenCV. Con `(W/2, H/2)` la pose del tablero se corre 0.2 mm.
- **`/sim_depth/points`:** coordenadas en el marco `sim_camera_link` (x adelante) aunque `frame_id` diga
  óptico, igual que gz: es lo que espera `cloud_frame_override` en `presets.py`.
- **Imágenes:** solo se renderizan si alguien está suscrito.

## Diferencias con Gazebo

- No simula a la persona (`person_target`), ni la óptica de `camera_intrinsics` / `camera_distortion`.
- J1, J4 y J6 giran ±360° como en el robot real. En Gazebo el tope es el del URDF `limited` (±178°).
- No hay `controller_manager`: el nodo mismo ofrece la acción, `joint_trajectory` y `controller_state`.
- El robot aparece ya en la pose `ready`; el log avisa con `simulación Genesis lista`.
- Agrega `/ufactory/joint_states` (el que leen `assembly_executor` y el gemelo digital) y
  `/sim_camera/depth_image` (32FC1 registrada a la imagen RGB).
- No se simulan los marcos de cinta (`zone_pick`, `zone_assembly`): las zonas se designan desde la app, con
  `assembly_origin_xy`. El `.sdf` no cambió, así que Gazebo los sigue mostrando.

## Pruebas

```bash
S=~/.ros/lite6_handeye/sim_scripts
bash $S/genesis_test.sh check       # control, TF, ventosa, cámara, inventario de cubos (~1 min)
bash $S/genesis_test.sh calib       # calibración mano-ojo contra el X verdadero
bash $S/genesis_test.sh assembly /ruta/piramide_3_cubos_h1.5mm.usda
# barrido pedido desde la app web, con la ZED 2i; compara cada centro con el verdadero. KEEP=1: la app queda abierta
CUBES=cube_1:blanco,cube_2:negro POSES='cube_1:0.2,0.2,0.3;cube_2:0.2,-0.2,0' bash $S/genesis_test.sh survey /ruta/piramide.usda
# en survey y assembly: LAMP=no, CAMERA=astra_pro_plus, COLOR_ONLY=1 (detección por color, sin profundidad)
```

Escriben en `/tmp/genesis_*`, no en `~/.ros/lite6_handeye`. **Ojo con lanzar `auto_calibrate` a mano:**
guarda `lite6_zed_calib.yaml` en `docker/data/` y pisa la calibración del robot real (con Gazebo pasa lo mismo).

Resultados del 2026-12-24 (RTX 2060, genesis-world 1.7.0):

| Prueba | Resultado | Meta |
|---|---|---|
| Trayectoria | error 0.000° ya asentado | < 0.5° |
| Velocidad, con cámara a 15 Hz y sin GUI | 1.00x tiempo real (física sola: 2.8x) | |
| Ventosa: cubo soltado desde 5 mm | cae a < 0.2 mm del destino y queda quieto | estable |
| ChArUco | reproyección 0.02 px | < 1 px |
| Inventario de cubos | color correcto, error < 0.3 mm | |
| Calibración mano-ojo | 0.01 mm, 0.005° (19 de 19 muestras) | < 3 mm, < 1° |
| Pirámide de 3 cubos (al doble de la velocidad por defecto) | 3/3, error < 0.1 mm, estable | sin caerse |

Son errores de una cámara ideal con cinemática exacta: sirven para probar el software, no predicen los del
robot real. Una sola simulación por GPU: con dos a la vez, cada una bajó a ~0.6x tiempo real.

## Entrenamiento con la ZED 2i

```bash
docker/start_train_zed_sim.sh "12:00"      # entrena hasta esa hora; si ya hay un last.pt, lo reanuda
docker/start_train_zed_sim.sh status       # últimas líneas y resumen
docker/start_train_zed_sim.sh stop         # guarda y para
```

La tarea es llevar la ventosa hasta el cubo del color pedido (verde, rojo o amarillo) viendo solo la imagen RGB-D de
la ZED y las articulaciones. La red imita a un experto que conoce la posición exacta (DAgger). No simula el agarre ni
el apilado, y no hay todavía un nodo de ROS que use la red. El contenedor no tiene red, así que no llega al robot real.

Los resultados quedan en `docker/data_train_zed/` (fuera de git): `best.pt`, `last.pt`, `progreso.csv`, `resumen.md` y
`vista.png` (lo que ve la cámara). Los detalles están en la cabecera de `sim_scripts/genesis_train_zed.py`.

`sim_scripts/genesis_bench.py` mide cuántas copias aguanta la GPU, sin y con cámara. En la RTX 2060 de 12 GB, con otros
programas ocupando unos 4 GB:

| Copias | Imagen RGB-D | Pasos de control/s | Memoria usada, con aprendizaje |
|---|---|---|---|
| 128 | 160 × 90 | 3936 | 6.5 GB |
| 384 | 128 × 72 | 7918 | 7.2 GB |

### Parámetros de la ZED 2i: intrínsecos y montaje

`docker/data/zed2i_camera.yaml` guarda la óptica y el montaje de la cámara. Desde el 2026-12-28 tiene los **intrínsecos
de fábrica de la cámara real** (lente izquierda rectificada, 1920 × 1080: `fx` = `fy` = 1060.06, `cx` = 961.14,
`cy` = 537.60, sin distorsión) y el montaje medido, que todavía tiene error
([`ZED_CALIBRACION_REAL.md`](ZED_CALIBRACION_REAL.md)). Si falta el archivo se usan valores ideales. Los usan el entrenamiento, el visor y el ajuste fino.

```bash
docker/start_train_zed_sim.sh camera                                      # qué se está usando
docker/start_train_zed_sim.sh camera --camera-info zed_camera_info.yaml   # intrínsecos reales
docker/start_train_zed_sim.sh camera --calib lite6_zed2i_calib.yaml       # montaje real (calibración mano-ojo)
docker/start_train_zed_sim.sh camera --ideal                              # volver a los supuestos
```

Los intrínsecos salen de la cámara encendida en HD1080 (imagen rectificada):

```bash
docker exec lite6_zed2i bash -c "source /opt/ros/jazzy/setup.bash; \
  ros2 topic echo --once /zed/zed_node/rgb/color/rect/camera_info" > zed_camera_info.yaml
```

Cambiar los intrínsecos no obliga a reentrenar: `zed_camera.to_ideal` lleva la imagen real a la óptica ideal con la que
se entrenó la red. El nodo de ROS que use la red tiene que llamarla. `sim_genesis.launch.py` y `sim_gazebo.launch.py`
todavía no leen este archivo (usan `sim_camera.ZED_2I` y `ZED_X_PRIOR`).

### Probar la red con la cámara real, sin mover el robot

`docker/start_politica_sombra.sh` lee la ZED y las articulaciones, y compara dónde ve la red cada cubo con lo que mide
`cube_depth`. No publica nada ni manda órdenes. Con el brazo quieto, ventosa vertical y un cubo verde, uno rojo y uno
amarillo a la vista. La imagen se construye con `docker build -t lite6_politica:jazzy - < docker/Dockerfile.politica`.

**No llevar el robot real a las poses del entrenamiento.** Parten con J6 entre -20° y 20°, y ahí la caja de la ZED
(modelo conservador) entra 15-16 mm en `link4` en 80 de 80 poses reproducidas con el montaje medido. Con J6 a 90° la
holgura mediana es de 17 mm, pero la red no entrenó ahí: solo vale su parte de visión. Para mover el robot hay que
reentrenar con J6 cerca de 90° y una holgura mínima.

## App web de armado sobre Genesis

`docker/start_app_genesis.sh` abre la simulación (ZED 2i, lámpara, 8 cubos) y la app en http://127.0.0.1:8099;
`stop` la cierra. En "Color del cubo para cada pieza" se elige con qué cubos armar. Los cubos se dibujan con el color
que vio la cámara. Para otro armado hay que despejar la zona: `stop` y volver a abrir.

### Pendiente (2026-12-25)

1. **Arma con cualquier color.** En la sesión donde se vio, la app mandó `piece_colors` vacío, así que el ejecutor
   tomó los cubos que quiso; el barrido y la confirmación los etiquetaron bien (8 de 8). Causa probable, sin
   confirmar: una pestaña abierta de antes, con la página anterior al selector de colores (o los tres selectores en
   "cualquiera"). Revisar: `Cache-Control: no-store`, recargar sola la página al cambiar el servidor y mostrar en la
   confirmación qué colores se van a pedir.
2. **El modelo 3D de la app no lleva la cámara de Genesis.** Muestra el soporte de la Orbbec: `twin_model.py` elige con
   la variable `TWIN_CAMERA`, que `genesis_survey.py` no define (`zed2i`).
3. **El modelo 3D de la app no muestra la ventosa.** El URDF de Genesis ya la trae, pero con la malla en `file://`, y
   `twin_model.build_urdf` solo convierte las rutas `package://` a `/pkg/`: el navegador no puede cargarla.
