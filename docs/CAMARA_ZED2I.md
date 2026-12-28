# Usar la ZED 2i en lugar de la Orbbec

**Estado (2026-12-22):**
- ⚠️ **La ZED 2i no está validada.** La calibración hand-eye en el robot real todavía no está bien resuelta y sigue
  habiendo error al tomar y dejar piezas en un lugar determinado. Las métricas del robot real en los demás documentos
  son de la Orbbec, que sí está validada.
- La ZED 2i está montada en el robot con su soporte y la ventosa.
- El driver corre en el contenedor `lite6_zed2i` (sección 2).
- Prueba aislada de agarre, que no valida la calibración: tomó un cubo y lo devolvió a 1.2 mm de donde estaba, usando un ArUco fijo como
  referencia (`docker/data/sim_scripts/zed_pick_test.py`).
- La calibración hand-eye se probó solo en simulación (sección 4.1); eso no demuestra la exactitud real.

Pendiente: resolver la calibración hand-eye en el robot real, medir el error al tomar y dejar, y adaptar los nodos (sección 5).

## Qué cambia

| | Orbbec Astra Pro Plus | ZED 2i (2.1 mm) |
|---|---|---|
| Imagen 1280 × 720, campo horizontal | 66° | ~100° (`fx` = 534 px) |
| Profundidad mínima | 0.6 m | 0.3 m |
| Peso | 310 g | 230 g |
| Driver | `orbbec_uvc` (V4L2, sin GPU) | `zed-ros2-wrapper` + ZED SDK (GPU NVIDIA) |

El barrido mira la mesa desde 0.435 m como máximo: la ZED 2i sí puede medir profundidad a esa distancia.
A cambio, en 720p cada pieza se ve con 45 % menos píxeles por lado que con la Orbbec (`fx` 534 contra 967 px). En
**HD1080** (`fx` 1060 px) la escala queda a la par: es el modo que usa `docker/zed2i/params.yaml`. Los intrínsecos
reales de la lente izquierda están en `docker/data/zed2i_camera.yaml`.

## 1. Comprobar la cámara

```bash
lsusb | grep 2b03     # 2b03:f880 (video) y 2b03:f881 (sensores)
lsusb -t              # el video debe ir a 5000M (USB 3)
/usr/local/zed/tools/ZED_Depth_Viewer
```

Lente: en `/usr/local/zed/settings/SN<serie>.conf`, `fx` de `LEFT_CAM_2K` × 0.002 mm da la focal. ~1069 px = 2.1 mm.
La versión de 4.6 mm mide desde 1.5 m y no sirve aquí.

## 2. Driver

En lab4-0 corre en un contenedor propio. La imagen `lite6_zed2i:jazzy` se construye con `docker/zed2i/Dockerfile`
y trae el ZED SDK 5.6.1 y el wrapper v5.6.1. Los parámetros están en `docker/zed2i/params.yaml`.

```bash
docker/zed2i/start_zed2i.sh          # crea o recrea el contenedor lite6_zed2i
docker/zed2i/start_zed2i.sh stop
```

El contenedor tiene que correr con el mismo uid que `lite6_gpu` (1000). Si corre como root, Fast DDS descarta
los mensajes entre contenedores y no avisa.

Notas de la instalación original:

La imagen `lite6_zed:jazzy` no trae ni el ZED SDK ni `zed_wrapper`. Hay que agregarlos:

- ZED SDK para Ubuntu 24.04. El wrapper pide la versión 5.0.7 o posterior.
- `zed-ros2-wrapper`, que ya está en `lite6_zed.repos`, compilado en `/ws`. Soporta Jazzy.
- Acceso USB: Stereolabs indica `--gpus all --privileged`. `docker/create_container.sh` hoy solo pasa `/dev/video*`.
- Volúmenes `/usr/local/zed/settings` (calibración de fábrica) y `/usr/local/zed/resources` (modelos de profundidad).

**Aceptación:** `ros2 topic hz /zed/zed_node/rgb/color/rect/image` estable a la frecuencia configurada.

## 3. Montar el soporte

Ver [`cad/adaptador_zed2i/README.md`](../cad/adaptador_zed2i/README.md). Después, pesar la herramienta y cargar
masa y centro de gravedad con `set_tcp_load` (`ARQUITECTURA_SEGUIMIENTO.md`, sección 2.4).

## 4. Calibración hand-eye

> ⚠️ El calibrador guarda en `lite6_zed_calib.yaml`. Pese al nombre, **ese archivo es hoy la calibración de la
> Orbbec** y se sobrescribiría.

Usar una copia de `config/lite6_handeye.yaml` con estos cambios en `handeye_auto_calibrator`:

```yaml
name: zed2i_calib
x_prior_xyz_rpy: [0.060, -0.070, 0.041, 0.0, 0.0, 3.14159265]   # lente izquierda, del CAD (z aproximado)
```

```bash
ros2 launch lite6_handeye bringup.launch.py camera:=zed tool_length:=0.19
ros2 launch lite6_handeye auto_calibrate.launch.py camera:=zed params_file:=<copia.yaml>
ros2 service call /handeye_auto_calibrator/start std_srvs/srv/Trigger   # MUEVE EL ROBOT
```

No reutilizar las poses guardadas de la Orbbec: la lente está en otro lugar. La caja de colisión de `bringup` es
aproximada, así que conviene revisar las poses en RViz y tener a mano la parada de emergencia.

**Aceptación:** menos de 2 mm y 0.3° RMS (`CALIBRACION_HANDEYE.md`, sección 5).

### 4.1 Calibración simulada (2026-12-21)

Se simuló la calibración en Gazebo con la ZED 2i: imagen de 1920 × 1080 con `fx` = 1060 px, la caja de colisión
de la cámara y el soporte, y la ventosa montada. Se corrieron 355 calibraciones en una noche, cada una con un error
de montaje al azar (unos 5 mm y 1.2°), con el tablero en otra posición y con otro nivel de ruido de imagen.

```bash
docker/start_zed_calib_sim.sh "tomorrow 09:00"     # en lab4-0; render en CPU, contenedor aislado
docker/start_zed_calib_sim.sh stop
```

El contenedor `lite6_calib_sim` no ve el robot, porque usa su propia red, y escribe solo en
`docker/data_zed_calib_sim/`. Los resultados quedan en `resumen.md` y `resultados.csv` dentro de esa carpeta.
El render va en CPU: la GPU se cayó del bus (`Xid 79`) varias veces bajo carga.

El error "realista" agrega errores típicos del robot real, que la simulación no tiene: 0.1° en el cero de cada
articulación, 0.1 mm / 0.3 mm en la detección y 0.2 % en la focal. Son valores supuestos, no medidos.

| Rango | Distancia | Correctas | Error simulado | Error realista (p90) | Con 15 poses |
|---|---|---|---|---|---|
| **cerca** | 0.18–0.26 m | 89/89 | 0.009 mm / 0.004° | **0.88 mm** (1.56) / 0.21° | 0.92 mm |
| base | 0.22–0.32 m | 88/89 | 0.014 mm / 0.005° | 1.15 mm (2.00) / 0.24° | 1.14 mm |
| poca inclinación (10–30°) | 0.22–0.32 m | 86/88 | 0.015 mm / 0.009° | 1.08 mm (1.83) / 0.27° | 1.04 mm |
| lejos | 0.28–0.40 m | 86/89 | 0.025 mm / 0.007° | 1.55 mm (2.67) / 0.27° | 1.49 mm |

Conclusiones:
- Usar el rango **cerca** (`distance_min: 0.18`, `distance_max: 0.26`). Con 20 muestras el error realista baja a
  unos 0.75 mm.
- De 25 poses pedidas se alcanzan unas 15: el 39 % falla en MoveIt. La causa probable es la caja de la ZED, de
  183 × 38 × 88 mm, que choca con `link4`. Pedir unas 30 poses.
- J4 puede recorrer hasta 339° en una calibración. No es un problema: el cable USB se puede extender.
- La pose `READY` de la simulación choca con la caja de la ZED. Se parte de `0.1811 -0.0996 0.9403 0.0 1.0398
  1.4901` rad: la cámara queda a 0.30 m sobre el tablero, con 13 mm de holgura con `link4`.
- El ruido de imagen y el error de montaje no cambian el resultado.

Corrida 114, la mejor del rango cerca, repetida con sus 20 poses: 0.004 mm y 0.004° contra la verdad de Gazebo.
Cada foto es lo que vio la cámara en una pose, con los ejes del tablero que calculó el detector. Hay 18 a 24
esquinas por foto y unos 0.05 px de error de reproyección.

![Vistas de la ZED en las poses de la corrida 114](img/zed2i/calib_sim_vistas.jpg)

![Poses de la cámara alrededor del tablero](img/zed2i/calib_sim_poses.png)

## 5. Adaptar los nodos (pendiente)

`camera:=zed` cubre el bringup, la calibración y `person_tracker.launch.py`. Ya se pueden configurar para la ZED
(por defecto siguen con la Orbbec):

- `assembly_executor_node.py`: parámetros `calib_file`, `xy_correction_file`, `image_topic`, `camera_info_topic`,
  `depth_topic` y `camera_box_*`.
- `webapp/server.py`: variable `WEB_RAW_TOPIC`.
- `twin_model.py`: variable `TWIN_CAMERA=zed2i`.

Esto sigue fijo a la Orbbec:

| Archivo | Qué está fijo |
|---|---|
| `handover_node.py` | `/camera/color/*` y `lite6_zed_calib.yaml` |
| `run_real_bringup.sh`, `pt_real.sh` | `/camera/color/*`; el bringup también fija la calibración |
| `assembly_sim_web.py` | `lite6_zed_calib.yaml` |

También hay que comprobar que los nodos acepten la codificación de imagen que publica la ZED.

## 6. Volver a validar en el robot

1. Altura del barrido (`survey_view_m`, hoy 0.435 m): se midió con la Orbbec y depende del choque cámara-brazo.
2. Recorrido del cable y del conector en todas las poses de trabajo.
3. Colores de los cubos (umbrales HSV) y foto de la zona vacía.
4. Error de colocación de las piezas: meta ≤ 3 mm.
5. Profundidad: porcentaje de píxeles válidos y error a 0.30–0.435 m.
