# Documentación Integral del Proyecto: Ensamblador Lite 6 (`lite6_zed`)

> Documento autocontenido para revisión técnica y arquitectónica en Gemini.  
> **Repositorio:** `git@github.com:Lich00o/Ensamblador_lite6.git` (rama `main`, último commit `a38a8f8`).  
> **Fecha de relevamiento:** 2026-12-01.

---

## 1. Resumen Ejecutivo y Objetivo

**Ensamblador Lite 6** es un sistema robótico basado en ROS 2 Jazzy donde un brazo **UFactory Lite 6** con una cámara RGB-D (**Orbbec Astra Pro Plus**) y una ventosa (**Vacuum Gripper Lite**) montadas en la muñeca debe:

1. **Orientarse hacia una persona** que le muestra una pieza y **reconocerla**.
2. Tomar la pieza desde una **zona de entrega** en la mesa de trabajo (no directamente de la mano, por seguridad y robustez).
3. **Montar o apilar las piezas** en la mesa siguiendo un **ensamble CAD en formato `.STEP`** (orden de montaje, cara de agarre y pose destino).

### Estado actual del proyecto
- **Base validada en el robot real (Etapa 0 completada):**
  - Calibración intrínseca RGB y calibración Hand-Eye (Eye-in-Hand) automática con tablero ChArUco (`1.93 mm` / `0.29°` RMS en robot real; `0.016 mm` / `0.006°` en Gazebo).
  - Seguimiento fluido de personas en tiempo real con detección **YOLO26n-pose**, **ByteTrack** con compensación de movimiento de cámara (CMC), re-identificación **OSNet-AIN**, **Kalman 3D**, **IK 6-DOF**, suavizador **Ruckig** y **app web FastAPI**.
  - Soporte mecánico paramétrico v3 impreso y montado (`cad/adaptador_orbbec/`), con carga del TCP configurada en el controlador del robot.
  - Puente de cámara por red **MJPEG/TCP desde una Raspberry Pi** (reemplazando `usbip` sobre WiFi).
- **En curso / pendiente (Etapas 1–6):**
  - Pick & place real con la ventosa, mesa de trabajo calibrada (`workbench`), estimación de pose de piezas sobre la mesa, flujo "Muéstrale y enséñale" y generador de plan de montaje desde `.STEP`.

---

## 2. Hardware, Restricciones Físicas y Topología

| Componente | Especificación / Detalle |
|---|---|
| **Robot** | UFactory Lite 6, IP `192.168.1.153`, firmware `v2.8.2`, alcance útil ~440 mm, carga nominal **600 g**. Operado en **modo servo (`mode 1`)** vía `ros2_control` (`set_servo_angle_j` a **150 Hz**). |
| **Cámara** | Orbbec Astra Pro Plus (RGB 1280×720 MJPEG UVC a 30 fps; profundidad 640×480 con rango mínimo **0.6 m**). El paquete también soporta presets para **Stereolabs ZED** y cámara simulada en **Gazebo**. |
| **Efector** | Vacuum Gripper Lite (UFactory), 250 g. |
| **Adaptador CAD (v3)** | Cuna + tapa impresas en PLA/PETG (diseño paramétrico en FreeCAD `cad/adaptador_orbbec/generar_soporte.py`). Disco sándwich de 10 mm (ventosa apoya en `z = 10 mm`), hueco de cable `33 × 17 mm`, cámara a `y = -70 mm`, lente RGB en `x = +12.5 mm`. |
| **Masa total herramienta** | **0.658 kg** (cámara 310 g + ventosa 250 g + cuna 73 g + tapa 11 g + tornillos/insertos 14 g). **Supera la carga nominal de 600 g.** Centro de gravedad en `(0, -40, 28) mm` respecto de `link_eef`, guardado en el controlador con `set_tcp_load(0.658, [0, -40, 28])` + `save_conf()`. |
| **PC de cómputo (Host)** | Linux Arch/Omarchy con GPU **NVIDIA RTX 3050 (4 GB VRAM)**. Corre Docker con `runtime: nvidia` y ONNX Runtime CUDA. |
| **Raspberry Pi** | `Interface-robot` (`192.168.50.1`). Conecta la Orbbec por USB local y sirve el stream RGB MJPEG por TCP en `:8090` (`docker/pi_cam_server.sh`). |

---

## 3. Arquitectura de Software y Flujo de Datos

Todo el stack ROS 2 corre en **un único contenedor persistente (`lite6_gpu`)** basado en Ubuntu 24.04 + ROS 2 Jazzy (`lite6_zed:jazzy`) con `network_mode: host`, `ipc: host`, `ROS_DOMAIN_ID=42` y `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. Dividir los nodos entre varios contenedores provoca pérdida de imágenes y `camera_info` en DDS.

```text
RASPBERRY PI (192.168.50.1)               HOST (Arch)                         CONTENEDOR lite6_gpu (Ubuntu 24.04, ROS 2 Jazzy, RTX 3050)
───────────────────────────               ────────────────────────────        ────────────────────────────────────────────────────────────
Orbbec /dev/video0 (USB local)            docker/camera_bridge.sh             orbbec_uvc ──► /camera/color/image_raw (+ camera_info)
  │ pi_cam_server.sh (ffmpeg)               │ pull HTTP MJPEG (o v4l2 local)    │            (stamp = hora de escritura del JPEG)
  ▼                                         ▼                                   ▼
http://192.168.50.1:8090  ═══ TCP ═══►  docker/data/.live_cam.jpg ══ vol ══►  person_tracker ───────────────► /lite6_traj_controller/
                                        (= ~/.ros/lite6_handeye/)               │  ▲   │ YOLO26n-pose (CUDA)    joint_trajectory (50 Hz)
                                                                                │  │   │ ByteTrack + CMC + ReID       │
Navegador ◄── http://127.0.0.1:8080 ──── webapp/server.py (FastAPI + WS) ◄──────┤  │   │ Kalman 3D → 6-DOF → IK       ▼
  (MJPEG, IDs, Más cercana, jog, STOP)                                          │  │   │ Ruckig smoother      lite6_traj_controller
                                                                                │  │   ▼                      (ros2_control, 150 Hz)
                                                                                │  └── /ufactory/joint_states         │ set_servo_angle_j
                                                                                ▼      (150 Hz)                       ▼
                                                                      /person_tracker/{tracks,target_point,    Lite 6 (192.168.1.153)
                                                                       target_eef_pose,debug_image}            modo servo (mode 1)
```

### Entorno Docker (`docker/`)
- `Dockerfile`: parte de `osrf/ros:jazzy-desktop-full` (incluye Gazebo Harmonic + `ros_gz`), instala `moveit`, `gz-ros2-control`, `onnxruntime-gpu[cuda,cudnn]`, `ruckig`, `fastapi`, `uvicorn` y `usd-core`.
- Compila en `/ws` los paquetes externos de `docker/sim.repos` (`xarm_ros2` rama `jazzy`, `easy_handeye2`) + `lite6_handeye` con `--symlink-install`.
- `install_deps.py` reemplaza a `rosdep` porque la red corporativa/local bloquea `raw.githubusercontent.com` y `github` release-assets.
- `compose.yaml` define 3 servicios: `sim` (GPU AMD/Intel `/dev/dri`), `sim-nvidia` (RTX 3050 con PRIME offload) y `uf-sim` (simulador de firmware UFactory v2.4.0, útil solo para modo 0 / Studio; **no soporta modo servo**).
- Volúmenes montados: `src/lite6_handeye -> /ws/src/lite6_handeye`, `boards -> /ws/boards:ro`, `docker/data -> ~/.ros/lite6_handeye`.

---

## 4. Estructura del Repositorio y Módulos

### 4.1 Paquete ROS 2 `src/lite6_handeye/` (`ament_python`, ~5.5k LOC)

| Archivo | LOC | Responsabilidad |
|---|---:|---|
| `lite6_handeye/charuco.py` | 255 | Definición del tablero ChArUco, compatibilidad OpenCV 4.6 y ≥ 4.7, detección y estimación de pose PnP, generación de SVG 1:1 para láser y PNG. |
| `lite6_handeye/charuco_detector_node.py` | 107 | Nodo ROS 2: suscribe imagen + `camera_info`, publica TF `óptico → charuco_board`, `~/board_pose` y `~/debug_image` escalada (`debug_image_scale: 0.5`). |
| `lite6_handeye/handeye_solver.py` | 162 | Solver `AX = XB` en `numpy`/`scipy`: método cerrado **Park-Martin** (Procrustes sobre rotvecs + mínimos cuadrados) + **refinamiento no lineal** conjunto de `X` y `T_base_board` (pérdida Huber) + rechazo de outliers (MAD). |
| `lite6_handeye/pose_sampler.py` | 125 | Generación de poses de calibración (órbita sobre el tablero con acimut limitado hacia la base y `follow_azimuth`) y `observation_viewpoints()` para vistas oblicuas respetando distancia mínima (≥ 0.62 m para Astra). |
| `lite6_handeye/auto_calibrator_node.py` | 511 | Nodo ROS 2 que añade la mesa al `PlanningScene` de MoveIt 2, recorre 15–25 poses con IK sembrada (mínimo giro de muñeca, `wrist_window_deg`), promedia 10 muestras/pose tras `settle_time`, resuelve `AX = XB` y exporta YAML + muestras. |
| `lite6_handeye/person_tracker.py` | 542 | Lógica pura: `PersonDetector` (YOLO26/v8 ONNX, HOG, humanoide), `TargetKalman` (velocidad constante 3D con gating Mahalanobis), `compute_tracking_pose_6dof`, cinemática directa exacta `lite6_fk` e IK numérica 6-DOF Levenberg-Marquardt `lite6_ik_6dof`. |
| `lite6_handeye/byte_tracker.py` | 325 | Tracker multi-persona estilo ByteTrack (asociación en dos etapas alto/bajo puntaje), compensación de movimiento de cámara (CMC vía homografía `K R K⁻¹`) y re-identificación por galería (120 s) usando embeddings OSNet-AIN (o fallback HSV). |
| `lite6_handeye/motion_smoother.py` | 101 | `JointSmoother`: generación de trayectorias online a 50 Hz con **Ruckig** (límites de velocidad, aceleración y jerk, actualizables en caliente) + fallback de 2.º orden. |
| `lite6_handeye/person_tracker_node.py` | 701 | Nodo ROS 2 principal del lazo de seguimiento: historial de `/ufactory/joint_states` (150 Hz), callback de imagen en grupo mutuamente exclusivo (QoS depth 1), detección/tracking/ReID, Kalman, zona muerta, IK, Ruckig y streaming de `JointTrajectory`. |
| `lite6_handeye/orbbec_uvc_node.py` | 167 | Nodo de cámara UVC para Orbbec: abre `/dev/video0` o sondea `~/.ros/lite6_handeye/.live_cam.jpg` (4× fps) y publica `/camera/color/image_raw` + `camera_info` usando `orbbec_intrinsics.yaml`. |
| `lite6_handeye/presets.py` | 39 | Configuración de tópicos y frames para `zed`, `orbbec` y `sim`. |
| `lite6_handeye/calib_io.py` | 127 | Lectura/escritura de calibraciones, muestras crudas y listas de poses articulares en YAML. |
| `lite6_handeye/transforms.py` | 75 | Utilidades SE(3), media de transformaciones y ángulos de rotación. |
| `lite6_handeye/image_conv.py` | 48 | Conversión `sensor_msgs/Image` ↔ `numpy` sin depender de `cv_bridge`. |
| `lite6_handeye/sim_camera.py` | 127 | Utilidades de simulación Gazebo (modelos Astra Pro Plus / genérica y ground truth). |
| `lite6_handeye/usd_person.py` | 1546 | Importador de avatares humanos USD para simulación en Gazebo. |
| `lite6_handeye/cli.py` | 86 | CLIs: `generate_board`, `solve_offline`, `compare_gt`. |
| `lite6_handeye/launch_utils.py` | 20 | Fusión de YAML + overrides para evitar bugs de precedencia en ROS 2 launch. |

**Launch files (`src/lite6_handeye/launch/`):**
- `bringup.launch.py`: robot (real o fake) + MoveIt 2 + cámara (`orbbec`/`zed`/`none`) + `charuco_detector` (opcional) + TF calibrado.
- `auto_calibrate.launch.py`, `easy_handeye2.launch.py`, `publish_calibration.launch.py`, `person_tracker.launch.py`, `sim_gazebo.launch.py`.

**Tests (`src/lite6_handeye/test/`):**
- 30 pruebas unitarias en `pytest` (`test_core.py` y `test_io_cli.py`) cubriendo solver AX=XB, ChArUco, SVG, viewpoints, detector, FK/IK, Kalman, Ruckig, ByteTrack + CMC + ReID, E/S YAML y `compare_gt`.

### 4.2 Scripts de operación, diagnóstico y app web (`docker/data/sim_scripts/`)
- **Operación real:**
  - `run_real_bringup.sh`: reconstruye symlink, limpia procesos previos, lanza `bringup.launch.py` en `setsid`, ejecuta `jtc_streaming.sh` y verifica tópicos.
  - `jtc_streaming.sh`: recarga `lite6_traj_controller` con `docker/data/jtc_streaming.yaml` (`interpolate_from_desired_state: true`).
  - `pt_real.sh`: lanza `webapp/server.py` + `person_tracker`, empaquetando overrides `-p` en `/tmp/pt_overrides.yaml` como segundo `--params-file` (workaround de precedencia de ROS 2).
  - `pose_guardado.py`: lleva el Lite 6 (sin herramientas) a `[180°, 0, 0, 0, 0, 0]` para guardarlo en su caja de fábrica sin sobrescribir `save_conf()`.
- **App web (`webapp/server.py` + `webapp/index.html`):**
  - FastAPI + Uvicorn en `127.0.0.1:8080` (sin autenticación).
  - Video MJPEG (`/stream.mjpg?src=debug|raw`) y WebSocket (`/ws` a 10 Hz).
  - Controles: elegir persona por clic o ID, interruptor **"Más cercana"** (`auto_select_target`), activar/pausar seguimiento, volver a pose de vigilancia, **Robot listo** (mode 1 / state 0 + reactivar controlador), **STOP** (state 4), velocidad y **Jog** manual (con keepalive).
- **Calibración y afinado:**
  - `calib_intrinsics.py`, `analyze_calib.py`, `resolve_calib.py`.
  - `rec_tracking.py` + `analyze_tracking.py` (métricas de ruido, retardo, apuntado, seguimiento, inversiones y vibración).
  - **Fase A (offline sin robot):** `tuning_record_host.sh` + `tuning_replay.py` (barrido de parámetros de percepción y Kalman sobre grabaciones).
  - **Fase B (en robot real):** `tuning_live_host.sh --ab` (comparación A/B porque la variabilidad entre corridas es ~±40%).
  - `reid_live_test.py`, `check_watch_pose.py`, `observable_map.py`, `reach_height.py`.

---

## 5. Subsistema 1: Calibración Intrínseca y Hand-Eye

### 5.1 Intrínsecos RGB (`docker/data/orbbec_intrinsics.yaml`)
- Calibrados el 2026-11-16 con 20 vistas a 35–57 cm (grilla 3×3):
  - `1280 × 720`, `fx = 967.75`, `fy = 966.37`, `cx = 632.44`, `cy = 364.57`
  - Distorsión `plumb_bob`: `k1 = 0.1142`, `k2 = -0.1976` (tangencial y `k3 = 0`)
  - **RMS de reproyección:** `0.547 px`

### 5.2 Hand-Eye Eye-in-Hand (`docker/data/lite6_zed_calib.yaml`)
- **Convención TF crítica:** El calibrador resuelve `X = link_eef → optical_frame`, pero publica `link_eef → camera_root_frame` (`X · (raíz → óptico)⁻¹`) para evitar conflicto de doble padre con el árbol TF del driver.
- **Resultado actual en robot real** (11 muestras, resuelto con K nominal HFOV 66.1°):
  - `eef_to_optical`: `t = (11.32, -69.19, 38.06) mm`, `yaw ≈ 180°` (consistente con el CAD `(12.5, -70, 42) mm`; los ~4 mm en Z corresponden al centro óptico detrás del vidrio).
  - **Métricas:** `trans_rms = 1.93 mm` (máx `3.38 mm`), `rot_rms = 0.29°` (máx `0.63°`).
- **Pendiente para tareas de precisión (pick & place):** repetir la calibración usando los intrínsecos recién calibrados, partiendo de J4/J6 ≈ 0 con `n_poses: 25`, `roll_max_deg: 45°`, `wrist_window_deg: 170°` para mejorar la diversidad de ejes de rotación (la corrida anterior tenía autovalores `0.05 / 0.13 / 0.82`).

---

## 6. Subsistema 2: Seguimiento de Personas 6-DOF

### 6.1 Pipeline por cuadro (~23–30 Hz)
1. **Pose sincronizada de la cámara:** interpola `/ufactory/joint_states` (150 Hz) a `stamp - image_latency_s` (`0.03 s`) y aplica `lite6_fk` + `T_eef_optical`. (Usar `/joint_states` a 10 Hz introducía hasta 100 ms de atraso y oscilaciones).
2. **Detección:** `yolo26n-pose.onnx` (ONNX Runtime CUDA, 17 keypoints COCO), filtrado a `max_people: 3`. Se apunta a la cabeza (keypoints faciales).
3. **Tracking + Re-ID:** ByteTrack con compensación de rotación de cámara (`K R K⁻¹`) + embeddings `osnet_ain_x1_0_msmt17.onnx` ejecutados cada `reid_every: 3` cuadros solo en detecciones de alta confianza. Galería de 120 s con `reid_thresh: 0.8`.
4. **Selección de objetivo:** manual por ID/clic en la app web, o automático con el interruptor "Más cercana" (`auto_select_target`, histéresis `auto_switch_ratio: 1.3`).
5. **Estimación 3D + Kalman:** rayo del píxel + profundidad aproximada por altura de bbox; `TargetKalman` (CV 3D) en `link_base` con baja confianza en profundidad (`kf_meas_depth_std: 0.6 m`, `kf_meas_lat_std: 0.05 m`, `kf_accel_std: 0.1 m/s²`, gating `3.5σ`).
6. **Generación de pose y zona muerta:** `cam_radius_gain = 0`, `cam_z_gain = 0` (la cámara **solo gira**, no se traslada con la profundidad ruidosa). Histéresis angular: quieta bajo `deadband_enter_deg: 5°`, recentra hasta `deadband_exit_deg: 2°`.
7. **IK 6-DOF:** `lite6_ik_6dof` sembrada en el último comando; rechaza cambios de rama de muñeca (`max_wrist_jump_deg: 25°` en J4/J6) y reintenta desde pose de vigilancia girada en J1.
8. **Suavizado y streaming:** `JointSmoother` (Ruckig) a **50 Hz** (`max_vel: 0.5 rad/s`, `max_acc: 0.8 rad/s²`, `max_jerk: 8.0 rad/s³`). Publica tramos cortos en `/lite6_traj_controller/joint_trajectory` con `stream_lookahead_s: 0.10 s`.

### 6.2 Hallazgo crítico de control resuelto
- `lite6_traj_controller` trae por defecto `interpolate_from_desired_state: false`. En streaming a 50 Hz, eso hacía que cada tramo arrancara desde la posición real atrasada (~600 ms), disparando velocidades de recuperación de hasta 3.4× en J1 y vibración de ~14 Hz en J4/J6.
- Recargar el controlador con `interpolate_from_desired_state: true` (`jtc_streaming.sh`) más configurar `set_tcp_load` resolvió la falta de fluidez y bajó la vibración TCP de `2.36 mm` a **`1.56 ± 0.05 mm`**.
- **Limitación actual:** el error medio de apuntado sigue en ~14° (combinación de la zona muerta de 5° + retraso) con ~17 arranques/min; la mejora propuesta es pasar a control continuo de baja ganancia en lugar de zona muerta discreta.

---

## 7. Puesta en Marcha Rápida (Robot Real)

```bash
# 0. En la Raspberry Pi (192.168.50.1) — servidor MJPEG de la Orbbec:
setsid /tmp/pi_cam_server.sh >/dev/null 2>&1 </dev/null &

# 1. En el Host (Arch) — puente de cámara (pull HTTP -> docker/data/.live_cam.jpg):
cd ~/Projects/lite6_zed && docker/camera_bridge.sh
# (Si la cámara está conectada por USB local al host: CAM_SRC=/dev/video0 docker/camera_bridge.sh)

# 2. Iniciar contenedor persistente con GPU:
docker start lite6_gpu

# 3. Bringup (driver, MoveIt, orbbec_uvc, TF calibrado, recarga JTC streaming):
docker exec lite6_gpu bash /home/ubuntu/.ros/lite6_handeye/sim_scripts/run_real_bringup.sh

# 4. Tracker + App Web (http://localhost:8080) — MUEVE EL ROBOT:
docker exec -it lite6_gpu bash /home/ubuntu/.ros/lite6_handeye/sim_scripts/pt_real.sh true

# Guardar el robot en su caja (SIN herramientas):
docker exec lite6_gpu python3 /home/ubuntu/.ros/lite6_handeye/sim_scripts/pose_guardado.py
```

---

## 8. Hoja de Ruta (Etapas 0–6)

| Etapa | Alcance | Criterio de aceptación | Estado |
|---|---|---|---|
| **0. Base** | Hand-eye, seguimiento de personas, soporte CAD v3, simulación Gazebo. | Calibración < 2 mm, seguimiento fluido. | ✅ Hecho |
| **1. Pick & place con ventosa** | Control de vacío (`set_vacuum_gripper` o salida digital), máquina de estados (aproximación → contacto → vacío → verificación → levantar → transporte → soltar) con MoveIt. | 20/20 bloques de A a B con error ≤ 3 mm. | ⏳ Pendiente |
| **2. Mesa de trabajo calibrada** | Tablero ChArUco fijo definiendo el marco `workbench` + zonas (entrega, armado, descarte). | Colocar bloque en coords `workbench` con error ≤ 3 mm. | ⏳ Pendiente |
| **3. Pose de piezas en mesa** | Pose 3-DOF `(x, y, yaw)` sobre cara conocida (RGB + profundidad o contorno/ICP 2D), usando vistas oblicuas a ≥ 0.6 m (`observation_viewpoints`). | Error ≤ 3 mm y ≤ 3°. | ⏳ Pendiente |
| **4. "Muéstrale y enséñale"** | Recorte junto a muñecas de YOLO pose + embedding visual (p. ej. DINOv2 ONNX); modo enseñanza (par embedding → pose destino) y modo trabajo. | ≥ 95 % de acierto con 4 piezas distintas. | ⏳ Pendiente |
| **5. STEP → plan de montaje** | Parseo de `.STEP` con FreeCAD/OpenCascade: grafo de contactos/gravedad → orden de montaje, cara plana de agarre y pose destino en `workbench`; validación previa en Gazebo. | Apilar 3–4 bloques en robot real con error ≤ 3 mm/pieza. | ⏳ Pendiente |
| **6. Reconocimiento desde CAD** | Comparación contra renders del STEP sin enseñanza previa; verificación visual post-colocación; opcionalmente pose 6D (limitado por 4 GB VRAM). | Identificación y verificación robusta. | ⏳ Pendiente |

---

## 9. Puntos Clave, Discrepancias y Preguntas Abiertas para Revisar en Gemini

Estos son los temas de mayor impacto técnico para discutir en la revisión:

1. **Sobrecarga mecánica del efector (658 g vs 600 g nominales):**
   - La herramienta completa ya excede la capacidad del Lite 6 antes de levantar una pieza (20–50 g).
   - Opciones: aligerar soporte/quitar carcasa a la Astra, cambiar a cámara más liviana, pasar a configuración **eye-to-hand** (cámara fija mirando la mesa + persona) o aceptar sobrecarga con velocidades/aceleraciones reducidas.
2. **Canal de profundidad (RGB-D) vs puente MJPEG actual:**
   - El nuevo puente desde la Raspberry Pi (`pi_cam_server.sh` + `camera_bridge.sh`) solo transporta **RGB MJPEG** (sin nube de puntos ni mapa de profundidad).
   - Además, la Astra Pro Plus tiene profundidad mínima de **0.6 m**, lo que deja un disco ciego interior (`r < 0.30 m`) y obliga a vistas oblicuas (`48°–62°`), reduciendo el área observable+agarrable a un anillo `r ≈ 0.30–0.44 m`.
   - Decidir cómo obtener profundidad en las Etapas 1–3: correr `OrbbecSDK_ROS2` en la Pi (publicando por red), conectar la Orbbec directo al PC, o resolver la pose 3-DOF de piezas en la mesa solo con **RGB + plano conocido de `workbench` + altura conocida desde el `.STEP`** (evitando por completo el ruido y rango mínimo del depth de la Astra).
3. **Código de `suction_grasp` no presente en `src/lite6_handeye/`:**
   - Tanto `README.md` como `docs/ROADMAP.md` mencionan un módulo `suction_grasp` validado en Gazebo (< 0.3 mm), pero en el árbol actual de `src/lite6_handeye/` no existe `suction_grasp.py` ni `suction_grasp_node.py` (solo permanecen `observation_viewpoints` en `pose_sampler.py` y los campos `cloud_topic`/`cloud_min_range` en `presets.py`). Conviene confirmar si fue eliminado intencionalmente al reenfocar el repo o si debe reescribirse para la Etapa 1.
4. **Precisión de la calibración Hand-Eye antes de Pick & Place:**
   - La calibración actual (`1.93 mm` RMS) se resolvió con K nominal y poca diversidad de ejes de rotación. Para cumplir el criterio de ≤ 3 mm en pick & place conviene recalibrar con `orbbec_intrinsics.yaml`, 25 poses y J4/J6 iniciales cerca de 0°, y verificar tocando físicamente una esquina del tablero con la ventosa.
5. **Control del seguimiento de personas:**
   - El error medio de apuntado (~14°) y los ~17 arranques/min se deben en gran parte a la zona muerta de 5°/2°. Evaluar si migrar a un controlador proporcional continuo (con ganancia suave cerca del centro) mejora la experiencia al "mostrar la pieza".
6. **Presupuesto de cómputo (RTX 3050, 4 GB VRAM):**
   - Actualmente corren `yolo26n-pose` + `osnet_ain_x1_0` en CUDA. Al sumar DINOv2 (Etapa 4) o segmentación/pose 6D (Etapa 6), habrá que planificar carga bajo demanda o modelos compactos/cuantizados (FP16/INT8) para no agotar los 4 GB de VRAM.
7. **Activación del vacío del Vacuum Gripper Lite:**
   - Falta confirmar en el hardware real si el vacío se controla vía servicio `xarm_api` (`set_vacuum_gripper`) o salida digital de herramienta, y cómo leer la confirmación de agarre (sensor de vacío).
