# Documentación Integral del Proyecto: Ensamblador Lite 6 (`lite6_zed`)

> Documento autocontenido para revisión técnica y arquitectónica.  
> **Repositorio:** `git@github.com:Lich00o/Ensamblador_lite6.git` (rama `main`, último commit `041fc5b`).  
> **Fecha de relevamiento:** 2026-12-26 (actualizado desde `a38a8f8` del 2026-12-01).

---

## 1. Resumen Ejecutivo y Objetivo

**Ensamblador Lite 6** es un sistema robótico basado en ROS 2 Jazzy donde un brazo **UFactory Lite 6** con una cámara RGB-D y una ventosa (**Vacuum Gripper Lite**) montadas en la muñeca debe:

1. **Orientarse hacia una persona** que le muestra una pieza y **reconocerla**.
2. Tomar la pieza desde la mesa de trabajo (no directamente de la mano, por seguridad y robustez).
3. **Montar o apilar las piezas** en la mesa siguiendo un **ensamble CAD en formato `.STEP` / `.FCStd` → OpenUSD** (orden de montaje, cara de agarre y pose destino).

### Estado actual por cámara (2026-12-26)
Los resultados de una cámara no se transfieren a la otra: cada una requiere su propia calibración hand-eye y soporte.

| Verificación | Orbbec Astra Pro Plus | Stereolabs ZED 2i (2.1 mm) |
|---|---|---|
| Soporte CAD montado y driver ROS 2 | ✅ `cad/adaptador_orbbec/` + `orbbec_uvc` | ✅ `cad/adaptador_zed2i/` + `lite6_zed2i` |
| Hand-eye en simulación (Gazebo) | ✅ `0.016 mm` / `0.006°` | ✅ 355 corridas simuladas |
| Hand-eye en el robot real | ✅ `1.93 mm` (11/16) / `2.42 mm` (12/02, 23 poses) | ❌ Aún no resuelta |
| Exactitud cámara → ventosa / Pick & place | ✅ `≤ 0.35 mm` con `xy_correction.yaml`, pick OK | ❌ Todavía hay error |
| Seguimiento de personas (YOLO + ReID + Ruckig) | ✅ Fluido (`1.5 rad/s`, zona muerta `2°/0.5°`) | ⏳ Sin validar |
| Entrega a persona (`handover`) | ✅ 6/6 entregas completas sin error | ⏳ Sin validar |
| Ensamble desde STEP/USD (pirámide 3 cubos) | ✅ 3/3 colocados en robot real | ⏳ Sin validar |
| Gemelo digital web 3D + Space público | ✅ `assembly_sim_web` (:8085) + `hf_space/` | 🟡 Modelo 3D y STL incluidos |

---

## 2. Hardware, Restricciones Físicas y Topología

| Componente | Especificación / Detalle |
|---|---|
| **Robot** | UFactory Lite 6, IP `192.168.1.153`, firmware `v2.8.2`, alcance útil ~440 mm (radio `0.10–0.425 m` con ventosa vertical), carga nominal **600 g**. Operado en **modo servo (`mode 1`)** vía `ros2_control` (`set_servo_angle_j` a **150 Hz**). |
| **Cámara validada (Orbbec)** | Orbbec Astra Pro Plus: RGB 1280×720 MJPEG UVC a 30 fps (`fx ≈ 967 px`, HFOV 66.1°); profundidad 640×480 con rango mínimo **0.6 m** (310 g). |
| **Cámara en integración (ZED 2i)** | Stereolabs ZED 2i lente 2.1 mm: HD1080 (`fx ≈ 1069 px`, HFOV ~100°), profundidad mínima **0.3 m**, peso **230 g** (80 g menos que la Orbbec). |
| **Efector** | Vacuum Gripper Lite (UFactory), 250 g. Punta (TCP) a **71 mm** de `link_eef` sobre el disco sándwich de 10 mm. |
| **Adaptadores CAD** | Orbbec v3 (`cad/adaptador_orbbec/generar_soporte.py`): masa total **0.658 kg** (supera los 600 g nominales), CoG `(0, -40, 28) mm` guardado con `set_tcp_load` + `save_conf()`. ZED 2i (`cad/adaptador_zed2i/generar_soporte.py`): montado actualmente en el robot junto a la ventosa. |
| **Mesa de trabajo real** | 80 × 80 cm con el Lite 6 al centro sobre placa metálica de 5 mm (`z = 0` en `link_base`). Zonas medidas el 2026-12-02: recogida `(270, 237.5) mm`, armado `(265, -230) mm`, ChArUco 5×7 fijo en `(296, -4) mm`. |
| **PC de cómputo (`lab4-0`)** | Linux con GPU **NVIDIA RTX 3050 (4 GB VRAM)**. Corre Docker con `runtime: nvidia` y ONNX Runtime CUDA. |

---

## 3. Arquitectura de Software y Entorno Docker

Todo el stack principal de ROS 2 corre en el contenedor persistente **`lite6_gpu`** (Ubuntu 24.04 + ROS 2 Jazzy, `network_mode: host`, `ipc: host`, `ROS_DOMAIN_ID=42` para robot real y `43` para simulación). En `lab4-0` la cámara Orbbec se captura directamente por V4L2 (`/dev/video0`) dentro del contenedor (reemplazando el puente por archivo/Raspberry Pi para menor latencia). Para la **ZED 2i** corre un contenedor hermano **`lite6_zed2i`** (ZED SDK 5.6.1 + `zed-ros2-wrapper` v5.6.1, uid 1000 obligatorio para compatibilidad con Fast DDS).

```text
CÁMARA (USB local en lab4-0)            CONTENEDOR lite6_gpu (Ubuntu 24.04, ROS 2 Jazzy, RTX 3050)
────────────────────────────            ──────────────────────────────────────────────────────────────────────
Orbbec (/dev/video0) ─────────────────► orbbec_uvc ──► /camera/color/image_raw (+ camera_info, 1280×720)
  (o ZED 2i vía lite6_zed2i)                            │
                                                        ├──► person_tracker (YOLO26n-pose + ByteTrack + OSNet
                                                        │    + Kalman 3D + IK + Ruckig 50 Hz) ──► webapp (:8080)
                                                        │
                                                        ├──► handover_node (pick + entrega con detección de
                                                        │    empuje por par/desplazamiento + camera_roll_180)
                                                        │
                                                        └──► assembly_executor (STEP→USD + barrido aéreo +
                                                             autocolisión cámara-brazo + pick & place)
                                                                │                                  │
                                                                ▼                                  ▼
                                                     assembly_sim_web (:8085)            lite6_traj_controller
                                                     (gemelo digital 3D + control)       (ros2_control, 150 Hz)
                                                                                                   │
                                                                                                   ▼
                                                                                         Lite 6 (192.168.1.153)
                                                                                         + Vacuum Gripper Lite
```

### Entorno Docker y Portafolio
- `docker/Dockerfile` y `docker/compose.yaml`: imagen `lite6_zed:jazzy` (Gazebo Harmonic, MoveIt 2, `xarm_ros2`, `easy_handeye2`, `onnxruntime-gpu`, `ruckig`, `fastapi`, `usd-core`). `docker/start_lite6.sh` levanta todo el stack en `lab4-0` con una instrucción.
- `docker/zed2i/`: `Dockerfile`, `params.yaml` (HD1080) y `start_zed2i.sh` para `lite6_zed2i`.
- `hf_space/`: portafolio web estático interactivo desplegado en Hugging Face Spaces (simulador 3D de cinemática 6-DOF, mesa de trabajo en 4 vistas con STL reales del Lite 6 y herramienta, visor 3D de soportes CAD).

---

## 4. Estructura del Repositorio y Módulos

### 4.1 Paquete ROS 2 `src/lite6_handeye/` (`ament_python`, 38 módulos, ~11.3k LOC)

| Grupo | Archivo | LOC | Responsabilidad |
|---|---|---:|---|
| **Calibración** | `charuco.py` / `charuco_detector_node.py` | 365 | Detección ChArUco (OpenCV 4.6/≥4.7), PnP, generación SVG/PNG y nodo detector. |
| | `handeye_solver.py` / `pose_sampler.py` | 287 | Solver `AX=XB` (Park-Martin + refinamiento Huber + MAD) y muestreo de poses/vistas oblicuas. |
| | `auto_calibrator_node.py` | 542 | Recorrido automático con MoveIt (`PlanningScene` = mesa real 80×80 cm), soporte Orbbec y ZED 2i. |
| **Seguimiento** | `person_tracker.py` / `person_tracker_node.py` | 1270 | YOLO26n-pose, Kalman 3D, FK/IK 6-DOF, `camera_roll_180`, zona muerta `2°/0.5°`, streaming a 50 Hz. |
| | `byte_tracker.py` / `motion_smoother.py` | 426 | ByteTrack + CMC (`K R K⁻¹`) + Re-ID OSNet-AIN (120 s) + suavizador Ruckig. |
| **Pick & Place y Handover** | `pick_place.py` / `pick_place_node.py` | 620 | Primitivas de agarre con ventosa, IK con equivalente ±360° seguro para cables en J1/J4/J6, máquina de estados. |
| | `piece_detector.py` | 251 | Detección de cubos solo por RGB (diferencia con referencia, saturación/tono calibrado para cubos impresos sin confundir con la cinta verde, ajuste de silueta y `fit_height`). |
| | `handover_node.py` | 460 | Pick de cubo (o tope de pila) + acercamiento a la persona más cercana + suelta al detectar contacto (par J1–J3 o desplazamiento 0.2°). |
| | `sim_vacuum.py` / `sim_vacuum_node.py` | 210 | Simulación de `Vacuum Gripper Lite` en Gazebo replicando los servicios `xarm_api`. |
| **Ensamble CAD → USD** | `cad_to_usd.py` / `assembly_usd.py` | 813 | Conversor `.FCStd`/`.step` → OpenUSD (`UsdPhysics`), detección de uniones por contacto (≤ 0.5 mm) en árbol sin ciclos y validación 1-a-1. |
| | `assembly_plan.py` / `assembly_exec.py` / `assembly_view.py` | 430 | Orden de montaje por gravedad/apoyos, factibilidad con ventosa, planificación IK continua, vista explosionada. |
| | `cube_survey.py` / `cube_watch.py` | 501 | Barrido aéreo del área útil, inventario de cubos por color/tono, confirmación de cerca y actualización en vivo del gemelo. |
| | `self_collision.py` | 172 | Verificación geométrica de autocolisión cámara-brazo para vistas del barrido y todo traslado articular. |
| | `assembly_executor_node.py` | 944 | Nodo ROS 2 ejecutor (`~/assemble`, `~/survey`, `~/state`), configurable para Orbbec/ZED 2i, zona desplazable y verificación de zona libre. |
| | `assembly_sim.py` / `assembly_sim_web.py` / `twin_model.py` | 1637 | Simulador cinemático y gemelo digital web 3D (`:8085`) con modelo STL real, arrastrar zona de armado, botón *Detectar mesa* e *Iniciar/Detener armado*. |
| | `depth_measure.py` | 62 | Medición de altura de cubos desde nube de profundidad (testeado, aún sin integrar al ejecutor). |
| **Infraestructura y Sim** | `orbbec_uvc_node.py`, `presets.py`, `calib_io.py`, `transforms.py`, `image_conv.py`, `sim_camera.py`, `usd_person.py`, `cli.py`, `launch_utils.py` | 2289 | Driver UVC Orbbec, presets `orbbec`/`zed`/`sim`, E/S YAML, simulación Gazebo con cámara real/ZED 2i y avatar humano USD. |

**Launch files (`src/lite6_handeye/launch/`):**
- `bringup.launch.py`, `auto_calibrate.launch.py`, `easy_handeye2.launch.py`, `publish_calibration.launch.py`, `person_tracker.launch.py`, `sim_gazebo.launch.py`.

**Tests (`src/lite6_handeye/test/`):**
- **72 pruebas unitarias** en `pytest` repartidas en 7 archivos (`test_core.py`, `test_cube_survey.py`, `test_assembly_cad.py`, `test_io_cli.py`, `test_cube_watch.py`, `test_depth_measure.py`, `test_self_collision.py`).

### 4.2 Scripts de operación y diagnóstico (`docker/data/sim_scripts/`)
- **Operación real:** `run_real_bringup.sh`, `jtc_streaming.sh`, `pt_real.sh`, `handover_real.sh`, `handover_loop.sh`, `handover_stop.sh`, `pose_guardado.py`, `webapp/` (FastAPI en `:8080`).
- **Calibración y validación física:** `calib_intrinsics.py`, `touch_test.py`, `aruco_go.py`, `zone_learn.py`, `real_pick_test.py`, `handover_test.py`, `height_test.py`, `stack_pick_test.py`, `depth_range_test.py`.
- **ZED 2i:** `zed_probe.py`, `zed_calib_night.py`, `zed_compare.py`, `zed_pick_test.py`, `zed_torre.py`, `zed_torre_medir.py`, `desarmar_torre.py`, `medir_torre_3d.py`, `medir_torre_rgb.py`, `ir_vista.py`.
- **Afinado del tracker:** `deadband_ab.sh`, `measure_deadband.py`, `tuning_record_host.sh`, `tuning_replay.py`, `tuning_live_host.sh`.

---

## 5. Subsistemas Validados en Robot Real (Orbbec Astra Pro Plus)

### 5.1 Calibración Intrínseca y Hand-Eye
- **Intrínsecos RGB (`docker/data/orbbec_intrinsics.yaml`):** 1280×720, `fx = 967.75`, `fy = 966.37`, `cx = 632.44`, `cy = 364.57`, RMS `0.547 px`.
- **Hand-Eye (`docker/data/lite6_zed_calib.yaml`, 2026-12-02):** 23/25 poses, `t = (13.15, -72.65, 41.11) mm`, `trans_rms = 2.42 mm`, `rot_rms = 0.48°` (la corrida previa del 16/11 había dado `1.93 mm` antes de que la cámara se desplazara ligeramente en el soporte).
- **Exactitud cámara → ventosa (`touch_test.py`):** `1.5–3.3 mm` sin corrección; **`≤ 0.35 mm`** aplicando `docker/data/xy_correction.yaml` (corrección afín en 4 puntos dentro de `x ∈ [255, 347] mm`, `y ∈ [-71, 80] mm`).

### 5.2 Seguimiento de Personas 6-DOF
- Pipeline a ~23–30 Hz (YOLO26n-pose + ByteTrack/CMC + OSNet-AIN + Kalman 3D + IK 6-DOF + Ruckig a 50 Hz) con `interpolate_from_desired_state: true` en `lite6_traj_controller` (vibración TCP `1.56 mm`).
- **Mejoras de diciembre:** zona muerta reducida de `5°/2°` a **`2°/0.5°`** (`measure_deadband.py`, `deadband_ab.sh`), velocidad articular subida de `0.5` a **`1.5 rad/s`** y `1.5 rad/s²`, captura V4L2 directa y suscripciones `reliable`.

### 5.3 Pick & Place con Ventosa y Entrega a Persona (`handover`)
- **Ventosa real:** activada por `/ufactory/set_vacuum_gripper` con **`sync=False` y `wait=False`**. Consultar el sensor de vacío (`get_vacuum_gripper` / `wait=True`) dispara `C19 End Module Communication Error` en el bus de la herramienta, por lo que se opera con `verify_grasp: none`.
- **Detección RGB de cubos:** filtro por saturación/tono calibrado para los cubos impresos (rojo, verde claro, amarillo; sin confundirse con la cinta verde de la mesa) y ajuste de silueta 2D/3D (incluyendo estimación de altura en pilas con `fit_height`).
- **Entrega (`handover_node.py`):** **6/6 entregas completas** (45–57 s cada una). Resolvió la colisión del conector de la ventosa al mirar hacia arriba usando `camera_roll_180` (cámara virtual rotada 180° en J6) y suelta segura al detectar empuje de la persona (`Δpar J1–J3 > 1.5 N·m` o desplazamiento `> 0.2°`).

### 5.4 Ensamble desde CAD/USD, Autocolisión y Gemelo Digital
- **Validado 3/3 en robot real (2026-12-09):** pirámide de 3 cubos de 30 mm (holgura 1.5 mm) generada desde `.STEP`/`.FCStd` → `.usda` (`docker/data/ensambles/`).
- **Barrido aéreo + autocolisión (`self_collision.py`):** 6 vistas a hasta `0.435 m` cubren el 100 % del sector útil (`r ∈ [0.15, 0.42] m`, `[-90°, 90°]`) sin requerir zona fija con ArUco. Las vistas prueban giros de cámara `[0, -90, 180, 90]°` para evitar choque cámara-antebrazo (`C31` observado a 0.475–0.525 m).
- **IK segura para cables (`03d015f`):** `pick_place.py` y `assembly_executor_node.py` eligen el equivalente ±360° más cercano para `J1/J4/J6` dentro de un rango seguro que evita enredar el cable de la cámara/ventosa.
- **Gemelo digital (`assembly_sim_web.py`, puerto 8085):** muestra el robot real con mallas STL, los cubos detectados en vivo, permite arrastrar la zona de armado con el mouse (X, Y, giro), lanzar `~/survey` (*Detectar mesa*) e iniciar/detener el armado real.

---

## 6. Subsistema en Curso: Migración a Stereolabs ZED 2i

Documentado en [`docs/CAMARA_ZED2I.md`](CAMARA_ZED2I.md). Motivación: reducir peso (`230 g` vs `310 g`) y obtener profundidad útil a **`0.3 m`** (la Astra tiene mínimo `0.6 m`, dejando un disco ciego sobre la mesa).

- **Hecho:** soporte CAD impreso y montado (`cad/adaptador_zed2i/`), contenedor `lite6_zed2i` (ZED SDK 5.6.1, HD1080), soporte en `sim_gazebo.launch.py` y `assembly_executor_node.py`, **355 corridas de calibración en simulación**, y prueba aislada de pick & place con ArUco (`1.2 mm` de repetibilidad relativa).
- **Pendiente (bloqueante):** la calibración hand-eye en el robot real todavía no converge con exactitud suficiente y persiste error al tomar y dejar piezas en coordenadas absolutas de la mesa.

---

## 7. Hoja de Ruta (Estado al 2026-12-26)

| Etapa | Alcance | Estado (Orbbec) | Estado (ZED 2i) |
|---|---|---|---|
| **0. Base** | Hand-eye, seguimiento 6-DOF, soporte CAD, simulación Gazebo. | ✅ Validado | 🟡 Driver y sim OK; falta hand-eye real |
| **1. Pick & place con ventosa** | Ventosa real (`sync=False`/`wait=False`), `pick_place_node`, `handover_node`. | ✅ Validado (pick + 6/6 entregas) | ❌ Error en robot real |
| **2. Mesa de trabajo calibrada** | Mesa 80×80 cm medida, zonas (`zonas.yaml`), `xy_correction.yaml`, barrido total del área. | ✅ Validado (falta marcador propio para zona de armado) | ⏳ Pendiente |
| **3. Pose de piezas en mesa** | Detección RGB por color/saturación, ajuste de silueta y pilas; `depth_measure.py` listo sin integrar. | ✅ Funcional en RGB (falta integrar profundidad) | ⏳ Pendiente |
| **4. "Muéstrale y enséñale"** | Reconocer pieza mostrada por la persona y asociarla a su destino. | ⏳ Pendiente | ⏳ Pendiente |
| **5. STEP/USD → plan de montaje** | `cad_to_usd` → `assembly_plan` → `assembly_executor` + gemelo digital 3D. | ✅ Validado 3/3 en pirámide (falta medir error mm/pieza) | ⏳ Pendiente |
| **6. Reconocimiento desde CAD / Verificación** | Identificación sin enseñanza previa y verificación post-colocación. | ⏳ Pendiente | ⏳ Pendiente |

---

## 8. Puntos Clave y Preguntas Abiertas para Revisión Técnica

1. **Resolver la calibración Hand-Eye real de la ZED 2i:**
   - Investigar por qué 355 corridas en Gazebo convergen pero en el robot real queda error al hacer pick & place (posibles causas: offset lente izquierda vs `zed_camera_link`, distorsión/rectificación HD1080, sincronización de timestamps entre `lite6_zed2i` y `/ufactory/joint_states`, o rigidez del soporte).
2. **Medir el error cuantitativo de ensamble (Etapa 5):**
   - La pirámide 3/3 con Orbbec se validó visualmente; falta medir el error real por pieza contra la meta de `≤ 3 mm` (usando `medir_torre_3d.py` / `medir_torre_rgb.py`).
3. **Modelar el conector del cable de la ventosa en colisiones:**
   - Provocó choques `C31` en vistas oblicuas (J3 ≈ 2.3, J5 ≈ 1.8 rad) pese a pasar la comprobación actual. Falta añadirlo a `self_collision.py` y al URDF/SRDF.
4. **Integración de profundidad (`depth_measure.py`):**
   - En Orbbec, `OrbbecSDK_ROS2 v1` desconecta `uvcvideo` al arrancar (requiere sacar RGB + depth del mismo driver v1 y vistas oblicuas por el mínimo de 0.6 m). Si se resuelve la ZED 2i (mínimo 0.3 m), la profundidad aérea directa a `0.435 m` simplificaría todo el pipeline.
5. **Sobrecarga térmica/mecánica de la muñeca:**
   - Con Orbbec (`658 g` > `600 g` nominales) hubo episodios puntuales de sobretemperatura en J5 (`C15`) y J6 (`C16`). Migrar exitosamente a ZED 2i (`-80 g`) devuelve la herramienta cerca del límite nominal.
6. **Evolución hacia Etapa 4 y Etapa 6 (posible arquitectura Doble Sistema VLM + ejecutor clásico):**
   - Con un **Sistema 1** geométrico y determinista ya funcional (`assembly_executor`, `handover`, IK segura), queda abierto evaluar si las Etapas 4 (*muéstrale y enséñale*) y 6 (*verificación post-colocación / recuperación de fallos*) se resuelven mejor con embeddings clásicos (DINOv2) o con una capa **Sistema 2 basada en VLM** sobre el ejecutor actual, respetando el límite de 4 GB VRAM de la RTX 3050.
