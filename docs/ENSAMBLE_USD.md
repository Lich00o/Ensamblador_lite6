# Ensamble desde CAD/USD en el Lite 6 real

**Estado 2026-12-09: validado en el robot real.** Pirámide de 3 cubos de 30 mm (2 abajo con holgura de
1.5 mm y 1 centrado encima) armada completa (3/3) con cubos PLA verde, rojo y celeste repartidos por la
mesa. El usuario la dio por buena a simple vista; el error por pieza (meta ≤ 3 mm) aún no se midió.

## Cadena completa

| Paso | Módulo | Qué hace |
|---|---|---|
| CAD → USD | `cad_to_usd.py` | `.FCStd` / `.step` → USD (`UsdPhysics`), mm → m, uniones por contacto (≤ 0.5 mm) en un árbol sin ciclos, validación 1 a 1 |
| Lectura y validación | `assembly_usd.py` | piezas, uniones, coherencia del USD |
| Vista | `assembly_view.py` | armado + explosionado + mapa de uniones |
| Factibilidad y orden | `assembly_plan.py` | orden de colocación por apoyos, factibilidad con ventosa |
| Poses e IK | `assembly_exec.py` | USD → `link_base` con origen `(x, y, table_z, yaw)`; agarre, aproximación, soltado y retiro; IK continua de todo el plan antes de mover |
| Inventario | `cube_survey.py` | colores por tono, inventario desde la vista aérea, elección de candidato, confirmación de cerca |
| Ejecutor ROS 2 | `assembly_executor_node.py` | servicio `~/assemble` (`std_srvs/Trigger`), estado en `~/state` |
| Simulador | `assembly_sim.py`, `assembly_sim_web.py` | trayectoria cinemática y visor 3D web (puerto 8085), sin ROS |
| Profundidad | `depth_measure.py` | alto de un cubo con la nube de la Astra (escrito y testeado, **sin integrar**) |

Piezas de ejemplo: `cad/piramide_3_cubos/` (`generar_piramide.py`, STEP/USD con holguras 0, 1, 1.5 y
2 mm, STL para imprimir en `impresion/`). En el robot los `.usda` deben estar en
`docker/data/ensambles/` (= `/home/ubuntu/.ros/lite6_handeye/ensambles` en `lite6_gpu`; `cad/` no está
montado en el contenedor).

## Flujo del ejecutor

1. Valida USD + factibilidad + IK de todas las colocaciones. Con `dry_run:=true` termina aquí.
2. **Barrido aéreo del área de trabajo** (ya no hay zona de recogida con ArUco: los cubos pueden estar
   en cualquier parte del área). Área = sector de anillo `pick_area_r_m` [0.15, 0.42] m ×
   `pick_area_deg` [-90, 90]°. Al llegar `camera_info` el nodo planifica una vez (~10 s, en segundo
   plano) pocas vistas que cubren el 100% del área con la huella real de la foto (6 vistas a
   hasta 0.435 m, la mayor altura con IK). Inventario de todos los cubos con posición, color y alto aproximado. Segmenta **por
   cada color por separado** (si no, un cubo pegado a la cinta verde se funde con ella). Un cubo visto
   en dos fotos se queda con la más centrada. Excluye la **zona de ensamble** (fija: destinos ±
   `assembly_keepout_m`), lo ya colocado y lo fuera del área. Imagen anotada: `/tmp/assembly_look.jpg`.
   La cámara con su soporte choca con el antebrazo (`link4`) si la muñeca queda con el giro de cámara 0°
   a 0.43-0.53 m, o si joint6 da una vuelta completa entre vistas. Por eso las vistas usan el giro con
   holgura (en la práctica -90°, unos +38 mm) y joint6 se normaliza a ±180°.
3. Por pieza: elige el cubo del color pedido identificado desde arriba (tono a ≤ `hue_tol` y silueta a
   ≤ `conf_residual_px`); si no hay, visita los de color dudoso. De cerca (`near_view_m`) confirma el
   color. Si no coincide, el cubo queda con su color real para otra pieza; si falla con el color pedido
   se descarta (máx. 2 visitas por cubo).
4. Agarre como `real_pick_test.py`: baja en recta, presiona `press_m` (2 mm), vacío ON, sube; traslada,
   baja en recta, vacío OFF, sube. Al final vuelve a la vista general.

```bash
# dentro de lite6_gpu, dominio 42, con start_lite6.sh corriendo y luego `start_lite6.sh stop`
# (tracker y handover no deben competir por el brazo)
ros2 run lite6_handeye assembly_executor --ros-args \
  -p usd_path:=/home/ubuntu/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda \
  -p piece_colors:=cubo_izq:verde,cubo_der:rojo,cubo_sup:celeste \
  -p joint_vel:=0.2 -p lin_speed:=0.01
ros2 service call /assembly_executor/assemble std_srvs/srv/Trigger {}
```

| Parámetro | Defecto | Uso |
|---|---|---|
| `piece_colors` | `''` | `pieza:color,...`; vacío = displayColor del USD o cualquiera. Colores: rojo, naranja, amarillo, verde, celeste (alias cian), azul, morado, rosa |
| `assembly_origin_xy` / `_yaw_deg` | `[0.30, -0.10]` / 0 | dónde se arma |
| `survey_view_m` | 0.435 | altura máx. de las vistas del barrido; baja de a 2.5 cm hasta `wide_view_m` si no hay IK. A 0.475-0.525 m la cámara choca con el brazo (C31) |
| `pick_area_r_m`, `pick_area_deg` | `[0.15, 0.42]`, `[-90, 90]` | área de trabajo donde se buscan cubos |
| `scan_edge_m`, `assembly_keepout_m` | 0.03, 0.04 | borde de foto no confiable; margen de la zona de ensamble |
| `view_yaw_offsets_deg`, `camera_clearance_m`, `path_clearance_m` | `[0,-90,180,90]`, 0.015, 0.008 | autocolisión cámara-brazo (`self_collision.py`): cada vista prueba esos giros de cámara y usa el primero con holgura; cada traslado articular se revisa y, si no hay holgura, pasa por la vista de reposo o aborta sin moverse |
| `home_xy` | `[0.28, 0.0]` | vista de reposo (cámara a `wide_view_m`) |
| `conf_residual_px`, `hue_tol` | 6.0, 10.0 | exigencia para identificar desde arriba |
| `depth_topic` | vacío | con la ZED 2i: los cubos se encuentran por su forma 3D (`cube_depth.py`) y el color solo los etiqueta (también blanco, gris y negro). Vacío: se segmentan por color, solo los 8 tonos de `HUE_CENTERS`. Probado solo en Genesis, con ruido de profundidad supuesto |
| `confirm_height` | `false` | exigir alto = múltiplo de la arista (solo con un alto confiable, p. ej. profundidad) |
| `xy_correction` | `false` | aplica `xy_correction.yaml` (medida en x 255–347, y −71..80 mm; fuera extrapola) |
| `start_step` | 1 | retomar desde esa pieza si las anteriores ya están colocadas |
| `survey_only` | `false` | solo vista aérea + qué cubo tomaría para cada pieza, sin agarrar |
| `dry_run` | `false` | solo plan + IK |

## Lecciones del robot real (2026-12-09)

- **Vacío con `wait=False`.** Con `wait=True` el driver consulta el módulo por el bus de la herramienta
  hasta confirmar la succión: dio `C19 End Module Communication Error` + `ret=41` las dos veces, justo
  al agarrar. `real_pick_test.py` siempre usó `wait=False`.
- **Alto fijo de cerca.** Con solo RGB el alto ajustado da ~15 mm en cubos de 30 (desde arriba casi no se
  ven los costados) y, como la cámara no está sobre el cubo, ese error corre el centro varios mm. Con el
  alto fijo en la arista mide 30.0 mm y agarra centrado.
- **Altura mínima dinámica.** Tras colocar, la herramienta queda a la altura de retiro (90 mm); el mínimo
  para ir a mirar de cerca es 30 mm sobre lo más alto ya colocado, no un valor fijo.
- **Colores medidos** (cámara de la muñeca): verde H≈79, celeste H≈103–106, rojo H≈179; la cinta verde de
  la mesa H≈67 con S≈114 (bajo `wide_min_saturation` 120). Cubos blancos/grises/negros no se ven: la
  detección sin foto de referencia es por saturación.
- **El conector de la ventosa no está en el modelo de colisión.** Una vista oblicua (J3≈2.3, J5≈1.8 rad)
  lo hizo chocar con el brazo (`C31`) aunque MoveIt daba el trayecto libre. Pendiente: modelarlo.
- J6 tuvo un `C16` por sobretemperatura con el brazo casi quieto (carga de la muñeca: cámara + ventosa).

## Profundidad de la Astra Pro Plus (en curso)

- `ros-jazzy-orbbec-camera` (apt) es v2 y no soporta la Astra Pro Plus (protocolo OpenNI). Sí la
  soporta **OrbbecSDK_ROS2 v1** (rama `main`, v1.5.22, `astra_pro_plus.launch.py`).
- Compilado en un contenedor aparte, `lite6_depth` (lab4-0, workspace `~/orbbec_ws`, acceso a
  `/dev/bus/usb` con `--device-cgroup-rule "c 189:* rmw"`), lanzado con
  `camera_name:=astra_depth enable_color:=false`. Publica `/astra_depth/depth/image_raw` 640×480.
- **Conflicto:** al arrancar, el SDK v1 desconecta `uvcvideo` y desaparece `/dev/video0`, así que
  `orbbec_uvc` (RGB de `lite6_gpu`) deja de publicar. Al detener el driver vuelve. Para usar las dos hay
  que sacar RGB y profundidad del mismo driver v1.
- A 0.30 m: 0 % de píxeles válidos (mínimo de datasheet 0.6 m). Mirando hacia abajo la cámara llega a
  0.425 m como máximo, así que hacen falta vistas oblicuas. `docker/data/sim_scripts/depth_range_test.py`
  las prueba (validadas con IK, límites, `/check_state_validity` y altura mínima), pero el choque del
  conector cortó la medición: falta el rango mínimo real.
- `depth_measure.cube_height`: alto = mediana de z en la huella del cubo − mediana de la mesa en un
  anillo alrededor (cancela el error de z de la calibración). Tests con escena sintética.

## Pendiente

1. Medir el error de colocación por pieza (meta ≤ 3 mm) y repetir varias veces.
2. Modelar el conector de la ventosa en la colisión de la herramienta.
3. Profundidad: un solo driver v1 para RGB + profundidad, rango mínimo real, e integrar `depth_measure`
   (alto real y `confirm_height:=true`).
4. Zona de ensamble con su propio marcador (otro ChArUco) en vez de `assembly_origin_xy` fijo.
