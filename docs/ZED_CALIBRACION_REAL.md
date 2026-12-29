# ZED 2i en el robot real: estado al 2026-12-28

**La calibración cámara-robot todavía tiene error y no se aplicó ninguna corrección nueva.**

## Qué se sabe
- La ventosa cae 2.5 a 3.5 mm hacia +Y de las esquinas del ChArUco (medido a mano con la herramienta a 0 y 90°).
- Los intrínsecos de fábrica de la ZED sí se usan (`docker/data/zed2i_camera.yaml`).
- **J4 se mece sola con el brazo detenido:** ciclo de unos 19 s, unos 3 px de extremo a extremo (cerca de 1 mm en la mesa).
  Coincide con el IMU de la cámara (correlación 0.93) y con la corriente de J4 (-0.90), mientras la lectura de las articulaciones
  sigue fija. Lo más probable es que el control de J4 oscile dentro de su juego. Apretar los tornillos no lo cambió.
- Una foto suelta cae en un momento cualquiera del ciclo. Por eso las capturas anteriores (290 y 58 paradas) y la prueba
  por articulación (`juego`) no sirven para calibrar. Hay que promediar unos 20 s por pose.
- El 2026-12-28 el robot se detuvo por choque consigo mismo (C22, hombro contra antebrazo). Toda ruta nueva se valida en Genesis.
- Los scripts con `--go` y la app miden ahora la distancia entre todas las piezas antes de mover (`link_clearance.py`).
  Rechazan agarres a unos 0.15 m de la base: la herramienta quedaría a menos de 60 mm de ella (margen para la manguera).

## Siguiente paso
Captura de 29 poses con 20 s en cada una (unos 12 min). El primer intento se cortó en la pose 1 por un fallo al guardar la
miniatura; está corregido, pero la captura con el arreglo **aún no se probó**.

En `lab4-0`, carpeta `~/Projects/lite6_politica`, con alguien junto al robot y la parada de emergencia a mano:

1. Colocar el ChArUco en el mismo sitio y comprobar que `lite6_zed2i` está en marcha y la app de armado cerrada.
2. Si el brazo ya no está en la pose 1 del plan: `docker/start_politica_sombra.sh estereo plan --poses 29`.
3. `docker/validar_ruta_genesis.sh estereo_plan.json` debe terminar en `SIN CHOQUES`.
4. `docker/start_politica_sombra.sh estereo tomar --seg 20` (prueba las fotos, no mueve).
5. `docker/start_politica_sombra.sh estereo tomar --seg 20 --go` (**mueve el robot**). Para cortar entre poses: crear el
   archivo `PARAR` en `docker/data_politica_sombra`.
6. `docker/start_politica_sombra.sh estereo resolver` y comparar con las medidas a mano. No cambia ninguna calibración.

`docker/data/zed_charuco/` guarda las medidas a mano (`contacto.json`) y el último plan validado (`estereo_plan.json`).
En otro equipo se copian a `docker/data_politica_sombra/`. Las capturas completas quedaron solo en `lab4-0`.

## Pendiente después
- Probar en Genesis el armado con la velocidad nueva antes de volver a usar la app en el robot real.
- El corte por tirón (`jtc_armado.yaml`) solo se probó con el robot simulado.
