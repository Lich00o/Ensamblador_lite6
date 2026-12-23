# Adaptador ZED 2i + Vacuum Gripper Lite para el Lite 6

**Estado (2026-12-22): montado en el robot con la ZED 2i y la ventosa. Las verificaciones de abajo son solo de CAD.**

Una sola pieza que va entre la brida y la ventosa. La cámara se atornilla por detrás con sus 4 roscas M3,
sin tapa, y un borde de 10 mm la alinea.

| Archivo | Contenido |
|---|---|
| `generar_soporte.py` | Generador paramétrico (FreeCAD), con las cotas al inicio y las verificaciones al final |
| `soporte_zed2i.step/.stl` | Soporte v2 (piso trasero de 6 mm; la v1 tenía 5 mm), con la nervadura redondeada: R4 arriba y R5.5 en la base |

## Geometría

- **Marco:** origen en el centro de la brida (`link_eef`), Z+ sale del robot. La cámara mira a +Z y su "arriba" es +Y.
- **Disco:** 10 mm, agujeros de Ø6.4 a 63 mm. Es el mismo del adaptador Orbbec v3, así que la ventosa no cambia de posición.
- **Cámara:** centro en y = −70 mm y cara trasera en z = 6 mm. Lente izquierda en x = +60 mm.
- **Tornillos de la cámara:** 4 × M3 × 12 Allen, sin tuercas ni arandelas. El piso trasero de 6 mm hace de tope: entran 6 mm y quedan ~2 mm hasta el fondo del agujero (según el CAD). No usar más largos. Antes de imprimir, comprobar a mano que la rosca trasera de la cámara sea M3 y admita más de 6 mm.
- **Cable:** el USB-C sale por detrás, hacia el brazo, por una abertura de 38 × 18 mm. Esa medida es supuesta: medir el conector antes de imprimir.

## Verificaciones en CAD

| Comprobación | Resultado |
|---|---|
| Interferencia soporte-cámara y soporte-ventosa | 0 mm³ |
| Holgura borde-cámara | 0.55 mm |
| Distancia cámara-ventosa | 16.3 mm |
| M3 × 12 contra la cámara | 0 mm³, con al menos 1.9 mm de margen al fondo |
| Ventosa, o un cubo de 30 mm sujeto, en la imagen izquierda HD720 | Fuera de cuadro (el cubo, por unos 60 px) |
| Soporte macizo en PETG | 105 cm³, 133 g |
| Herramienta con soporte macizo, sin cable ni tornillos | 613 g, centro de gravedad (0, −34, 24) mm |

Con el relleno del adaptador anterior (15 %) debería pesar menos. Hay que pesarla armada antes de usar `set_tcp_load`.

**Sin verificar:** choque de la cámara o del cable con el antebrazo, rigidez y ajuste impreso.

## Regenerar

Hacen falta `zed2i.step` (Stereolabs) y `gripper_posicionado.step` (UFactory, desplazado +10 mm en z). Son de
terceros y no se versionan. Se buscan en `~/Work/adaptador_zed2i`, o en la carpeta de la variable `REF_CAD`.

```bash
cd cad/adaptador_zed2i
freecadcmd -c "exec(open('generar_soporte.py').read())"
```
