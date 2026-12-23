---
title: Ensamblador Lite 6
emoji: 🦾
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Portafolio 3D — UFactory Lite 6, Visión 6-DOF y CAD (ROS 2)
---

# Ensamblador Lite 6 — Portafolio Interactivo

Portafolio interactivo del proyecto **Ensamblador Lite 6** (UFactory Lite 6 + cámara RGB-D en muñeca + ROS 2 Jazzy):

- **Simulador 3D de cinemática 6-DOF** en vivo (modelo cinemático real del Lite 6 + IK Levenberg-Marquardt).
- **Mesa de trabajo** en 4 vistas (perspectiva, superior, frontal y lateral), con las medidas de la simulación de Gazebo.
- **Visor 3D CAD (STL)** de los soportes paramétricos diseñados en FreeCAD para Orbbec Astra Pro Plus + ventosa y ZED 2i.
- **Validado en el robot real con la Orbbec Astra Pro Plus (Dic. 2026):** calibración hand-eye (1.93 mm / ≤ 0.35 mm cámara→ventosa), pick & place y handover (6/6), ensamble STEP → OpenUSD validado 3/3 y autocolisión cámara-brazo.
- **ZED 2i, en curso y sin validar:** soporte y driver funcionando, calibración probada solo en simulación. En el robot real la calibración aún no está resuelta y hay error al tomar y dejar piezas en un lugar determinado.

Código fuente completo (ROS 2, Docker, scripts, CAD y docs): [GitHub — Lich00o/Ensamblador_lite6](https://github.com/Lich00o/Ensamblador_lite6)
