"""Inventario de cubos desde una vista aérea alta de la mesa (sin ROS, testeable).

Problema: desde la vista de la zona `recogida` (cámara a ~0.20-0.30 m) los cubos que quedaron fuera de
ese campo visual no se ven. Solución: al iniciar el ensamble el brazo sube la cámara (`survey_view_m`,
~0.45 m) y mira un área grande de la mesa. De esa foto sale un inventario: posición, tono (color) y
alto aproximado de cada cubo. Después, por cada pieza del USD:

  1. Se elige un candidato del inventario. Si desde arriba el color ya se identificó con poco error
     (`confident`), se elige directo el cubo del color pedido. Si no, se visitan los cubos de color
     dudoso hasta encontrar el correcto.
  2. De cerca (`near_view_m`) se confirma color y tamaño (alto = múltiplo de la arista) antes de
     agarrarlo. Si no coincide, el cubo queda en el inventario con su color real (sirve para otra
     pieza) y se prueba el siguiente.

Colores: tono HSV de OpenCV (0-179). El rojo cruza 0/180.
"""
from __future__ import annotations

import colorsys

import numpy as np

# Centros de tono (HSV OpenCV, 0-179). Verde y celeste medidos con los cubos PLA del lab (2026-12-09,
# cámara de la muñeca): verde H~79, celeste H~103-106, rojo H~179. La cinta verde de la mesa: H~67, S~114.
HUE_CENTERS = {
    'rojo': 0.0,
    'naranja': 12.0,
    'amarillo': 27.0,
    'verde': 76.0,
    'celeste': 102.0,
    'azul': 118.0,
    'morado': 140.0,
    'rosa': 162.0,
}
ALIASES = {'cian': 'celeste', 'calipso': 'celeste', 'red': 'rojo', 'green': 'verde', 'blue': 'azul'}


def hue_dist(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def hue_to_color(hue: float | None) -> tuple[str | None, float]:
    """(nombre del color más cercano, distancia de tono a su centro). (None, inf) si no hay tono."""
    if hue is None:
        return None, float('inf')
    name = min(HUE_CENTERS, key=lambda n: hue_dist(hue, HUE_CENTERS[n]))
    return name, hue_dist(hue, HUE_CENTERS[name])


def rgb_to_color(rgb, min_sat: float = 0.25) -> str | None:
    """Nombre de color de un displayColor USD (rgb 0-1). None si es gris/blanco/negro."""
    if rgb is None:
        return None
    h, s, v = colorsys.rgb_to_hsv(*[float(c) for c in rgb])
    if s < min_sat or v < 0.15:
        return None
    return hue_to_color(h * 180.0)[0]


def parse_piece_colors(text: str) -> dict[str, str]:
    """'cubo_izq:rojo, cubo_der:azul' -> {'cubo_izq': 'rojo', 'cubo_der': 'azul'}."""
    out = {}
    for item in (text or '').split(','):
        item = item.strip()
        if not item:
            continue
        if ':' not in item:
            raise ValueError(f'piece_colors: falta ":" en {item!r} (formato pieza:color)')
        name, color = (s.strip() for s in item.split(':', 1))
        color = ALIASES.get(color.lower(), color.lower())
        if color not in HUE_CENTERS:
            raise ValueError(f'piece_colors: color {color!r} desconocido (usar {", ".join(HUE_CENTERS)})')
        out[name] = color
    return out


def want_color(step_name: str, step_rgb, piece_colors: dict[str, str]) -> str | None:
    """Color pedido para una pieza: el parámetro manda; si no, el displayColor del USD; si no, cualquiera."""
    if step_name in piece_colors:
        return piece_colors[step_name]
    return rgb_to_color(step_rgb)


def dedupe(found: list[dict], size: float) -> list[dict]:
    """Une detecciones repetidas del mismo cubo (al segmentar por cada color, clases vecinas como rojo y
    naranja ven el mismo cubo): se queda con la de menor residuo."""
    out = []
    for f in sorted(found, key=lambda d: d['residual_px']):
        if all(np.hypot(f['x'] - o['x'], f['y'] - o['y']) >= size * 0.7 for o in out):
            out.append(f)
    return out


def build_inventory(found: list[dict], hues: list[float | None], size: float, reach_m: float,
                    exclude_xy=(), conf_residual_px: float = 6.0, hue_tol: float = 10.0) -> list[dict]:
    """Inventario desde la vista aérea.

    found: detecciones de `piece_detector.detect_cubes_diff` (x, y, yaw, residual_px, height).
    hues: tono medido en el centro de cada detección (None si no se pudo).
    exclude_xy: destinos del ensamble; lo que esté encima de uno se considera ya colocado.
    Cada ítem: color (None si dudoso), confident, layers (cubos apilados estimados), reachable.
    """
    inv = []
    for f, hue in zip(found, hues):
        if any(np.hypot(f['x'] - ex[0], f['y'] - ex[1]) < size for ex in exclude_xy):
            continue
        name, d = hue_to_color(hue)
        confident = name is not None and d <= hue_tol and f['residual_px'] <= conf_residual_px
        inv.append({
            'x': float(f['x']), 'y': float(f['y']), 'yaw': float(f['yaw']),
            'height': float(f.get('height', size)), 'residual_px': float(f['residual_px']),
            'hue': hue, 'color': name if confident else None, 'color_guess': name,
            'confident': bool(confident),
            'layers': max(1, int(round(float(f.get('height', size)) / size))),
            'reachable': bool(np.hypot(f['x'], f['y']) <= reach_m),
            'bad': False,
        })
    return inv


def pick_candidate(inv: list[dict], want: str | None, zone_c) -> dict | None:
    """Siguiente cubo a visitar para una pieza de color `want` (None = cualquiera).

    Orden: (1) identificados desde arriba con el color pedido; (2) de color dudoso (se confirma de
    cerca); dentro de cada grupo, el más cercano al centro de recogida."""
    pool = [c for c in inv if c['reachable'] and not c['bad']]

    def near(cs):
        return min(cs, key=lambda c: np.hypot(c['x'] - zone_c[0], c['y'] - zone_c[1])) if cs else None

    if want is None:
        return near([c for c in pool if c['confident']]) or near(pool)
    return near([c for c in pool if c['confident'] and c['color'] == want]) or \
        near([c for c in pool if not c['confident']])


def confirm(want: str | None, hue_near: float | None, height_near: float, size: float,
            size_tol: float = 0.25, check_size: bool = True) -> tuple[bool, str, str | None]:
    """Confirmación de cerca. Devuelve (ok, motivo, color visto).

    Tamaño (si check_size): el alto medido debe ser múltiplo de la arista (±size_tol aristas), o es otra
    pieza. Con solo RGB el alto de cerca no es confiable (desde arriba casi no se ven los costados): en
    ese caso check_size=False y el alto solo se informa.
    Color: el tono de cerca debe corresponder al color pedido."""
    seen, _ = hue_to_color(hue_near)
    k = height_near / size
    if check_size and (k < 0.5 or abs(k - round(k)) > size_tol):
        return False, f'tamaño no coincide (alto {1000 * height_near:.1f} mm, arista {1000 * size:.0f} mm)', seen
    if want is not None:
        if seen is None:
            return False, 'de cerca no se distingue el color', None
        if seen != want:
            return False, f'es {seen}, se pedía {want}', seen
    alto = f'{int(round(k))} cubo(s) de alto' if check_size else f'alto medido {1000 * height_near:.1f} mm (no se usa)'
    return True, f'{seen or "sin color"}, {alto}', seen


def mark_rejected(item: dict, seen_color: str | None, want: str | None = None, max_visits: int = 2) -> None:
    """Tras una confirmación fallida.

    - Color real visto y distinto del pedido: el cubo queda identificado (sirve para otra pieza).
    - Sin color, o con el color pedido (falló por tamaño u otra cosa): se descarta. Si no, se elegiría
      de nuevo para la misma pieza en un ciclo sin fin.
    - Ningún cubo se visita más de max_visits veces."""
    item['visits'] = item.get('visits', 0) + 1
    if seen_color is None or seen_color == want or item['visits'] >= max_visits:
        item['bad'] = True
    else:
        item['color'] = seen_color
        item['confident'] = True


def summary(inv: list[dict]) -> str:
    if not inv:
        return 'sin cubos'
    parts = []
    for c in inv:
        col = c['color'] or f'{c["color_guess"] or "?"}?'
        flag = '' if c['reachable'] else ' (fuera de alcance)'
        parts.append(f'{col} ({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f}) mm x{c["layers"]}{flag}')
    return '; '.join(parts)
