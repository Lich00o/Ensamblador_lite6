"""Inventario de cubos desde una vista aérea alta de la mesa (sin ROS, testeable).

Los cubos pueden estar en cualquier parte del área de trabajo del robot (sector de anillo alrededor
de la base, `in_pick_area`), no en una zona marcada. Al iniciar el ensamble el brazo barre esa área
con pocas vistas aéreas que cubren toda el área (`greedy_cover` sobre la huella real de la cámara). De esas fotos sale un inventario: posición, tono (color)
y alto aproximado de cada cubo. La zona de ensamble es fija y se excluye. Después, por cada pieza:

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
    'verde': 68.0,          # cubos impresos verde claro H~65 (los de madera eran H~79-81)
    'celeste': 102.0,
    'azul': 118.0,
    'morado': 140.0,
    'rosa': 162.0,
}
ACHROMATIC = ('blanco', 'gris', 'negro')     # etiquetas sin tono (cube_depth.label)
ALIASES = {'cian': 'celeste', 'calipso': 'celeste', 'red': 'rojo', 'green': 'verde', 'blue': 'azul'}


def hue_dist(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def hue_to_color(hue: float | None) -> tuple[str | None, float]:
    """(nombre del color más cercano, distancia de tono a su centro). (None, inf) si no hay tono."""
    if hue is None:
        return None, float('inf')
    if isinstance(hue, str):                 # ya es una etiqueta (blanco, gris, negro)
        return hue, 0.0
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
        if color not in HUE_CENTERS and color not in ACHROMATIC:
            raise ValueError(f'piece_colors: color {color!r} desconocido (usar {", ".join([*HUE_CENTERS, *ACHROMATIC])})')
        out[name] = color
    return out


def want_color(step_name: str, step_rgb, piece_colors: dict[str, str]) -> str | None:
    """Color pedido para una pieza: el parámetro manda; si no, el displayColor del USD; si no, cualquiera."""
    if step_name in piece_colors:
        return piece_colors[step_name]
    return rgb_to_color(step_rgb)


def dedupe(found: list[dict], size: float, key: str = 'residual_px') -> list[dict]:
    """Une detecciones repetidas del mismo cubo (al segmentar por cada color, clases vecinas como rojo y
    naranja ven el mismo cubo; o dos vistas del barrido): se queda con la de menor `key`."""
    out = []
    for f in sorted(found, key=lambda d: d[key]):
        if all(np.hypot(f['x'] - o['x'], f['y'] - o['y']) >= size * 0.7 for o in out):
            out.append(f)
    return out


def in_pick_area(x: float, y: float, r_lim, deg_lim) -> bool:
    """¿(x, y) está en el área de trabajo del robot? Sector de anillo centrado en la base:
    r_lim = [r_min, r_max] (m), deg_lim = [ángulo_min, ángulo_max] (grados, atan2(y, x))."""
    r = float(np.hypot(x, y))
    a = float(np.degrees(np.arctan2(y, x)))
    return r_lim[0] <= r <= r_lim[1] and deg_lim[0] <= a <= deg_lim[1]


def in_box(x: float, y: float, box) -> bool:
    """box = (x_min, y_min, x_max, y_max) en m."""
    return box is not None and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def points_in_poly(pts, poly) -> np.ndarray:
    """Máscara de los puntos (N x 2) dentro del polígono (M x 2), por cruce de rayos."""
    pts, poly = np.asarray(pts, float), np.asarray(poly, float)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (x < xi)
    return inside


def area_samples(r_lim, deg_lim, spacing: float = 0.02, exclude_box=None) -> np.ndarray:
    """Puntos de muestra (grilla de `spacing`) del área de trabajo, sin la zona de ensamble."""
    r1 = float(r_lim[1])
    g = np.arange(-r1, r1 + 1e-9, spacing)
    pts = [(x, y) for x in g for y in g if in_pick_area(x, y, r_lim, deg_lim) and not in_box(x, y, exclude_box)]
    return np.array(pts, float).reshape(-1, 2)


def scan_candidates(r_lim, deg_lim, spacing: float = 0.07, margin: float = 0.08) -> list[np.ndarray]:
    """Centros posibles de vista: grilla sobre el área ampliada en `margin` (la foto ve alrededor)."""
    r0, r1 = max(0.0, float(r_lim[0]) - margin), float(r_lim[1]) + margin
    d0, d1 = float(deg_lim[0]) - 15.0, float(deg_lim[1]) + 15.0
    g = np.arange(-r1, r1 + 1e-9, spacing)
    return [np.array([x, y]) for x in g for y in g if in_pick_area(x, y, [r0, r1], [d0, d1])]


def greedy_cover(samples, polys, min_gain: int = 1) -> tuple[list[int], np.ndarray]:
    """Elige pocas vistas que cubran los puntos: en cada paso la que cubre más puntos aún no vistos.
    polys: huella de cada vista candidata en la mesa. Devuelve (índices elegidos, máscara cubierta)."""
    masks = [points_in_poly(samples, p) for p in polys]
    covered = np.zeros(len(samples), bool)
    chosen = []
    while True:
        gains = [int(np.sum(m & ~covered)) for m in masks]
        if not gains:
            break
        i = int(np.argmax(gains))
        if gains[i] < min_gain:
            break
        chosen.append(i)
        covered |= masks[i]
    return chosen, covered


def order_sweep(points, start) -> list[int]:
    """Orden de visita en barrido angular alrededor de la base (sin cruzar de un lado al otro, que gira
    mucho joint1 y acerca la cámara al antebrazo), empezando por el extremo más cercano a `start`."""
    ang = [float(np.arctan2(p[1], p[0])) for p in points]
    idx = sorted(range(len(points)), key=lambda k: ang[k])
    a0 = float(np.arctan2(start[1], start[0]))
    if idx and abs(ang[idx[-1]] - a0) < abs(ang[idx[0]] - a0):
        idx.reverse()
    return idx


def order_tour(points, start) -> list[int]:
    """Orden de visita por vecino más cercano desde `start` (menos recorrido del brazo)."""
    left = list(range(len(points)))
    cur, out = np.asarray(start, float), []
    while left:
        j = min(left, key=lambda k: np.hypot(*(np.asarray(points[k]) - cur)))
        out.append(j)
        left.remove(j)
        cur = np.asarray(points[j], float)
    return out


def build_inventory(found: list[dict], hues: list[float | None], size: float, reach_m: float,
                    exclude_xy=(), conf_residual_px: float = 6.0, hue_tol: float = 10.0,
                    exclude_box=None) -> list[dict]:
    """Inventario desde la vista aérea.

    found: detecciones de `piece_detector.detect_cubes_diff` (x, y, yaw, residual_px, height).
    hues: tono medido en el centro de cada detección (None si no se pudo).
    exclude_xy: destinos del ensamble; lo que esté encima de uno se considera ya colocado.
    exclude_box: zona de ensamble (x_min, y_min, x_max, y_max); lo que esté dentro no se recoge.
    Cada ítem: color (None si dudoso), confident, layers (cubos apilados estimados), reachable.
    """
    inv = []
    for f, hue in zip(found, hues):
        if any(np.hypot(f['x'] - ex[0], f['y'] - ex[1]) < size for ex in exclude_xy):
            continue
        if in_box(f['x'], f['y'], exclude_box):
            continue
        name, d = hue_to_color(hue)
        confident = name is not None and d <= hue_tol and f['residual_px'] <= conf_residual_px
        inv.append({
            'x': float(f['x']), 'y': float(f['y']), 'yaw': float(f['yaw']),
            'height': float(f.get('height', size)), 'residual_px': float(f['residual_px']),
            'edge_m': float(f.get('edge_m', size)),
            'rgb': f.get('rgb'),                     # color visto, para dibujarlo igual
            'hue': hue, 'color': name if confident else None, 'color_guess': name,
            'confident': bool(confident),
            'layers': max(1, int(round(float(f.get('height', size)) / size))),
            'reachable': bool(np.hypot(f['x'], f['y']) <= reach_m),
            'bad': False,
        })
    return inv


# Pesos del puntaje para elegir entre varios cubos posibles (menor = mejor). Unidades: "puntos".
W_SIZE_PER_MM = 1.0       # cada mm de diferencia entre la arista estimada y la nominal
W_RESIDUAL_PER_PX = 0.5   # cada px de residuo de silueta (cubo inclinado, montado o deformado)
W_CROWDED = 3.0           # vecino a menos de CROWD_GAP_M (se segmenta peor y se agarra peor)
W_DIST_PER_CM = 0.2       # cada cm hasta la zona de ensamble (desempata por trayecto)
CROWD_GAP_M = 0.015


def score(c: dict, inv: list[dict], size: float, ref_xy) -> tuple[float, dict]:
    """Puntaje de un candidato (menor = mejor) y su detalle, para elegir entre cubos del mismo color.

    Criterios, de mayor a menor peso: arista más parecida a la nominal, silueta que calza mejor (cubo bien
    apoyado), separado de los vecinos y más cerca de la zona de ensamble (`ref_xy`)."""
    size_mm = abs(c.get('edge_m', size) - size) * 1000.0
    gaps = [np.hypot(c['x'] - o['x'], c['y'] - o['y']) - size for o in inv if o is not c]
    crowded = bool(gaps) and min(gaps) < CROWD_GAP_M
    dist_cm = np.hypot(c['x'] - ref_xy[0], c['y'] - ref_xy[1]) * 100.0
    parts = {
        'arista_mm': round(size_mm, 1),
        'residuo_px': round(c['residual_px'], 1),
        'vecino_cerca': crowded,
        'dist_cm': round(float(dist_cm), 1),
    }
    total = (W_SIZE_PER_MM * size_mm + W_RESIDUAL_PER_PX * c['residual_px']
             + (W_CROWDED if crowded else 0.0) + W_DIST_PER_CM * dist_cm)
    return float(total), parts


def pick_candidate(inv: list[dict], want: str | None, ref_xy, size: float = 0.030) -> dict | None:
    """Siguiente cubo a visitar para una pieza de color `want` (None = cualquiera).

    Grupos en orden: (1) identificados desde arriba con el color pedido; (2) de color dudoso (se confirma
    de cerca). Dentro de un grupo, si hay varios (p. ej. dos cubos verdes) gana el de menor `score`.
    El elegido lleva `c['why']` con el detalle del puntaje y cuántos competían."""
    pool = [c for c in inv if c['reachable'] and not c['bad']]

    def best(cs):
        if not cs:
            return None
        ranked = sorted(((score(c, inv, size, ref_xy), c) for c in cs), key=lambda t: t[0][0])
        (tot, parts), c = ranked[0]
        c['why'] = f'mejor de {len(cs)}: puntaje {tot:.1f} {parts}' if len(cs) > 1 else ''
        return c

    if want is None:
        return best([c for c in pool if c['confident']]) or best(pool)
    return best([c for c in pool if c['confident'] and c['color'] == want]) or \
        best([c for c in pool if not c['confident']])


def confirm(want: str | None, hue_near: float | None, height_near: float, size: float,
            size_tol: float = 0.25, check_size: bool = True, edge_near: float | None = None,
            edge_tol: float = 0.003) -> tuple[bool, str, str | None]:
    """Confirmación de cerca. Devuelve (ok, motivo, color visto).

    Tamaño (si check_size): el alto medido debe ser múltiplo de la arista (±size_tol aristas), o es otra
    pieza. Con solo RGB el alto de cerca no es confiable (desde arriba casi no se ven los costados): en
    ese caso check_size=False y el alto solo se informa.
    Arista (si edge_near): la estimada de cerca debe estar a ≤ edge_tol de la nominal (otro cubo de
    otra medida, aunque sea del mismo color).
    Color: el tono de cerca debe corresponder al color pedido."""
    seen, _ = hue_to_color(hue_near)
    if edge_near is not None and abs(edge_near - size) > edge_tol:
        return False, (f'arista {1000 * edge_near:.1f} mm, nominal {1000 * size:.0f} mm '
                       f'(tolerancia {1000 * edge_tol:.0f} mm)'), seen
    k = height_near / size
    if check_size and (k < 0.5 or abs(k - round(k)) > size_tol):
        return False, f'tamaño no coincide (alto {1000 * height_near:.1f} mm, arista {1000 * size:.0f} mm)', seen
    if want is not None:
        if seen is None:
            return False, 'de cerca no se distingue el color', None
        if seen != want:
            return False, f'es {seen}, se pedía {want}', seen
    alto = f'{int(round(k))} cubo(s) de alto' if check_size else f'alto medido {1000 * height_near:.1f} mm (no se usa)'
    arista = f', arista {1000 * edge_near:.1f} mm' if edge_near is not None else ''
    return True, f'{seen or "sin color"}, {alto}{arista}', seen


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
        parts.append(f'{col} ({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f}) mm a{1000 * c.get("edge_m", 0):.0f}'
                     f' x{c["layers"]}{flag}')
    return '; '.join(parts)
