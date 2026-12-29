"""Guarda las fotos que analiza la app de armado, sin dibujos encima, para entrenar o evaluar después.

Por foto, en la carpeta de la sesión:
  <hora>_<tipo>.png        imagen original (BGR de 8 bits, sin pérdida)
  <hora>_<tipo>_prof.png   profundidad registrada a la imagen, uint16 en 0.1 mm (0 = sin dato); solo si la hay
  <hora>_<tipo>.json       articulaciones, pose de la cámara en la base, K, D y cubos detectados. Se escribe al final:
                           si existe, la foto está completa

Los cubos son lo que calculó cube_depth, no una medida independiente: sirven de etiqueta aproximada.
Escribe en un hilo aparte y nunca lanza errores al que llama: grabar no puede detener al robot.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time

import cv2
import numpy as np

DEPTH_UNIT_M = 1e-4
MIN_FREE_BYTES = 5e9


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def encode_depth(d):
    d = np.nan_to_num(np.asarray(d, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    d = np.round(d / DEPTH_UNIT_M)
    return np.where((d < 0) | (d > 65535), 0, d).astype(np.uint16)


class PhotoRecorder:
    def __init__(self, root, log=print, min_free=MIN_FREE_BYTES, size=16):
        self.root, self.log, self.min_free = root, log, min_free
        self.saved, self.lost, self._warned = 0, 0, False
        self.n = 0
        self.q = queue.Queue(maxsize=size)
        threading.Thread(target=self._run, daemon=True).start()

    def save(self, kind, bgr, q, T_base_opt, K, D, depth=None, cubes=(), **extra):
        """Encola una foto. Copia lo que recibe; si la cola está llena, la descarta y avisa."""
        try:
            self.n += 1
            meta = {'version': 1, 't': time.time(), 'tipo': kind, 'q_rad': np.array(q), 'T_base_optico': np.array(T_base_opt),
                    'K': np.array(K), 'D': np.array(D),
                    # los recortes ya dibujados que lleva cada detección no se guardan
                    'cubos': [{k: v for k, v in c.items() if k != 'closeup'} for c in cubes], **extra}
            meta = json.loads(json.dumps(meta, default=_plain))
            self.q.put_nowait((f'{time.time():.3f}_{self.n:04d}_{kind}', bgr.copy(), None if depth is None else np.array(depth), meta))
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _fail(self, e):
        self.lost += 1
        if not self._warned:
            self._warned = True
            self.log(f'grabación de fotos: {e!r}; el armado sigue')

    def _run(self):
        while True:
            name, bgr, depth, meta = self.q.get()
            try:
                os.makedirs(self.root, exist_ok=True)
                if shutil.disk_usage(self.root).free < self.min_free:
                    raise OSError('queda poco disco')
                p = os.path.join(self.root, name)
                fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ok = cv2.imwrite(p + '.png', bgr, fast)
                if depth is not None:
                    ok = cv2.imwrite(p + '_prof.png', encode_depth(depth), fast) and ok
                if not ok:
                    raise OSError(f'no se pudo escribir {p}')
                with open(p + '.tmp', 'w') as f:
                    json.dump(meta, f, ensure_ascii=False)
                os.replace(p + '.tmp', p + '.json')
                self.saved += 1
            except Exception as e:  # noqa: BLE001
                self._fail(e)
            finally:
                self.q.task_done()


def load(json_path):
    """(bgr, profundidad en m con NaN donde no hay dato o None, datos del json)."""
    with open(json_path) as f:
        meta = json.load(f)
    p = json_path[:-len('.json')]
    bgr = cv2.imread(p + '.png')
    raw = cv2.imread(p + '_prof.png', cv2.IMREAD_UNCHANGED) if os.path.exists(p + '_prof.png') else None
    depth = None if raw is None else np.where(raw > 0, raw * DEPTH_UNIT_M, np.nan).astype(np.float32)
    return bgr, depth, meta
