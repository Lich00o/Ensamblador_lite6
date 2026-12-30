"""Estado del robot (xarm_msgs/RobotMsg) en palabras: qué impide moverlo y qué hacer."""
from __future__ import annotations

ESTOP = 'comprueba que la parada de emergencia esté liberada y que llegue alimentación'
CAUSES = {2: 'parada de emergencia presionada', 19: 'el módulo de la herramienta no responde',
          31: 'corriente anormal o choque: revisa que nada toque el brazo'}


def problem(state: int, mode: int, err: int) -> str | None:
    """Por qué el robot no acepta trayectorias, o None si está listo (modo servo, sin error)."""
    if err:
        cause = f'servo de J{err - 10}: {ESTOP}' if 11 <= err <= 16 else CAUSES.get(err, 'ver el código en UFactory Studio')
        return f'robot en error C{err} ({cause})'
    if state >= 3:
        return f'robot detenido (estado {state})'
    if mode != 1:
        return f'robot fuera del modo de trayectorias (modo {mode})'
    return None
