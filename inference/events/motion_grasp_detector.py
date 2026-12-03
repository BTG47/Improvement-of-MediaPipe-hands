"""Detector de agarre/suelta por cierre multidedo y patrón de movimiento.

Idea: en DexYCB la referencia de agarre es el inicio del movimiento del
objeto. Físicamente eso ocurre cuando la mano se acerca, se detiene sobre el
objeto, cierra los dedos y empieza a levantarlo. El baseline solo mira la
distancia pulgar-índice, que casi no cambia en agarres de potencia (cajas,
latas), y por eso pierde la mayoría de los agarres.

Este detector combina cuatro técnicas, cada una con un interruptor para la
ablación individual:

1. ``use_multi_finger``: apertura media de las cinco puntas respecto al
   centro de la palma (en vez de solo pulgar-índice).
2. ``use_motion``: el agarre se confirma en el inicio del movimiento que sigue
   a una pausa (aproximación -> pausa -> levantamiento).
3. ``smooth_window``: suavizado temporal centrado (1 = desactivado).
4. ``max_gap``: interpolación de huecos cortos solo para las señales internas
   (0 = desactivado). Las poses no se modifican.

Restricciones del contrato: no usa GT ni la trayectoria del objeto, no fuerza
cantidad ni alternancia de eventos, la pérdida de la mano nunca produce una
suelta y no guarda estado entre secuencias.
"""
import math
import numpy as np
from core import EventDetector, Event, EventType

PALM = (0, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)


def _interpolate_gaps(points, valid, max_gap):
    """Rellena huecos internos de longitud <= max_gap; devuelve copia y máscara."""
    points = points.copy()
    valid = valid.copy()
    if max_gap <= 0:
        return points, valid
    idx = np.flatnonzero(valid)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            w = (np.arange(1, gap + 1) / (gap + 1))[:, None, None]
            points[a + 1:b] = points[a] * (1 - w) + points[b] * w
            valid[a + 1:b] = True
    return points, valid


def _smooth(values, valid, window):
    """Media móvil centrada que solo promedia cuadros válidos."""
    if window <= 1:
        return values
    half = window // 2
    out = np.full_like(values, np.nan)
    for t in np.flatnonzero(valid):
        lo, hi = max(0, t - half), min(len(values), t + half + 1)
        block = values[lo:hi][valid[lo:hi]]
        out[t] = block.mean()
    return out


def compute_signals(landmarks, valid, use_multi_finger=True, smooth_window=3, max_gap=3):
    """Devuelve (apertura, velocidad, válido) por cuadro, normalizados por la mano.

    ``landmarks``: arreglo N x 21 x 2; ``valid``: máscara N. La velocidad se mide
    en longitudes de mano por cuadro, así que no depende de la resolución ni de
    la distancia a la cámara.
    """
    points, valid = _interpolate_gaps(np.asarray(landmarks, dtype=np.float64),
                                      np.asarray(valid, dtype=bool), max_gap)
    n = len(points)
    opening = np.full(n, np.nan)
    speed = np.full(n, np.nan)
    if not valid.any():
        return opening, speed, valid
    scale = np.linalg.norm(points[:, 0] - points[:, 9], axis=1)
    valid &= scale > 1e-6
    safe = np.where(valid, scale, 1.0)
    center = points[:, PALM].mean(axis=1)
    if use_multi_finger:
        raw = np.linalg.norm(points[:, TIPS] - center[:, None], axis=2).mean(axis=1) / safe
    else:
        raw = np.linalg.norm(points[:, 4] - points[:, 8], axis=1) / safe
    opening = np.where(valid, raw, np.nan)
    move = np.full(n, np.nan)
    pair = valid[1:] & valid[:-1]
    step = np.linalg.norm(np.diff(center, axis=0), axis=1) / (0.5 * (safe[1:] + safe[:-1]))
    move[1:] = np.where(pair, step, np.nan)
    move_valid = np.isfinite(move)
    opening = _smooth(opening, valid, smooth_window)
    speed = _smooth(np.nan_to_num(move), move_valid, smooth_window)
    speed[~move_valid] = np.nan
    return opening, speed, valid


class MotionGraspDetector(EventDetector):
    """Máquina de estados FREE/HOLDING/UNKNOWN sobre señales de forma y movimiento."""

    def __init__(self, close_delta=0.10, open_delta=0.15, persistence=2,
                 max_missing=5, use_multi_finger=True, use_motion=True,
                 smooth_window=3, max_gap=3, still_speed=0.03, move_speed=0.06,
                 dwell_window=8, min_approach=0.5, onset_offset=0):
        for name, value in (('close_delta', close_delta), ('open_delta', open_delta),
                            ('still_speed', still_speed), ('move_speed', move_speed),
                            ('min_approach', min_approach)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} debe ser real >= 0')
        if open_delta <= 0:
            raise ValueError('open_delta debe ser positivo')
        if still_speed > move_speed:
            raise ValueError('still_speed no puede superar move_speed')
        for name, value, minimum in (('persistence', persistence, 1), ('max_missing', max_missing, 0),
                                     ('smooth_window', smooth_window, 1), ('max_gap', max_gap, 0),
                                     ('dwell_window', dwell_window, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f'{name} debe ser entero >= {minimum}')
        if type(onset_offset) is not int:
            raise ValueError('onset_offset debe ser entero')
        for name, value in (('use_multi_finger', use_multi_finger), ('use_motion', use_motion)):
            if not isinstance(value, bool):
                raise ValueError(f'{name} debe ser booleano')
        self.close_delta = float(close_delta)
        self.open_delta = float(open_delta)
        self.persistence = persistence
        self.max_missing = max_missing
        self.use_multi_finger = use_multi_finger
        self.use_motion = use_motion
        self.smooth_window = smooth_window
        self.max_gap = max_gap
        self.still_speed = float(still_speed)
        self.move_speed = float(move_speed)
        self.dwell_window = dwell_window
        self.min_approach = float(min_approach)
        self.onset_offset = onset_offset
        self._info = None

    def reset(self, info):
        """Asocia el detector a la secuencia; no conserva nada de la anterior."""
        self._info = info

    def detect(self, source, poses):
        if self._info != source.get_info():
            raise ValueError('Detector sin reset para esta secuencia')
        n = len(poses)
        landmarks = np.zeros((n, 21, 2))
        valid = np.zeros(n, dtype=bool)
        for i, pose in enumerate(poses):
            if pose.frame_index != i:
                raise ValueError('Poses fuera de orden')
            if pose.landmarks is not None:
                landmarks[i] = pose.landmarks
                valid[i] = True
        opening, speed, valid = compute_signals(
            landmarks, valid, self.use_multi_finger, self.smooth_window, self.max_gap)
        return self._run_states(opening, speed, valid)

    # --- Máquina de estados -------------------------------------------------
    def _moving_from(self, speed, t):
        """Movimiento sostenido desde t (mira hacia adelante: método offline)."""
        block = speed[t:t + self.persistence]
        return len(block) == self.persistence and np.all(np.isfinite(block)) and np.all(block > self.move_speed)

    def _paused_before(self, speed, t):
        block = speed[max(0, t - self.dwell_window):t]
        block = block[np.isfinite(block)]
        return len(block) > 0 and block.min() <= self.still_speed

    def _run_states(self, opening, speed, valid):
        n = len(opening)
        events = []
        state = 'unknown'
        missing = 0
        ref = None          # apertura máxima en FREE o mínima en HOLDING
        approach = 0.0      # recorrido acumulado desde que la mano está libre
        pending, count = None, 0
        t = 0
        while t < n:
            if not valid[t] or not np.isfinite(opening[t]):
                missing += 1
                pending, count = None, 0
                if missing > self.max_missing:
                    state, ref = 'unknown', None
                t += 1
                continue
            missing = 0
            a = opening[t]
            if state == 'unknown':
                # Primera observación: solo inicializa, nunca emite evento.
                state, ref, approach = 'free', a, 0.0
                pending, count = None, 0
                t += 1
                continue
            if state == 'free':
                if np.isfinite(speed[t]):
                    approach += speed[t]
                closed = a <= ref - self.close_delta
                if self.use_motion:
                    crossing = (self._moving_from(speed, t)
                                and not (t > 0 and np.isfinite(speed[t - 1]) and speed[t - 1] > self.move_speed))
                    if (crossing and closed and approach >= self.min_approach
                            and self._paused_before(speed, t)):
                        frame = min(n - 1, max(0, t + self.onset_offset))
                        events.append(Event(frame, EventType.GRASP))
                        state, ref, pending, count = 'holding', a, None, 0
                        t += 1
                        continue
                else:
                    count = count + 1 if closed else 0
                    if count >= self.persistence:
                        start = t - self.persistence + 1
                        frame = min(n - 1, max(0, start + self.onset_offset))
                        events.append(Event(frame, EventType.GRASP))
                        state, ref, count = 'holding', a, 0
                        t += 1
                        continue
                ref = max(ref, a)
            else:  # holding
                if a >= ref + self.open_delta:
                    count += 1
                    if count >= self.persistence:
                        events.append(Event(t - self.persistence + 1, EventType.RELEASE))
                        state, ref, approach, count = 'free', a, 0.0, 0
                        t += 1
                        continue
                else:
                    count = 0
                    ref = min(ref, a)
            t += 1
        return events
