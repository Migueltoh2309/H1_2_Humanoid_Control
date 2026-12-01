"""Geometría del teclado y nombres de notas (sin MuJoCo ni ROS).

Notas: en inglés (C4, F#4, Bb3) o en solfeo (Do4, Fa#4, Sib3); Do4 = Do central = MIDI 60.
Marco: torso_link del robot sentado (x adelante, y izquierda, z arriba). Las notas más agudas
quedan a la derecha del robot (y menor).
"""
import math
import re

import numpy as np

_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SOLFEO = {"DO": "C", "RE": "D", "MI": "E", "FA": "F", "SOL": "G", "LA": "A", "SI": "B"}
_NEGRAS = {1, 3, 6, 8, 10}
_NOMBRE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_RE = re.compile(r"^(DO|RE|MI|FA|SOL|LA|SI|[A-G])(#|B)?(-?\d)$")


def midi(nombre):
    """'C4' / 'Do4' / 'F#4' / 'Sib3' -> número MIDI (Do4 = 60)."""
    m = _RE.match(nombre.strip().upper())
    if m is None:
        raise ValueError(f"nota no válida: {nombre!r}")
    letra, alt, octava = m.groups()
    letra = _SOLFEO.get(letra, letra)
    n = _BASE[letra] + {None: 0, "#": 1, "B": -1}[alt]
    return 12 * (int(octava) + 1) + n


def nombre(m):
    return f"{_NOMBRE[m % 12]}{m // 12 - 1}"


def es_negra(m):
    return (m % 12) in _NEGRAS


def indice_blanca(m):
    """Índice de tecla blanca (Do4 = 0, Re4 = 1, ..., Do3 = -7). Solo blancas."""
    if es_negra(m):
        raise ValueError(f"{nombre(m)} es negra")
    octava, r = divmod(m - 60, 12)
    return 7 * octava + [0, None, 1, None, 2, 3, None, 4, None, 5, None, 6][r]


def blanca_a_midi(w):
    octava, r = divmod(int(w), 7)
    return 60 + 12 * octava + [0, 2, 4, 5, 7, 9, 11][r]


def indice(m):
    """Posición de CUALQUIER tecla en blancas: la blanca, su índice; la negra está en la frontera
    entre sus dos blancas, media blanca más (Do#4 = 0.5, Fa#4 = 3.5)."""
    return indice_blanca(m - 1) + 0.5 if es_negra(m) else float(indice_blanca(m))


def es_media(s):
    """Una posición de la mano en medias blancas: los dedos sobre las NEGRAS (la mano adelantada)."""
    return not float(s).is_integer()


def tecla_en(s):
    """La tecla en la posición s: entera, la blanca; media, la negra (None donde no hay: Mi-Fa, Si-Do)."""
    if not es_media(s):
        return blanca_a_midi(int(round(s)))
    m = blanca_a_midi(math.floor(s)) + 1
    return m if es_negra(m) else None


class Teclado:
    def __init__(self, cfg):
        self.cfg = cfg
        for k, v in cfg.items():
            setattr(self, k, v)
        self.midis = list(range(int(cfg["midi_min"]), int(cfg["midi_max"]) + 1))

    def y(self, m):
        """Centro lateral de la tecla `m`. Las negras, en la frontera entre sus blancas."""
        if es_negra(m):
            return 0.5 * (self.y(m - 1) + self.y(m + 1))
        return self.y_do4 - indice_blanca(m) * self.paso_blanca

    def y_blanca(self, w):
        return self.y_do4 - w * self.paso_blanca

    def contiene(self, m):
        return self.midi_min <= m <= self.midi_max

    def contacto(self, m, toque):
        """Punto de la cara de arriba de la tecla donde apoya la yema (marco del torso)."""
        if es_negra(m):
            x = self.x_frente + (self.largo_blanca - self.largo_negra) + toque
            return np.array([x, self.y(m), self.z_teclas + self.alto_negra])
        return np.array([self.x_frente + toque, self.y(m), self.z_teclas])

    def blancas(self):
        return [m for m in self.midis if not es_negra(m)]

    def negras(self):
        return [m for m in self.midis if es_negra(m)]

    def nombre_cuerpo(self, m):
        """Nombre del cuerpo de la tecla en el MJCF (sim/construir_escena.py)."""
        return f"tecla_{m}"
