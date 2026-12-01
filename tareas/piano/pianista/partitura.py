"""Partituras (canciones/*.yaml) -> lista de notas con instante y duración en segundos.

Formato: `notas` es una cadena de fichas NOTA:DURACIÓN (o R:DURACIÓN = silencio) en la
`unidad` de la canción; '|' separa compases y se comprueba que cada compás completo sume lo que
pide `compas`. `tempo` = unidades por minuto.
"""
import os
from dataclasses import dataclass

import yaml

from .teclado import midi, nombre

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANCIONES = os.path.join(RAIZ, "canciones")
# cuántas unidades caben en un compás de denominador d (unidad -> figura)
_FIGURA = {"redonda": 1, "blanca": 2, "negra": 4, "corchea": 8, "semicorchea": 16}


@dataclass
class Nota:
    t: float          # inicio (s, desde el primer tiempo)
    dur: float        # duración escrita (s)
    midi: int
    compas: int       # 1..N

    @property
    def nombre(self):
        return nombre(self.midi)


@dataclass
class Partitura:
    titulo: str
    notas: list
    tempo: float      # unidades por minuto efectivo
    unidad: str
    duracion: float   # s

    def rango(self):
        ms = [n.midi for n in self.notas]
        return min(ms), max(ms)


def ruta(cancion):
    if os.path.isfile(cancion):
        return cancion
    p = os.path.join(CANCIONES, cancion if cancion.endswith(".yaml") else cancion + ".yaml")
    if not os.path.isfile(p):
        disp = sorted(f[:-5] for f in os.listdir(CANCIONES) if f.endswith(".yaml"))
        raise FileNotFoundError(f"no existe la canción {cancion!r}; hay: {', '.join(disp)}")
    return p


def disponibles():
    return sorted(f[:-5] for f in os.listdir(CANCIONES) if f.endswith(".yaml"))


def cargar(cancion, tempo=None, factor=1.0, transponer=0):
    """`tempo` (unidades/min) sustituye al de la canción; `factor` lo multiplica (0.8 = más lento)."""
    with open(ruta(cancion)) as f:
        d = yaml.safe_load(f)
    tempo = float(tempo or d["tempo"]) * float(factor)
    seg = 60.0 / tempo
    num, den = d.get("compas", [4, 4])
    por_compas = num * _FIGURA[d["unidad"]] / den
    notas, t, compas, en_compas = [], 0.0, 1, 0.0
    for ficha in d["notas"].split():
        if ficha == "|":
            if abs(en_compas - por_compas) > 1e-6:
                raise ValueError(f"{d['titulo']}: el compás {compas} suma {en_compas}, no {por_compas}")
            compas, en_compas = compas + 1, 0.0
            continue
        n, dur = ficha.split(":")
        dur = float(dur)
        if n.upper() not in ("R", "S", "-"):
            notas.append(Nota(t * seg, dur * seg, midi(n) + int(transponer), compas))
        t += dur
        en_compas += dur
    return Partitura(d["titulo"], notas, tempo, d["unidad"], t * seg)
