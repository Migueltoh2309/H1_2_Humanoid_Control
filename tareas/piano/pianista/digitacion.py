"""DIGITACIÓN: qué mano, en qué posición y con qué dedo se toca cada nota.

Modelo de la mano (medido, herramientas/medir_dedos.py): con la palma hacia abajo las cuatro
yemas (meñique, anular, medio, índice) quedan a ~22-23 mm, es decir, sobre CUATRO TECLAS BLANCAS
SEGUIDAS. La posición de una mano es `p` = índice de la blanca bajo su dedo más grave
(teclado.indice_blanca: Do4 = 0); sus dedos k = 0..3 (de grave a agudo) tocan p..p+3. El pulgar
no toca (doblado, sin oponer: así no cuelga bajo las yemas).

Programación dinámica sobre las notas con las dos manos a la vez (digitar): cada nota la toca la
mano que convenga desde una posición que la tenga bajo un dedo y que el brazo alcance; coste =
cambios de posición (más la distancia); un cambio solo es posible si cabe en el tiempo (mínima
sacudida con v_lateral de pico, pudiendo acortar la nota anterior hasta recorte_max). Con una
división fija (graves a la izquierda) el final de Noche de paz no tiene solución: la izquierda
no llega a pasar de Re4 a Do4 en una corchea; la derecha tiene que coger el Sol4.

TECLAS NEGRAS (2026-11-16): en este teclado cada negra está en la frontera entre sus dos blancas,
media blanca más (teclado.indice: Do#4 = 0.5). Una posición MEDIA de la mano (p = 0.5, 1.5, ...)
la pone adelantada (`adelante`, ~5 cm, sobre la zona de las negras) y 12 mm más alta, con cada dedo
sobre una negra: la separación de las negras vecinas (23.5 mm) es la de las blancas y la de los
dedos. Donde no hay negra (Mi-Fa, Si-Do) ese dedo no toca nada. Adelantada NO toca blancas: entre
dos negras quedan ~10 mm de blanca y la yema mide 17. Pasar de blancas a negras es un cambio de
posición (con su tiempo: la distancia lateral y la de adelantar); si una melodía alterna blanca y
negra deprisa, la programación dinámica la reparte entre las dos manos.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .teclado import es_media, indice, nombre, tecla_en

INF = float("inf")


@dataclass
class Asignacion:
    i: int            # índice de la nota en la partitura
    t: float
    dur: float
    midi: int
    w: float          # posición de la tecla en blancas (negra: media más; teclado.indice)
    lado: str
    p: float          # posición de la mano (entera: blancas; media: negras, adelantada)
    k: int            # dedo (0..3, de grave a agudo)
    fantasma: bool = False   # sin nota: la mano se APARTA a p para dejar sitio a la otra


@dataclass
class Digitacion:
    asignaciones: list
    coste: float
    cambios: dict = field(default_factory=dict)
    posiciones: dict = field(default_factory=dict)   # lado -> posiciones usadas

    def de(self, lado, fantasmas=True):
        return [a for a in self.asignaciones if a.lado == lado and (fantasmas or not a.fantasma)]

    def notas(self):
        return [a for a in self.asignaciones if not a.fantasma]


def t_cambio(dp, tiempos, paso, adelante=0.0):
    """Duración de un cambio de |dp| blancas (mínima sacudida: pico = 1.875 d / T); `adelante`: lo que
    además avanza o retrocede la mano al pasar de blancas a negras (m)."""
    d = math.hypot(abs(dp) * paso, adelante)
    return max(float(tiempos["t_cambio_min"]), 1.875 * d / float(tiempos["v_lateral"]))


def ventana(prev, sig, tiempos):
    """Tiempo disponible para mover la mano entre la nota `prev` y la `sig` (s): desde lo más
    pronto que se puede soltar `prev` hasta que hay que empezar a pulsar `sig`."""
    held_min = max(float(tiempos["nota_min"]), prev.dur * float(tiempos["articulacion"]) * float(tiempos["recorte_max"]))
    return (sig.t - float(tiempos["anticipo_pulsar"])) - (prev.t + held_min + float(tiempos["anticipo_soltar"]))


def digitar(partitura, tiempos, paso, alcanzable, una_mano=None, rango=range(-25, 26), adelante=0.05):
    """Mejor digitación de la partitura con las DOS manos a la vez. `alcanzable(lado, p)` -> bool.
    `una_mano`: 'izq'/'der' para tocar todo con una.

    Programación dinámica con estado (p_izq, p_der, mano que tocó la nota anterior). En cada nota
    la toca una de las manos desde una posición que la cubre; solo se mueve la que toca. Ventana
    de un cambio: si esa mano tocó la nota anterior, `ventana(anterior, nota)`; si no, estaba libre
    desde (por lo menos) el inicio de la nota anterior. Las manos no se cruzan: entre el índice de
    la izquierda y el de la derecha queda al menos una blanca libre."""
    notas = partitura.notas
    if not notas:
        raise ValueError("partitura vacía")
    lados = [una_mano] if una_mano else ["izq", "der"]
    ws = [indice(n.midi) for n in notas]
    # posiciones: las enteras (blancas) y las medias que hacen falta para las negras de la pieza
    medias = sorted({w - k for w in ws if es_media(w) for k in range(4)})
    candidatas = [float(p) for p in rango] + medias
    alc = {lado: {p for p in candidatas if alcanzable(lado, p)} for lado in ("izq", "der")}

    def libre(pi, pd):
        return pi is None or pd is None or pi + 3 <= pd - 2

    def cubre(lado, w):
        return [w - k for k in range(4) if w - k in alc[lado]]

    # estado: (p_izq, p_der, mano) ; None = esa mano aún no se ha usado (sigue en reposo)
    coste = {}
    for lado in lados:
        for p in cubre(lado, ws[0]):
            e = (p, None, lado) if lado == "izq" else (None, p, lado)
            coste[e] = 0.02 * abs(p + 1.5 - ws[0])
    if not coste:
        raise ValueError(f"nadie alcanza la primera nota ({nombre(notas[0].midi)})")
    atras = [{}]
    for i in range(1, len(notas)):
        nuevo, a = {}, {}
        hueco_misma = ventana(notas[i - 1], notas[i], tiempos)
        hueco_otra = notas[i].t - notas[i - 1].t - float(tiempos["anticipo_pulsar"])
        for (pi, pd, h), c in coste.items():
            for lado in lados:
                pact = pi if lado == "izq" else pd
                for p in cubre(lado, ws[i]):
                    ni, nd = (p, pd) if lado == "izq" else (pi, p)
                    extra = 0.0
                    if not libre(ni, nd):
                        # la otra mano se APARTA (libre desde su última nota) a la posición entera más
                        # cercana que deja sitio, si le da tiempo; si no, esta posición no vale
                        otro = "der" if lado == "izq" else "izq"
                        potro = nd if lado == "izq" else ni
                        if una_mano or potro is None:
                            continue
                        if otro == "der":
                            cand = [q for q in alc["der"] if not es_media(q) and q >= p + 5]
                            q = min(cand) if cand else None
                        else:
                            cand = [q for q in alc["izq"] if not es_media(q) and q + 5 <= p]
                            q = max(cand) if cand else None
                        if q is None:
                            continue
                        hueco_o = hueco_misma if h == otro else hueco_otra
                        if t_cambio(q - potro, tiempos, paso, adelante if es_media(potro) else 0.0) > hueco_o:
                            continue
                        ni, nd = (p, q) if lado == "izq" else (q, p)
                        extra = 1.0 + 0.2 * abs(q - potro)
                    if pact is None:
                        v = c + 0.5                      # entra la otra mano
                    elif p == pact:
                        v = c
                    else:
                        hueco = hueco_misma if h == lado else hueco_otra
                        otra = es_media(p) != es_media(pact)        # de blancas a negras o al revés
                        if t_cambio(p - pact, tiempos, paso, adelante if otra else 0.0) > hueco:
                            continue
                        v = c + 1.0 + 0.2 * abs(p - pact) + (0.3 if otra else 0.0)
                    if h != lado:
                        v += 0.05                        # alternar manos: algo de coste
                    v += extra
                    e = (ni, nd, lado)
                    if v < nuevo.get(e, INF):
                        nuevo[e], a[e] = v, (pi, pd, h)
        if not nuevo:
            raise ValueError(f"no hay digitación posible en la nota {i + 1} ({nombre(notas[i].midi)}, "
                             f"compás {notas[i].compas}): alcance, tiempo del cambio o manos cruzadas")
        coste = nuevo
        atras.append(a)
    e = min(coste, key=coste.get)
    total = coste[e]
    camino = [e]
    for i in range(len(notas) - 1, 0, -1):
        e = atras[i][e]
        camino.append(e)
    camino = camino[::-1]
    asig, cambios, posiciones = [], {"izq": 0, "der": 0}, {"izq": set(), "der": set()}
    ultimo = {}
    for i, ((pi, pd, lado), n, w) in enumerate(zip(camino, notas, ws)):
        p = pi if lado == "izq" else pd
        otro, q = ("der", pd) if lado == "izq" else ("izq", pi)
        if otro in ultimo and q is not None and ultimo[otro] != q:      # la otra mano se apartó
            cambios[otro] += 1
            ultimo[otro] = q
            posiciones[otro].add(q)
            asig.append(Asignacion(i, n.t, 0.0, -1, q, otro, q, 0, fantasma=True))
        if lado in ultimo and ultimo[lado] != p:
            cambios[lado] += 1
        ultimo[lado] = p
        posiciones[lado].add(p)
        asig.append(Asignacion(i, n.t, n.dur, n.midi, w, lado, p, int(round(w - p))))
    return Digitacion(asig, total, cambios, {k: sorted(v) for k, v in posiciones.items()})


def resumen(dig):
    lineas = []
    for lado in ("izq", "der"):
        a = dig.de(lado, fantasmas=False)
        if a:
            lineas.append(f"  {lado}: {len(a)} notas, {dig.cambios[lado]} cambios de posición, "
                          f"posiciones {[nombre_pos(p) for p in dig.posiciones[lado]]}")
    return "\n".join(lineas)


def nombre_pos(p):
    if es_media(p):         # adelantada: las negras bajo los dedos ('·' donde no hay)
        return "negras " + "/".join(nombre(m) if m else "·" for m in (tecla_en(p + k) for k in range(4)))
    return f"{nombre(tecla_en(p))}-{nombre(tecla_en(p + 3))}"


def intervalos(asig):
    """Para el análisis de velocidad: entre notas seguidas de la misma mano y del mismo dedo."""
    out = {"mano": [], "dedo": []}
    for lado in ("izq", "der"):
        a = [x for x in asig if x.lado == lado and not x.fantasma]
        out["mano"] += [b.t - x.t for x, b in zip(a, a[1:])]
        ultimo = {}
        for x in a:
            if x.k in ultimo and ultimo[x.k].p == x.p:
                out["dedo"].append(x.t - ultimo[x.k].t)
            ultimo[x.k] = x
    return {k: np.array(v) for k, v in out.items()}
