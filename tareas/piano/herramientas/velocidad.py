#!/usr/bin/env python3
"""¿A qué velocidad puede tocar? Lo que pide cada canción frente a lo que da el robot, sin simular.

Por canción y tempo: notas por segundo, el intervalo más corto entre notas de una mano, la
repetición más rápida de una misma tecla, y si hay digitación (la misma programación dinámica
que usa el programa: cambios de posición de la mano que quepan en el tiempo). Busca además el
tempo máximo con digitación posible.

Referencias del hardware (README, "velocidad"): dedo de la Inspire RH56DFX ~66 ms de latencia y
0.18-0.30 s de subida para 500 registros (Tan et al. 2026); pulsar una tecla pide ~100-150
registros. En el simulador la mano recorre 1000 registros en 0.6 s.

Uso:  python3 herramientas/velocidad.py [canción ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianista import config as CF  # noqa: E402
from pianista import partitura as P  # noqa: E402
from pianista.digitacion import digitar, intervalos  # noqa: E402
from pianista.plan import Planificador  # noqa: E402


def analizar(cancion, pl, cfg, tempo=None):
    p = P.cargar(cancion, tempo=tempo)
    t = np.array([n.t for n in p.notas])
    ioi = np.diff(t)
    rep = [b.t - a.t for a, b in zip(p.notas, p.notas[1:]) if a.midi == b.midi]
    try:
        d = digitar(p, cfg["tiempos"], cfg["teclado"]["paso_blanca"], pl.alcanzable)
        iv = intervalos(d.asignaciones)
        dig = f"sí ({sum(d.cambios.values())} cambios; mano {iv['mano'].min():.2f} s entre notas)"
    except ValueError as e:
        dig = f"NO: {str(e).split(':')[0]}"
    return p, {"notas_s": len(p.notas) / p.duracion, "ioi_min": ioi.min(),
               "rep_min": min(rep) if rep else None, "digitacion": dig}


def tempo_maximo(cancion, pl, cfg):
    base = P.cargar(cancion).tempo
    ok = None
    for f in np.arange(0.5, 2.01, 0.05):
        try:
            digitar(P.cargar(cancion, tempo=base * f), cfg["tiempos"], cfg["teclado"]["paso_blanca"], pl.alcanzable)
            ok = base * f
        except ValueError:
            break
    return ok


def main():
    cfg = CF.leer()
    pl = Planificador(cfg)
    canciones = sys.argv[1:] or P.disponibles()
    for c in canciones:
        p0 = P.cargar(c)
        import yaml
        with open(P.ruta(c)) as f:
            orig = yaml.safe_load(f).get("tempo_original")
        print(f"\n{p0.titulo} ({p0.unidad}s/min)")
        for tempo in sorted({p0.tempo, orig} - {None}):
            p, r = analizar(c, pl, cfg, tempo)
            rep = f"{r['rep_min']:.2f} s" if r["rep_min"] else "-"
            print(f"  tempo {tempo:5.0f}: {len(p.notas)} notas en {p.duracion:5.1f} s = {r['notas_s']:.2f} notas/s; "
                  f"nota más corta tras otra {r['ioi_min']:.2f} s; misma tecla repetida {rep}; digitación {r['digitacion']}")
        tm = tempo_maximo(c, pl, cfg)
        print(f"  tempo máximo con digitación posible (config actual): {tm:.0f}"
              + (f" = {100 * tm / orig:.0f}% del original ({orig})" if orig and tm else ""))


if __name__ == "__main__":
    main()
