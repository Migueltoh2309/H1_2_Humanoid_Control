#!/usr/bin/env python3
"""Holgura brazo-cuerpo en cada posición de la mano: distancia mínima (mm) entre los eslabones del
brazo y de la mano y el torso / pelvis / piernas, con la pose de la IK del plan. Con la RH56
(2.5 cm más larga que la mano vieja) el codo derecho tocaba el torso cerca del centro.

Uso:  python3 herramientas/holgura.py [--fijar teclado.x_frente=0.43]
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from pianista.plan import Planificador  # noqa: E402
from pianista.teclado import blanca_a_midi, nombre  # noqa: E402

BRAZO = ("elbow", "wrist", "hand_base", "thumb", "index", "middle", "ring", "little")
CUERPO = ("torso", "pelvis", "hip", "knee", "logo", "head")


def holguras(cfg, m=None):
    m = m or mujoco.MjModel.from_xml_path(CF.ESCENA)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("de_pie").id)
    pl = Planificador(cfg)
    ancho = {"izq": "left", "der": "right"}
    cuerpo = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
              and any(c in m.body(m.geom_bodyid[g]).name for c in CUERPO)]
    out = {}
    for lado in C.LADOS:
        brazo = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                 and m.body(m.geom_bodyid[g]).name.startswith(ancho[lado] + "_")
                 and any(b in m.body(m.geom_bodyid[g]).name for b in BRAZO)]
        for p in range(-25, 26):
            if not pl.alcanzable(lado, p):
                continue
            q = pl.pose(lado, p)[0]
            for n, v in zip(C.NOMBRES_JUNTAS[lado], q):
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
            mujoco.mj_forward(m, d)
            dmin, par = np.inf, None
            ft = np.zeros(6)
            for a in brazo:
                for b in cuerpo:
                    dist = mujoco.mj_geomDistance(m, d, a, b, 0.2, ft)
                    if dist < dmin:
                        dmin, par = dist, (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)
            out[(lado, p)] = (dmin, par)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=float, default=0.02, help="avisa por debajo de esta holgura (m)")
    a = ap.parse_args()
    h = holguras(CF.leer())
    for lado in C.LADOS:
        fila = [(p, v) for (l_, p), v in sorted(h.items()) if l_ == lado]
        peor = min(fila, key=lambda x: x[1][0])
        print(f"{lado}: holgura mínima {1000 * peor[1][0]:.0f} mm en {nombre(blanca_a_midi(peor[0]))} "
              f"({peor[1][1][0]} - {peor[1][1][1]})")
        for p, (dist, par) in fila:
            if dist < a.min:
                print(f"   {nombre(blanca_a_midi(p))}: {1000 * dist:.0f} mm ({par[0]} - {par[1]})")


if __name__ == "__main__":
    main()
