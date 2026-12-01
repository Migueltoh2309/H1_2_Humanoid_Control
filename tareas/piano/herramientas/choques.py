#!/usr/bin/env python3
"""¿Choca el robot con el teclado? Recorre una tirada grabada (tocar.py --grabar: simulacion.npz) y,
fotograma a fotograma, mide la distancia (mj_geomDistance) de los brazos y las manos a:
  * el MUEBLE del teclado (psr_*: bandeja, mejillas, lomo, panel): no se tiene que tocar nunca;
  * las TECLAS desde lo que NO es una yema (palma, pulgar, falange de abajo, muñeca, antebrazo): tampoco.
Las yemas (falange de arriba de los cuatro dedos, *_2) sí tocan teclas: es tocar.

Uso:  python3 herramientas/choques.py datos/tiradas/<tirada grabada con --grabar> [--paso 3]
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402

BRAZO = ("shoulder_yaw", "elbow", "wrist", "hand", "thumb", "index", "middle", "ring", "little")
YEMAS = ("index_2", "middle_2", "ring_2", "little_2")


def geoms(m):
    def col(i):
        return m.geom_contype[i] or m.geom_conaffinity[i]
    nb = lambda i: m.body(m.geom_bodyid[i]).name  # noqa: E731
    robot = [i for i in range(m.ngeom) if col(i) and any(k in nb(i) for k in BRAZO)]
    mueble = [i for i in range(m.ngeom) if col(i) and (m.geom(i).name or "").startswith("psr_")]
    teclas = [i for i in range(m.ngeom) if col(i) and nb(i).startswith("tecla_")]
    return robot, mueble, teclas, nb


def analizar(carpeta, holgura=0.01, paso=1, escena=None):
    """Por fotograma: (t, distancia mínima al mueble, par, distancia mínima a teclas sin ser yema, par, fase).
    Con el detector de colisiones de MuJoCo (el de la física) y un margen = holgura en los brazos: da
    los pares a menos de `holgura` con su distancia (mj_geomDistance con estas mallas daba 0 espurios)."""
    z = np.load(os.path.join(carpeta, "simulacion.npz"))
    if escena is None:
        escena = CF.ESCENA
        if os.path.isfile(os.path.join(carpeta, "registro.npz")):
            r = np.load(os.path.join(carpeta, "registro.npz"))
            if "escena" in r.files:
                escena = str(r["escena"])
    m = mujoco.MjModel.from_xml_path(escena)
    d = mujoco.MjData(m)
    robot, mueble, teclas, nb = geoms(m)
    no_yema = {i for i in robot if not any(nb(i).endswith(y) for y in YEMAS)}
    robot_s, mueble_s, teclas_s = set(robot), set(mueble), set(teclas)
    m.geom_margin[robot] = holgura
    fases = []
    if os.path.isfile(os.path.join(carpeta, "log.json")):
        with open(os.path.join(carpeta, "log.json")) as f:
            fases = [(float(t_), x) for t_, x in json.load(f)["lineas"]]
    t = z["t"]
    filas = []
    for k in range(0, len(t), paso):
        d.qpos[:] = z["qpos"][k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        best_m, par_m, best_t, par_t = 1.0, None, 1.0, None
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if b in robot_s:
                a, b = b, a
            if a not in robot_s:
                continue
            if b in mueble_s and c.dist < best_m:
                best_m, par_m = float(c.dist), (nb(a), m.geom(b).name)
            elif b in teclas_s and a in no_yema and c.dist < best_t:
                best_t, par_t = float(c.dist), (nb(a), nb(b))
        fase = ""
        for tf, x in fases:
            if tf <= t[k] and (x.startswith("[") or x.startswith("tocando") or x.startswith("rampa")):
                fase = x[:60]
        filas.append((float(t[k]), best_m, par_m, best_t, par_t, fase))
    return filas


def tramos(filas, umbral):
    """Tramos seguidos con distancia < umbral: (t0, t1, mínima, par en la mínima)."""
    out = {"mueble": [], "teclas": []}
    for col, clave in ((1, "mueble"), (3, "teclas")):
        act = None
        for f in filas:
            if f[col] < umbral:
                if act is None:
                    act = [f[0], f[0], f[col], f[col + 1]]
                act[1] = f[0]
                if f[col] < act[2]:
                    act[2], act[3] = f[col], f[col + 1]
            elif act is not None:
                out[clave].append(act)
                act = None
        if act is not None:
            out[clave].append(act)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tirada")
    ap.add_argument("--holgura", type=float, default=0.05, help="mide distancias hasta aquí (m)")
    ap.add_argument("--paso", type=int, default=1, help="cada cuántos fotogramas (30 Hz)")
    ap.add_argument("--escena")
    a = ap.parse_args()
    filas = analizar(a.tirada, a.holgura, a.paso, a.escena)
    tr = tramos(filas, 0.0)
    dm = min(f[1] for f in filas)
    dt = min(f[3] for f in filas)
    mm = lambda x: f"{1000 * x:6.1f} mm" if x < a.holgura else f"> {1000 * a.holgura:.0f} mm "  # noqa: E731
    print(f"{len(filas)} fotogramas. Distancia mínima por fase (brazos y manos; < 0 = CHOQUE):")
    print(f"  {'fase':58s} {'al MUEBLE':>12s} {'teclas sin ser yema':>20s}")
    fases = {}
    for f in filas:
        v = fases.setdefault(f[5], [1.0, None, 1.0, None])
        if f[1] < v[0]:
            v[0], v[1] = f[1], f[2]
        if f[3] < v[2]:
            v[2], v[3] = f[3], f[4]
    for fase, v in fases.items():
        print(f"  {(fase or '(antes)')[:58]:58s} {mm(v[0]):>12s} {mm(v[2]):>20s}"
              + (f"   {v[1] if v[0] <= v[2] else v[3]}" if min(v[0], v[2]) < a.holgura else ""))
    for k, nombre in (("mueble", "MUEBLE"), ("teclas", "TECLA (sin ser yema)")):
        for t0, t1, x, par in tr[k]:
            print(f"  CHOQUE con {nombre}: t {t0 - filas[0][0]:7.2f}-{t1 - filas[0][0]:7.2f} s, {1000 * x:+.1f} mm  {par}")
    print("SIN CHOQUES" if dm >= 0 and dt >= 0 else "HAY CHOQUES",
          f"(mínimo al mueble {mm(dm).strip()}, a teclas sin ser yema {mm(dt).strip()})")
    with open(os.path.join(a.tirada, "choques.json"), "w") as f:
        json.dump({"min_mueble_m": dm, "min_teclas_m": dt, "tramos": tr}, f, indent=1, default=str)
    sys.exit(1 if dm < 0 or dt < 0 else 0)


if __name__ == "__main__":
    main()
