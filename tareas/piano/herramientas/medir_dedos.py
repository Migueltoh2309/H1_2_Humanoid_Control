#!/usr/bin/env python3
"""Mide en el MJCF del robot dónde quedan las yemas de los dedos de la Inspire al tocar y
escribe config/dedos.yaml. Mano: la RH56DFTP oficial (pianista/manos.py).

Con la muñeca en la orientación de tocar (config/piano.yaml: mano.elevacion, azimut_dentro), para
cada dedo y cada registro (1000 abierto ... 500), el punto MÁS BAJO de la falange distal (el que
toca la tecla), en el marco de *_wrist_yaw_link. También, con el pulgar en su consigna fija
(mano.pulgar), lo que cuelga el resto de la mano por debajo de las yemas abiertas: si cuelga,
tiene que quedar por delante del canto del teclado (hacia el robot).

Uso:  python3 herramientas/medir_dedos.py
"""
import os
import sys

import mujoco
import numpy as np
import yaml

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from pianista import manos as MANOS  # noqa: E402

REGISTROS = list(range(1000, 475, -25))
MUNECA = {"izq": "left_wrist_yaw_link", "der": "right_wrist_yaw_link"}


def vertices(m, d, cuerpo):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cuerpo)
    P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g]:
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            P.append((d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g])
    return np.vstack(P) if P else np.zeros((0, 3))


def poner(m, d, nombre, v):
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nombre)]] = v


def medir(lado, cfg):
    m = MANOS.modelo_robot_rh56()
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
    s = 1.0 if lado == "izq" else -1.0
    R = C.rotacion_agarre(lado, "arriba", cfg["mano"]["elevacion"], -s * cfg["mano"]["azimut_dentro"])
    q, _, eo, ok = C.ik(lado, [0.30, s * 0.20, 0.0], R, nombre="muneca", iters=400)
    if eo > 0.5:
        raise SystemExit(f"{lado}: la IK no llega a la orientación de tocar ({eo:.1f} grados)")
    for n, v in zip(C.NOMBRES_JUNTAS[lado], q):
        poner(m, d, n, v)
    pulgar_flex, pulgar_rot = cfg["mano"]["pulgar"]
    wid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, MUNECA[lado])
    yemas = {k: [] for k in range(4)}
    for r in REGISTROS:
        MANOS.poner(m, d, lado, [r] * 4 + [pulgar_flex, pulgar_rot])
        mujoco.mj_forward(m, d)
        Rw, pw = d.xmat[wid].reshape(3, 3), d.xpos[wid]
        for k in range(4):
            V = vertices(m, d, MANOS.distal(lado, k))
            baja = Rw.T @ (V[np.argmin(V[:, 2])] - pw)
            # de lado (z de la muñeca): el centro de la almohadilla (lo que queda a <= 3 mm del punto
            # más bajo), no el vértice más bajo, que en la RH56 cae en un canto del dedo
            almohadilla = (Rw.T @ (V[V[:, 2] < V[:, 2].min() + 0.003] - pw).T).T
            baja[2] = almohadilla[:, 2].mean()
            yemas[k].append([round(float(x), 5) for x in baja])
        if r == 1000:
            z_yema = min(yemas[k][0][2] for k in range(4))
            p_yemas = np.array([Rw @ np.array(yemas[k][0]) + pw for k in range(4)])
            # el resto de la mano (base y pulgar) con los dedos abiertos
            resto = [MUNECA[lado]] + MANOS.resto_mano(lado)
            V = np.vstack([vertices(m, d, b) for b in resto if mujoco.mj_name2id(m, 1, b) >= 0])
            z_min_yemas = p_yemas[:, 2].min()
            bajo = V[:, 2] < z_min_yemas + 0.002
            info = {"cuelga": round(float(z_min_yemas - V[:, 2].min()), 4),
                    # x más adelantado (hacia el teclado) de lo que cuelga, respecto de las yemas
                    "x_cuelga_max": round(float(V[bajo, 0].max() - p_yemas[:, 0].min()), 4) if bajo.any() else None}
            # distancia lateral entre yemas
            ys = p_yemas[:, 1]
            info["paso_yemas"] = [round(float(abs(ys[i + 1] - ys[i])), 4) for i in range(3)]
            info["z_yema_muneca"] = z_yema
    return {"registros": REGISTROS, "yemas": yemas, "info": info,
            "elevacion": cfg["mano"]["elevacion"], "azimut_dentro": cfg["mano"]["azimut_dentro"],
            "pulgar": [pulgar_flex, pulgar_rot]}


def main():
    cfg = CF.leer()
    out = {}
    for lado in C.LADOS:
        r = medir(lado, cfg)
        out[lado] = r
        i = r["info"]
        print(f"{lado}: paso entre yemas {[round(1000 * p, 1) for p in i['paso_yemas']]} mm "
              f"(tecla {1000 * cfg['teclado']['paso_blanca']:.1f}); el resto de la mano cuelga "
              f"{1000 * i['cuelga']:.1f} mm bajo las yemas, hasta {1000 * (i['x_cuelga_max'] or 0):.0f} mm "
              f"por delante de la yema más atrasada")
        for k in range(4):
            y = r["yemas"][k]
            print(f"   dedo {k}: yema abierta {y[0]} (muñeca); de 1000 a 900 se mueve "
                  f"{1000 * np.linalg.norm(np.subtract(y[4], y[0])):.1f} mm")
    with open(os.path.join(CF.CONFIG, "dedos.yaml"), "w") as f:
        f.write("# GENERADO por herramientas/medir_dedos.py: yemas (punto más bajo de la falange distal) en el\n"
                "# marco de *_wrist_yaw_link con la muñeca en la orientación de tocar, por registro.\n")
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    print("-> config/dedos.yaml")


if __name__ == "__main__":
    main()
