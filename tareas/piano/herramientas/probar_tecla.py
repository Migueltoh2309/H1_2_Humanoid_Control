#!/usr/bin/env python3
"""Banco de una posición: lleva las manos a su primera posición de la canción, mide con la verdad
del simulador dónde quedan las yemas respecto de sus teclas (marco del mundo) y pulsa cada dedo
una vez registrando cuánto baja cada tecla. Para ajustar flotar / toque / pulsar_extra.

Uso:  python3 herramientas/probar_tecla.py [--cancion noche_de_paz] [--visor]
"""
import argparse
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402
from pianista import partitura as P  # noqa: E402
from pianista.plan import Planificador  # noqa: E402
from pianista.teclado import Teclado, blanca_a_midi, nombre  # noqa: E402
from tocar import cuaternion_a_R, marco_sim  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from manip import robot_io as IO  # noqa: E402
from manip.brazo import Brazo  # noqa: E402
from manip.compensacion import Compensador  # noqa: E402
from manip.mano import Mano  # noqa: E402
from robot_mujoco import RobotMujoco  # noqa: E402

MUNECA = {"izq": "left_wrist_yaw_link", "der": "right_wrist_yaw_link"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cancion", default="noche_de_paz")
    ap.add_argument("--visor", action="store_true")
    a = ap.parse_args()
    cfg = CF.leer()
    tk = Teclado(cfg["teclado"])
    teclas = [tk.nombre_cuerpo(m) for m in tk.midis]
    robot = RobotMujoco(CF.ESCENA, camara=False, visor=a.visor, cuerpos_extra=teclas + list(MUNECA.values()))
    try:
        estado = IO.Estado(robot)
        estado.esperar(5.0)
        time.sleep(2.0)
        Rk, tk_, pel0 = marco_sim(robot)
        print("pelvis al planificar", np.round(pel0[0], 4), np.round(pel0[1], 4))
        pl = Planificador(cfg, marco=(Rk, tk_))
        plan = pl.planificar(P.cargar(a.cancion))
        cb = cfg["brazo"]
        brazo = Brazo(estado, cb, comp=Compensador(CF.ESCENA, cb["kp"]), robot=robot)
        cm = cfg["mano"]
        manos = {}
        for lado in C.LADOS:
            manos[lado] = Mano(lado, True, velocidad=int(cm["velocidad"]), cliente=robot.cliente_mano(lado))
            manos[lado].poner_force_set([cm["force_set"]] * 4 + [300, 300])
            manos[lado].mover([1000] * 4 + list(cm["pulgar"]))
        brazo.rampa_entrada()
        brazo.mover({l_: pl.pose(l_, p, dz=0.05)[0] for l_, p in plan.p_ini.items()}, duracion=3.0)
        brazo.mover(plan.q_ini, duracion=1.0)
        time.sleep(1.5)
        with open(CF.ESCENA.replace(".xml", ".json")) as f:
            import json
            zn = json.load(f)["z_pelvis_nominal"]
        for lado, p in plan.p_ini.items():
            pos, quat = robot.verdad(MUNECA[lado])
            Rw = cuaternion_a_R(quat)
            q_cmd, q_med = brazo.consigna(lado), estado.brazo(lado)
            ppos, pq = robot.verdad("pelvis")
            T = C.fk(lado, q_med)
            esperado = ppos + cuaternion_a_R(pq) @ T[:3, 3]
            print(f"\n{lado}: muñeca verdad - FK(q medida) = {np.round(1000 * (pos - esperado), 1)} mm; "
                  f"giro {np.round(np.degrees(C.log_rot(cuaternion_a_R(pq) @ T[:3, :3] @ Rw.T)), 2)} grados")
            Tc = C.fk(lado, plan.q_ini[lado])
            print(f"   pelvis ahora {np.round(ppos, 4)} {np.round(pq, 4)}")
            for k in range(4):
                yt = Tc[:3, 3] + Tc[:3, :3] @ pl.yema(lado, pl.regs[lado][k])
                yw_plan = cuaternion_a_R(pq) @ yt + ppos
                yw_ver = pos + Rw @ pl.yema(lado, pl.regs[lado][k])
                print(f"   dedo {k}: plan(q deseada, pelvis ahora) - verdad = {np.round(1000 * (yw_plan - yw_ver), 1)} mm")
            print(f"{lado} en p={p}: error articular (consigna - medida) {np.round(np.degrees(q_cmd - q_med), 2)} grados")
            for k in range(4):
                reg = pl.regs[lado][k]
                y = pos + Rw @ pl.yema(lado, reg)
                m = blanca_a_midi(p + k)
                c = tk.contacto(m, cm["toque"]) + [0, 0, zn]       # mundo (teclado nominal)
                print(f"  dedo {k} (reg {reg}) sobre {nombre(m)}: yema - punto de toque = "
                      f"{np.round(1000 * (y - c), 1)} mm (x, y, z mundo)")
        # pulsar cada dedo
        idx = {m: robot.cuerpos.index(tk.nombre_cuerpo(m)) for m in tk.midis}

        def hund():
            V = robot.verdades()
            return {m: 2 * np.arctan2(-V[i, 5], V[i, 3]) * tk.largo_blanca for m, i in idx.items()}

        h0 = hund()
        for lado, p in plan.p_ini.items():
            for k in range(4):
                reg = pl.regs[lado][k]
                v = [1000] * 4 + list(cm["pulgar"])
                v[reg] = pl.pulsar[lado][reg]
                manos[lado].mover(v)
                serie = []
                t0 = time.monotonic()
                while time.monotonic() - t0 < 0.4:
                    h = hund()
                    serie.append({m: h[m] - h0[m] for m in h})
                    time.sleep(0.01)
                manos[lado].mover([1000] * 4 + list(cm["pulgar"]))
                fondo = {m: max(s[m] for s in serie) for m in tk.midis}
                bajadas = {nombre(m): round(1000 * d, 1) for m, d in fondo.items() if d > 0.001}
                ang = manos[lado].angulos()
                print(f"  {lado} dedo {k} -> {nombre(blanca_a_midi(p + k))}: teclas bajadas (mm) {bajadas}; ANGLE_ACT {ang}")
                time.sleep(0.4)
        brazo.mover({l_: pl.pose(l_, p, dz=0.05)[0] for l_, p in plan.p_ini.items()}, duracion=1.0)
        brazo.rampa_salida(1.0)
        brazo.parar()
    finally:
        robot.cerrar()


if __name__ == "__main__":
    main()
