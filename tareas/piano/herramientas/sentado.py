#!/usr/bin/env python3
"""Prueba SOLO el arranque sentado con el arnés (pianista/arranque.py) y el cuerpo sentado
(pianista/cuerpo_sentado.py): enderezar con la grúa, control de orientación por la IMU (rt/lowcmd de
cuerpo entero, como en el robot en modo debug), aflojar el arnés y subir los brazos al reposo. Sin
rt/arm_sdk ni manos; después se queda sentado y derecho mostrando el estado.

    python3 herramientas/sentado.py --sim [--visor] [--segundos 20]
    python3 herramientas/sentado.py --robot --iface eth0      # robot REAL: ver el procedimiento

Robot real (primer paso antes de tocar):
  1. el H1-2 SENTADO en el banco, modo debug (L2+R2, motores amortiguados), brazos colgando y el
     arnés enganchado al cuello; nadie más publica rt/lowcmd;
  2. se teclea SENTADO; el programa enseña el cabeceo de la IMU: SUBIR LA GRÚA hasta el torso
     derecho y Enter;
  3. arranca el control (postura sentado + IMU) con el cable tenso;
  4. BAJAR LA GRÚA hasta el cable flojo (sin soltarlo) y Enter: se sostiene solo;
  5. los brazos suben al reposo;
  6. Ctrl+C: amortigua (rampa de t_amortiguar s) y deja de publicar.
Corta solo (amortigua) si deja de llegar rt/lowstate o el torso pasa de inclinacion_corte_deg.
"""
import argparse
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--robot", action="store_true")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--segundos", type=float, default=20.0, help="sim: cuánto dura (robot: hasta Ctrl+C)")
    ap.add_argument("--visor", action="store_true", help="sim: con el visor de MuJoCo (se ve el arnés)")
    a = ap.parse_args()
    cfg = CF.leer()
    from manip import robot_io as IO
    from pianista.cuerpo_sentado import CuerpoSentado
    from robot_mujoco import MASA_TORSO
    with open(CF.ESCENA.replace(".xml", ".json")) as f:
        reposo = json.load(f)["brazos_reposo"]
    robot = None
    if a.sim:
        import numpy as np
        from robot_mujoco import RobotMujoco
        ar = cfg["arranque"]
        colg = np.array(ar["brazos_colgando"], float)
        robot = RobotMujoco(CF.ESCENA, camara=False, log=print, debug=True, visor=a.visor,
                            arnes_sentado={"brazos": np.concatenate([colg, colg * [1, -1, -1, 1, -1, 1, -1]]),
                                           "holgura": ar["holgura_inicial"]})
    else:
        IO.iniciar_dds(False, a.iface)
    estado = IO.Estado(robot)
    if not estado.esperar(5.0):
        sys.exit("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
    print(f"rt/lowstate: mode_machine {estado.mode_machine()}, rpy {[round(x, 3) for x in estado.rpy()]}")
    if not IO.confirmar("SENTADO", a.sim):
        sys.exit("cancelado")
    cuerpo = CuerpoSentado(cfg["cuerpo"], cfg["sentado"], reposo, CF.ESCENA, MASA_TORSO, robot=robot,
                           iface=a.iface)
    if robot is not None:
        robot.cuerpo = cuerpo
    from pianista import arranque as ARR
    try:
        try:
            ARR.arrancar(cuerpo, estado, cfg, robot=robot)
        except RuntimeError as e:
            print(f"arranque: {e}")
            return
        t0 = time.monotonic()
        while a.robot or time.monotonic() - t0 < a.segundos:
            s = cuerpo.estado()
            print(f"{time.monotonic() - t0:6.1f} s {s['fase']:11s} cabeceo {s['cabeceo_deg']:+6.2f}  alabeo "
                  f"{s['alabeo_deg']:+6.2f}  integral {s['integral_deg']:+5.2f}  tau_g {s['tau_gravedad']}  "
                  f"tau_imu {s['tau_imu']:+6.1f}  ciclo {s['t_ciclo_ms']} ms{'  CORTE: ' + s['corte'] if s['corte'] else ''}")
            if s["fase"] in ("AMORTIGUADO", "PARADO"):
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Ctrl+C: amortiguo")
    finally:
        cuerpo.cerrar()
        if robot is not None:
            robot.cerrar()


if __name__ == "__main__":
    main()
