#!/usr/bin/env python3
"""Mueve UN codo del H1-2 con el SDK de Unitree (unitree_sdk2py), con los mismos mensajes que el robot.

Sirve igual para MuJoCo (simulador que hable el protocolo del robot: rt/lowstate, rt/lowcmd, rt/arm_sdk)
y para el robot real. Solo necesita unitree_sdk2py (+ cyclonedds); nada de este repo.

Qué hace:
  1. Escucha rt/lowstate y toma la postura actual (no publica nada hasta tenerla).
  2. Sujeta todas las juntas en esa postura y mueve el codo: sube --amplitud rad, oscila --ciclos veces
     (seno suave, periodo --periodo s) y vuelve a donde estaba.
  3. Suelta con rampa y sale. Ctrl+C en cualquier momento -> vuelve y suelta igual.

Dos caminos (--modo):
  arm_sdk  rt/arm_sdk, solo torso + brazos (juntas 12-26); el peso va en motor_cmd[27].q con rampa 0->1->0.
           En el robot real: con el control de Unitree activo (NO en modo debug). Las piernas las lleva él.
           unitree_mujoco (el oficial) NO implementa arm_sdk: ahí usa lowcmd.
  lowcmd   rt/lowcmd, las 27 juntas (piernas sujetas en su postura medida). En el robot real: SOLO en modo
           debug (L2+R2) y con el robot colgado del arnés. Es lo que entiende unitree_mujoco.

Ejemplos:
  python3 mover_codo.py --sim                       # MuJoCo: dominio 1, interfaz lo, lowcmd, codo izquierdo
  python3 mover_codo.py --sim --modo arm_sdk --lado der
  python3 mover_codo.py --iface eth0 --modo arm_sdk # robot real, control de Unitree activo
  python3 mover_codo.py --iface eth0 --modo lowcmd  # robot real en modo debug, colgado

Índices DDS del H1-2 (27 DOF): 0-11 piernas, 12 torso, 13-19 brazo izq (16 = codo), 20-26 brazo der (23 = codo).
Codo: límites -0.95 .. 1.60 rad (positivo = flexionar).
"""
import argparse
import math
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

N = 27
PESO = 27                              # slot del peso de rt/arm_sdk
CODO = {"izq": 16, "der": 23}
LIM_CODO = (-0.95 + 0.05, 1.60 - 0.05)
# Ganancias ya probadas en el H1-2: piernas = ejemplo oficial h1_27dof; torso 200/5; brazos 100/2.
KP = [100, 100, 100, 200, 80, 80] * 2 + [200] + [100] * 14
KD = [3, 3, 3, 5, 2, 2] * 2 + [5] + [2] * 14


def suave(x):
    """0..1 -> 0..1 con velocidad 0 en los extremos."""
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulador: dominio 1, interfaz lo")
    ap.add_argument("--iface", default=None, help="interfaz de red (robot: eth0; sim: lo)")
    ap.add_argument("--dominio", type=int, default=None, help="dominio DDS (robot 0, sim 1)")
    ap.add_argument("--modo", choices=("lowcmd", "arm_sdk"), default="lowcmd")
    ap.add_argument("--lado", choices=("izq", "der"), default="izq")
    ap.add_argument("--amplitud", type=float, default=0.5, help="cuánto flexiona el codo (rad)")
    ap.add_argument("--periodo", type=float, default=3.0, help="periodo de cada oscilación (s)")
    ap.add_argument("--ciclos", type=int, default=2)
    ap.add_argument("--rampa", type=float, default=2.0, help="segundos de entrada/salida")
    ap.add_argument("--hz", type=float, default=500.0)
    ap.add_argument("--si", action="store_true", help="no pedir Enter antes de mover")
    a = ap.parse_args()

    dominio = a.dominio if a.dominio is not None else (1 if a.sim else 0)
    iface = a.iface or ("lo" if a.sim else None)
    if iface is None:
        sys.exit("falta --iface (robot: eth0) o --sim")
    ChannelFactoryInitialize(dominio, iface)

    # 1. Estado actual.
    ultimo = {}
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: ultimo.__setitem__("m", m), 10)
    t0 = time.time()
    while "m" not in ultimo:
        if time.time() - t0 > 3.0:
            sys.exit(f"sin rt/lowstate en 3 s (dominio {dominio}, interfaz {iface}). ¿Está corriendo el sim/robot?")
        time.sleep(0.01)
    ls = ultimo["m"]
    q0 = [ls.motor_state[i].q for i in range(N)]
    j = CODO[a.lado]
    c0 = q0[j]
    arriba = min(max(c0 + a.amplitud, LIM_CODO[0]), LIM_CODO[1])
    print(f"dominio {dominio}, {iface}, modo {a.modo}, mode_machine {ls.mode_machine}")
    print(f"codo {a.lado} (junta {j}): ahora {c0:+.3f} rad -> hasta {arriba:+.3f} rad, {a.ciclos} ciclos de {a.periodo} s")
    if a.modo == "lowcmd":
        print("OJO lowcmd: en el robot real SOLO en modo debug (L2+R2) y colgado del arnés.")
    else:
        print("OJO arm_sdk: en el robot real con el control de Unitree activo; no en modo debug.")
    if not a.si:
        input("Enter para mover (Ctrl+C para salir) ")

    # 2. Publicar.
    topico = "rt/lowcmd" if a.modo == "lowcmd" else "rt/arm_sdk"
    pub = ChannelPublisher(topico, LowCmd_)
    pub.Init()
    crc = CRC()
    cmd = unitree_hg_msg_dds__LowCmd_()
    cmd.mode_pr = 0
    cmd.mode_machine = ls.mode_machine
    juntas = range(N) if a.modo == "lowcmd" else range(12, N)
    for i in juntas:
        cmd.motor_cmd[i].mode = 1
        cmd.motor_cmd[i].kp = KP[i]
        cmd.motor_cmd[i].kd = KD[i]
        cmd.motor_cmd[i].q = q0[i]

    def enviar(q_codo, peso):
        cmd.motor_cmd[j].q = q_codo
        if a.modo == "arm_sdk":
            cmd.motor_cmd[PESO].q = peso
        else:
            # lowcmd: la rampa sube las ganancias desde 0 para no dar un tirón.
            for i in juntas:
                cmd.motor_cmd[i].kp = KP[i] * peso
                cmd.motor_cmd[i].kd = KD[i] * max(peso, 0.2)
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    dt = 1.0 / a.hz
    t_osc = a.ciclos * a.periodo
    ir = a.periodo / 2                        # subir y bajar el codo de un tirón: medio periodo
    total = a.rampa + ir + t_osc + ir

    def consigna(t):
        """(codo, peso) en t desde que empieza a publicar."""
        if t < a.rampa:                                       # entra: peso 0 -> 1, codo quieto
            return c0, suave(t / a.rampa)
        t -= a.rampa
        if t < ir:                                            # sube al centro de la oscilación
            return c0 + (arriba - c0) * 0.5 * suave(t / ir), 1.0
        t -= ir
        if t < t_osc:                                         # oscila entre c0 y arriba
            return c0 + (arriba - c0) * (0.5 + 0.5 * math.sin(2 * math.pi * t / a.periodo)), 1.0
        t -= t_osc
        return c0 + (arriba - c0) * 0.5 * (1 - suave(t / ir)), 1.0   # vuelve a c0

    def soltar(q_desde):
        """Vuelve el codo a c0 y baja el peso (arm_sdk) o deja el robot quieto (lowcmd)."""
        n = max(1, int(a.rampa / dt))
        for k in range(n + 1):
            x = suave(k / n)
            q = q_desde + (c0 - q_desde) * x
            enviar(q, 1.0 - x if a.modo == "arm_sdk" else 1.0)
            time.sleep(dt)
        if a.modo == "lowcmd":
            # Amortiguado: kp 0, kd pequeño. En el robot real el arnés tiene que estar tenso.
            for i in juntas:
                cmd.motor_cmd[i].kp = 0.0
                cmd.motor_cmd[i].kd = 2.0
            cmd.crc = crc.Crc(cmd)
            for _ in range(int(0.5 / dt)):
                pub.Write(cmd)
                time.sleep(dt)

    q_ult = c0
    t_ini = time.time()
    siguiente = t_ini
    t_print = 0.0
    try:
        while True:
            t = time.time() - t_ini
            if t >= total:
                break
            q_ult, peso = consigna(t)
            enviar(q_ult, peso)
            m = ultimo["m"]
            if t >= t_print:
                t_print += 0.5
                print(f"\r t {t:5.1f}/{total:.1f} s  codo consigna {q_ult:+.3f}  medido {m.motor_state[j].q:+.3f}"
                      f"  peso {peso:.2f}", end="", flush=True)
            siguiente += dt
            time.sleep(max(0.0, siguiente - time.time()))
        print()
        soltar(q_ult)
        print("hecho")
    except KeyboardInterrupt:
        print("\nCtrl+C: vuelvo el codo y suelto")
        soltar(q_ult)


if __name__ == "__main__":
    main()
