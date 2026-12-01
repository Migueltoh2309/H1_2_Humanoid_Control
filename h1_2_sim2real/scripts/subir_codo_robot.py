#!/usr/bin/env python3
"""Robot real, MODO DEBUG: mueve un codo despacio (--delta + flexiona, - extiende) desde donde está y vuelve. Corre EN el PC del robot (eth0).

rt/lowcmd: solo el brazo elegido queda sujeto en su postura medida (kp con rampa desde 0); piernas, torso
y el otro brazo amortiguados (kp 0, kd bajo), como ya están en debug. Al final (o con Ctrl+C / error):
el codo vuelve despacio, el kp baja a 0 y todo queda amortiguado.

Cortes automáticos: sin rt/lowstate 0.1 s, alguna junta del brazo a más de 0.25 rad de su consigna,
torso inclinado > 15°, u otro programa publicando rt/lowcmd -> amortiguar y salir.

  PYTHONPATH=~/unitree_sdk2_python python3 -u subir_codo_robot.py --lado izq --delta 0.2
"""
import argparse
import math
import signal
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

N = 27
BRAZO = {"izq": list(range(13, 20)), "der": list(range(20, 27))}
CODO = {"izq": 16, "der": 23}
CODO_LIM = (-0.90, 1.55)             # límites -0.95 .. 1.60 menos margen
KP_BRAZO = [80, 80, 60, 80, 30, 30, 30]   # hombro p/r/y, codo, muñeca r/p/y
KD_BRAZO = [2, 2, 2, 2, 1, 1, 1]
KD_AMORT = 2.0


def suave(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


class Corte(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--dominio", type=int, default=0, help="0 robot, 1 simulador (con --iface lo)")
    ap.add_argument("--lado", choices=("izq", "der"), default="izq")
    ap.add_argument("--delta", type=float, default=0.2, help="cuánto se mueve el codo (rad, |delta| <= 0.35; + flexiona, - extiende)")
    ap.add_argument("--no-comprobar-otro", action="store_true", help="solo simulador: su control interno publica rt/lowcmd")
    ap.add_argument("--t-subir", type=float, default=5.0)
    ap.add_argument("--t-quieto", type=float, default=3.0)
    ap.add_argument("--t-rampa", type=float, default=2.0)
    a = ap.parse_args()
    if not (0 < abs(a.delta) <= 0.35):
        sys.exit("--delta entre -0.35 y 0.35 rad (no 0)")

    ChannelFactoryInitialize(a.dominio, a.iface)
    est = {"m": None, "t": 0.0, "otro": 0}
    s1 = ChannelSubscriber("rt/lowstate", LowState_)
    s1.Init(lambda m: est.update(m=m, t=time.time()), 10)
    s2 = ChannelSubscriber("rt/lowcmd", LowCmd_)
    s2.Init(lambda m: est.update(otro=est["otro"] + 1), 10)
    time.sleep(1.0)
    if est["m"] is None:
        sys.exit("sin rt/lowstate")
    if est["otro"] > 0 and not a.no_comprobar_otro:
        sys.exit(f"otro programa publica rt/lowcmd ({est['otro']} msgs en 1 s): no sigo")

    # Postura justo antes de publicar (en debug el brazo puede haberse movido durante la espera).
    t_e = time.time()
    while time.time() - est["t"] > 0.01:
        if time.time() - t_e > 0.5:
            sys.exit("rt/lowstate se paró")
        time.sleep(0.002)
    m = est["m"]
    juntas = BRAZO[a.lado]
    j = CODO[a.lado]
    q0 = {i: m.motor_state[i].q for i in juntas}
    c0 = q0[j]
    c1 = min(max(c0 + a.delta, CODO_LIM[0]), CODO_LIM[1])
    if abs(c1 - c0) < 0.02:
        sys.exit(f"codo en {c0:+.3f}: ya está en el límite hacia ese lado; usa --delta con el otro signo")
    print(f"brazo {a.lado}: " + " ".join(f"{i}:{q0[i]:+.3f}" for i in juntas))
    print(f"codo {j}: {c0:+.3f} -> {c1:+.3f} rad en {a.t_subir} s, quieto {a.t_quieto} s, vuelve; mode_machine {m.mode_machine}")

    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    crc = CRC()
    cmd = unitree_hg_msg_dds__LowCmd_()
    cmd.mode_pr = 0
    cmd.mode_machine = m.mode_machine
    for i in range(N):
        mc = cmd.motor_cmd[i]
        mc.mode, mc.q, mc.dq, mc.tau, mc.kp, mc.kd = 1, 0.0, 0.0, 0.0, 0.0, KD_AMORT
    for i in juntas:
        cmd.motor_cmd[i].q = q0[i]

    dt = 0.002
    tgt = dict(q0)

    def enviar(ganancia):
        for k, i in enumerate(juntas):
            cmd.motor_cmd[i].q = tgt[i]
            cmd.motor_cmd[i].kp = KP_BRAZO[k] * ganancia
            cmd.motor_cmd[i].kd = KD_BRAZO[k] * ganancia + KD_AMORT * (1 - ganancia)
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    def vigilar(ganancia):
        ahora = time.time()
        if ahora - est["t"] > 0.1:
            raise Corte("sin rt/lowstate 0.1 s")
        m = est["m"]
        r, p = m.imu_state.rpy[0], m.imu_state.rpy[1]
        if max(abs(r), abs(p)) > math.radians(15):
            raise Corte(f"torso inclinado {math.degrees(r):+.1f}/{math.degrees(p):+.1f}°")
        if ganancia > 0.5:
            for i in juntas:
                e = m.motor_state[i].q - tgt[i]
                if abs(e) > 0.25:
                    raise Corte(f"junta {i} a {e:+.2f} rad de la consigna")

    def fase(dur, f_tgt, f_gan, texto):
        print(texto)
        n = max(1, int(dur / dt))
        sig = time.time()
        for k in range(n + 1):
            x = k / n
            g = f_gan(x)
            tgt[j] = f_tgt(x)
            enviar(g)
            vigilar(g)
            if k % 250 == 0:
                print(f"   codo consigna {tgt[j]:+.3f}  medido {est['m'].motor_state[j].q:+.3f}  par {est['m'].motor_state[j].tau_est:+.2f} N·m  kp x{g:.2f}", flush=True)
            sig += dt
            time.sleep(max(0.0, sig - time.time()))

    def amortiguar():
        for i in range(N):
            cmd.motor_cmd[i].kp = 0.0
            cmd.motor_cmd[i].kd = KD_AMORT
        cmd.crc = crc.Crc(cmd)
        for _ in range(250):
            pub.Write(cmd)
            time.sleep(dt)
        print("amortiguado (como en debug)")

    signal.signal(signal.SIGHUP, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    g_act = 0.0
    try:
        fase(a.t_rampa, lambda x: c0, lambda x: suave(x), "1) sujeto el brazo (kp 0 -> 1)")
        g_act = 1.0
        fase(a.t_subir, lambda x: c0 + (c1 - c0) * suave(x), lambda x: 1.0, "2) muevo el codo")
        avance = est["m"].motor_state[j].q - c0
        if abs(avance) < 0.3 * abs(c1 - c0):
            raise Corte(f"el codo no responde (se movió {avance:+.3f} de {c1 - c0:+.3f} rad): "
                        "¿motores sin potencia / no está en modo debug?")
        fase(a.t_quieto, lambda x: c1, lambda x: 1.0, "3) quieto")
        fase(a.t_subir, lambda x: c1 + (c0 - c1) * suave(x), lambda x: 1.0, "4) vuelvo el codo")
        fase(a.t_rampa, lambda x: c0, lambda x: 1 - suave(x), "5) suelto el brazo (kp 1 -> 0)")
        g_act = 0.0
        amortiguar()
        print("HECHO")
    except (KeyboardInterrupt, Corte) as e:
        print(f"\nPARO: {e or 'Ctrl+C'}")
        if isinstance(e, Corte) or g_act == 0.0:
            amortiguar()
        else:
            try:
                q = tgt[j]
                fase(a.t_subir / 2, lambda x: q + (c0 - q) * suave(x), lambda x: 1.0, "vuelvo el codo")
                fase(a.t_rampa, lambda x: c0, lambda x: 1 - suave(x), "suelto")
            except (KeyboardInterrupt, Corte):
                pass
            amortiguar()
        sys.exit(1)


if __name__ == "__main__":
    main()
