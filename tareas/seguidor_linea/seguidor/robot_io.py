"""Entradas/salidas del robot con el SDK de Unitree. EL MISMO CODIGO en el robot
real y en el simulador de h1_2_sim2real: solo cambia dominio e interfaz DDS
  robot real:  dominio 0, eth0     (en el PC2)
  simulador :  dominio 1, lo       (rt/lowstate y el servicio "loco" los da el sim)

  * Imu: rt/lowstate -> roll, pitch, yaw, gyro, motores (como wasd.py y cuadrado.py).
  * Marcha: LocoClient.SetVelocity(vx, vy, vyaw, duration = 1 s) (si el programa
    muere, el robot para solo); parar = SetVelocity(0, 0, 0). Se llama a SetVelocity
    y no a Move/StopMove porque estas tiran el codigo de retorno del RPC: sin el, un
    robot que no acepta la orden (FSM equivocada, servicio colgado) parece que anda.
    Timeout del RPC corto (rpc_timeout_s): un RPC colgado bloquea el lazo entero.
    En modo SIMULACRO no se llama a nada: las ordenes solo se registran (hito 3).
  * leer_fsm: GetFsmId (8001) por RPC, como lee_fsm.cpp de robotics40; si falla,
    se prueba el propio lee_fsm del robot. Antes de andar se exige una FSM valida.
Solo alto nivel: nada de rt/lowcmd, rt/arm_sdk ni ReleaseMode (sec. 10).
"""
import json
import math
import os
import re
import subprocess
import threading
import time

from .tipos import Imu, Orden


def iniciar_dds(sim: bool, iface: str = "eth0"):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    if sim:
        ChannelFactoryInitialize(1, "lo")
    else:
        ChannelFactoryInitialize(0, iface)


class FuenteImu:
    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        self.msg, self.t = None, 0.0
        self.cerrojo = threading.Lock()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._al_recibir, 10)

    def _al_recibir(self, m):
        with self.cerrojo:
            self.msg, self.t = m, time.monotonic()

    def esperar(self, timeout=5.0):
        t0 = time.monotonic()
        while self.msg is None:
            if time.monotonic() - t0 > timeout:
                return False
            time.sleep(0.05)
        return True

    def leer(self) -> Imu:
        with self.cerrojo:
            m, t = self.msg, self.t
        if m is None:
            return None
        r, p, y = (float(v) for v in m.imu_state.rpy)
        motores_ok = all(m.motor_state[i].motorstate == 0 for i in range(27))
        return Imu(t, r, p, y, tuple(float(v) for v in m.imu_state.gyroscope), motores_ok)


# ~/robotics40 en el PC2: SOLO se ejecuta (lectura), no se modifica (sec. 10 del reto)
LEE_FSM = "/home/unitree/robotics40/lectores_h1_2/build/lee_fsm"


def leer_fsm(cliente, iface="eth0"):
    """(fsm, origen) o (None, error). GetFsmId por el RPC del SDK (el python no trae el
    metodo, pero la API 8001 esta registrada: se llama como lo hace el C++, parametro
    vacio y respuesta {"data": fsm}); si no responde, el binario lee_fsm de robotics40."""
    from unitree_sdk2py.h1.loco.h1_loco_api import ROBOT_API_ID_LOCO_GET_FSM_ID
    error = ""
    try:
        code, data = cliente._Call(ROBOT_API_ID_LOCO_GET_FSM_ID, "")
        if code == 0 and data:
            return int(json.loads(data)["data"]), "GetFsmId"
        error = f"GetFsmId ret={code}"
    except Exception as ex:                       # respuesta con otro formato
        error = f"GetFsmId: {ex!r}"
    if os.path.exists(LEE_FSM):
        try:
            out = subprocess.run([LEE_FSM, iface], capture_output=True, text=True, timeout=25).stdout
            m = re.search(r"GetFsmId\s+->\s+ret=(-?\d+)\s+valor=(-?\d+)", out)
            if m and m.group(1) == "0":
                return int(m.group(2)), "lee_fsm"
            error += " · lee_fsm sin respuesta valida"
        except Exception as ex:
            error += f" · lee_fsm: {ex!r}"
    return None, error


class Marcha:
    """Unico punto que habla con la marcha. aplicar() devuelve el codigo del RPC (0 = OK)
    y lleva la cuenta de fallos seguidos para el vigilante."""

    def __init__(self, simulacro: bool, timeout=0.5, iface="eth0"):
        self.simulacro = simulacro
        self.iface = iface
        self.cliente = None
        self.n_move = 0
        self.fallos_seguidos = 0
        self.ultimo_error = ""
        if not simulacro:
            from unitree_sdk2py.h1.loco.h1_loco_client import LocoClient
            self.cliente = LocoClient()
            self.cliente.SetTimeout(timeout)      # el SDK lo aplica al envio Y a la respuesta
            self.cliente.Init()

    def fsm(self):
        return leer_fsm(self.cliente, self.iface) if self.cliente else (None, "simulacro")

    def _velocidad(self, vx, vy, vyaw):
        try:
            code = self.cliente.SetVelocity(float(vx), float(vy), float(vyaw), 1.0)   # duration = 1 s
        except Exception as ex:
            code, self.ultimo_error = -1, repr(ex)
        if code == 0:
            self.fallos_seguidos = 0
        else:
            self.fallos_seguidos += 1
            if code != -1:
                self.ultimo_error = f"SetVelocity ret={code}" + (" (timeout)" if code == 3104 else "")
        return code

    def aplicar(self, o: Orden):
        if self.simulacro:
            return 0
        if o.parar:
            return self._velocidad(0.0, 0.0, 0.0)
        code = self._velocidad(o.vx, o.vy, o.vyaw)
        if code == 0:
            self.n_move += 1
        return code

    def parar(self):
        if self.simulacro:
            return True
        for _ in range(3):
            if self._velocidad(0.0, 0.0, 0.0) == 0:
                return True
            time.sleep(0.05)
        return False


def yaw_grados(imu: Imu):
    return math.degrees(imu.yaw)
