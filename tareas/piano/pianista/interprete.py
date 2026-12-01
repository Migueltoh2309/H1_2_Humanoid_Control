"""INTÉRPRETE: reproduce el plan en tiempo real con los comandos del robot.

  * brazos: el bloque BRAZO de manipulación (rt/arm_sdk con su hilo a `hz`, rampas de peso,
    compensación de la gravedad g(q)/kp); aquí se le cambia la consigna en cada tic con la
    trayectoria del plan;
  * dedos: la MANO de manipulación (registros Modbus de la Inspire). Cada mano tiene un hilo que
    escribe ANGLE_SET con el estado completo de los 6 DOF cuando cambia algo (las órdenes de la
    pieza no esperan a que acabe la escritura anterior);
  * registro: consigna y medida de los brazos y las órdenes de dedo enviadas, con su instante.
"""
import threading
import time

import numpy as np

from . import config as CF

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from manip.robot_io import INDICES  # noqa: E402


class ManoAsincrona:
    def __init__(self, mano, inicial):
        self.mano = mano
        self.estado = list(inicial)
        self.version, self.escrita = 0, 0
        self.t_orden = time.monotonic()
        self.cv = threading.Condition()
        self.vivo = True
        self.retrasos = []
        self.hilo = threading.Thread(target=self._bucle, daemon=True, name=f"mano_{mano.lado}")
        self.hilo.start()

    def poner(self, reg, valor, t_orden=None):
        with self.cv:
            self.estado[reg] = int(valor)
            self.version += 1
            self.t_orden = t_orden if t_orden is not None else time.monotonic()
            self.cv.notify()

    def _bucle(self):
        while self.vivo:
            with self.cv:
                while self.vivo and self.version == self.escrita:
                    self.cv.wait(0.1)
                if not self.vivo:
                    return
                estado, v, t_orden = list(self.estado), self.version, self.t_orden
            self.mano.mover(estado)
            self.retrasos.append(time.monotonic() - t_orden)
            self.escrita = v

    def parar(self):
        self.vivo = False
        with self.cv:
            self.cv.notify()
        self.hilo.join(timeout=1.0)


class Interprete:
    def __init__(self, brazo, manos, estado, plan, hz=200.0, log=print):
        self.brazo, self.estado, self.plan, self.hz, self.log = brazo, estado, plan, float(hz), log
        self.manos = manos            # lado -> ManoAsincrona
        self.registro = {"t": [], "q_cmd": [], "q_med": []}
        self.enviadas = []

    def poner_brazos(self, poses):
        with self.brazo.cerrojo:
            for lado, q in poses.items():
                for j, v in zip(INDICES[lado], q):
                    self.brazo.obj[j] = self.brazo.recortar(j, float(v))

    def tocar(self, t0, t_fin=None):
        """Bloquea hasta el final de la pieza. `t0`: instante (monotonic) del primer tiempo."""
        plan = self.plan
        t_fin = plan.tiempos[-1] if t_fin is None else t_fin
        ordenes = list(plan.ordenes)
        k = 0
        per = 1.0 / self.hz
        t_sig = time.monotonic()
        while True:
            ahora = time.monotonic()
            t = ahora - t0
            if t > t_fin:
                break
            poses = {lado: (plan.q_ini[lado] if t < 0 else plan.q_en(lado, t)) for lado in plan.tray}
            self.poner_brazos(poses)
            while k < len(ordenes) and ordenes[k].t <= t:
                o = ordenes[k]
                if o.lado in self.manos:
                    self.manos[o.lado].poner(o.reg, o.valor, ahora)
                self.enviadas.append((t, o.t, o.lado, o.reg, o.valor, o.nota, o.pulsa))
                k += 1
            q = self.estado.q()
            self.registro["t"].append(t)
            self.registro["q_cmd"].append(np.concatenate([poses.get(l_, np.full(7, np.nan)) for l_ in C.LADOS]))
            self.registro["q_med"].append(np.concatenate([q[INDICES[l_]] for l_ in C.LADOS]))
            t_sig += per
            espera = t_sig - time.monotonic()
            if espera > 0:
                time.sleep(espera)
            else:
                t_sig = time.monotonic()
        return {k_: np.array(v) for k_, v in self.registro.items()}
