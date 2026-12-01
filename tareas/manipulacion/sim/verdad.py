"""Verdad de terreno del simulador para EVALUAR una tirada (no la usa el programa para decidir):
poses de los objetos, la pelvis y los pies, leídas del simulador en el mismo proceso
(RobotMujoco.verdad) por un hilo a 50 Hz. El programa
principal la guarda en el registro al empezar, en cada cambio de estado (máximo de pies) y al
acabar; herramientas/metricas.py calcula con ella las métricas de la sección 9."""
import math
import threading
import time

import numpy as np

PIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def guinada(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Verdad:
    def __init__(self, robot, objetos, hz=50.0):
        self.robot, self.hz = robot, hz
        self.cuerpos = list(objetos) + ["pelvis", *PIES]
        self.cerrojo = threading.Lock()
        self.ult = {}
        self.pies0 = None
        self.pies_max = {p: 0.0 for p in PIES}
        for b in self.cuerpos:
            self._leer(b)
        threading.Thread(target=self._bucle, daemon=True, name="verdad").start()

    def _bucle(self):
        while self.robot.vivo:
            for b in self.cuerpos:
                self._leer(b)
            time.sleep(1.0 / self.hz)

    def _leer(self, b):
        v = self.robot.verdad(b)
        if v is None:
            return
        pos, quat = np.asarray(v[0], float), np.asarray(v[1], float)
        with self.cerrojo:
            self.ult[b] = (pos, quat)
            if b in PIES:
                if self.pies0 is None or b not in self.pies0:
                    self.pies0 = dict(self.pies0 or {}, **{b: pos.copy()})
                self.pies_max[b] = max(self.pies_max[b], float(np.linalg.norm(pos[:2] - self.pies0[b][:2])))

    def foto(self):
        """{cuerpo: {pos, guinada_deg, inclinacion_deg}} y el desplazamiento máximo de cada pie."""
        with self.cerrojo:
            out = {}
            for b, (p, q) in self.ult.items():
                w, x, y, z = q
                zz = 1 - 2 * (x * x + y * y)               # componente z del eje z del cuerpo
                out[b] = {"pos": p.tolist(), "quat": [float(v) for v in q], "guinada_deg": math.degrees(guinada(q)),
                          "inclinacion_deg": math.degrees(math.acos(min(1.0, abs(zz))))}
            return {"cuerpos": out, "pies_max_m": dict(self.pies_max)}
