"""Camara simulada SIN ROS: la D435 del simulador (sim/robot_sim.py) deja aqui cada
fotograma, y el seguidor lo lee como en el robot lee pyrealsense2 (en el mismo PC,
sin red). Ademas: la verdad de terreno de la pelvis (solo para evaluar) y la
bandera "camara tapada" (hito 3).

Una memoria compartida con nombre fijo (un simulador a la vez):
  cabecera float64[16] | IR uint8[h*w] | profundidad float32[h*w] (de la IR izquierda)
Escritura con contador impar mientras se escribe (seqlock): el lector copia y
comprueba que el contador no cambio.
"""
import time
from multiprocessing import resource_tracker, shared_memory

import numpy as np

NOMBRE = "h12_seguidor_sim"
W, H = 640, 480
# indices de la cabecera
SEQ, T, FX, FY, CX, CY, TAPA, GT_X, GT_Y, GT_Z, GT_YAW, GT_T, CON_PROF, LISTO = range(14)
N_CAB = 16


def _abrir(desregistrar=True):
    """Abrir sin crear. En Python 3.10 el resource_tracker de un proceso que solo ABRE la
    memoria la borra al salir (bpo-39959): se le quita del registro."""
    s = shared_memory.SharedMemory(name=NOMBRE)
    if not desregistrar:          # hijo del simulador: comparte el resource_tracker del que la creo
        return s
    try:
        resource_tracker.unregister(s._name, "shared_memory")
    except Exception:
        pass
    return s


def _tam():
    return 8 * N_CAB + W * H + 4 * W * H


class MemoriaSim:
    def __init__(self, crear=False, hijo=False):
        if crear:
            try:
                viejo = shared_memory.SharedMemory(name=NOMBRE)
                viejo.close()
                viejo.unlink()
            except FileNotFoundError:
                pass
            self.shm = shared_memory.SharedMemory(name=NOMBRE, create=True, size=_tam())
        else:
            self.shm = _abrir(desregistrar=not hijo)
        self.creador = crear
        b = self.shm.buf
        self.cab = np.ndarray((N_CAB,), np.float64, buffer=b, offset=0)
        self.ir = np.ndarray((H, W), np.uint8, buffer=b, offset=8 * N_CAB)
        self.prof = np.ndarray((H, W), np.float32, buffer=b, offset=8 * N_CAB + W * H)
        if crear:
            self.cab[:] = 0.0

    @staticmethod
    def existe():
        try:
            _abrir().close()
            return True
        except FileNotFoundError:
            return False

    # ------------------------------------------------ escritor (simulador)
    def escribir(self, t, ir, K, prof=None):
        c = self.cab
        c[SEQ] += 1                      # impar: escribiendo
        self.ir[:] = ir
        if prof is not None:
            self.prof[:] = prof
        c[CON_PROF] = 1.0 if prof is not None else 0.0
        c[T], c[FX], c[FY], c[CX], c[CY] = t, *K
        c[SEQ] += 1                      # par: listo

    def verdad(self, x, y, z, yaw):
        c = self.cab
        c[GT_X], c[GT_Y], c[GT_Z], c[GT_YAW], c[GT_T] = x, y, z, yaw, time.monotonic()

    # ------------------------------------------------ lector (seguidor, herramientas)
    def leer(self, ultimo_seq):
        """(seq, t, ir, K, prof) del fotograma mas nuevo si es distinto de ultimo_seq; si no, None."""
        for _ in range(5):
            s0 = self.cab[SEQ]
            if s0 == ultimo_seq or s0 == 0 or int(s0) % 2:
                return None
            ir = self.ir.copy()
            prof = self.prof.copy() if self.cab[CON_PROF] > 0.5 else None
            t, K = float(self.cab[T]), tuple(float(k) for k in self.cab[FX:CY + 1])
            if self.cab[SEQ] == s0:
                return s0, t, ir, K, prof
        return None

    def pose_verdad(self):
        c = self.cab
        if c[GT_T] == 0:
            return None
        return float(c[GT_X]), float(c[GT_Y]), float(c[GT_YAW])

    def tapar(self, si=True):
        self.cab[TAPA] = 1.0 if si else 0.0

    def tapada(self):
        return self.cab[TAPA] > 0.5

    def cerrar(self):
        self.cab = self.ir = self.prof = None
        self.shm.close()
        if self.creador:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
