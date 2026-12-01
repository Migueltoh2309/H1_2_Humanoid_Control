#!/usr/bin/env python3
"""Repite una tirada en el visor de MuJoCo, a tiempo real y con sonido, tal como ocurrió en la física.

Con el visor abierto DURANTE la simulación (`tocar.py --visor`) la física se retrasa (hasta
0.2-0.3 s; el visor y la física comparten el proceso) y las órdenes, que van con el reloj, llegan
descoordinadas: la tirada sale peor que sin visor. Lo fiable es simular sin visor y verla después
con esto: brazos medidos (200 Hz), ángulo REAL de cada dedo y hundimiento REAL de cada tecla (250 Hz),
y cada nota suena cuando sonó.

    python3 herramientas/repetir.py datos/tiradas/<tirada> [--lento 2] [--sin-sonido]
    python3 herramientas/repetir.py datos/tiradas/<tirada> --comprobar   # sin visor: cuánto se mete
                                                                          # cada dedo en las teclas
"""
import argparse
import csv
import os
import sys
import time

import mujoco
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402
from pianista import manos as MANOS  # noqa: E402
from pianista.teclado import Teclado, nombre  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402

NOMBRES = ["meñique", "anular", "medio", "índice"]


class Repeticion:
    def __init__(self, tirada):
        self.cfg = cfg = CF.leer()
        self.tk = Teclado(cfg["teclado"])
        self.reg = r = np.load(os.path.join(tirada, "registro.npz"))
        if "dedos_q" not in r:
            raise SystemExit("esta tirada no tiene el registro de dedos y teclas: vuelve a correrla con tocar.py --sim")
        self.notas = list(csv.DictReader(open(os.path.join(tirada, "notas.csv"))))
        escena = str(r["escena"]) if "escena" in r and os.path.isfile(str(r["escena"])) else CF.ESCENA
        self.m = m = mujoco.MjModel.from_xml_path(escena)
        self.d = d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("de_pie").id)
        d.qpos[:7] = r["pelvis"]
        qadr = lambda n: int(m.jnt_qposadr[m.joint(n).id])  # noqa: E731
        self.brazo = {lado: [qadr(n) for n in C.NOMBRES_JUNTAS[lado]] for lado in C.LADOS}
        self.bisagra = [qadr(f"bisagra_{mm}") for mm in r["teclas_midi"]]
        if "cintura" in r:                                   # giro de cintura de la secuencia 2
            d.qpos[qadr("torso_joint")] = float(r["cintura"])
        self.largo = np.array([self.tk.largo_negra if (mm % 12) in (1, 3, 6, 8, 10) else self.tk.largo_blanca
                               for mm in r["teclas_midi"]])
        self.pulgar = list(cfg["mano"]["pulgar"])
        self.t0, self.t1 = float(r["t"][0]), float(r["t"][-1])

    def poner(self, t):
        r, m, d = self.reg, self.m, self.d
        i = int(np.clip(np.searchsorted(r["t"], t), 0, len(r["t"]) - 1))
        for j, lado in enumerate(C.LADOS):
            d.qpos[self.brazo[lado]] = r["q_med"][i, 7 * j:7 * j + 7]
        k = int(np.clip(np.searchsorted(r["dedos_t"], t), 0, len(r["dedos_t"]) - 1))
        a = r["dedos_q"][k]
        for j, lado in enumerate(sorted(MANOS.ANCHO)):          # "der", "izq": el orden del registro
            regs = [1000.0 * (1.0 - a[4 * j + f] / MANOS.DOF[f][1]) for f in range(4)]
            MANOS.poner(m, d, lado, regs + self.pulgar)
        h = r["teclas_h"][int(np.clip(np.searchsorted(r["teclas_t"], t), 0, len(r["teclas_t"]) - 1))]
        d.qpos[self.bisagra] = np.clip(h / self.largo, 0.0, None)
        mujoco.mj_kinematics(m, d)

    def comprobar(self):
        """Contactos dedo-tecla en cada instante: cuánto se mete cada dedo en una tecla (que en la
        física no ocurre más allá de la blandura del contacto) y si un dedo toca dos teclas a la vez."""
        m, d = self.m, self.d
        pen = {}
        dobles = {}
        for t in np.arange(self.t0, self.t1, 0.004):
            self.poner(t)
            mujoco.mj_collision(m, d)
            toca = {}
            for c in d.contact[:d.ncon]:
                b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
                if "tecla_" not in b1 + b2:
                    continue
                dedo, tecla = (b1, b2) if "tecla_" in b2 else (b2, b1)
                if not any(f in dedo for f in MANOS.DEDOS):
                    continue
                pen[dedo] = max(pen.get(dedo, 0.0), -c.dist)
                if -c.dist > 0.0005:
                    toca.setdefault(dedo, set()).add(int(tecla.split("_")[1]))
            for dedo, ts in toca.items():
                if len(ts) > 1:
                    dobles.setdefault(dedo, []).append((round(float(t), 2), sorted(ts)))
        print("se mete en la tecla (máx, mm):")
        for dedo in sorted(pen):
            print(f"   {dedo:18s} {1000 * pen[dedo]:5.1f}")
        print("un dedo tocando dos teclas a la vez (> 0.5 mm):", "ninguno" if not dobles else "")
        for dedo, v in dobles.items():
            print(f"   {dedo}: {len(v)} instantes, p. ej. t={v[0][0]} s teclas {[nombre(x) for x in v[0][1]]}")

    def ver(self, lento=1.0, sonido=True):
        import mujoco.viewer
        altavoz = None
        if sonido:
            from pianista.altavoz import Altavoz
            altavoz = Altavoz(self.tk.midis)
        notas = sorted(((float(n["t_ini"]), int(n["midi"])) for n in self.notas))
        self.poner(self.t0)
        with mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False) as vw:
            with vw.lock():
                vw.cam.lookat[:] = [0.42, 0.0, 0.74]
                vw.cam.distance, vw.cam.azimuth, vw.cam.elevation = 1.1, 200.0, -40.0
            print(f"repitiendo {self.t1 - self.t0:.0f} s{f' (x{lento} más lento)' if lento != 1 else ''}... (cierra la ventana para salir)")
            inicio = time.monotonic()
            j = 0
            while vw.is_running():
                t = self.t0 + (time.monotonic() - inicio) / lento
                if t > self.t1 + 1.0:
                    break
                with vw.lock():
                    self.poner(min(t, self.t1))
                while j < len(notas) and notas[j][0] <= t:
                    if altavoz and lento == 1.0:
                        altavoz.sonar(notas[j][1])
                    j += 1
                vw.sync()
                time.sleep(1 / 60)
        if altavoz:
            altavoz.cerrar()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tirada")
    ap.add_argument("--lento", type=float, default=1.0, help="factor de cámara lenta (con sonido solo a 1)")
    ap.add_argument("--sin-sonido", action="store_true")
    ap.add_argument("--comprobar", action="store_true", help="sin visor: dedos dentro de las teclas y teclas dobles")
    a = ap.parse_args()
    r = Repeticion(a.tirada)
    if a.comprobar:
        r.comprobar()
    else:
        r.ver(a.lento, not a.sin_sonido)
        # al destruir el visor (glfw) en la salida normal de Python a veces revienta (segfault /
        # "corrupted double-linked list"); la repetición ya terminó, así que se sale sin limpieza.
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
