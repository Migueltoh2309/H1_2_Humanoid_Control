"""SECUENCIA 2: localizar el teclado con la D435 y ORIENTAR el cuerpo hacia él (giro de cintura).

Después de la secuencia 1 (pianista/arranque.py: sentado, derecho, sin arnés, brazos en el reposo):

  1. LOCALIZAR (pianista/vision.py): pose del teclado en torso_link con la profundidad de IR1;
  2. ORIENTAR: el plan es muy sensible al lateral (Noche de paz solo se puede tocar con el teclado
     entre -2 y -1 cm de lo nominal: la melodía está en la línea media, donde ningún brazo llega
     sobrado; distancia +-4 cm y altura +-3 cm sí caben). El robot gira la CINTURA (torso_joint,
     guiñada) hasta que la línea media del torso apunte al punto de referencia del teclado (el de
     la línea media nominal, en el punto de toque). Antes de moverse comprueba con el
     planificador (girando el marco medido, sin mover nada) que la pieza se puede tocar con ese
     giro; si no, prueba giros cercanos;
  3. gira (cuerpo_sentado.girar_cintura) y VUELVE A LOCALIZAR: la cámara va en el torso y gira con
     él. Lazo visual: si queda error lateral en el punto de referencia (> tol), corrige otra vez;
  4. el marco de la última localización es el del plan.

Sin control de cuerpo propio (modo `interno`) solo localiza.
"""
import math
import time

import numpy as np

from .plan import Planificador
from .vision import LocalizadorTeclado


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def girado(marco, psi):
    """El marco (Rk, tk) visto desde el torso girado `psi` (cintura) alrededor de su eje z."""
    Rk, tk = marco
    R = _rz(-psi)
    return R @ Rk, R @ tk


class Orientador:
    def __init__(self, cfg, T_torso_cam, fuente, cuerpo=None, log=print):
        self.cfg, self.fuente, self.cuerpo, self.log = cfg, fuente, cuerpo, log
        self.loc = LocalizadorTeclado(cfg["teclado"], T_torso_cam)
        o = cfg.get("orientar", {})
        self.n_fot = int(o.get("fotogramas", 5))
        self.tol = float(o.get("tol_lateral", 0.002))
        self.giro_max = math.radians(float(o.get("giro_max_deg", 12.0)))
        self.busqueda = [math.radians(x) for x in o.get("busqueda_deg", [0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0])]
        tc = cfg["teclado"]
        self.p_ref = np.array([tc["x_frente"] + cfg["mano"]["toque"], 0.0, tc["z_teclas"]])

    def localizar(self):
        fs = []
        for _ in range(self.n_fot):
            f = self.fuente.fotograma(timeout=5.0, despues_de=time.monotonic())
            if f is None:
                raise RuntimeError("la D435 no da imagen")
            fs.append(f)
        r = self.loc(fs)
        if r["confianza_lateral"] < 0.05:
            raise RuntimeError("no se sabe qué tecla es cuál (patrón de negras ambiguo)")
        return r

    def angulo_ref(self, marco):
        """Ángulo (rad, en planta) del punto de referencia del teclado visto desde el torso."""
        p = marco[0] @ self.p_ref + marco[1]
        return math.atan2(p[1], p[0]), float(np.hypot(p[0], p[1]))

    def tocable(self, marco, partitura, una_mano=None):
        try:
            Planificador(self.cfg, marco=marco).planificar(partitura, una_mano=una_mano)
            return True
        except ValueError:
            return False

    def __call__(self, partitura, una_mano=None):
        """-> (marco, informe)."""
        log = self.log
        r = self.localizar()
        marco = (r["Rk"], r["tk"])
        a, dist = self.angulo_ref(marco)
        inf = {"inicial": {k: round(float(r[k]), 4) for k in ("x_frente", "y_do4", "z_teclas", "guinada_deg")},
               "lateral_inicial_mm": round(1000 * dist * math.sin(a), 1), "giros": []}
        log(f"[2.1] teclado visto: Do4 en x {r['x_frente']:.3f} y {r['y_do4']:+.3f} z {r['z_teclas']:.3f}, guiñada "
            f"{r['guinada_deg']:+.2f} grados; el punto de referencia está {1000 * dist * math.sin(a):+.1f} mm de la línea media")
        if self.cuerpo is None:
            ok = self.tocable(marco, partitura, una_mano)
            log(f"[2.2] sin control de cuerpo (modo interno): no se orienta; la pieza {'SÍ' if ok else 'NO'} se puede tocar")
            inf["tocable"] = ok
            return marco, r, inf
        # ---- elegir el giro: el geométrico y, si no se puede tocar, los de alrededor (sin mover nada)
        q0 = self.cuerpo.cintura()
        delta = None
        for d in [0.0] + self.busqueda:
            psi = a - d
            if abs(q0 + psi) > self.giro_max:
                continue
            if self.tocable(girado(marco, psi), partitura, una_mano):
                delta = d
                break
        if delta is None:
            raise RuntimeError("ningún giro de cintura deja la pieza tocable: hay que acercar el robot o el teclado")
        log(f"[2.2] la pieza se puede tocar girando la cintura {math.degrees(a - delta):+.2f} grados"
            + (f" (no apuntando justo al centro: {math.degrees(delta):+.1f} grados)" if delta else ""))
        # ---- girar y volver a mirar (lazo visual), hasta que el error lateral sea < tol
        for it in range(4):
            corr = a - delta
            if abs(corr) * dist < self.tol:
                break
            obj = self.cuerpo.cintura() + corr
            self.cuerpo.girar_cintura(obj)
            r = self.localizar()
            marco = (r["Rk"], r["tk"])
            a, dist = self.angulo_ref(marco)
            inf["giros"].append({"cintura_deg": round(math.degrees(self.cuerpo.cintura()), 3),
                                 "error_lateral_mm": round(1000 * dist * math.sin(a - delta), 2)})
            log(f"[2.3] cintura a {math.degrees(self.cuerpo.cintura()):+.2f} grados; la cámara ve el punto de referencia a "
                f"{1000 * dist * math.sin(a - delta):+.1f} mm de donde se quería")
        inf["cintura_deg"] = round(math.degrees(self.cuerpo.cintura()), 3)
        inf["final"] = {k: round(float(r[k]), 4) for k in ("x_frente", "y_do4", "z_teclas", "guinada_deg")}
        return marco, r, inf
