"""SECUENCIA 3: MEDIR LA MANO sobre el teclado y corregir (lazo cerrado antes de tocar).

La secuencia 2 dice dónde está el TECLADO; esta, dónde quedan de verdad los DEDOS cuando el plan
los pone sobre sus teclas. El modelo del brazo (cinemática de la tesis + tabla de yemas de
config/dedos.yaml) no es el robot: la mano montada unos mm o grados distinta, holguras, cómo cede
el brazo... y medio dedo de error lateral (8-12 mm) ya pulsa la tecla vecina.

  1. LATERAL con la D435 (mano sobre su primera posición, flotando): en la MISMA imagen se vuelve a
     localizar el teclado (el cuerpo puede haberse movido) y se toma lo que sobresale 3.5-40 mm por
     encima de las blancas en la franja delantera (donde no hay negras): los dedos. Su perfil a lo
     largo del teclado se correlaciona con los 4 dedos donde el PLAN cree que están (cinemática con
     las juntas medidas + tabla de yemas), +-25 mm: el desplazamiento = error lateral de la mano;
  2. ALTURA por TOQUE: un dedo baja despacio (SPEED_SET bajo) sobre su tecla hasta que el táctil de
     la yema (RH56DFTP) pasa del umbral, ANTES de que la tecla se mueva (la precarga del muelle la
     sujeta: en el sim el táctil sube a ~35 con la tecla quieta y la tecla no se mueve hasta ~190).
     Con el ángulo del dedo en ese instante, la yema según el modelo está en H; la tecla de verdad,
     en H + error del modelo. Así no hace falta saber ni el error del modelo ni el de altura de la
     cámara: la consigna de flotar pasa a ser H + flotar;
  3. AJUSTE de cada mano en el marco del teclado (0, -error lateral, H - altura de las teclas):
     el plan lo suma a todos sus objetivos (Planificador(ajuste=...)), se replanifica y se vuelve a
     medir para ver lo que queda.
"""
import math
import time

import numpy as np

from .vision import LocalizadorTeclado, nube

SPEED_SET = 1522
NOMBRE_TACTIL = ["menique", "anular", "medio", "indice"]       # por registro 0..3


class MedidorMano:
    def __init__(self, cfg, T_torso_cam, fuente, log=print):
        self.cfg, self.fuente, self.log = cfg, fuente, log
        self.T = np.asarray(T_torso_cam, float)
        self.loc = LocalizadorTeclado(cfg["teclado"], T_torso_cam)
        m = cfg.get("medir_mano", {})
        self.n_fot = int(m.get("fotogramas", 5))
        self.ancho = float(m.get("ancho_dedo", 0.017))
        self.busqueda = float(m.get("busqueda", 0.025))
        self.h = (float(m.get("alto_min", 0.0035)), float(m.get("alto_max", 0.040)))
        self.v_toque = int(m.get("velocidad_toque", 40))
        self.umbral = float(m.get("umbral_tactil", 25.0))

    # ------------------------------------------------------------ 1. lateral con la cámara
    def fotogramas(self):
        fs = []
        for _ in range(self.n_fot):
            f = self.fuente.fotograma(timeout=5.0, despues_de=time.monotonic())
            if f is None:
                raise RuntimeError("la D435 no da imagen")
            fs.append(f)
        return fs

    def lateral(self, pl, q, posiciones):
        """{lado: error lateral (m: + = la mano real está hacia +y del teclado)} y el marco medido
        en la misma imagen. `pl`: Planificador (tabla de yemas); `q`: 27 juntas medidas;
        `posiciones`: {lado: p} donde está cada mano."""
        from manip import cinematica as C
        from manip.robot_io import INDICES
        fs = self.fotogramas()
        # el teclado ya está localizado (secuencia 2: el marco de `pl`): se vuelve a medir en ESTA imagen,
        # buscando el patrón de negras solo a +-1 cm de ahí (las manos tapan teclas)
        # y sin contar donde están las manos (por el modelo; +-5 cm alrededor de las yemas)
        excluir = []
        for lado in posiciones:
            T = C.fk(lado, q[INDICES[lado]])
            ys = [(pl.Rk.T @ (T[:3, 3] + T[:3, :3] @ pl.yema(lado, pl.regs[lado][k]) - pl.tk_))[1] for k in range(4)]
            excluir.append((min(ys) - 0.05, max(ys) + 0.05))
        r = self.loc(fs, cerca=pl.Rk @ self.loc.c_nom + pl.tk_, excluir=excluir)
        Rk, tk = r["Rk"], r["tk"]
        from .vision import fusionar
        P, _, _ = nube(fusionar(fs), fs[-1].K_prof, self.T)
        Q = (P - tk) @ Rk                                # marco nominal del teclado
        tc = self.cfg["teclado"]
        alto = Q[:, 2] - tc["z_teclas"]
        sel = (Q[:, 0] > tc["x_frente"] - 0.005) & (Q[:, 0] < tc["x_frente"] + 0.05) & \
              (alto > self.h[0]) & (alto < self.h[1])
        out = {}
        for lado, p in posiciones.items():
            T = C.fk(lado, q[INDICES[lado]])
            ys = np.array([(Rk.T @ (T[:3, 3] + T[:3, :3] @ pl.yema(lado, pl.regs[lado][k]) - tk))[1] for k in range(4)])
            lo, hi = ys.min() - 0.045, ys.max() + 0.045
            s = sel & (Q[:, 1] > lo) & (Q[:, 1] < hi)
            paso = 0.0005
            eje = np.arange(lo, hi, paso)
            hist, _ = np.histogram(Q[s, 1], bins=np.append(eje, eje[-1] + paso))
            occ = (hist > 0).astype(float)
            ds = np.arange(-self.busqueda, self.busqueda + 1e-9, paso)
            punt = np.empty(len(ds))
            for i, d in enumerate(ds):
                mod = np.zeros(len(eje))
                for y in ys:
                    mod[np.abs(eje - (y + d)) <= 0.5 * self.ancho] = 1.0
                punt[i] = np.sum(occ * mod) - 0.5 * np.sum(occ * (1 - mod)) - 0.5 * np.sum((1 - occ) * mod)
            i0 = int(np.argmax(punt))
            d = ds[i0]
            if 0 < i0 < len(ds) - 1:
                y1, y2, y3 = punt[i0 - 1], punt[i0], punt[i0 + 1]
                den = y1 - 2 * y2 + y3
                if den < 0:
                    d += 0.5 * (y1 - y3) / den * paso
            cubre = float(occ.mean())
            teclas = np.array([pl.tk.y_blanca(p + k) for k in range(4)])
            out[lado] = {"error_lateral": float(d), "puntos": int(s.sum()), "ocupacion": round(cubre, 3),
                         # dónde quedan los dedos DE VERDAD respecto del centro de sus teclas (media)
                         "residuo_teclas": float(np.mean(ys + d - teclas)),
                         "en_borde": bool(i0 in (0, len(ds) - 1))}
        return out, (Rk, tk), r

    # ------------------------------------------------------------ 2. altura por toque
    def toque(self, mano, pl, lado, p, q, marco, k=1, abierto=1000, velocidad_normal=700, pulgar=(0, 1000)):
        """Baja el dedo k (0..3, de grave a agudo) despacio sobre su tecla hasta el contacto (táctil).
        -> altura H de la yema según el modelo en el contacto (marco del teclado) y detalles."""
        from manip import cinematica as C
        from manip.robot_io import INDICES
        reg = pl.regs[lado][k]
        dn = NOMBRE_TACTIL[reg]
        base = [abierto] * 4 + list(pulgar)
        mano._escribir(SPEED_SET, [velocidad_normal] * 6)
        mano.mover(base)
        t0 = time.monotonic()
        while mano.angulos()[reg] < abierto - 10 and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        time.sleep(0.2)
        mano.tactil_reposo((dn,))
        mano._escribir(SPEED_SET, [self.v_toque] * 6)
        cmd = list(base)
        cmd[reg] = pl.pulsar[lado][k]
        mano.mover(cmd)
        t0, ang, tac = time.monotonic(), None, 0.0
        while time.monotonic() - t0 < 8.0:
            a = float(mano.angulos()[reg])
            tac = mano.tactil(dn)
            if tac > self.umbral:
                ang = a
                break
            time.sleep(0.005)
        mano._escribir(SPEED_SET, [velocidad_normal] * 6)
        mano.mover(base)                                  # arriba enseguida
        time.sleep(0.4)
        if ang is None:
            raise RuntimeError(f"toque {lado}: el dedo no llegó a tocar la tecla")
        Rk, tk = marco
        T = C.fk(lado, q[INDICES[lado]])
        y = T[:3, 3] + T[:3, :3] @ pl.yema(lado, reg, ang)
        H = float((Rk.T @ (y - tk))[2])
        return H, {"registro": int(reg), "angulo_contacto": ang, "tactil": round(tac, 1)}
