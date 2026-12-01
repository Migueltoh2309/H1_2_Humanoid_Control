"""PLAN de la pieza: de la digitación a trayectorias de brazo (rt/arm_sdk) y órdenes de dedo
(ANGLE_SET de la Inspire), todo con su instante. Se calcula entero ANTES de tocar.

  * pose de una posición p de la mano: IK (cinemática de la tesis, marco del torso) con la muñeca
    en la orientación de tocar y las yemas de los dedos centrales (k = 1, 2) sobre el punto de
    toque de sus blancas, `flotar` por encima;
  * cambio de posición: mínima sacudida en ARTICULARES entre las dos poses, más una subida
    (`elevar_cambio` a mitad de camino; la IK en cada muestra saltaba de rama); se programa lo más tarde
    posible (justo antes de la nota que lo pide) y la nota anterior se suelta antes si hace falta;
  * dedo: pulsar = consigna a la que la yema baja `flotar + recorrido + pulsar_extra` (tabla de
    config/dedos.yaml); FORCE_SET limita la fuerza contra el fondo de la tecla. Se ordena
    `anticipo_pulsar` antes de la nota y se suelta `anticipo_soltar` antes de su final.
"""
from dataclasses import dataclass

import numpy as np

from . import config as CF
from .digitacion import digitar, t_cambio
from .teclado import Teclado, blanca_a_midi, es_media

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402


def minima_sacudida(x):
    x = np.clip(x, 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


@dataclass
class OrdenDedo:
    t: float
    lado: str
    reg: int          # registro Inspire 0..3 (meñique, anular, medio, índice)
    valor: int
    nota: int         # midi (para el registro)
    pulsa: bool


class Planificador:
    def __init__(self, cfg=None, dedos=None, marco=None, ajuste=None):
        """Todo se plantea en el MARCO DEL TECLADO = el marco del torso NOMINAL de config/piano.yaml
        (teclas horizontales, el robot sentado derecho). `marco` = (Rk, tk): de ese marco al
        torso_link de verdad, p_torso = Rk p + tk (sim: la pelvis asentada, que se inclina ~3.6
        grados hacia atrás; robot: la calibración). La IK se resuelve en el torso.
        `ajuste` = {lado: (dx, dy, dz)} (m, marco del teclado): lo medido de cada mano sobre el
        teclado (pianista/medir_mano.py), sumado a todos sus objetivos."""
        self.cfg = cfg or CF.leer()
        self.dedos = dedos or CF.dedos()
        self.tk = Teclado(self.cfg["teclado"])
        self.Rk, self.tk_ = (np.eye(3), np.zeros(3)) if marco is None else (np.asarray(marco[0], float),
                                                                            np.asarray(marco[1], float))
        mano = self.cfg["mano"]
        # orientación de la muñeca en el marco del teclado (para la tabla de dedos) y en el torso
        self.R = {lado: C.rotacion_agarre(lado, "arriba", mano["elevacion"],
                                          (-1 if lado == "izq" else 1) * mano["azimut_dentro"])
                  for lado in C.LADOS}
        self.R_torso = {lado: self.Rk @ R for lado, R in self.R.items()}
        # azimut de la muñeca por posición: el nominal y, si la IK no llega, estos de más (grados).
        # Con el teclado girado respecto del torso (o la cintura girada hacia él) la muñeca tiene
        # que girar con el teclado y cerca de la línea media no llega; el azimut no tiene que ser
        # exacto (el lateral de cada dedo se centra igual, pose_dedo)
        self.az_alt = [float(x) for x in mano.get("azimut_alternativas", [])]
        # negras: la yema apoya `toque_negra` detrás del canto de la negra; la mano se adelanta esto
        tc = self.cfg["teclado"]
        self.toque_negra = float(mano.get("toque_negra", 0.025))
        self.adelante = (tc["largo_blanca"] - tc["largo_negra"]) + self.toque_negra - float(mano["toque"])
        self._az = {}
        self.ajuste = {lado: np.zeros(3) for lado in C.LADOS}
        for lado, v in (ajuste or {}).items():
            self.ajuste[lado] = np.asarray(v, float)
        # límites de la IK = los del bloque BRAZO (URDF con margen): si la IK deja una junta en el
        # tope, el BRAZO la recorta y las yemas se corren (5-8 mm con la muñeca en cabeceo 0.46)
        # y en el hombro, además, una reserva para la compensación de gravedad (consigna = q + g/kp
        # + lazo): con la RH56 (0.84 kg) el alabeo derecho cerca del centro se quedaba sin sitio
        # para compensar, el BRAZO lo recortaba y el brazo caía ~18 mrad (la mano, 5 mm de lado)
        mg = np.full(7, float(self.cfg["brazo"]["margen_limites"]) + 0.005)
        mg[:3] += float(self.cfg["brazo"].get("reserva_hombro", 0.0))
        self.lim = {}
        for lado in C.LADOS:
            lo, hi = C.limites(lado)
            self.lim[lado] = (lo + mg, hi - mg)
        self.regs = {lado: list(mano["dedos"][lado]) for lado in C.LADOS}   # k -> registro
        self._pose = {}
        self._q_prev = {lado: None for lado in C.LADOS}
        self.pulsar = {lado: [self._registro_pulsar(lado, r) for r in range(4)] for lado in C.LADOS}

    # ------------------------------------------------------------ geometría
    def yema(self, lado, reg, valor=1000):
        """Yema del dedo (registro `reg`) en el marco de la muñeca, interpolada en la tabla."""
        d = self.dedos[lado]
        regs = np.array(d["registros"], float)
        Y = np.array(d["yemas"][reg], float)
        orden = np.argsort(regs)
        return np.array([np.interp(valor, regs[orden], Y[orden, i]) for i in range(3)])

    def _registro_pulsar(self, lado, reg):
        mano, tc = self.cfg["mano"], self.cfg["teclado"]
        bajar = mano["flotar"] + tc["recorrido"] + mano["pulsar_extra"]
        z0 = (self.R[lado] @ self.yema(lado, reg))[2]
        for v in range(1000, 0, -5):
            if z0 - (self.R[lado] @ self.yema(lado, reg, v))[2] >= bajar:
                return v
        raise ValueError("la tabla de dedos no llega a bajar lo pedido")

    def R_de(self, lado, p):
        """Orientación de la muñeca en la posición p (marco del teclado)."""
        mano = self.cfg["mano"]
        az = (-1 if lado == "izq" else 1) * mano["azimut_dentro"] + self._az.get((lado, p), 0.0)
        return C.rotacion_agarre(lado, "arriba", mano["elevacion"], az)

    def punto(self, s):
        """Donde apoya la yema de un dedo en la posición s (en blancas): entera, el punto de toque de la
        blanca; media, el de la negra (adelantado y 12 mm más alto), haya negra o no (Mi-Fa, Si-Do)."""
        tc = self.cfg["teclado"]
        if not es_media(s):
            return self.tk.contacto(blanca_a_midi(int(round(s))), self.cfg["mano"]["toque"])
        return np.array([tc["x_frente"] + tc["largo_blanca"] - tc["largo_negra"] + self.toque_negra,
                         self.tk.y_blanca(s), tc["z_teclas"] + tc["alto_negra"]])

    def objetivo(self, lado, p):
        """(punto de la muñeca-referencia, offset en la muñeca) de la posición p.

        Fondo y altura: el punto medio de las yemas k=1,2 sobre el punto medio de sus teclas. De
        lado: la media de las 4 yemas sobre la media de las 4 teclas (mínimos cuadrados: reparte
        el error si el paso entre yemas no es uniforme, como en la RH56)."""
        mano = self.cfg["mano"]
        r1, r2 = self.regs[lado][1], self.regs[lado][2]
        off12 = 0.5 * (self.yema(lado, r1) + self.yema(lado, r2))
        off = np.mean([self.yema(lado, r) for r in self.regs[lado]], axis=0)
        c1, c2 = self.punto(p + 1), self.punto(p + 2)
        meta = 0.5 * (c1 + c2) + np.array([0, 0, mano["flotar"]])   # = media de las 4 teclas de lado
        d = self.R_de(lado, p) @ (off - off12)                         # en el marco del teclado
        meta = meta + np.array([d[0], 0.0, d[2]]) + self.ajuste[lado]
        return meta, off

    def al_torso(self, p):
        return self.Rk @ np.asarray(p, float) + self.tk_

    def pose(self, lado, p, dz=0.0, q0=None):
        if (lado, p) not in self._az:                 # elegir el azimut de esta posición (con dz = 0)
            for extra in [0.0] + self.az_alt:
                self._az[(lado, p)] = extra
                if self._pose_az(lado, p, 0.0)[3]:
                    break
                for k in [k for k in self._pose if k[0] == lado and k[1] == p]:
                    del self._pose[k]
            else:
                self._az[(lado, p)] = 0.0
        return self._pose_az(lado, p, dz, q0)

    def _pose_az(self, lado, p, dz=0.0, q0=None):
        clave = (lado, p, round(dz, 4))
        if clave in self._pose and q0 is None:
            return self._pose[clave]
        meta, off = self.objetivo(lado, p)
        semillas = [q0] if q0 is not None else []
        semillas += [s for s in (self._q_prev[lado], C.postura_inicial(lado),
                                 np.array([-0.3, 0.3 * (1 if lado == "izq" else -1), 0, 1.2, 0, 0, 0])) if s is not None]
        mejor = None
        for s in semillas:
            q, ep, eo, ok = C.ik(lado, self.al_torso(meta + [0, 0, dz]), self.Rk @ self.R_de(lado, p), q0=s, off=off, iters=300,
                                 lim=self.lim[lado],
                                 tol_pos=0.001, tol_ori_deg=1.0)
            if mejor is None or ep + 0.01 * eo < mejor[1] + 0.01 * mejor[2]:
                mejor = (q, ep, eo, ok)
            if ok:
                break
        # de lado, minimax con la pose resuelta (la IK no siempre da la orientación exacta): se
        # corre la mano para que el peor dedo quede lo más centrado posible en su tecla
        for _ in range(2):
            e = self._errores(lado, p, mejor[0])
            corr = 0.5 * (max(e) + min(e))
            if abs(corr) < 2e-4:
                break
            meta = meta - np.array([0.0, corr, 0.0])
            q, ep, eo, ok = C.ik(lado, self.al_torso(meta + [0, 0, dz]), self.Rk @ self.R_de(lado, p), q0=mejor[0], off=off,
                                 iters=300, lim=self.lim[lado], tol_pos=0.0002, tol_ori_deg=1.0)
            if not ok:
                break
            mejor = (q, ep, eo, ok)
        if q0 is None:
            self._pose[clave] = mejor
            if mejor[3]:
                self._q_prev[lado] = mejor[0]
        return mejor

    def pose_dedo(self, lado, p, k):
        """Pose de la posición p corrida de lado para que el dedo k quede centrado en su tecla
        (las yemas de la RH56 no tienen el paso de las teclas: ±3 mm en la pose de la posición)."""
        clave = (lado, p, "dedo", k)
        if clave not in self._pose:
            base = self.pose(lado, p)
            e = self._errores(lado, p, base[0])[k]
            meta, off = self.objetivo(lado, p)
            q = base[0]
            for _ in range(3):
                meta = meta - np.array([0.0, e, 0.0])
                q1, ep, eo, ok = C.ik(lado, self.al_torso(meta), self.Rk @ self.R_de(lado, p), q0=q, off=off, iters=200,
                                      lim=self.lim[lado], tol_pos=0.0002, tol_ori_deg=1.0)
                if not ok:
                    break
                q = q1
                e = self._errores(lado, p, q)[k]
                if abs(e) < 3e-4:
                    break
            self._pose[clave] = (q, base[1], base[2], base[3])
        return self._pose[clave]

    def alcanzable(self, lado, p):
        return bool(self.pose(lado, p)[3])

    def error_dedos(self, lado, p):
        """Error lateral (mm) de cada yema respecto del centro de su tecla, en la pose de p."""
        return [1000 * e for e in self._errores(lado, p, self.pose(lado, p)[0])]

    def _errores(self, lado, p, q):
        T = C.fk(lado, q)
        out = []
        for k in range(4):
            y = T[:3, 3] + T[:3, :3] @ self.yema(lado, self.regs[lado][k])
            y = self.Rk.T @ (y - self.tk_)
            # la yema de verdad está donde el modelo menos el ajuste medido (ajuste = -error de la mano)
            out.append(float(y[1] - self.ajuste[lado][1] - self.tk.y_blanca(p + k)))
        return out

    # ------------------------------------------------------------ plan completo
    def planificar(self, partitura, hz=100.0, una_mano=None):
        ti = self.cfg["tiempos"]
        dig = digitar(partitura, ti, self.tk.paso_blanca, self.alcanzable, una_mano=una_mano, adelante=self.adelante)
        ordenes = []
        movimientos = {lado: [] for lado in C.LADOS}     # (t_ini, t_fin, p_de, p_a)
        pulsaciones = {lado: [] for lado in C.LADOS}     # (t_on, t_off, p, k)
        p_ini = {}
        for lado in C.LADOS:
            a = dig.de(lado)
            if not a:
                continue
            p_ini[lado] = a[0].p
            for i, x in enumerate(a):
                sig = a[i + 1] if i + 1 < len(a) else None
                t_on = x.t - ti["anticipo_pulsar"]
                t_off = x.t + max(ti["nota_min"], x.dur * ti["articulacion"]) - ti["anticipo_soltar"]
                if sig is not None and sig.p != x.p:
                    T = t_cambio(sig.p - x.p, ti, self.tk.paso_blanca,
                                 self.adelante if es_media(sig.p) != es_media(x.p) else 0.0)
                    # el brazo llega con retraso (kp): se termina `asentar` antes de pulsar si cabe
                    # (apartarse, `fantasma`: llegar antes de que la otra mano empiece a pulsar)
                    pronto = x.t if x.fantasma else \
                        x.t + max(ti["nota_min"], x.dur * ti["articulacion"] * ti["recorte_max"]) + ti["anticipo_soltar"]
                    holgura = (sig.t - ti["anticipo_pulsar"]) - pronto - T
                    asentar = float(np.clip(holgura, 0.02, ti["asentar"]))
                    t_fin = sig.t - ti["anticipo_pulsar"] - asentar
                    t_ini = t_fin - T
                    t_off = min(t_off, t_ini - ti["anticipo_soltar"])
                    movimientos[lado].append((t_ini, t_fin, x.p, sig.p))
                elif sig is not None and sig.midi == x.midi:
                    # la misma tecla otra vez: el dedo tiene que subir antes. La consigna de la
                    # Inspire es una rampa a SPEED_SET desde la consigna anterior (no desde donde
                    # paró el dedo contra la tecla): subir y volver a bajar ~0.15 s
                    t_off = min(t_off, sig.t - ti["anticipo_pulsar"] - ti["t_repetir"])
                if x.fantasma:
                    continue
                t_off = max(t_off, t_on + 0.06)
                reg = self.regs[lado][x.k]
                ordenes.append(OrdenDedo(t_on, lado, reg, self.pulsar[lado][reg], x.midi, True))
                ordenes.append(OrdenDedo(t_off, lado, reg, int(self.cfg["mano"]["abierto"]), x.midi, False))
                pulsaciones[lado].append((t_on, t_off, x.p, x.k))
        ordenes.sort(key=lambda o: o.t)
        t_fin = partitura.duracion + 0.5
        tiempos = np.arange(0.0, t_fin, 1.0 / hz)
        tray = {}
        for lado in C.LADOS:
            if lado not in p_ini:
                continue
            Q = np.empty((len(tiempos), 7))
            p_act = p_ini[lado]
            q_prev = self.pose(lado, p_act)[0]
            movs = movimientos[lado]
            j = 0
            for n, t in enumerate(tiempos):
                while j < len(movs) and t >= movs[j][1]:
                    p_act = movs[j][3]
                    j += 1
                if j < len(movs) and movs[j][0] <= t < movs[j][1]:
                    # en articulares (las dos poses de la IK, sin saltos de rama), con la subida
                    # como la diferencia articular hasta la pose elevada `elevar_cambio`
                    t0, t1, pa, pb = movs[j]
                    s = float(minima_sacudida((t - t0) / (t1 - t0)))
                    qa, qb = self.pose(lado, pa)[0], self.pose(lado, pb)[0]
                    sube = 0.5 * ((self.pose(lado, pa, dz=ti["elevar_cambio"])[0] - qa) +
                                  (self.pose(lado, pb, dz=ti["elevar_cambio"])[0] - qb))
                    q = qa + s * (qb - qa) + 4 * s * (1 - s) * sube
                else:
                    q = self.pose(lado, p_act)[0]
                Q[n] = q
                q_prev = q
            if ti.get("centrar_dedo", True):
                Q += self._correccion_dedo(lado, tiempos, pulsaciones[lado], ti)
            tray[lado] = Q
        v = {lado: float(np.max(np.abs(np.diff(Q, axis=0))) * hz) if len(Q) > 1 else 0.0 for lado, Q in tray.items()}
        return Plan(dig, ordenes, tiempos, tray, movimientos, p_ini, v,
                    {lado: tray[lado][0].copy() for lado in p_ini})

    def _correccion_dedo(self, lado, tiempos, puls, ti):
        """Δq(t) que centra en su tecla el dedo de cada pulsación: de la corrección de la nota
        anterior a la de la siguiente con mínima sacudida, después de soltar la anterior (si
        cabe) y `asentar_dedo` antes de pulsar."""
        D = np.zeros((len(tiempos), 7))
        if not puls:
            return D
        delta = [self.pose_dedo(lado, p, k)[0] - self.pose(lado, p)[0] for _, _, p, k in puls]
        D[:] = delta[0]
        antes = float(ti.get("asentar_dedo", 0.04))
        for i in range(1, len(puls)):
            t_b = puls[i][0] - antes
            t_a = max(puls[i - 1][1], t_b - 0.20)
            if t_b - t_a < 0.06:
                t_a = t_b - 0.06
            s = np.clip((tiempos - t_a) / (t_b - t_a), 0.0, 1.0)
            s = s * s * s * (10 - 15 * s + 6 * s * s)
            m = tiempos >= t_a
            D[m] = delta[i - 1] + s[m, None] * (delta[i] - delta[i - 1])
        return D


@dataclass
class Plan:
    digitacion: object
    ordenes: list
    tiempos: np.ndarray
    tray: dict            # lado -> (N, 7)
    movimientos: dict
    p_ini: dict
    v_max: dict           # rad/s por brazo
    q_ini: dict

    def q_en(self, lado, t):
        Q = self.tray[lado]
        i = int(np.clip(np.searchsorted(self.tiempos, t), 0, len(Q) - 1))
        return Q[i]
