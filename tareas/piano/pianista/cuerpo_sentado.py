"""Bloque CUERPO SENTADO: el H1-2 en MODO DEBUG (L2+R2) sentado en el banco, con los comandos del
robot. La FSM de Unitree no tiene "sentado": en debug nadie sostiene el cuerpo y lo hace este bloque.

  * publica rt/lowcmd de CUERPO ENTERO (unitree_hg LowCmd_: 27 motores, mode 1, q dq kp kd tau,
    mode_machine del rt/lowstate, CRC) a `hz` (500), en SU PROPIO PROCESO (el plan y el oído no
    le quitan el GIL), y lee rt/lowstate (encoders + IMU del torso);
  * piernas y cintura: pianista/postura.py (postura sentado, compensación de gravedad del cuerpo
    de arriba con el modelo y lazo de la IMU en el cabeceo, por las caderas);
  * brazos y cintura: recibe el MISMO LowCmd_ de rt/arm_sdk que el bloque BRAZO publica (peso en
    motor_cmd[27].q) y lo mezcla con su postura de reposo, como el control de Unitree en FSM 201
    (si deja de llegar 0.5 s, el peso cae a 0 en 1 s). Brazo, Mano y el plan no cambian;
  * cortes (como manip/cuerpo.py): sin rt/lowstate nuevo `t_sin_estado` s, o el torso inclinado
    más de `inclinacion_corte_deg` -> AMORTIGUAR: rigidez y par a 0 en rampa, solo kd.

Fases: ESPERA (nadie publica: el firmware amortigua) -> POSTURA (mínima sacudida de lo medido a
la postura sentado; la gravedad entra en rampa; los brazos QUIETOS donde están) -> SENTADO (el lazo
de la IMU entra en `rampa_imu` s) ; AMORTIGUADO ; PARADO.
Brazos (`subir_brazos()`, ya sentado y con el arnés flojo): de lo medido (colgando) al reposo por
los puntos de paso de config (`abrir_hombro` y `brazos_subida`), `t_tramo_brazos` s cada tramo.
Solo con los brazos ARRIBA se mezcla rt/arm_sdk.

La secuencia de arranque con el arnés (enderezar con la grúa, control, aflojar, brazos) está en
pianista/arranque.py. Simulador: lee rt/lowstate y escribe rt/lowcmd en la memoria del robot
simulado (manipulacion/sim/robot_mujoco.py, debug=True), con el mismo LowCmd_ y su CRC.
"""
import math
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory

import numpy as np

N = 27
PESO_ARM_SDK = 27
FASES = ("ESPERA", "POSTURA", "SENTADO", "AMORTIGUADO", "PARADO")
ESPERA, POSTURA, SENTADO, AMORTIGUADO, PARADO = range(len(FASES))
ORDEN_POSTURA, ORDEN_AMORTIGUAR, ORDEN_BRAZOS, ORDEN_BAJAR, ORDEN_FIN = 1, 2, 3, 4, 9
BRAZOS = ("ABAJO", "SUBIENDO", "ARRIBA", "BAJANDO")
CORTES = {0: "", 1: "rt/lowstate parado", 2: "inclinación excesiva"}
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CAMPOS = [("arm_t", 1), ("arm_q", N), ("arm_dq", N), ("arm_kp", N), ("arm_kd", N), ("arm_tau", N), ("arm_w", 1),
           ("orden", 1), ("vivo", 1), ("fase", 1), ("corte", 1), ("peso", 1), ("f_imu", 1),
           ("cabeceo", 1), ("alabeo", 1), ("w", 1), ("integral", 1), ("tau_g", 2), ("tau_imu", 1),
           ("tau_cadera", 2), ("q_cadera", 2), ("n_pub", 1), ("t_ciclo", 1), ("retraso", 1), ("edad_estado", 1),
           ("t_muestra", 1), ("brazos", 1), ("cintura_obj", 1), ("cintura_t", 1), ("cintura_n", 1),
           ("cintura", 1), ("cintura_cmd", 1)]


class _Mem:
    def __init__(self, nombre=None):
        n = sum(k for _, k in _CAMPOS)
        self.shm = shared_memory.SharedMemory(create=nombre is None, size=8 * n, name=nombre)
        self.f = np.ndarray((n,), np.float64, self.shm.buf)
        if nombre is None:
            self.f[:] = 0.0
        self.v, o = {}, 0
        for k, m in _CAMPOS:
            self.v[k] = self.f[o:o + m]
            o += m

    def cerrar(self, borrar=False):
        self.v = self.f = None
        self.shm.close()
        if borrar:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


def _minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


def _juntas():
    s2r = os.path.normpath(os.path.join(RAIZ, "..", "..", "h1_2_sim2real", "comun"))
    if s2r not in sys.path:
        sys.path.insert(0, s2r)
    import h1_2_juntas as J
    return J


# ====================================================================== proceso del control
def _proceso(nombre, cerrojo_arm, cfg, sentado, brazos_reposo, xml, masa_torso, sim, iface):
    sys.path.insert(0, RAIZ)
    from pianista.postura import Postura
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    mem = _Mem(nombre)
    v = mem.v
    J = _juntas()
    pos = Postura(xml, J.NOMBRES, cfg, sentado, masa_torso)
    crc = CRC()

    # ---- E/S: memoria del robot simulado, o DDS (rt/lowstate, rt/lowcmd)
    if sim is not None:
        sys.path.insert(0, os.path.normpath(os.path.join(RAIZ, "..", "manipulacion", "sim")))
        from robot_mujoco import _Memoria, escribir_lowcmd_mem
        nombres, nb, w, h, cerrojo_robot = sim
        rob = _Memoria(nb, w, h, nombres)
        rv = rob.v

        def leer():
            while True:
                n0 = rv["est_n"][0]
                if int(n0) % 2:
                    time.sleep(0.0001)
                    continue
                e = (rv["q"].copy(), rv["dq"].copy(), rv["quat"].copy(), rv["gyro"].copy())
                if rv["est_n"][0] == n0:
                    return e, n0

        def publicar(cmd):
            if int(cmd.crc) == int(crc.Crc(cmd)):          # el robot descarta los de CRC mal
                escribir_lowcmd_mem(rv, cerrojo_robot, cmd)
        mode_machine = int(cfg.get("mode_machine", 6))
    else:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        ChannelFactoryInitialize(0, iface)
        ultimo = {"m": None, "n": 0}

        def al_recibir(m):
            ultimo["m"] = m
            ultimo["n"] += 1
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init(al_recibir, 10)
        pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        pub.Init()
        while ultimo["m"] is None:
            time.sleep(0.01)
        mode_machine = int(ultimo["m"].mode_machine)  # el del robot: con otro descarta el LowCmd

        def leer():
            m = ultimo["m"]
            q = np.array([m.motor_state[i].q for i in range(N)])
            dq = np.array([m.motor_state[i].dq for i in range(N)])
            return (q, dq, np.array(m.imu_state.quaternion, float), np.array(m.imu_state.gyroscope, float)), ultimo["n"]

        def publicar(cmd):
            pub.Write(cmd)

    hz = float(cfg["hz"])
    dt = 1.0 / hz
    kp_b = np.array(cfg["kp_brazos"], float)
    kd_b = np.array(cfg["kd_brazos"], float)
    q_reposo = np.asarray(brazos_reposo, float)            # 14: izquierdo y derecho
    kd_amort = np.array(cfg.get("kd_amortiguar", [8.0] * 13 + [3.0] * 14), float)
    t_amort = float(cfg.get("t_amortiguar", 1.0))
    corte_incl = math.radians(float(cfg["inclinacion_corte_deg"]))
    t_sin_estado = float(cfg.get("t_sin_estado", 0.1))
    t_postura = float(cfg["t_postura"])
    rampa_imu = float(cfg["rampa_imu"])
    espejo = np.array([1, -1, -1, 1, -1, 1, -1], float)
    pasos_b = [np.array(p, float) if len(p) == 14 else np.concatenate([np.array(p, float), np.array(p, float) * espejo])
               for p in cfg.get("brazos_subida", [])]          # 7: el izquierdo y el derecho en espejo; 14: los dos
    abrir = float(cfg.get("abrir_hombro", 0.0))
    t_tramo = float(cfg.get("t_tramo_brazos", 2.0))
    q_brazos = None                                        # consigna de los brazos (None: lo medido al empezar)
    cin = {"n": 0, "ini": 0.0, "fin": 0.0, "t0": 0.0, "T": 1.0}    # giro de la cintura (girar_cintura)
    est_b, ruta_b, t_b = 0, None, 0.0
    ruta_subida = None
    fase, t_fase = ESPERA, time.monotonic()
    q_ini = None
    ult = None
    n_ant, t_n = None, time.monotonic()
    t_sig = time.monotonic()
    while v["vivo"][0] > 0:
        t0 = time.monotonic()
        (q, dq, quat, gyro), n_est = leer()
        if n_est != n_ant:
            n_ant, t_n = n_est, t0
        edad = t0 - t_n
        v["edad_estado"][0] = edad
        orden = int(v["orden"][0])
        if orden == ORDEN_FIN:
            break
        if fase in (POSTURA, SENTADO):
            alab, cab = pos.alabeo, pos.e + pos.ref
            corte = 1 if edad > t_sin_estado else 2 if max(abs(alab), abs(cab)) > corte_incl else 0
            if corte:
                v["corte"][0] = corte
                v["orden"][0] = orden = ORDEN_AMORTIGUAR
        if orden == ORDEN_AMORTIGUAR and fase in (POSTURA, SENTADO):
            fase, t_fase = AMORTIGUADO, t0
        elif orden == ORDEN_POSTURA and fase == ESPERA:
            fase, t_fase, q_ini = POSTURA, t0, q.copy()
            if sentado.get("medido"):                      # cualquier silla: las piernas se quedan como están
                pos.q_nom[:12] = q[:12]
                pos.q_nom[12] = 0.0
            q_brazos = q[13:].copy()                       # quietos donde están (colgando)
            if np.max(np.abs(q_brazos - q_reposo)) < 0.05:
                est_b, q_brazos = 2, q_reposo.copy()
        elif orden == ORDEN_BRAZOS and fase == SENTADO and est_b == 0:
            v["orden"][0] = 0
            p0 = q_brazos.copy()
            p1 = p0.copy()
            p1[1], p1[8] = max(p0[1], abrir), min(p0[8], -abrir)   # alabeo del hombro hacia fuera
            ruta_b = [p0] + ([p1] if abrir > 0 else []) + pasos_b + [q_reposo.copy()]
            ruta_subida = list(ruta_b)
            est_b, t_b = 1, t0
        elif orden == ORDEN_BAJAR and fase == SENTADO and est_b == 2:
            # la misma ruta al revés, hasta donde estaban al arrancar (colgando)
            v["orden"][0] = 0
            ruta_b = [q_brazos.copy()] + [x.copy() for x in reversed(ruta_subida[:-1])]
            est_b, t_b = 3, t0
        if fase == ESPERA:                 # nadie publica: el firmware amortigua
            v["fase"][0] = fase
            t_sig += dt
            time.sleep(max(0.0, t_sig - time.monotonic()))
            continue
        w = 0.0
        if fase == AMORTIGUADO:            # rigidez y par a 0 en rampa, amortiguamiento
            a = min(1.0, (t0 - t_fase) / t_amort)
            q0, kp0, kd0, tau0 = ult if ult is not None else (q.copy(), np.zeros(N), kd_amort, np.zeros(N))
            qc, kpc, tauc = q0, kp0 * (1 - a), tau0 * (1 - a)
            kdc = kd0 + (kd_amort - kd0) * a
            dqc = np.zeros(N)
        else:
            if fase == POSTURA:
                a = _minjerk((t0 - t_fase) / t_postura)
                f_imu, f_grav = 0.0, a
            else:
                a = 1.0
                f_imu, f_grav = min(1.0, (t0 - t_fase) / rampa_imu), 1.0
            ql, dql, kpl, kdl, taul = pos.orden(q, dq, quat, gyro, dt, f=f_imu, f_grav=f_grav)
            if int(v["cintura_n"][0]) != cin["n"] and fase == SENTADO:      # nueva orden de giro
                cin.update(n=int(v["cintura_n"][0]), ini=float(v["cintura_cmd"][0]), fin=float(v["cintura_obj"][0]),
                           t0=t0, T=max(float(v["cintura_t"][0]), 0.2))
            ql[12] = cin["ini"] + (cin["fin"] - cin["ini"]) * _minjerk((t0 - cin["t0"]) / cin["T"]) if cin["n"] else ql[12]
            v["cintura_cmd"][0] = ql[12]
            if est_b in (1, 3):
                x = (t0 - t_b) / t_tramo
                if x >= len(ruta_b) - 1:
                    est_b, q_brazos = (2, q_reposo.copy()) if est_b == 1 else (0, ruta_b[-1].copy())
                else:
                    i = int(x)
                    q_brazos = ruta_b[i] + (ruta_b[i + 1] - ruta_b[i]) * _minjerk(x - i)
            q_obj = np.concatenate([ql, q_brazos])
            qc = q_obj.copy()
            if fase == POSTURA:
                qc[:13] = q_ini[:13] + (q_obj[:13] - q_ini[:13]) * a
            if fase == POSTURA and a >= 1.0:
                fase, t_fase = SENTADO, t0
            dqc = np.zeros(N)
            dqc[:13] = dql
            kpc = np.concatenate([kpl, kp_b])
            kdc = np.concatenate([kdl, kd_b])
            tauc = np.zeros(N)
            tauc[:13] = taul
            v["f_imu"][0] = f_imu
            # ---- rt/arm_sdk mezclado (cintura + brazos), como el control de Unitree en FSM 201
            with cerrojo_arm:
                a_t, a_w = float(v["arm_t"][0]), float(v["arm_w"][0])
                a_q, a_dq, a_kp, a_kd, a_tau = (v[k].copy() for k in ("arm_q", "arm_dq", "arm_kp", "arm_kd", "arm_tau"))
            w = min(max(a_w, 0.0), 1.0) if fase == SENTADO and est_b == 2 else 0.0
            if t0 - a_t > 0.5:
                w *= max(0.0, 1.0 - (t0 - a_t - 0.5))
            if w > 0.0:
                b = slice(12, 27)
                qc[b] = (1 - w) * qc[b] + w * a_q[b]
                dqc[b] = (1 - w) * dqc[b] + w * a_dq[b]
                kpc[b] = (1 - w) * kpc[b] + w * a_kp[b]
                kdc[b] = (1 - w) * kdc[b] + w * a_kd[b]
                tauc[b] = (1 - w) * tauc[b] + w * a_tau[b]
        ult = (qc.copy(), np.asarray(kpc, float).copy(), np.asarray(kdc, float).copy(), np.asarray(tauc, float).copy())
        # ---- rt/lowcmd
        cmd = unitree_hg_msg_dds__LowCmd_()
        cmd.mode_pr = 0
        cmd.mode_machine = mode_machine
        for i in range(N):
            c = cmd.motor_cmd[i]
            c.mode, c.q, c.dq, c.kp, c.kd, c.tau = 1, float(qc[i]), float(dqc[i]), float(kpc[i]), float(kdc[i]), \
                float(tauc[i])
        cmd.crc = crc.Crc(cmd)
        publicar(cmd)
        # ---- estado para el programa
        v["fase"][0], v["peso"][0], v["brazos"][0] = fase, w, est_b
        v["cabeceo"][0], v["alabeo"][0], v["w"][0] = pos.e + pos.ref, pos.alabeo, pos.w
        v["integral"][0], v["tau_g"][:], v["tau_imu"][0] = pos.integral, pos.tau_g, pos.tau_imu
        v["tau_cadera"][:] = tauc[[1, 7]]
        v["q_cadera"][:] = q[[1, 7]]
        v["cintura"][0] = q[12]
        v["t_muestra"][0] = t0
        v["n_pub"][0] += 1
        v["t_ciclo"][0] = time.monotonic() - t0
        t_sig += dt
        espera = t_sig - time.monotonic()
        if espera > 0:
            time.sleep(espera)
        elif espera < -0.02:
            v["retraso"][0] = max(v["retraso"][0], -espera)
            t_sig = time.monotonic()
    v["fase"][0] = PARADO
    mem.cerrar()


# ====================================================================== lado del programa
class CuerpoSentado:
    def __init__(self, cfg, sentado, brazos_reposo, xml, masa_torso=None, robot=None, iface="eth0", log=print):
        """`cfg`: config/piano.yaml `cuerpo`; `brazos_reposo`: {izq, der} (7 + 7) que sostiene
        mientras no manda rt/arm_sdk; `xml`: el modelo de la compensación de gravedad;
        `robot`: el RobotMujoco (debug=True) o None (robot real por DDS en `iface`)."""
        self.cfg, self.log = cfg, log
        self.mem = _Mem()
        self.mem.v["vivo"][0] = 1
        self.mem.v["arm_t"][0] = -1e9
        ctx = mp.get_context("spawn")
        self.cerrojo = ctx.Lock()
        sim = None
        if robot is not None:
            nombres, nb, w, h = robot.nombres_memoria()
            sim = (nombres, nb, w, h, robot.cerrojo)
        reposo = list(brazos_reposo["izq"]) + list(brazos_reposo["der"])
        self.proc = ctx.Process(target=_proceso, name="cuerpo_sentado", daemon=True,
                                args=(self.mem.shm.name, self.cerrojo, cfg, sentado, reposo, xml, masa_torso, sim, iface))
        self.proc.start()
        from unitree_sdk2py.utils.crc import CRC
        self.crc = CRC()
        self.n_crc_mal = 0

    # ------------------------------------------------------------ rt/arm_sdk (lo publica BRAZO)
    def escribir_arm_sdk(self, cmd):
        if int(cmd.crc) != int(self.crc.Crc(cmd)):
            self.n_crc_mal += 1
            return
        mc = cmd.motor_cmd
        v = self.mem.v
        vals = {"arm_q": [mc[i].q for i in range(N)], "arm_dq": [mc[i].dq for i in range(N)],
                "arm_kp": [mc[i].kp for i in range(N)], "arm_kd": [mc[i].kd for i in range(N)],
                "arm_tau": [mc[i].tau for i in range(N)]}
        with self.cerrojo:
            for k, x in vals.items():
                v[k][:] = x
            v["arm_w"][0] = float(mc[PESO_ARM_SDK].q)
            v["arm_t"][0] = time.monotonic()

    # ------------------------------------------------------------ estado
    def fase(self):
        return FASES[int(self.mem.v["fase"][0])]

    def fsm(self):
        """201 mientras esté SENTADO y sosteniéndose (el vigilante lo lee como la FSM)."""
        return 201 if self.fase() == "SENTADO" and self.proc.is_alive() else 0

    def brazos(self):
        """ABAJO (donde estaban al arrancar), SUBIENDO o ARRIBA (en el reposo: ya manda rt/arm_sdk)."""
        return BRAZOS[int(self.mem.v["brazos"][0])]

    def girar_cintura(self, angulo, duracion=None, esperar=True):
        """Guiñada de la cintura (torso_joint) a `angulo` rad, mínima sacudida (solo SENTADO y antes
        de que mande rt/arm_sdk: Brazo toma luego la cintura donde esté)."""
        v = self.mem.v
        if duracion is None:
            duracion = max(1.0, 1.875 * abs(angulo - float(v["cintura_cmd"][0])) / 0.3)   # <= 0.3 rad/s
        v["cintura_obj"][0], v["cintura_t"][0] = angulo, duracion
        v["cintura_n"][0] += 1
        if esperar:
            time.sleep(duracion + 0.5)

    def cintura(self):
        return float(self.mem.v["cintura"][0])

    def bajar_brazos(self, esperar=True, timeout=30.0):
        """Del reposo a donde estaban al arrancar, por la ruta de subida al revés (rt/arm_sdk ya fuera:
        Brazo.rampa_salida antes)."""
        self.mem.v["orden"][0] = ORDEN_BAJAR
        if not esperar:
            return True
        time.sleep(0.2)
        t0 = time.monotonic()
        while self.brazos() == "BAJANDO" and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        return self.brazos() == "ABAJO"

    def subir_brazos(self):
        """Ya SENTADO (y con el arnés flojo): los brazos al reposo por los puntos de paso."""
        self.mem.v["orden"][0] = ORDEN_BRAZOS

    def esperar_brazos(self, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.brazos() == "ARRIBA":
                return True
            if not self.proc.is_alive() or self.fase() in ("AMORTIGUADO", "PARADO"):
                return False
            time.sleep(0.05)
        return False

    def corte(self):
        return CORTES.get(int(self.mem.v["corte"][0]), "?")

    def muestra(self):
        """(t, cabeceo, alabeo, giro, integral, tau_g izq, tau_g der, tau_imu, tau cadera izq, der,
        q cadera izq, der, peso arm_sdk, f_imu): para el registro."""
        v = self.mem.v
        return np.array([v["t_muestra"][0], v["cabeceo"][0], v["alabeo"][0], v["w"][0], v["integral"][0],
                         *v["tau_g"], v["tau_imu"][0], *v["tau_cadera"], *v["q_cadera"], v["peso"][0], v["f_imu"][0]])

    def estado(self):
        v = self.mem.v
        return {"fase": self.fase(), "cabeceo_deg": round(math.degrees(v["cabeceo"][0]), 2),
                "alabeo_deg": round(math.degrees(v["alabeo"][0]), 2),
                "integral_deg": round(math.degrees(v["integral"][0]), 2),
                "tau_gravedad": v["tau_g"].round(1).tolist(), "tau_imu": round(float(v["tau_imu"][0]), 1),
                "peso_arm_sdk": round(float(v["peso"][0]), 2), "t_ciclo_ms": round(1000 * float(v["t_ciclo"][0]), 2),
                "retraso_max_s": round(float(v["retraso"][0]), 3), "n_pub": int(v["n_pub"][0]),
                "brazos": self.brazos(), "cintura_deg": round(math.degrees(v["cintura"][0]), 2),
                "corte": self.corte()}

    def esperar(self, fases, timeout):
        fases = (fases,) if isinstance(fases, str) else tuple(fases)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.fase() in fases:
                return True
            if not self.proc.is_alive() or self.fase() in ("AMORTIGUADO", "PARADO"):
                return False
            time.sleep(0.02)
        return False

    def esperar_derecho(self, tol_deg=0.3, quieto_s=1.0, timeout=20.0):
        """Espera a que el cabeceo esté dentro de `tol_deg` de la referencia `quieto_s` seguidos."""
        ref = float(self.cfg.get("cabeceo_ref_deg", 0.0))
        t0, desde = time.monotonic(), None
        while time.monotonic() - t0 < timeout:
            ok = abs(math.degrees(self.mem.v["cabeceo"][0]) - ref) < tol_deg and self.mem.v["f_imu"][0] >= 1.0
            desde = (desde or time.monotonic()) if ok else None
            if desde and time.monotonic() - desde >= quieto_s:
                return True
            if self.fase() != "SENTADO":
                return False
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------ procedimiento
    def arrancar(self):
        """De lo medido a la postura sentado (t_postura) y, ya sentado, el lazo de la IMU."""
        self.mem.v["orden"][0] = ORDEN_POSTURA

    def amortiguar(self):
        self.mem.v["orden"][0] = ORDEN_AMORTIGUAR

    def cerrar(self):
        if self.mem is None:
            return
        # nunca dejar de publicar con rigidez: primero amortiguar (sentado no se cae: el banco)
        if self.proc.is_alive() and self.fase() in ("POSTURA", "SENTADO"):
            self.amortiguar()
            time.sleep(float(self.cfg.get("t_amortiguar", 1.0)) + 0.3)
        self.mem.v["orden"][0] = ORDEN_FIN
        self.mem.v["vivo"][0] = 0
        self.proc.join(timeout=3.0)
        if self.proc.is_alive():
            self.proc.terminate()
        self.mem.cerrar(borrar=True)
        self.mem = None
