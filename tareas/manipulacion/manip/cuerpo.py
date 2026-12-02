"""Bloque CUERPO: el robot en modo DEBUG (L2+R2), sin la FSM ni la política de Unitree.

En las pruebas el H1-2 está colgado del arnés del laboratorio y en modo debug: rt/arm_sdk no tiene
quien lo mezcle y las piernas no las sostiene nadie. Este bloque hace de "control interno":

  * publica rt/lowcmd de CUERPO ENTERO (27 motores, mode 1, q dq kp kd tau, CRC) a `hz` (500), en
    SU PROPIO PROCESO: la planificación (RRT, IK) y la percepción no le quitan el GIL;
  * piernas y cintura: equilibrio de pie con las rodillas algo dobladas, compensación de gravedad y
    estrategia de tobillo con la IMU (manip/equilibrio.py);
  * brazos y cintura: recibe el MISMO LowCmd_ de rt/arm_sdk que el bloque BRAZO publicaría en FSM 201
    (peso en motor_cmd[27].q) y lo mezcla con su postura de reposo como el control de Unitree
    (si deja de llegar, el peso cae a 0 en 1 s). Así Brazo, supervisor y herramientas no cambian;
  * `fsm()` responde 201 ("de pie, sosteniéndose") solo cuando está apoyado y estable: el vigilante
    del supervisor lo sigue leyendo como la FSM.

Procedimiento (el del laboratorio, el de la referencia h1_2_sim_mujoco):
  1. el robot cuelga de la grúa en debug, motores amortiguados (aquí nadie publica todavía);
  2. `arrancar()`: postura de pie en `t_postura` s (mínima sacudida desde la medida), colgado;
  3. el operador BAJA LA GRÚA despacio: el contacto de los pies se detecta por el par de las
     rodillas y la ayuda de equilibrio entra en rampa; con el cable flojo (sigue enganchado, de
     seguridad) queda DE_PIE.

Simulador: lee rt/lowstate y escribe rt/lowcmd en la memoria del robot simulado
(sim/robot_mujoco.py), con el mismo LowCmd_ y su CRC. Robot: DDS en `iface`, dominio 0.
"""
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from multiprocessing import shared_memory

import numpy as np

N = 27
PESO_ARM_SDK = 27
FASES = ("ESPERA", "POSTURA", "COLGADO", "APOYANDO", "DE_PIE", "INESTABLE", "PARADO", "SUJETANDO", "AMORTIGUADO")
ESPERA, POSTURA, COLGADO, APOYANDO, DE_PIE, INESTABLE, PARADO, SUJETANDO, AMORTIGUADO = range(len(FASES))
# órdenes del programa al proceso (campo "orden")
ORDEN_POSTURA, ORDEN_AMORTIGUAR, ORDEN_SUJETAR, ORDEN_FIN = 1, 2, 3, 9
# por qué cortó solo (campo "corte")
CORTES = {0: "", 1: "rt/lowstate parado", 2: "inclinación excesiva"}
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CAMPOS = [("arm_t", 1), ("arm_q", N), ("arm_dq", N), ("arm_kp", N), ("arm_kd", N), ("arm_tau", N), ("arm_w", 1),
           ("orden", 1), ("vivo", 1), ("fase", 1), ("soporte", 1), ("lean", 2), ("par_imu", 2), ("cop", 1),
           ("frac_rodilla", 1), ("n_pub", 1), ("t_ciclo", 1), ("retraso", 1), ("peso", 1),
           ("corte", 1), ("err_piernas", 1), ("dq_piernas", 1), ("rpy", 2), ("edad_estado", 1),
           ("brazos", 1)]
BRAZOS = ("ABAJO", "SUBIENDO", "ARRIBA")      # v["brazos"]: dónde están los brazos del arranque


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


# ====================================================================== proceso del control
def _proceso(nombre, cerrojo_arm, cfg, xml, sim, iface):
    for p in (RAIZ, os.path.join(RAIZ, "sim")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from manip.equilibrio import Equilibrio, _rpy
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    mem = _Mem(nombre)
    v = mem.v
    s2r = os.path.normpath(os.path.join(RAIZ, "..", "..", "h1_2_sim2real", "comun"))
    sys.path.insert(0, s2r)
    import h1_2_juntas as J
    eq = Equilibrio(xml, J.NOMBRES, cfg)
    crc = CRC()

    # ---- E/S: memoria del robot simulado, o DDS
    if sim is not None:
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
                e = (rv["q"].copy(), rv["dq"].copy(), rv["tau"].copy(), rv["quat"].copy(), rv["gyro"].copy())
                if rv["est_n"][0] == n0:
                    return e, n0

        def publicar(cmd):
            if int(cmd.crc) == int(crc.Crc(cmd)):          # el robot descarta los de CRC mal
                escribir_lowcmd_mem(rv, cerrojo_robot, cmd)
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
        mm_robot = int(ultimo["m"].mode_machine)      # el lowcmd lleva el del lowstate (como brazo.py)

        def leer():
            m = ultimo["m"]
            q = np.array([m.motor_state[i].q for i in range(N)])
            dq = np.array([m.motor_state[i].dq for i in range(N)])
            tau = np.array([m.motor_state[i].tau_est for i in range(N)])
            return (q, dq, tau, np.array(m.imu_state.quaternion, float), np.array(m.imu_state.gyroscope, float)), \
                ultimo["n"]

        def publicar(cmd):
            pub.Write(cmd)

    hz = float(cfg["hz"])
    dt = 1.0 / hz
    # ---- arranque por etapas (herramientas/arranque_cuerpo.py) y seguridad; por defecto, como siempre
    f_kp = float(cfg.get("factor_kp_piernas", 1.0))          # ganancia de piernas y cintura reducida
    f_imu = float(cfg.get("factor_imu", 1.0))                 # ayuda de equilibrio reducida
    eq.k_imu *= f_imu
    eq.kd_imu *= f_imu
    permitir_apoyo = bool(cfg.get("permitir_apoyo", True))    # False: PD puro aunque toque el suelo
    f_suj = float(cfg.get("factor_sujetar", 0.1))             # SUJETAR: la postura medida con kp x esto
    kd_amort = np.array(cfg.get("kd_amortiguar", [8.0] * 13 + [3.0] * 14), float)
    t_amort = float(cfg.get("t_amortiguar", 1.0))             # s de rampa de kp (y par) a 0
    corte_incl = math.radians(float(cfg.get("inclinacion_corte_deg", 15.0)))
    t_sin_estado = float(cfg.get("t_sin_estado", 0.1))        # s sin rt/lowstate nuevo -> amortiguar
    n_ant, t_n = None, time.monotonic()
    q_suj = None
    ult = None                                                # (q, kp, kd, tau) del último lowcmd
    kp_b = np.array(cfg["kp_brazos"], float)
    kd_b = np.array(cfg["kd_brazos"], float)
    brazos_reposo = np.array(cfg["brazos_reposo"]["izq"] + cfg["brazos_reposo"]["der"], float)
    lim_incl = math.radians(float(cfg["inclinacion_max_deg"]))
    t_postura = float(cfg["t_postura"])
    # subida de los brazos (el robot arranca con los brazos colgando): por los puntos de paso de config
    # (brazo izquierdo; el derecho en espejo), cada tramo en t_tramo_brazos s. La recta directa de
    # colgando a la pose de reposo barre la mesa con los dedos (-2.9 cm).
    # brazos_al_final (por defecto): primero las piernas, bajar la grúa y DE PIE estable t_espera_brazos
    # s, y solo entonces los brazos. Colgado, mover los brazos balancea el cuerpo en el cable; de pie lo
    # recoge el equilibrio. Si no: los brazos antes que las piernas, colgado.
    espejo = np.array([1, -1, -1, 1, -1, 1, -1], float)
    pasos_brazos = [np.concatenate([np.array(p, float), np.array(p, float) * espejo])
                    for p in cfg.get("brazos_subida", [])]
    t_tramo_b = float(cfg.get("t_tramo_brazos", 2.0))
    ruta_b, t_b = None, 0.0
    al_final = bool(cfg.get("brazos_al_final", True))
    t_espera_b = float(cfg.get("t_espera_brazos", 2.0))
    q_brazos = brazos_reposo.copy()           # consigna de los brazos fuera de la subida
    est_b, t_sub = 2, 0.0                     # BRAZOS: 0 abajo, 1 subiendo, 2 arriba
    fase = ESPERA
    t_fase = time.monotonic()
    q_ini = None
    q_int = np.zeros(N)            # postura que sostiene el control (brazos: reposo)
    # el del robot (rt/lowstate); el de config solo en el simulador. El H1-2 del laboratorio reporta 6
    # (2026-11-11), no el 4 que se suponía: con otro, el robot descarta el LowCmd
    mode_machine = mm_robot if sim is None else int(cfg.get("mode_machine", 6))
    t_sig = time.monotonic()
    t_estable = None
    while v["vivo"][0] > 0:
        t0 = time.monotonic()
        (q, dq, tau_m, quat, gyro), n_est = leer()
        if n_est != n_ant:
            n_ant, t_n = n_est, t0
        edad_est = t0 - t_n
        incl = _rpy(*[float(x) for x in quat])
        v["edad_estado"][0], v["rpy"][:] = edad_est, incl
        orden = int(v["orden"][0])
        if orden == ORDEN_FIN:
            break
        # ---- cortes: sin estado nuevo del robot o volcando -> amortiguar (lo sostiene el arnés)
        if fase not in (ESPERA, AMORTIGUADO):
            corte = 1 if edad_est > t_sin_estado else 2 if max(abs(incl[0]), abs(incl[1])) > corte_incl else 0
            if corte:
                v["corte"][0] = corte
                v["orden"][0] = orden = ORDEN_AMORTIGUAR
        if orden == ORDEN_AMORTIGUAR and fase not in (ESPERA, AMORTIGUADO):
            fase, t_fase = AMORTIGUADO, t0
        elif orden == ORDEN_SUJETAR and fase == ESPERA:
            fase, t_fase, q_suj = SUJETANDO, t0, q.copy()
        elif orden == ORDEN_POSTURA and fase in (ESPERA, SUJETANDO):
            fase, t_fase, q_ini = POSTURA, t0, q.copy()
            if cfg.get("brazos_quietos", False):
                # solo control de postura (de_pie.py del piano): los brazos se sostienen donde estaban
                # al empezar la postura, sin subida ni pose de reposo (y arm_sdk se puede mezclar)
                brazos_reposo = q_ini[13:].copy()
            arriba = np.max(np.abs(q_ini[13:] - brazos_reposo)) < 0.3      # ya están en reposo
            ruta_b = [q_ini[13:].copy()] + ([] if arriba else pasos_brazos) + [brazos_reposo.copy()]
            t_b = (len(ruta_b) - 1) * (1.5 if arriba else t_tramo_b)
            if al_final and not arriba:
                q_brazos, est_b = q_ini[13:].copy(), 0       # quietos donde están hasta estar de pie
            else:
                q_brazos, est_b = brazos_reposo.copy(), 1     # suben en la fase POSTURA
        if fase == ESPERA:                 # nadie publica: el firmware amortigua
            v["fase"][0] = fase
            t_sig += dt
            time.sleep(max(0.0, t_sig - time.monotonic()))
            continue
        if fase in (SUJETANDO, AMORTIGUADO):
            if fase == SUJETANDO:          # la postura medida, blanda: ¿obedecen los motores?
                qc, kpc = q_suj.copy(), f_suj * np.concatenate([eq.kp, kp_b])
                kdc, tauc = np.concatenate([eq.kd, kd_b]), np.zeros(N)
            else:                          # rigidez y par a 0 en rampa, amortiguamiento
                a = min(1.0, (t0 - t_fase) / t_amort)
                q0, kp0, kd0, tau0 = ult if ult is not None else (q.copy(), np.zeros(N), kd_amort, np.zeros(N))
                qc, kpc, tauc = q0, kp0 * (1 - a), tau0 * (1 - a)
                kdc = kd0 + (kd_amort - kd0) * a
            dqc = np.zeros(N)
            w, sop = 0.0, eq.soporte
        else:
            # ---- piernas y cintura
            apoyado = fase in (COLGADO, APOYANDO, DE_PIE, INESTABLE)
            sop = eq.carga_pies(tau_m, dt) if apoyado and permitir_apoyo else 0.0
            ql, dql, kpl, kdl, taul = eq.orden(q, dq, quat, gyro, dt, apoyado=apoyado, soporte=sop)
            kpl = kpl * f_kp
            def en_ruta(t):
                x = min(max(t / t_b, 0.0), 1.0) * (len(ruta_b) - 1)
                i = min(int(x), len(ruta_b) - 2)
                return ruta_b[i] + (ruta_b[i + 1] - ruta_b[i]) * _minjerk(x - i)
            # de pie y estable un rato: empieza la subida de los brazos (brazos_al_final)
            if est_b == 0 and fase == DE_PIE and t0 - t_fase > t_espera_b:
                est_b, t_sub = 1, t0
            if est_b == 1 and fase != POSTURA:
                if t0 - t_sub >= t_b:
                    est_b, q_brazos = 2, brazos_reposo.copy()
                else:
                    q_brazos = en_ruta(t0 - t_sub)
            q_obj = np.concatenate([ql, q_brazos])
            if fase == POSTURA:
                tp = t0 - t_fase
                t_b_col = 0.0 if al_final or est_b != 1 else t_b
                if tp < t_b_col:             # 1) los brazos suben (piernas quietas, colgado)
                    q_int = np.concatenate([q_ini[:13], en_ruta(tp)])
                else:                        # 2) las piernas a la postura de pie
                    a = _minjerk((tp - t_b_col) / t_postura)
                    if est_b == 1:
                        est_b, q_brazos = 2, brazos_reposo.copy()
                    q_int = np.concatenate([q_ini[:13] + (q_obj[:13] - q_ini[:13]) * a, q_brazos])
                    if a >= 1.0:
                        fase, t_fase = COLGADO, t0
            else:
                q_int = q_obj
            if fase in (APOYANDO, DE_PIE, INESTABLE) and not eq.contacto:
                fase, t_fase = COLGADO, t0          # lo han vuelto a colgar de la grúa
            if fase == COLGADO and eq.contacto and permitir_apoyo:
                fase, t_fase = APOYANDO, t0
            if fase == APOYANDO and sop >= 1.0 and t0 - t_fase > float(cfg["rampa_apoyo"]) + 1.0:
                fase, t_fase = DE_PIE, t0
            if fase in (DE_PIE, INESTABLE):
                mal = np.max(np.abs(eq.error_incl)) > lim_incl or eq.cop_max() > float(cfg["cop_max"])
                if mal:
                    fase, t_estable = INESTABLE, None
                elif fase == INESTABLE:
                    t_estable = t_estable or t0
                    if t0 - t_estable > 1.0:
                        fase = DE_PIE
            qc = q_int.copy()
            dqc = np.zeros(N)
            kpc = np.concatenate([kpl, kp_b])
            kdc = np.concatenate([kdl, kd_b])
            tauc = np.zeros(N)
            dqc[:13], tauc[:13] = dql, taul
            if fase == POSTURA:
                dqc[:13], tauc[:13] = 0.0, 0.0
            # ---- rt/arm_sdk mezclado (cintura + brazos), como el control de Unitree en FSM 201
            with cerrojo_arm:
                a_t, a_w = float(v["arm_t"][0]), float(v["arm_w"][0])
                a_q, a_dq, a_kp, a_kd, a_tau = (v[k].copy() for k in ("arm_q", "arm_dq", "arm_kp", "arm_kd", "arm_tau"))
            # arm_sdk solo de pie y con los brazos ya arriba (la subida del arranque no se mezcla)
            w = min(max(a_w, 0.0), 1.0) if fase in (DE_PIE, INESTABLE) and est_b == 2 else 0.0
            edad = t0 - a_t
            if edad > 0.5:
                w *= max(0.0, 1.0 - (edad - 0.5))
            if w > 0.0:
                b = slice(12, 27)
                qc[b] = (1 - w) * qc[b] + w * a_q[b]
                dqc[b] = (1 - w) * dqc[b] + w * a_dq[b]
                kpc[b] = (1 - w) * kpc[b] + w * a_kp[b]
                kdc[b] = (1 - w) * kdc[b] + w * a_kd[b]
                tauc[b] = (1 - w) * tauc[b] + w * a_tau[b]
        ult = (qc.copy(), np.asarray(kpc, float).copy(), np.asarray(kdc, float).copy(), np.asarray(tauc, float).copy())
        v["err_piernas"][0] = float(np.max(np.abs(q[:12] - qc[:12])))
        v["dq_piernas"][0] = float(np.sqrt(np.mean(dq[:12] ** 2)))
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
        v["fase"][0], v["soporte"][0], v["peso"][0] = fase, sop, w
        v["brazos"][0] = est_b
        v["lean"][:], v["par_imu"][:] = eq.error_incl, eq.par_imu
        v["cop"][0], v["frac_rodilla"][0] = eq.cop_max(), eq.frac_rodilla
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
class Cuerpo:
    def __init__(self, cfg, xml, robot=None, iface="eth0", log=print):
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
        self.proc = ctx.Process(target=_proceso, name="control_cuerpo", daemon=True,
                                args=(self.mem.shm.name, self.cerrojo, cfg, xml, sim, iface))
        self.proc.start()
        self.crc = None
        try:
            from unitree_sdk2py.utils.crc import CRC
            self.crc = CRC()
        except Exception:
            pass
        self.n_crc_mal = 0

    # ------------------------------------------------------------ rt/arm_sdk (lo publica BRAZO)
    def escribir_arm_sdk(self, cmd):
        if self.crc is not None and int(cmd.crc) != int(self.crc.Crc(cmd)):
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
        """201 mientras esté de pie y estable (lo que el vigilante exige para seguir), si no 0."""
        return 201 if self.fase() == "DE_PIE" and self.proc.is_alive() else 0

    def estado(self):
        v = self.mem.v
        return {"fase": self.fase(), "soporte": float(v["soporte"][0]), "lean_deg": np.degrees(v["lean"]).round(2).tolist(),
                "par_imu": v["par_imu"].round(1).tolist(), "cop": round(float(v["cop"][0]), 2),
                "frac_rodilla": round(float(v["frac_rodilla"][0]), 2), "peso_arm_sdk": round(float(v["peso"][0]), 2),
                "t_ciclo_ms": round(1000 * float(v["t_ciclo"][0]), 2), "retraso_max_s": round(float(v["retraso"][0]), 3),
                "n_pub": int(v["n_pub"][0]), "rpy_deg": np.degrees(v["rpy"]).round(2).tolist(),
                "err_piernas_deg": round(math.degrees(float(v["err_piernas"][0])), 2),
                "dq_piernas": round(float(v["dq_piernas"][0]), 3), "edad_estado_ms": round(1000 * float(v["edad_estado"][0]), 1),
                "corte": self.corte(), "brazos": self.brazos()}

    def brazos(self):
        """ABAJO (sin subir aún), SUBIENDO o ARRIBA (en la pose de reposo: ya manda arm_sdk)."""
        return BRAZOS[int(self.mem.v["brazos"][0])]

    def esperar_brazos(self, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.brazos() == "ARRIBA":
                return True
            if not self.proc.is_alive() or self.fase() in ("AMORTIGUADO", "PARADO"):
                return False
            time.sleep(0.05)
        return False

    def esperar(self, fases, timeout):
        fases = (fases,) if isinstance(fases, str) else tuple(fases)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.fase() in fases:
                return True
            if not self.proc.is_alive():
                return False
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------ procedimiento
    def arrancar(self):
        """A la postura de pie (colgado), y queda esperando a que bajen la grúa."""
        self.mem.v["orden"][0] = ORDEN_POSTURA

    def sujetar(self):
        """Arranque por etapas: sostener la postura MEDIDA con poca rigidez (kp x factor_sujetar).
        No mueve nada: sirve para comprobar que el robot acepta nuestro rt/lowcmd (CRC, mode_machine)."""
        self.mem.v["orden"][0] = ORDEN_SUJETAR

    def amortiguar(self):
        """Rigidez y par a 0 en rampa (t_amortiguar) y solo amortiguamiento: el robot se queda blando
        (colgado: lo sostiene el arnés). Sigue publicando hasta cerrar()."""
        self.mem.v["orden"][0] = ORDEN_AMORTIGUAR

    def corte(self):
        """Por qué amortiguó solo ('' si no cortó)."""
        return CORTES.get(int(self.mem.v["corte"][0]), "?") if self.mem is not None else ""

    def poner_en_pie(self, robot=None, timeout=120.0):
        """Todo el procedimiento: postura colgado -> bajar la grúa -> de pie y estable. En el
        simulador la grúa la baja el 'operador' simulado; en el robot se pide al operador."""
        a = self.cfg["arnes"]
        self.arrancar()
        if not self.esperar("COLGADO", self.cfg["t_postura"] + 3 * self.cfg.get("t_tramo_brazos", 2.0) + 10.0):
            return False
        self.log(f"cuerpo: postura de pie (colgado del arnés); {self.estado()}")
        if robot is not None and getattr(robot, "arnes", False):
            g = robot.grua("enderezar")
            self.log(f"  [operador simulado] endereza el robot colgado ({g:+.2f} grados de guiñada)")
            time.sleep(1.0)
            self.log(f"  [operador simulado] baja la grúa a {100 * a['bajada_vel']:.0f} cm/s hasta dejar "
                     f"{100 * a['holgura_final']:.0f} cm de cable flojo")
            robot.grua("bajar_hasta_flojo", float(a["holgura_final"]), float(a["bajada_vel"]))
        elif robot is None:
            self.log("  BAJA LA GRÚA DESPACIO hasta que los pies carguen el peso y el cable quede flojo "
                     "(enganchado, de seguridad)")
        ok = self.esperar("DE_PIE", timeout)
        self.log(f"cuerpo: {'DE PIE' if ok else 'NO se puso de pie'}; {self.estado()}")
        if ok and self.brazos() != "ARRIBA":
            n = len(self.cfg.get("brazos_subida", [])) + 1
            self.log("cuerpo: de pie y estable: los brazos suben a la pose inicial (por el lado)")
            ok = self.esperar_brazos(float(self.cfg.get("t_espera_brazos", 2.0)) + n * float(self.cfg.get("t_tramo_brazos", 2.0)) + 10.0)
            self.log(f"cuerpo: brazos {'ARRIBA' if ok else 'NO subieron'}; {self.estado()}")
        if ok and robot is not None and getattr(robot, "arnes", False):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 30.0 and robot.mem.v["arnes_on"][0] == 2.0:
                time.sleep(0.1)
            carga, holgura, _ = robot.grua("estado")
            self.log(f"  arnés: cable flojo {100 * holgura:.1f} cm, carga {100 * carga:.0f} % del peso")
            time.sleep(1.0)
        return ok

    def terminar(self, timeout=180.0):
        """Fin en el ROBOT: de pie no se amortigua (se quedaría sentado en el arnés): se pide al operador
        que suba la grúa; con las rodillas sin carga el control vuelve solo a COLGADO y entonces se
        amortigua y se deja de publicar. Ctrl+C: amortiguar ya."""
        if self.mem is None:
            return
        if self.fase() in ("APOYANDO", "DE_PIE", "INESTABLE"):
            self.log("cuerpo: SUBE LA GRÚA DESPACIO hasta que el robot cuelgue (Ctrl+C: amortiguar ya)")
            t0 = time.monotonic()
            try:
                while self.fase() != "COLGADO" and time.monotonic() - t0 < timeout and self.proc.is_alive():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                pass
            self.log(f"cuerpo: {self.fase()}; amortiguo")
        self.cerrar()

    def cerrar(self):
        if self.mem is None:
            return
        # nunca dejar de publicar con rigidez: primero amortiguar (si estaba mandando)
        if self.proc.is_alive() and self.fase() not in ("ESPERA", "PARADO", "AMORTIGUADO"):
            self.amortiguar()
            time.sleep(float(self.cfg.get("t_amortiguar", 1.0)) + 0.3)
        self.mem.v["orden"][0] = ORDEN_FIN
        self.mem.v["vivo"][0] = 0
        self.proc.join(timeout=3.0)
        if self.proc.is_alive():
            self.proc.terminate()
        self.mem.cerrar(borrar=True)
        self.mem = None


def cargar_cfg():
    import yaml
    with open(os.path.join(RAIZ, "config", "cuerpo.yaml")) as f:
        c = yaml.safe_load(f)
    if os.environ.get("MANIP_MODO"):           # debug | fsm201 (pruebas: comparar con el modo anterior)
        c["modo"] = os.environ["MANIP_MODO"]
    if os.environ.get("MANIP_MASA_TORSO"):
        c["masa_torso"] = float(os.environ["MANIP_MASA_TORSO"])
    return c
