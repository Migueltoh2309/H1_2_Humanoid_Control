"""POSTURA SENTADO con la IMU: piernas y cintura del H1-2 sentado en el banco, torso derecho.

Lo que el robot hace sentado (modo debug: nadie más sostiene el cuerpo):

  * el banco carga los muslos y las plantas están en el suelo; lo que hay que SOSTENER es el
    cuerpo de arriba (pelvis + torso + brazos + manos, ~50 kg) colgado de las dos caderas. Su
    centro de masas está por encima y algo por detrás de las caderas, y cuando los brazos van
    al teclado se adelanta: con un PD de posición solo, la cadera cede (el par sale del error)
    y el torso se inclina hacia delante;
  * SOLO EL CABECEO se corrige con las caderas: con el muslo horizontal (cadera -1.57) el eje
    de hip_roll queda VERTICAL y ni hip_yaw ni hip_roll inclinan la pelvis de lado; el alabeo lo
    aguantan los dos muslos apoyados (se vigila, con corte). La cintura (torso_joint) es guiñada.

Ley de control en las dos hip_pitch (iguales), cada ciclo de rt/lowcmd:

    tau      = tau_g  +  f · (K·e + D·w)                    (par por delante, motor_cmd.tau)
    q_cadera = q_sentado + f · integral(Ki·e dt)            (consigna, motor_cmd.q)

  * tau_g: COMPENSACIÓN DE GRAVEDAD con el modelo (MJCF de la escena) en la postura MEDIDA
    (encoders + orientación de la IMU): el momento del peso del cuerpo de arriba alrededor del
    eje de cada cadera. Al adelantar los brazos crece y el PD no tiene que ceder para darlo;
  * e = cabeceo del torso (IMU de torso_link) - referencia (0: derecho); w = giróscopo y.
    K y D: rigidez y amortiguamiento del cabeceo ABSOLUTO (el PD de la cadera solo ve el ángulo
    relativo al muslo, y el muslo también cede sobre el banco);
  * la integral lleva el cabeceo a la referencia en régimen (lo que el modelo no sabe: masas,
    la blandura del banco); con tope y solo cuando el control está activo (f > 0).
  * f: rampa 0 -> 1 al entrar (rampa_imu).

Solo calcula (sin E/S): lo publica pianista/cuerpo_sentado.py, en el simulador y en el robot.
"""
import math

import numpy as np

CADERA = (1, 7)          # left/right_hip_pitch_joint en el orden de motores de unitree_hg
ALABEO_CADERA = (2, 8)
CINTURA = 12
PIERNAS = ("left_hip_yaw_link", "right_hip_yaw_link")
G = 9.81


def rpy_de_cuaternion(qw, qx, qy, qz):
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
    return roll, pitch


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Postura:
    def __init__(self, xml, nombres, cfg, sentado, masa_torso=None):
        """`nombres`: las 27 juntas en el orden de motores; `cfg`: config/piano.yaml `cuerpo`;
        `sentado`: config/piano.yaml `sentado` (cadera, rodilla, tobillo)."""
        import mujoco
        self.mj = mujoco
        self.m = m = mujoco.MjModel.from_xml_path(xml)
        if masa_torso:
            m.body_mass[m.body("torso_link").id] = float(masa_torso)
        self.d = mujoco.MjData(m)
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "de_pie")
        if k >= 0:
            mujoco.mj_resetDataKeyframe(m, self.d, k)
        self.qadr = np.array([m.joint(n).qposadr[0] for n in nombres])
        self.j_cadera = [m.joint(nombres[i]).id for i in CADERA]
        self.cintura_adr = int(m.joint(nombres[CINTURA]).qposadr[0])
        # el cuerpo de arriba: la pelvis y todo lo que cuelga de ella menos las dos piernas
        pelvis = m.body("pelvis").id
        piernas = {m.body(p).id for p in PIERNAS}

        def arriba(b):
            while b != 0:
                if b in piernas:
                    return False
                if b == pelvis:
                    return True
                b = int(m.body_parentid[b])
            return False
        self.cuerpos = np.array([b for b in range(1, m.nbody) if arriba(b)])
        self.masa = m.body_mass[self.cuerpos]
        self.masa_arriba = float(self.masa.sum())

        s = sentado
        piern = [0.0, s["cadera"], 0.0, s["rodilla"], s["tobillo"], 0.0]
        self.q_nom = np.array(piern + piern + [0.0])
        if s.get("q") is not None:
            # OTRA silla: piernas donde las MIDIÓ el robot sentado (12; cintura al centro) en vez de
            # los ángulos nominales; el lazo de la IMU sigue llevando la cadera hasta el torso derecho
            self.q_nom = np.array(list(s["q"])[:12] + [0.0], float)
        self.kp = np.array(cfg["kp_piernas"] + [cfg["kp_cintura"]], float)
        self.kd = np.array(cfg["kd_piernas"] + [cfg["kd_cintura"]], float)
        self.K = float(cfg["imu_kp"])
        self.D = float(cfg["imu_kd"])
        self.Ki = float(cfg["imu_ki"])
        self.tope_int = math.radians(float(cfg["imu_integral_max_deg"]))
        self.par_max = float(cfg["par_cadera_max"])
        self.ref = math.radians(float(cfg.get("cabeceo_ref_deg", 0.0)))
        self.gravedad = bool(cfg.get("compensar_gravedad", True))
        self.integral = 0.0
        self.e = 0.0
        self.alabeo = 0.0
        self.w = 0.0
        self.tau_g = np.zeros(2)
        self.tau_imu = 0.0

    # ------------------------------------------------------------ modelo
    def par_gravedad(self, q, quat_torso):
        """Par (N m) que cada hip_pitch tiene que dar para sostener el cuerpo de arriba, con la
        postura medida q (27) y la orientación del torso de la IMU (wxyz). Reparto 50/50."""
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        # pelvis = torso · Rz(-cintura): la IMU va en torso_link
        c = float(q[CINTURA])
        d.qpos[3:7] = _qmul(np.asarray(quat_torso, float), [math.cos(-c / 2), 0.0, 0.0, math.sin(-c / 2)])
        d.qpos[:3] = 0.0
        self.mj.mj_kinematics(m, d)
        self.mj.mj_comPos(m, d)
        com = (self.masa[:, None] * d.xipos[self.cuerpos]).sum(0) / self.masa_arriba
        peso = np.array([0.0, 0.0, -G * self.masa_arriba])
        tau = np.zeros(2)
        for i, j in enumerate(self.j_cadera):
            # el cuerpo de arriba es el PADRE de la cadera: tau = eje · (r x F) (ver el docstring)
            tau[i] = 0.5 * float(d.xaxis[j] @ np.cross(com - d.xanchor[j], peso))
        return tau

    # ------------------------------------------------------------ un ciclo
    def orden(self, q, dq, quat_torso, gyro, dt, f=1.0, f_grav=1.0):
        """-> (q, dq, kp, kd, tau) de piernas y cintura (13). `f`: peso del lazo de la IMU (0..1),
        `f_grav`: de la compensación de gravedad."""
        self.alabeo, cab = rpy_de_cuaternion(*[float(x) for x in quat_torso])
        self.e = cab - self.ref
        self.w = float(gyro[1])
        if f > 0.0:
            self.integral = float(np.clip(self.integral + self.Ki * self.e * dt, -self.tope_int, self.tope_int))
        self.tau_g = self.par_gravedad(q, quat_torso) if self.gravedad else np.zeros(2)
        self.tau_imu = f * (self.K * self.e + self.D * self.w)
        qc = self.q_nom.copy()
        tau = np.zeros(13)
        for i, j in enumerate(CADERA):
            qc[j] += f * self.integral
            tau[j] = float(np.clip(f_grav * self.tau_g[i] + self.tau_imu, -self.par_max, self.par_max))
        return qc, np.zeros(13), self.kp.copy(), self.kd.copy(), tau
