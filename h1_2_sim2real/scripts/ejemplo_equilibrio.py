#!/usr/bin/env python3
"""H1-2 de pie con LowCmd: equilibrio + altura ajustable (bajar el torso doblando las rodillas).

El control tiene 3 capas (para las 12 juntas de las piernas):
  1. PD de juntas hacia una POSTURA de pie con el pie plano y el centro de masas sobre la suela.
     La altura se cambia doblando la rodilla: cadera ~ tobillo ~ -rodilla/2.
  2. COMPENSACIÓN DE GRAVEDAD: con el modelo de MuJoCo, el par que necesita cada junta para
     sostener el peso en la postura deseada (va en motor_cmd[i].tau). El PD solo corrige errores.
  3. ESTRATEGIA DE TOBILLO: el cuerpo es un péndulo invertido sobre los tobillos. Si el centro de
     masas se inclina respecto de lo que debería, par en los tobillos = K (e + integral) + D de/dt.
Las capas 2 y 3 solo actúan con los pies apoyados (`soporte`, de 0 a 1 en rampa).

Uso, simulador (dos terminales, las dos con entorno.sh):
  ./scripts/sim.sh suelo arnes:=true          # robot colgado del arnés
  python3 scripts/ejemplo_equilibrio.py
Órdenes por teclado en ESTA terminal (escribir y Enter):
  a      apoyado: activa gravedad + tobillo (cuando los pies ya tocan el suelo)
  c      colgado: los desactiva (antes de subir el arnés)
  10     baja el torso 10 cm (0 = altura normal; máximo ~25)
  q      salir (amortiguado: con el robot de pie, ANTES colgarlo del arnés)
Secuencia: bajar el arnés (tecla 8 del visor) hasta que los pies toquen -> "a" -> seguir bajando
hasta carga 0 % -> quitar el arnés (6) -> probar alturas ("10", "20", "0").

Robot real: modo debug (L2+R2), colgado de la grúa, ChannelFactoryInitialize(0, "eth0"),
y MASA_TORSO = 27.789 (con baterías). Necesita mujoco y el MJCF del robot.
"""
import math
import os
import threading
import time

import mujoco
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

AQUI = os.path.dirname(os.path.abspath(__file__))
MJCF = os.path.join(AQUI, "..", "src", "h1_2_sim2real", "mjcf", "h1_2_escena_suelo.xml")
MASA_TORSO = 27.789          # None = la del modelo (simulador). Robot real con baterías: 27.789

# ---------------------------------------------------------------------------- parámetros
# Ganancias (deploy_real de Unitree; más kd en cadera y rodilla para estar quieto)
KP = np.array([200, 200, 200, 300, 40, 40] * 2 + [200] + [100] * 14, float)
KD = np.array([5, 5, 5, 8, 2, 2] * 2 + [5] + [2] * 14, float)
K_TOBILLO, D_TOBILLO = 800.0, 100.0   # N·m/rad y N·m·s/rad por tobillo (probado en sim)
T_INTEGRAL = 2.0                      # s
PAR_MAX = 60.0                        # N·m, límite del tobillo
VEL_ALTURA = 0.02                     # m/s al cambiar de altura (despacio)
RAMPA_APOYO = 1.5                     # s para que entre/salga la ayuda
DT = 0.002

NOMBRES = [f"{l}_{j}_joint" for l in ("left", "right")
           for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")]
NOMBRES += ["torso_joint"] + [f"{l}_{j}_joint" for l in ("left", "right") for j in
                              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                               "wrist_roll", "wrist_pitch", "wrist_yaw")]
PIERNAS = range(12)
TOB_PITCH, TOB_ROLL = (4, 10), (5, 11)
PLANTA = np.array([0.044, 0.0, -0.045])   # centro de la suela en el marco del tobillo

# ---------------------------------------------------------------------------- modelo
m = mujoco.MjModel.from_xml_path(MJCF)
if MASA_TORSO:
    m.body("torso_link").mass = MASA_TORSO
d = mujoco.MjData(m)
QADR = np.array([m.joint(n).qposadr[0] for n in NOMBRES])
VADR = np.array([m.joint(n).dofadr[0] for n in NOMBRES])
PELVIS, TORSO = m.body("pelvis").id, m.body("torso_link").id
PIES = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]


def postura_piernas(rodilla):
    """Pie plano y torso derecho: cadera + rodilla + tobillo = 0 (como la de pie de Unitree)."""
    cadera, tobillo = -rodilla / 2 + 0.02, -rodilla / 2 - 0.02
    return np.array([0, cadera, 0, rodilla, tobillo, 0] * 2, float)


def poner_modelo(q, quat_torso):
    """Copia la postura al modelo; la orientación de la pelvis sale de la IMU (que va en el torso)."""
    d.qpos[:] = m.qpos0
    d.qpos[QADR] = q
    d.qpos[0:3], d.qpos[3:7] = 0.0, [1, 0, 0, 0]
    mujoco.mj_kinematics(m, d)
    R_torso_pelvis = d.xmat[TORSO].reshape(3, 3)
    R_torso = np.zeros(9)
    mujoco.mju_quat2Mat(R_torso, np.asarray(quat_torso, float))
    quat_pelvis = np.zeros(4)
    mujoco.mju_mat2Quat(quat_pelvis, (R_torso.reshape(3, 3) @ R_torso_pelvis.T).ravel())
    d.qpos[3:7] = quat_pelvis
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)


def centro_suelas():
    return sum(0.5 * (d.xpos[b] + d.xmat[b].reshape(3, 3) @ PLANTA) for b in PIES)


def inclinacion():
    """(cabeceo, alabeo) del centro de masas visto desde el centro de los pies [rad]."""
    v = d.subtree_com[PELVIS] - centro_suelas()
    R = d.xmat[PELVIS].reshape(3, 3)
    guinada = math.atan2(R[1, 0], R[0, 0])       # en el marco de los pies (la IMU deriva en guiñada)
    c, s = math.cos(guinada), math.sin(guinada)
    x, y = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    return np.array([math.atan2(x, v[2]), -math.atan2(y, v[2])])


def gravedad():
    """Par de gravedad de las 27 juntas con el peso repartido entre los dos pies (mínima norma)."""
    g = np.zeros(m.nv)
    mujoco.mj_rne(m, d, 0, g)                    # gravedad en coordenadas generalizadas (dq = 0)
    J = []
    for b in PIES:
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, d.xpos[b] + d.xmat[b].reshape(3, 3) @ PLANTA, b)
        J.append(np.vstack([jp, jr]))
    J = np.vstack(J)                             # 12 x nv: fuerza y momento de cada pie
    w = np.linalg.lstsq(J[:, :6].T, g[:6], rcond=None)[0]   # llaves de los pies que sostienen la base
    return (g - J.T @ w)[VADR]


# Tabla bajada [m] -> rodilla [rad] (la pelvis baja al doblar las rodillas con el pie plano)
RODILLAS = np.linspace(0.36, 1.75, 40)
BAJADAS = []
for r in RODILLAS:
    poner_modelo(np.r_[postura_piernas(r), np.zeros(15)], [1, 0, 0, 0])
    BAJADAS.append(d.xpos[PELVIS][2] - centro_suelas()[2])
BAJADAS = BAJADAS[0] - np.array(BAJADAS)
BAJADA_MAX = float(BAJADAS[-1])

# ---------------------------------------------------------------------------- DDS
ChannelFactoryInitialize(1, "lo")          # robot real: ChannelFactoryInitialize(0, "eth0")
estado = None


def al_recibir(msg):
    global estado
    estado = msg


sub = ChannelSubscriber("rt/lowstate", LowState_)
sub.Init(al_recibir, 10)
while estado is None:
    time.sleep(0.01)
pub = ChannelPublisher("rt/lowcmd", LowCmd_)
pub.Init()
crc = CRC()
cmd = unitree_hg_msg_dds__LowCmd_()
cmd.mode_machine = estado.mode_machine

# ---------------------------------------------------------------------------- órdenes por teclado
orden = {"apoyado": False, "bajada": 0.0, "salir": False}


def teclado():
    while not orden["salir"]:
        t = input().strip().lower()
        if t == "a":
            orden["apoyado"] = True
        elif t == "c":
            orden["apoyado"] = False
        elif t == "q":
            orden["salir"] = True
        else:
            try:
                orden["bajada"] = min(max(float(t) / 100, 0.0), BAJADA_MAX)
            except ValueError:
                continue
        print(f"  -> apoyado={orden['apoyado']}  bajada={100 * orden['bajada']:.0f} cm")


threading.Thread(target=teclado, daemon=True).start()
print(f"Órdenes: a (apoyado), c (colgado), número en cm (0..{100 * BAJADA_MAX:.0f}), q (salir)")

# ---------------------------------------------------------------------------- lazo de control
q_inicio = np.array([estado.motor_state[i].q for i in range(27)])
q_brazos = q_inicio[12:].copy()            # torso y brazos: quietos donde estaban
bajada, soporte = 0.0, 0.0
integral, e_ant, de = np.zeros(2), None, np.zeros(2)
t0 = t_ant = time.time()
t_print = 0.0
while not orden["salir"]:
    ahora = time.time()
    dt, t = ahora - t_ant, ahora - t0
    t_ant = ahora
    ls = estado
    q = np.array([ls.motor_state[i].q for i in range(27)])
    quat = np.array(ls.imu_state.quaternion)   # w, x, y, z

    # 1) postura deseada: la altura va hacia la pedida a VEL_ALTURA; los 3 primeros segundos se
    #    pasa de la postura en la que estaba a la de pie
    bajada += np.clip(orden["bajada"] - bajada, -VEL_ALTURA * dt, VEL_ALTURA * dt)
    q_des = np.r_[postura_piernas(np.interp(bajada, BAJADAS, RODILLAS)), q_brazos]
    x = min(t / 3.0, 1.0)
    q_des[:12] = (1 - x) * q_inicio[:12] + x * q_des[:12]

    # 2) soporte: 0 colgado, 1 apoyado (en rampa)
    meta = 1.0 if orden["apoyado"] else 0.0
    soporte += np.clip(meta - soporte, -dt / RAMPA_APOYO, dt / RAMPA_APOYO)

    tau = np.zeros(27)
    if soporte > 0.0:
        # inclinación MEDIDA del centro de masas y la que DEBERÍA tener en la postura deseada
        poner_modelo(q, quat)
        incl_medida = inclinacion()
        poner_modelo(np.r_[q_des[:13], q[13:]], [1, 0, 0, 0])
        incl_deseada = inclinacion()
        tau = gravedad()                         # en la postura DESEADA (no en la medida)

        # 3) estrategia de tobillo
        e = incl_medida - incl_deseada
        if e_ant is None:
            e_ant = e
        de += min(1.0, dt * 2 * math.pi * 15.0) * ((e - e_ant) / max(dt, 1e-4) - de)  # derivada filtrada 15 Hz
        e_ant = e
        if soporte > 0.9:
            integral = np.clip(integral + e * dt / T_INTEGRAL, -0.09, 0.09)
        par = K_TOBILLO * (e + integral) + D_TOBILLO * de
        par[1] *= 0.5                            # el alabeo lo sostiene sobre todo la separación de los pies
        par = np.clip(par, -PAR_MAX, PAR_MAX)
        for j in TOB_PITCH:
            tau[j] += par[0]
        for j in TOB_ROLL:
            tau[j] += par[1]
        tau *= soporte
    else:
        integral[:], e_ant = 0.0, None

    # 4) enviar
    for i in range(27):
        mc = cmd.motor_cmd[i]
        mc.mode, mc.q, mc.dq, mc.tau, mc.kp, mc.kd = 1, q_des[i], 0.0, tau[i], KP[i], KD[i]
    cmd.crc = crc.Crc(cmd)
    pub.Write(cmd)

    if t >= t_print:
        t_print += 1.0
        rpy = np.degrees(ls.imu_state.rpy)
        print(f"t {t:5.1f}s  soporte {soporte:.2f}  bajada {100 * bajada:4.1f} cm  "
              f"cabeceo {rpy[1]:+5.1f}°  alabeo {rpy[0]:+5.1f}°", flush=True)
    time.sleep(max(0.0, DT - (time.time() - ahora)))

# ---------------------------------------------------------------------------- salida
print("Amortiguando")
for i in range(27):
    cmd.motor_cmd[i].kp, cmd.motor_cmd[i].kd, cmd.motor_cmd[i].tau = 0.0, 2.0, 0.0
cmd.crc = crc.Crc(cmd)
pub.Write(cmd)
