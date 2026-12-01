#!/usr/bin/env python3
"""
EJEMPLO: controlar el H1-2 con LowCmd (rt/lowcmd)
=================================================

Qué hace: mueve el hombro izquierdo hacia adelante y atrás 2 veces.

Con LowCmd TÚ mandas las 27 juntas del robot (piernas incluidas).
  - Simulador: ./scripts/sim.sh suelo arnes:=true   (robot colgado del arnés)
  - Robot real: SOLO en modo debug (L2+R2) y colgado del arnés.

Cómo funciona:
  1. Conectarse a la red del robot (DDS).
  2. Leer el estado del robot (tópico rt/lowstate).
  3. Armar un comando con la posición deseada de cada junta.
  4. Enviar el comando 500 veces por segundo (tópico rt/lowcmd).
"""
import math
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


# ============================================================================
# CONFIGURACIÓN
# ============================================================================

NUM_JUNTAS = 27
# Orden de las juntas en el mensaje:
#   0-5   pierna izquierda   (cadera x3, rodilla, tobillo x2)
#   6-11  pierna derecha
#   12    torso
#   13-19 brazo izquierdo    (hombro x3, codo, muñeca x3)
#   20-26 brazo derecho
HOMBRO_IZQ = 13

# Ganancias del PD de cada motor: rigidez (KP) y amortiguamiento (KD)
KP = [100, 100, 100, 200, 80, 80] * 2 + [200] + [100] * 14
KD = [3, 3, 3, 5, 2, 2] * 2 + [5] + [2] * 14

DT = 0.002          # periodo del lazo: 2 ms = 500 Hz
DURACION = 8.0      # segundos de movimiento
AMPLITUD = 0.5      # cuánto sube el hombro [rad]
PERIODO = 4.0       # segundos por cada subida y bajada


# ============================================================================
# FUNCIONES
# ============================================================================

ultimo_estado = None    # aquí se guarda el último mensaje que llega del robot


def al_recibir_estado(msg):
    """Se llama sola cada vez que llega un mensaje rt/lowstate."""
    global ultimo_estado
    ultimo_estado = msg


def conectar():
    """Inicia la comunicación DDS y devuelve el publicador de comandos."""
    ChannelFactoryInitialize(1, "lo")       # simulador. Robot real: ChannelFactoryInitialize(0, "eth0")

    suscriptor = ChannelSubscriber("rt/lowstate", LowState_)    # para LEER el estado
    suscriptor.Init(al_recibir_estado, 10)

    publicador = ChannelPublisher("rt/lowcmd", LowCmd_)         # para ENVIAR comandos
    publicador.Init()
    return publicador, suscriptor


def esperar_estado():
    """Espera hasta recibir el primer estado del robot y lo devuelve."""
    print("Esperando rt/lowstate...")
    while ultimo_estado is None:
        time.sleep(0.01)
    return ultimo_estado


def leer_posiciones(estado):
    """Devuelve la posición actual [rad] de las 27 juntas."""
    return [estado.motor_state[i].q for i in range(NUM_JUNTAS)]


def crear_comando(estado, q_inicial):
    """Arma un LowCmd que deja todas las juntas quietas en su posición actual."""
    cmd = unitree_hg_msg_dds__LowCmd_()
    cmd.mode_machine = estado.mode_machine  # hay que copiarlo del robot; si no, ignora el comando
    for i in range(NUM_JUNTAS):
        cmd.motor_cmd[i].mode = 1           # 1 = motor encendido
        cmd.motor_cmd[i].q = q_inicial[i]   # posición deseada [rad]
        cmd.motor_cmd[i].dq = 0.0           # velocidad deseada [rad/s]
        cmd.motor_cmd[i].tau = 0.0          # torque extra [N·m]
        cmd.motor_cmd[i].kp = KP[i]
        cmd.motor_cmd[i].kd = KD[i]
    # Cada motor hace: torque = kp·(q - q_medida) + kd·(dq - dq_medida) + tau
    return cmd


def enviar(publicador, cmd, crc):
    """Calcula el CRC (código de verificación) y envía el comando."""
    cmd.crc = crc.Crc(cmd)      # siempre justo antes de enviar; si está mal, el robot lo descarta
    publicador.Write(cmd)


def angulo_hombro(t, q_inicial):
    """Posición deseada del hombro en el instante t: sube y baja suavemente."""
    return q_inicial - AMPLITUD * 0.5 * (1 - math.cos(2 * math.pi * t / PERIODO))


def amortiguar(publicador, cmd, crc):
    """Al terminar: kp = 0 -> los motores frenan pero ya no sostienen al robot."""
    for i in range(NUM_JUNTAS):
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].kd = 2.0
    enviar(publicador, cmd, crc)


# ============================================================================
# MAIN  <-- el programa empieza aquí
# ============================================================================

def main():
    # 1. Conectarse y leer dónde está el robot
    publicador, suscriptor = conectar()
    estado = esperar_estado()
    q_inicial = leer_posiciones(estado)

    # 2. Preparar el comando (todo quieto donde está)
    cmd = crear_comando(estado, q_inicial)
    crc = CRC()

    # 3. Lazo de control: 500 veces por segundo
    print("Moviendo el hombro izquierdo...")
    t0 = time.time()
    while time.time() - t0 < DURACION:
        t = time.time() - t0
        cmd.motor_cmd[HOMBRO_IZQ].q = angulo_hombro(t, q_inicial[HOMBRO_IZQ])
        enviar(publicador, cmd, crc)
        time.sleep(DT)

    # 4. Terminar
    amortiguar(publicador, cmd, crc)
    print("Listo")


if __name__ == "__main__":
    main()
