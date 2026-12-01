#!/usr/bin/env python3
"""
EJEMPLO: controlar los brazos del H1-2 con arm_sdk (rt/arm_sdk)
===============================================================

Qué hace: mueve el hombro izquierdo hacia adelante y atrás 2 veces.

Con arm_sdk TÚ mandas solo el torso y los brazos (juntas 12 a 26).
Las piernas y el equilibrio los sigue llevando el control de Unitree.
  - Simulador: ./scripts/sim.sh suelo   (robot de pie)
  - Robot real: de pie con el control de Unitree activo (NO en modo debug).

Diferencias con LowCmd:
  - Otro tópico: rt/arm_sdk (el mensaje es el mismo: LowCmd_).
  - Un "PESO" en motor_cmd[27].q dice quién manda los brazos:
        peso 0 -> manda Unitree        peso 1 -> mandas tú
    El peso SIEMPRE se sube y se baja poco a poco (si no, el brazo da un salto).

Cómo funciona:
  1. Conectarse y leer el estado del robot (rt/lowstate).
  2. Subir el peso de 0 a 1 (tomar el control).
  3. Mover el brazo.
  4. Bajar el peso de 1 a 0 (devolver el control a Unitree).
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

JUNTAS_BRAZOS = range(12, 27)
# Orden de las juntas en el mensaje:
#   12    torso
#   13-19 brazo izquierdo    (hombro x3, codo, muñeca x3)
#   20-26 brazo derecho
HOMBRO_IZQ = 13
INDICE_PESO = 27    # el peso de arm_sdk va en motor_cmd[27].q

KP = 100.0          # rigidez de los motores de los brazos
KD = 2.0            # amortiguamiento

DT = 0.002          # periodo del lazo: 2 ms = 500 Hz
T_RAMPA = 2.0       # segundos para subir o bajar el peso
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

    publicador = ChannelPublisher("rt/arm_sdk", LowCmd_)        # para ENVIAR comandos de brazos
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
    return [estado.motor_state[i].q for i in range(27)]


def crear_comando(q_inicial):
    """Arma un comando que deja torso y brazos quietos en su posición actual."""
    cmd = unitree_hg_msg_dds__LowCmd_()
    for i in JUNTAS_BRAZOS:
        cmd.motor_cmd[i].q = q_inicial[i]   # posición deseada [rad]: empezar donde ya está
        cmd.motor_cmd[i].dq = 0.0           # velocidad deseada [rad/s]
        cmd.motor_cmd[i].tau = 0.0          # torque extra [N·m]
        cmd.motor_cmd[i].kp = KP
        cmd.motor_cmd[i].kd = KD
    return cmd


def enviar(publicador, cmd, crc, peso):
    """Pone el peso (0 a 1), calcula el CRC y envía el comando."""
    cmd.motor_cmd[INDICE_PESO].q = peso
    cmd.crc = crc.Crc(cmd)      # siempre justo antes de enviar
    publicador.Write(cmd)


def cambiar_peso(publicador, cmd, crc, desde, hasta):
    """Lleva el peso de `desde` a `hasta` poco a poco, en T_RAMPA segundos."""
    pasos = int(T_RAMPA / DT)
    for k in range(pasos + 1):
        peso = desde + (hasta - desde) * k / pasos
        enviar(publicador, cmd, crc, peso)
        time.sleep(DT)


def angulo_hombro(t, q_inicial):
    """Posición deseada del hombro en el instante t: sube y baja suavemente
    (empieza y termina en q_inicial)."""
    return q_inicial - AMPLITUD * 0.5 * (1 - math.cos(2 * math.pi * t / PERIODO))


# ============================================================================
# MAIN  <-- el programa empieza aquí
# ============================================================================

def main():
    # 1. Conectarse y leer dónde está el robot
    publicador, suscriptor = conectar()
    estado = esperar_estado()
    q_inicial = leer_posiciones(estado)

    # 2. Preparar el comando (brazos quietos donde están)
    cmd = crear_comando(q_inicial)
    crc = CRC()

    # 3. Tomar el control: peso 0 -> 1
    print("Tomando el control de los brazos...")
    cambiar_peso(publicador, cmd, crc, desde=0.0, hasta=1.0)

    # 4. Lazo de control: mover el hombro, 500 veces por segundo
    print("Moviendo el hombro izquierdo...")
    t0 = time.time()
    while time.time() - t0 < DURACION:
        t = time.time() - t0
        cmd.motor_cmd[HOMBRO_IZQ].q = angulo_hombro(t, q_inicial[HOMBRO_IZQ])
        enviar(publicador, cmd, crc, peso=1.0)
        time.sleep(DT)

    # 5. Devolver el control a Unitree: peso 1 -> 0
    print("Devolviendo el control...")
    cmd.motor_cmd[HOMBRO_IZQ].q = q_inicial[HOMBRO_IZQ]
    cambiar_peso(publicador, cmd, crc, desde=1.0, hasta=0.0)
    print("Listo")


if __name__ == "__main__":
    main()
