"""Conexión con el robot, igual para el programa y las herramientas:

  * robot real: rt/lowstate y rt/arm_sdk por DDS (dominio 0, `iface` del PC2), FSM por el RPC
    "loco"; las manos por Modbus TCP y la cámara por pyrealsense2 los abre cada uno;
  * simulador (`sim`): el H1-2 en MuJoCo en el mismo proceso (sim/robot_mujoco.py), sin ROS ni
    DDS, con la escena `escena` (MJCF de sim/estaciones). Recibe los mismos LowCmd_ y registros.

Devuelve (robot, estado, fsm); `robot` es None en el robot real y, en el simulador, también hace
de fuente de imagen (fotograma, edad) y da los clientes de las manos (cliente_mano).

MODO DEBUG (config/cuerpo.yaml, `modo: debug`; el de las pruebas con el arnés): no hay FSM de Unitree.
Se arranca el control de cuerpo (manip/cuerpo.py: rt/lowcmd de cuerpo entero con el equilibrio), se
hace el procedimiento de la grúa (postura colgado -> bajar -> de pie) y queda en `estado.cuerpo`:
Brazo le manda a él su rt/arm_sdk y `fsm` le pregunta a él (201 = de pie y estable).
"""
import os
import sys

from . import robot_io as IO

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def conectar(sim, iface="eth0", escena=None, visor=False, log=print):
    from .cuerpo import Cuerpo, cargar_cfg
    cfgc = cargar_cfg()
    debug = cfgc["modo"] == "debug"
    robot = None
    if sim:
        sys.path.insert(0, os.path.join(RAIZ, "sim"))
        from robot_mujoco import RobotMujoco
        escena = escena or os.path.join(RAIZ, "sim", "estaciones", "estacion_n0_s0.xml")
        arnes = debug and bool(cfgc["arnes"]["simular"])
        robot = RobotMujoco(escena, visor=visor, log=log, debug=debug, arnes=arnes,
                            alto_colgado=float(cfgc["arnes"]["alto_colgado"]), masa_torso=float(cfgc["masa_torso"]),
                            adelanto_x=float(cfgc["arnes"].get("adelanto_x", 0.0)))
    else:
        IO.iniciar_dds(False, iface)
    estado = IO.Estado(robot)
    estado.cuerpo = None
    if not estado.esperar(5.0):
        sys.exit("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
    if not debug:
        return robot, estado, IO.LectorFsm(robot=robot)
    if os.path.join(RAIZ, "sim") not in sys.path:
        sys.path.insert(0, os.path.join(RAIZ, "sim"))
    from rutas import ESCENA_ROBOT          # el MJCF del robot solo (modelo del equilibrio)
    cuerpo = Cuerpo(cfgc, ESCENA_ROBOT, robot=robot, iface=iface, log=log)
    estado.cuerpo = cuerpo
    if robot is not None:
        robot.cuerpo = cuerpo
    if not cuerpo.poner_en_pie(robot):
        cuerpo.cerrar()
        if robot is not None:
            robot.cerrar()
        sys.exit("el robot no se puso de pie (control de cuerpo en modo debug)")
    return robot, estado, IO.LectorFsm(robot=cuerpo)


def fuente_imagen(robot, emisor=True):
    """La D435: la del simulador en el mismo proceso, o pyrealsense2 en el robot."""
    if robot is not None:
        return robot
    from .fuentes import FuenteRealsense
    return FuenteRealsense(emisor=emisor)
