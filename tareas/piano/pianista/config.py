"""Configuración (config/*.yaml) y rutas a manipulación (de donde se reutilizan la cinemática
de la tesis, el bloque BRAZO, la MANO por Modbus y el robot en MuJoCo)."""
import os
import sys

import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(RAIZ, "config")
MANIP = os.path.normpath(os.path.join(RAIZ, "..", "manipulacion"))
ESCENA = os.path.join(RAIZ, "sim", "escenas", "piano.xml")


def usar_manipulacion():
    """Pone manipulacion/ en sys.path (paquete `manip` y sim/robot_mujoco)."""
    for p in (MANIP, os.path.join(MANIP, "sim")):
        if p not in sys.path:
            sys.path.insert(0, p)


def leer(nombre="piano"):
    with open(os.path.join(CONFIG, nombre + ".yaml")) as f:
        return yaml.safe_load(f)


def dedos():
    """config/dedos.yaml (herramientas/medir_dedos.py): yemas en el marco de la muñeca."""
    p = os.path.join(CONFIG, "dedos.yaml")
    if not os.path.isfile(p):
        raise SystemExit("falta config/dedos.yaml: python3 herramientas/medir_dedos.py")
    return leer("dedos")
