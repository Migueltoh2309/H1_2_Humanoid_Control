#!/usr/bin/env python3
"""Tapar o destapar la camara del simulador SIN ROS (hito 3: el vigilante tiene que parar).
    python3 herramientas/tapar_camara.py on | off"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seguidor.memoria_sim import MemoriaSim   # noqa: E402

m = MemoriaSim()
m.tapar(len(sys.argv) > 1 and sys.argv[1] == "on")
print("camara TAPADA" if m.tapada() else "camara destapada")
m.cerrar()
