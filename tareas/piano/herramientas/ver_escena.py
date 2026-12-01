#!/usr/bin/env python3
"""Visor de la escena QUIETA: el robot sentado (keyframe `de_pie` = postura sentado, brazos en reposo)
frente al teclado, sin simular (sin control el cuerpo se caería sobre el piano). Solo para mirar.

Uso:  python3 herramientas/ver_escena.py [sim/escenas/piano.xml]
"""
import os
import sys
import time

import mujoco
import mujoco.viewer

AQUI = os.path.dirname(os.path.abspath(__file__))
xml = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "..", "sim", "escenas", "piano.xml")
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.lookat[:] = [0.45, 0.0, 0.80]
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 160, -20
    while v.is_running():
        v.sync()
        time.sleep(0.03)
os._exit(0)
