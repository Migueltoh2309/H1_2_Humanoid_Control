#!/usr/bin/env bash
# Copia el pianista al PC del robot (por SSH) con la MISMA estructura de carpetas que aquí, y comprueba
# que importa y que carga el modelo con el python del robot. NO mueve nada del robot.
#
#   ./scripts/instalar_en_robot.sh                         (WiFi: unitree@192.168.0.143)
#   ROBOT_SSH=unitree@192.168.123.164 ./scripts/instalar_en_robot.sh
#   PY_ROBOT=/ruta/a/python ./scripts/instalar_en_robot.sh
#
# Lo que copia (a ~/MiTo_pruebas/pianista en el robot):
#   tareas/piano                       el pianista (sin tiradas ni vídeos)
#   tareas/manipulacion                E/S del robot (manip/), robot_mujoco, calibración cámara-torso
#   h1_2_sim2real/comun                tabla de juntas
#   h1_2_sim2real/src/.../meshes, mjcf mallas y modelo del H1-2 (compensación de gravedad, control de pie)
#   h1_2_scenes/meshes/inspire_rh56dftp  mallas de las manos
# Después, en el robot:
#   cd ~/MiTo_pruebas/pianista/tareas/piano && ./scripts/espalda_recta.sh robot --ganancia 0.5
set -e
AQUI="$(cd "$(dirname "$0")/.." && pwd)"                 # tareas/piano
REPO="$(cd "$AQUI/../.." && pwd)"                          # H1_2_Humanoid_Control
ROBOT_SSH=${ROBOT_SSH:-unitree@192.168.0.143}
DESTINO=${DESTINO:-MiTo_pruebas/pianista}
PY_ROBOT=${PY_ROBOT:-/home/unitree/utec/manipulacion/.venv/bin/python}   # numpy, yaml, mujoco, cyclonedds, SDK

echo "-> $ROBOT_SSH:~/$DESTINO"
ssh -o ConnectTimeout=10 "$ROBOT_SSH" "mkdir -p ~/$DESTINO"
# la escena de de_pie.py (modelo de la compensación de gravedad): en el robot no se puede generar
[ -f "$AQUI/sim/escenas/de_pie.xml" ] || (cd "$AQUI" && python3 sim/construir_escena.py --de-pie > /dev/null)
cd "$REPO"
rsync -aR --info=stats1 \
  --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'tareas/piano/datos/tiradas' --exclude 'tareas/piano/datos/puesta_en_marcha' \
  --exclude 'tareas/piano/datos/espalda_recta' --exclude 'tareas/piano/datos/de_pie' --exclude 'tareas/piano/datos/ver_piano' --exclude 'tareas/piano/videos' --exclude '*.npz' --exclude '*.wav' \
  --include 'tareas/manipulacion/datos/calibracion/***' --exclude 'tareas/manipulacion/datos/*' \
  tareas/piano tareas/manipulacion/manip tareas/manipulacion/sim tareas/manipulacion/config \
  tareas/manipulacion/datos/calibracion \
  h1_2_sim2real/comun h1_2_sim2real/src/h1_2_sim2real/meshes h1_2_sim2real/src/h1_2_sim2real/mjcf h1_2_scenes/meshes/inspire_rh56dftp \
  "$ROBOT_SSH:$DESTINO/"

# las escenas llevan rutas absolutas de este PC (mallas de las manos): pasarlas a las del robot
ssh "$ROBOT_SSH" "cd ~/$DESTINO && sed -i \"s#$REPO#\$HOME/$DESTINO#g\" tareas/piano/sim/escenas/*.xml"

echo "-> comprobación con $PY_ROBOT"
ssh "$ROBOT_SSH" "cd ~/$DESTINO/tareas/piano && PYTHONNOUSERSITE=1 PYTHONPATH=\$HOME/unitree_sdk2_python:\$PYTHONPATH $PY_ROBOT - <<'EOF'
import importlib, sys
falta = []
for m in ('numpy', 'yaml', 'mujoco', 'cyclonedds', 'unitree_sdk2py'):
    try:
        mod = importlib.import_module(m)
        print(f'  {m:15s} {getattr(mod, \"__version__\", \"ok\")}')
    except Exception as e:
        print(f'  {m:15s} FALTA ({e})')
        falta.append(m)
if falta:
    pip = {'yaml': 'pyyaml'}
    print('FALTAN paquetes: ' + sys.executable + ' -m pip install ' + ' '.join(pip.get(m, m) for m in falta if m != 'unitree_sdk2py'))
    sys.exit(1)
sys.path.insert(0, '.')
from pianista import config as CF
CF.usar_manipulacion()
from pianista.postura import Postura
from pianista.cuerpo_sentado import _juntas
from robot_mujoco import MASA_TORSO
cfg = CF.leer()
J = _juntas()
p = Postura(CF.ESCENA, J.NOMBRES, cfg['cuerpo'], cfg['sentado'], MASA_TORSO)
print(f'  modelo cargado: cuerpo de arriba {p.masa_arriba:.1f} kg; espalda_recta.py lista ({sys.executable})')
EOF"
echo "OK. En el robot:  cd ~/$DESTINO/tareas/piano && PY=$PY_ROBOT ./scripts/espalda_recta.sh robot --iface eth0 --ganancia 0.5"
