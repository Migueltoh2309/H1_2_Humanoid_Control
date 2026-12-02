#!/usr/bin/env bash
# VER EL PIANO: el H1-2 sentado (espalda recta) localiza el teclado con la D435, por fases con Enter.
# Todo por rt/lowcmd (modo debug, L2+R2). Mismo código en el simulador y en el robot.
#
#   ./scripts/ver_piano.sh robot --iface eth0 --ganancia 0.5   (o --solo-camara: sin control)
#   ./scripts/ver_piano.sh sim   [--visor] [--auto] [--escena sim/escenas/silla_baja.xml]
#
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
[ -f ../../h1_2_sim2real/entorno.sh ] && source scripts/entorno.sh > /dev/null 2>&1   # en el robot no hay
VENV_ROBOT=/home/unitree/utec/manipulacion/.venv/bin/python      # en el robot: numpy, yaml, mujoco, SDK
if [ -z "$PY" ] && [ -x "$VENV_ROBOT" ]; then PY=$VENV_ROBOT; fi
PY=${PY:-python3}
[ -f sim/escenas/piano.xml ] || $PY sim/construir_escena.py > /dev/null
case "$MODO" in
  sim)   exec $PY -u ver_piano.py --sim "$@" ;;
  robot) exec $PY -u ver_piano.py --robot "$@" ;;
  *)     echo "uso: $0 sim|robot [argumentos]"; exit 2 ;;
esac
