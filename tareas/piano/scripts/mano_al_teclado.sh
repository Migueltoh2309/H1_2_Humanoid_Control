#!/usr/bin/env bash
# MANO AL TECLADO: sentado y con la espalda recta, una mano encima del teclado sin tocarlo (por ahora solo sim).
#   ./scripts/mano_al_teclado.sh sim [--visor] [--auto] [--mano der|izq]
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
[ -f ../../h1_2_sim2real/entorno.sh ] && source scripts/entorno.sh > /dev/null 2>&1   # en el robot no hay
VENV_ROBOT=/home/unitree/utec/manipulacion/.venv/bin/python      # en el robot: numpy, yaml, mujoco, SDK
if [ -z "$PY" ] && [ -x "$VENV_ROBOT" ]; then PY=$VENV_ROBOT; fi
PY=${PY:-python3}
[ -f sim/escenas/piano.xml ] || $PY sim/construir_escena.py > /dev/null
case "$MODO" in
  sim)   exec $PY -u mano_al_teclado.py --sim "$@" ;;
  robot) exec $PY -u mano_al_teclado.py --robot "$@" ;;
  *)     echo "uso: $0 sim|robot [argumentos]"; exit 2 ;;
esac
