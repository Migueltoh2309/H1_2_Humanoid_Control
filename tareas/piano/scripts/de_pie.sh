#!/usr/bin/env bash
# DE PIE: el H1-2 PARADO se mantiene derecho (plan B sin silla): solo el control de postura de pie de
# manipulación, con los brazos quietos y el modelo con las manos del pianista (RH56DFTP).
# Todo por rt/lowcmd (modo debug, L2+R2 o ReleaseMode). Mismo código en el simulador y en el robot.
#
#   ./scripts/de_pie.sh robot [--iface eth0] [--ganancia 0.5 = solo colgado]
#   ./scripts/de_pie.sh sim   [--visor] [--auto]
#
# Fases: 0 leer (COLGADO, pies sin tocar el suelo) · 1 postura de pie colgado · 2 BAJA la grúa ·
#        3 mantener (Enter = fin) · cierre: SUBE la grúa hasta que cuelgue -> amortiguar
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
[ -f ../../h1_2_sim2real/entorno.sh ] && source scripts/entorno.sh > /dev/null 2>&1   # en el robot no hay
VENV_ROBOT=/home/unitree/utec/manipulacion/.venv/bin/python      # en el robot: numpy, yaml, mujoco, SDK
if [ -z "$PY" ] && [ -x "$VENV_ROBOT" ]; then PY=$VENV_ROBOT; fi
PY=${PY:-python3}
[ -f sim/escenas/de_pie.xml ] || $PY sim/construir_escena.py --de-pie > /dev/null   # H1-2 + RH56DFTP de pie
case "$MODO" in
  sim)   exec $PY -u de_pie.py --sim "$@" ;;
  robot) exec $PY -u de_pie.py --robot "$@" ;;
  *)     echo "uso: $0 sim|robot [argumentos]"; exit 2 ;;
esac
