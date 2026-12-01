#!/usr/bin/env bash
# ESPALDA RECTA: el H1-2 sentado (cualquier silla) mantiene el torso derecho, por fases con Enter.
# Todo por rt/lowcmd (modo debug, L2+R2). Mismo código en el simulador y en el robot.
#
#   ./scripts/espalda_recta.sh robot [--iface eth0]
#   ./scripts/espalda_recta.sh sim   [--visor] [--auto] [--escena sim/escenas/silla_baja.xml]
#
# Fases: 0 leer (robot encendido, debug, sentado) · 1 LEVANTA el arnés · 2 ACTIVAR control del torso ·
#        3 QUITA carga al arnés · 4 manteniendo (Enter = fin) · cierre: TENSA el arnés -> amortiguar
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
source scripts/entorno.sh > /dev/null 2>&1
[ -f sim/escenas/piano.xml ] || python3 sim/construir_escena.py > /dev/null
case "$MODO" in
  sim)   exec python3 -u espalda_recta.py --sim "$@" ;;
  robot) exec python3 -u espalda_recta.py --robot "$@" ;;
  *)     echo "uso: $0 sim|robot [argumentos]"; exit 2 ;;
esac
