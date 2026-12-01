#!/usr/bin/env bash
# CALIBRAR BRAZOS Y MANOS: espalda recta (fases 0-3) + brazos al reposo, teclado con la cámara, manos a 15 y 5 cm,
# medir los dedos (cámara + toque) y guardar la corrección. Todo por rt/lowcmd (modo debug).
#
#   ./scripts/calibrar_manos.sh robot [--iface eth0] [--cancion peces_en_el_rio_izq8]
#   ./scripts/calibrar_manos.sh sim   [--visor] [--auto] [--escena sim/escenas/piano_50.xml]
#
# Distancia segura del canto de las teclas: 0.45-0.56 m del torso (recomendada 0.50 = ~37.5 cm del pecho).
# docs/calibracion_brazos_matematica.pdf
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
source scripts/entorno.sh > /dev/null 2>&1
[ -f sim/escenas/piano.xml ] || python3 sim/construir_escena.py > /dev/null
case "$MODO" in
  sim)   exec python3 -u calibrar_manos.py --sim "$@" ;;
  robot) exec python3 -u calibrar_manos.py --robot "$@" ;;
  *)     echo "uso: $0 sim|robot [argumentos]"; exit 2 ;;
esac
