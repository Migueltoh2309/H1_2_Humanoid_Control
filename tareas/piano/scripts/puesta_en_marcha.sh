#!/usr/bin/env bash
# PUESTA EN MARCHA del pianista en el H1-2, por etapas (docs/PUESTA_EN_MARCHA.md). Cada etapa añade UNA
# cosa a lo ya probado; no pases a la siguiente hasta que la anterior diga BIEN.
#
#   ./scripts/puesta_en_marcha.sh robot ETAPA [--iface eth0] [argumentos]
#   ./scripts/puesta_en_marcha.sh sim   ETAPA [argumentos]          (ensayo en MuJoCo, sin Enter)
#
#   etapa     qué prueba                                          publica
#   1 leer    rt/lowstate, modo debug, IMU y su signo (con la grúa)  nada
#   2 manos   Modbus de las RH56: dedos, pulgar, táctil              solo Modbus
#   3 camara  D435 + calibración: localiza el teclado               nada
#   4 sujetar primer rt/lowcmd: postura medida al 10 %, sin IMU      rt/lowcmd
#   5 postura secuencia 1 sin brazos (--ganancia 0.5, luego 1)       rt/lowcmd
#   6 brazos  secuencia 1 completa (brazos al reposo y vuelta)      rt/lowcmd
#   7 teclado + secuencia 2: cámara y giro de cintura              + cintura
#   8 mano    + rt/arm_sdk, manos sobre el teclado, secuencia 3 (primer toque de una tecla)
#   9 aire    la pieza entera 5 cm POR ENCIMA de las teclas (no suena nada)
#  10 lenta   la pieza a la mitad de tempo
#  11 pieza   la pieza (= scripts/tocar.sh robot CANCION)
#
# Etapas 9-11 aceptan la canción: ./scripts/puesta_en_marcha.sh robot aire noche_de_paz --iface eth0
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
ETAPA=${1:?"etapa: leer manos camara sujetar postura brazos teclado mano aire lenta pieza"}; shift
CANCION=peces_en_el_rio_izq8
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then CANCION=$1; shift; fi
source scripts/entorno.sh > /dev/null 2>&1
[ -f sim/escenas/piano.xml ] || python3 sim/construir_escena.py > /dev/null
case "$MODO" in
  sim)   M=(--sim); A=(--auto) ;;
  robot) M=(--robot); A=() ;;
  *)     echo "uso: $0 sim|robot ETAPA [CANCION] [argumentos]"; exit 2 ;;
esac
case "$ETAPA" in
  leer|manos|camara|sujetar|postura|brazos)
         exec python3 -u herramientas/puesta_en_marcha.py --etapa "$ETAPA" "${M[@]}" "${A[@]}" "$@" ;;
  teclado|mano)
         exec python3 -u tocar.py "${M[@]}" --cancion "$CANCION" --hasta "$ETAPA" "$@" ;;
  aire)  exec python3 -u tocar.py "${M[@]}" --cancion "$CANCION" --al-aire 0.05 "$@" ;;
  lenta) exec python3 -u tocar.py "${M[@]}" --cancion "$CANCION" --factor 0.5 "$@" ;;
  pieza) exec python3 -u tocar.py "${M[@]}" --cancion "$CANCION" "$@" ;;
  *)     echo "etapa desconocida: $ETAPA"; exit 2 ;;
esac
