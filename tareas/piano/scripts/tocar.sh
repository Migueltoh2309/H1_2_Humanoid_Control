#!/usr/bin/env bash
# El pianista de principio a fin, con los COMANDOS DEL ROBOT (rt/lowstate, rt/lowcmd, rt/arm_sdk y
# Modbus de las manos) en el simulador o en el H1-2 real:
#   secuencia 1  arranque sentado con el arnés: enderezar con la grúa, control de orientación (IMU),
#                aflojar el arnés, brazos al reposo                           (pianista/arranque.py)
#   secuencia 2  teclado con la D435 y giro de cintura hacia él (lazo visual)  (pianista/orientar.py)
#   secuencia 3  medir la mano sobre el teclado: lateral con la cámara, altura por toque (táctil)
#                                                                             (pianista/medir_mano.py)
#   pieza        plan + brazos (rt/arm_sdk) + dedos (Modbus)
#   cierre       brazos abajo, arnés tenso, amortiguar
#
#   ./scripts/tocar.sh sim   [CANCION] [argumentos de tocar.py]
#   ./scripts/tocar.sh robot [CANCION] [--iface eth0] [argumentos de tocar.py]
#
#   ./scripts/tocar.sh sim                                   # Noche de paz, sin visor
#   ./scripts/tocar.sh sim cascabel --visor                  # al terminar, la repite en MuJoCo con sonido
#   ./scripts/tocar.sh sim noche_de_paz --visor-directo --sonido   # todo en directo en el visor
#   ./scripts/tocar.sh sim cascabel --escena sim/escenas/piano_todo.xml   # teclado desplazado y manos mal montadas
#   ./scripts/tocar.sh robot noche_de_paz --iface eth0       # H1-2 REAL (SIN PROBAR): ver abajo
#
# ROBOT REAL (SIN PROBAR TODAVÍA). Antes:
#   * H1-2 sentado en el banco, modo debug (L2+R2, motores amortiguados), brazos colgando, arnés
#     enganchado al cuello; nadie más publica rt/lowcmd; operador en la grúa y con la parada a mano;
#   * manos RH56DFTP por Modbus TCP (las IP de h1_2_juntas), D435 por USB (pyrealsense2);
#   * calibración cámara-torso al día (manipulacion/herramientas/calibrar.py; --calib);
#   * el programa pide teclear PIANO y, en cada paso de la grúa, Enter (enseña el cabeceo de la IMU).
#   Primero, solo el cuerpo:  python3 herramientas/sentado.py --robot --iface eth0
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
MODO=${1:?"sim o robot"}; shift
CANCION=peces_en_el_rio_izq8
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then CANCION=$1; shift; fi
source scripts/entorno.sh > /dev/null 2>&1
[ -f sim/escenas/piano.xml ] || python3 sim/construir_escena.py > /dev/null   # escena = también el modelo
case "$MODO" in
  sim)   exec python3 -u tocar.py --sim --cancion "$CANCION" "$@" ;;
  robot) exec python3 -u tocar.py --robot --cancion "$CANCION" "$@" ;;
  *)     echo "uso: $0 sim|robot [CANCION] [argumentos]"; exit 2 ;;
esac
