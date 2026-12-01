#!/usr/bin/env bash
# Hito 2 en el simulador, de principio a fin y sin ventanas: el H1-2 en MuJoCo dentro de cada
# herramienta (sin ROS), estación vacía (nivel 0). Calibración cámara-torso con el ArUco del
# dorso (la IR simulada no tiene el patrón del proyector: como con el emisor apagado), curva de
# pasos y fuerza de la mano. Resultados en datos/.
#   ./scripts/hito2_sim.sh            # todo (~10 min)
#   ./scripts/hito2_sim.sh calibrar   # solo una parte: calibrar | curva | fuerza
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
source scripts/entorno.sh > /dev/null 2>&1
PARTES=${*:-calibrar curva fuerza}
for p in $PARTES; do
    case $p in
        calibrar) python3 herramientas/calibrar.py --sim --escena sim/estaciones/estacion_n0_s0.xml ;;
        curva)    python3 herramientas/curva_pasos.py --sim --lado izq ;;
        fuerza)   python3 herramientas/fuerza_mano.py --sim --dedo indice ;;
    esac < /dev/null 2>&1
done
