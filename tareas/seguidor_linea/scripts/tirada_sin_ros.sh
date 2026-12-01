#!/usr/bin/env bash
# Una tirada completa SIN ROS: sim/robot_sim.py (MuJoCo + rt/lowstate + servicio loco + camara en
# memoria) en segundo plano y el seguidor con los mismos comandos que en el robot (--sim solo cambia
# el dominio DDS a 1/lo y la fuente de la camara). Al final, las metricas con verdad de terreno.
#   ./scripts/tirada_sin_ros.sh 2                    # nivel 2
#   ./scripts/tirada_sin_ros.sh 3 --escala 0.5       # argumentos extra para seguidor.py
#   SIM_ARGS="--emisor off" ./scripts/tirada_sin_ros.sh 1
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
N=${1:?nivel 1..4}; shift
source "$AQUI/scripts/entorno_sin_ros.sh"
LOG=${LOG_SIM:-$(mktemp /tmp/robot_sim_XXXX.log)}
python3 "$AQUI/sim/robot_sim.py" --nivel "$N" ${SIM_ARGS:-} > "$LOG" 2>&1 &
SIM=$!
trap 'kill -TERM $SIM 2>/dev/null; wait $SIM 2>/dev/null' EXIT
for _ in $(seq 240); do grep -q "SIM LISTO" "$LOG" && break; sleep 0.5; kill -0 $SIM 2>/dev/null || { cat "$LOG"; exit 1; }; done
grep -q "SIM LISTO" "$LOG" || { echo "el simulador no arranco"; cat "$LOG"; exit 1; }
sleep 2
EXTRA=(); [[ " ${SIM_ARGS:-} " == *" --marcha cinematica "* ]] && EXTRA=(--config-extra "$AQUI/config/planta_cinematica.yaml")
python3 "$AQUI/seguidor.py" --sim "${EXTRA[@]}" --sin-confirmacion --nivel "$N" "$@" 2>&1 | grep -v "multicast"
CSV=$(ls -t "$AQUI"/datos/tiradas/nivel"$N"_*.csv | head -1)
python3 "$AQUI/herramientas/metricas.py" "$CSV" --png 2>&1 | grep -v "Axes3D\|warnings.warn"
grep "% del tiempo real" "$LOG" | tail -3
