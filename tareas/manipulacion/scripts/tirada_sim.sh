#!/usr/bin/env bash
# Una tirada en el simulador de principio a fin: manipulacion.py --sim lleva el H1-2 en MuJoCo en el
# mismo proceso (sin ROS ni DDS; los mismos LowCmd_ de rt/arm_sdk y registros Modbus que el robot).
#   ./scripts/tirada_sim.sh NIVEL SEMILLA [argumentos de manipulacion.py]
#   ./scripts/tirada_sim.sh 3 0 --instructor
#   ./scripts/tirada_sim.sh 4 1 --objeto prisma
#   ./scripts/tirada_sim.sh 2 0 --visor          # con el visor de MuJoCo
# Registro en datos/tiradas/; métricas: python3 herramientas/metricas.py datos/tiradas/nivel*
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
N=${1:?nivel}; SEM=${2:?semilla}; shift 2
source scripts/entorno.sh > /dev/null 2>&1
[ -f "sim/estaciones/estacion_n${N}_s${SEM}.xml" ] || python3 sim/construir_estacion.py --nivel "$N" --semilla "$SEM" > /dev/null
timeout 2400 python3 -u manipulacion.py --sim --nivel "$N" --semilla "$SEM" "$@" < /dev/null 2>&1
