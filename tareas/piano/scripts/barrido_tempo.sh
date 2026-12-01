#!/bin/bash
# Barrido de tempo en el simulador: ./scripts/barrido_tempo.sh noche_de_paz 120 130 140 ...
# Una tirada por tempo (datos/tiradas/) y una línea de resumen por tempo en datos/barridos/<canción>.txt
cd "$(dirname "$0")/.."
source scripts/entorno.sh
c=$1; shift
mkdir -p datos/barridos
for t in "$@"; do
    r=$(timeout 300 python3 tocar.py --sim --cancion "$c" --tempo "$t" 2>&1 | grep -E "RESULT|no hay digit" | tail -1)
    echo "$c tempo $t: $r" | tee -a "datos/barridos/$c.txt"
done
