#!/usr/bin/env bash
# TODOS los experimentos del reto en el simulador SIN ROS, con los mismos comandos que en el robot
# (seguidor.py y herramientas/ con --sim = DDS dominio 1 en lo; la camara por memoria compartida).
# Deja todo en resultados/<fecha>/ (un .log por paso + los json/png/csv que da cada herramienta).
#   ./scripts/campania_sin_ros.sh                  # todo
#   ./scripts/campania_sin_ros.sh hito1 tiradas    # solo algunos pasos
#   CARGA_MAX=6 ./scripts/campania_sin_ros.sh      # espera a que la carga del PC baje de esto antes de cada paso
# Pasos: hito1 escalon datos percepcion hito3 tiradas seguridad pruebas
AQUI="$(cd "$(dirname "$0")/.." && pwd)"
cd "$AQUI"
source scripts/entorno_sin_ros.sh
OUT=${OUT:-$AQUI/resultados/$(date +%Y%m%d_%H%M)}
mkdir -p "$OUT"
REP=${REP:-2}
PASOS=("$@"); [ ${#PASOS[@]} -eq 0 ] && PASOS=(hito1 escalon datos percepcion hito3 tiradas seguridad pruebas)
SIM=""

esperar_carga() {
    local max=${CARGA_MAX:-0}
    [ "$max" = 0 ] && return
    while (( $(awk -v m="$max" '{print ($1 > m)}' /proc/loadavg) )); do sleep 30; done
}
nota() { echo "[$(date +%T)] $*" | tee -a "$OUT/campania.log"; }
arrancar() {     # arrancar <log> <args de robot_sim.py>
    local log=$1; shift
    python3 sim/robot_sim.py "$@" > "$log" 2>&1 &
    SIM=$!
    for _ in $(seq 240); do grep -q "SIM LISTO" "$log" && break; sleep 0.5; kill -0 $SIM 2>/dev/null || break; done
    grep -q "SIM LISTO" "$log" || { nota "  el simulador no arranco ($log)"; return 1; }
    sleep 2
}
parar_sim() { [ -n "$SIM" ] && kill -TERM $SIM 2>/dev/null && wait $SIM 2>/dev/null; SIM=""; }
trap 'parar_sim; python3 herramientas/tapar_camara.py off >/dev/null 2>&1' EXIT
filtro() { grep -v "multicast\|Axes3D\|warnings.warn"; }
carga() { echo "carga del PC: $(cut -d' ' -f1-3 /proc/loadavg) (${OMP_NUM_THREADS:-} $(nproc) nucleos)"; }

hito1() {
    nota "== Hito 1: geometria de la camara y calibracion (robot quieto de pie)"
    arrancar "$OUT/hito1_sim.log" --nivel 1 --marcha ninguna --profundidad || return
    { carga; python3 herramientas/geometria_camara.py; } 2>&1 | filtro > "$OUT/hito1_geometria.log"
    python3 herramientas/calibrar_camara.py --sim --n 10 --salida "$OUT/calibracion.json" 2>&1 | filtro > "$OUT/hito1_calibracion.log"
    parar_sim
    tail -6 "$OUT/hito1_calibracion.log" | tee -a "$OUT/campania.log"
}
escalon() {
    nota "== Dinamica: escalon de vyaw y factor_vx (marcha con la politica)"
    arrancar "$OUT/escalon_sim.log" --nivel 1 || return
    { carga; python3 herramientas/escalon_vyaw.py --sim --png; } 2>&1 | filtro > "$OUT/escalon_vyaw.log"
    cp datos/escalon_vyaw.json datos/escalon_vyaw.png "$OUT/" 2>/dev/null
    parar_sim
    arrancar "$OUT/factor_vx_sim.log" --nivel 1 || return
    python3 herramientas/calibrar_vx.py --sim --vx 0.3 2>&1 | filtro > "$OUT/factor_vx.log"
    cp datos/factor_vx.json "$OUT/" 2>/dev/null
    parar_sim
    tail -3 "$OUT/escalon_vyaw.log" "$OUT/factor_vx.log" | tee -a "$OUT/campania.log"
}
dataset() {      # dataset <nivel> <nombre> [args sim]
    local n=$1 nombre=$2; shift 2
    arrancar "$OUT/${nombre}_sim.log" --nivel "$n" "$@" || return
    python3 herramientas/grabar_dataset.py --sim --nivel "$n" --salida "$OUT/$nombre" > "$OUT/${nombre}_grabar.log" 2>&1 &
    local G=$!
    sleep 2
    python3 herramientas/operador_sim.py --nivel "$n" --vx 0.25 2>&1 | filtro > "$OUT/${nombre}_operador.log"
    kill -TERM $G 2>/dev/null; wait $G
    parar_sim
    nota "  $nombre: $(($(wc -l < "$OUT/$nombre/indice.csv") - 1)) fotogramas"
}
datos() {
    nota "== Conjunto de datos: niveles 1 a 3 llevados por el operador (wasd.py en el robot)"
    dataset 1 dataset_n1
    dataset 2 dataset_n2
    dataset 3 dataset_n3
    dataset 3 dataset_n3_emisor_off --emisor off
}
percepcion() {
    nota "== Hito 2: percepcion sobre los datos grabados (fijo vs adaptativo, emisor)"
    for d in dataset_n1 dataset_n2 dataset_n3 dataset_n3_emisor_off; do
        [ -d "$OUT/$d" ] || continue
        python3 herramientas/evaluar_percepcion.py "$OUT/$d" --umbral ambos 2>&1 | filtro > "$OUT/percepcion_$d.log"
        tail -4 "$OUT/percepcion_$d.log" | tee -a "$OUT/campania.log"
    done
}
hito3() {
    nota "== Hito 3: simulacro (ordenes calculadas, NO enviadas) y vigilante al tapar la camara"
    arrancar "$OUT/hito3_sim.log" --nivel 2 || return
    python3 seguidor.py --sim --simulacro --nivel 2 --registro "$OUT/simulacro" > "$OUT/hito3_seguidor.log" 2>&1 &
    local S=$!
    sleep 2
    python3 herramientas/operador_sim.py --nivel 2 --espera 3 > "$OUT/hito3_operador.log" 2>&1 &
    local O=$!
    sleep 30
    python3 herramientas/tapar_camara.py on | tee -a "$OUT/hito3_seguidor.log"
    wait $S
    kill -INT $O 2>/dev/null; wait $O
    python3 herramientas/tapar_camara.py off > /dev/null
    parar_sim
    local csv; csv=$(ls -t "$OUT"/simulacro/nivel2_*.csv | head -1)
    python3 herramientas/grafica_simulacro.py "$csv" 2>&1 | filtro > "$OUT/hito3_grafica.log"
    grep "supervisor\|FIN" "$OUT/hito3_seguidor.log" | filtro | tee -a "$OUT/campania.log"
    cat "$OUT/hito3_grafica.log" | tee -a "$OUT/campania.log"
}
tirada() {       # tirada <nivel> <etiqueta> [args seguidor]
    local n=$1 et=$2; shift 2
    arrancar "$OUT/tirada_${et}_sim.log" --nivel "$n" || return
    { carga; python3 seguidor.py --sim --sin-confirmacion --nivel "$n" --registro "$OUT/tiradas" "$@"; } 2>&1 \
        | filtro > "$OUT/tirada_${et}.log"
    parar_sim
    local csv; csv=$(ls -t "$OUT"/tiradas/nivel"$n"_*.csv | head -1)
    python3 herramientas/metricas.py "$csv" --png 2>&1 | filtro > "$OUT/metricas_${et}.log"
    nota "  $et: $(grep -m1 "EXITO" "$OUT/metricas_${et}.log") · $(grep -m1 "parada:" "$OUT/metricas_${et}.log" | sed 's/  */ /g') · $(grep '% del tiempo real' "$OUT/tirada_${et}_sim.log" | tail -1)"
}
tiradas() {
    nota "== Tiradas por niveles (la primera de cada nivel a mitad de velocidad, como exige el reto)"
    for n in 1 2 3 4; do
        tirada $n "n${n}_mitad" --escala 0.5
        for r in $(seq "$REP"); do tirada $n "n${n}_r$r"; done
    done
}
seguridad() {
    nota "== Seguridad: FSM equivocada y servicio loco colgado"
    arrancar "$OUT/seg_fsm_sim.log" --nivel 1 --fsm 0 || return
    python3 seguidor.py --sim --sin-confirmacion --nivel 1 --registro "$OUT/seguridad" 2>&1 | filtro > "$OUT/seg_fsm.log"
    parar_sim
    tail -1 "$OUT/seg_fsm.log" | tee -a "$OUT/campania.log"
    arrancar "$OUT/seg_loco_sim.log" --nivel 2 || return
    local L; L=$(grep -o "h12_loco=[0-9]*" "$OUT/seg_loco_sim.log" | cut -d= -f2)
    python3 seguidor.py --sim --sin-confirmacion --nivel 2 --registro "$OUT/seguridad" > "$OUT/seg_loco.log" 2>&1 &
    local S=$!
    sleep 14
    kill -STOP "$L"; echo "[$(date +%T.%N)] SIGSTOP al servicio loco ($L)" >> "$OUT/seg_loco.log"
    wait $S
    kill -CONT "$L"
    parar_sim
    grep "supervisor\|FIN\|ATENCION\|SIGSTOP" "$OUT/seg_loco.log" | tee -a "$OUT/campania.log"
}
pruebas() {
    nota "== Pruebas automaticas"
    python3 -m pytest tests -q 2>&1 | tail -3 | tee "$OUT/pruebas.log" | tee -a "$OUT/campania.log"
}

nota "Campania SIN ROS -> $OUT ($(carga))"
for p in "${PASOS[@]}"; do esperar_carga; "$p"; done
nota "Fin."
