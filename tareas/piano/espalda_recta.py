#!/usr/bin/env python3
"""ESPALDA RECTA — el H1-2 SENTADO (en cualquier silla) mantiene el torso derecho.

Todo por rt/lowcmd en modo debug (L2+R2): el MISMO código corre en MuJoCo y en el robot.
El operador activa cada fase con Enter; mientras espera, se ve el cabeceo del torso en vivo.

  FASE 0  LEER       robot encendido y sentado: comprobar que se puede mandar (no publica nada)
  FASE 1  ARNÉS ↑    el operador sube la grúa hasta que el torso quede derecho
  FASE 2  CONTROL    se activa el control de orientación del torso
  FASE 3  ARNÉS ↓    el operador afloja el cable (sin soltarlo): el control sostiene solo
  FASE 4  MANTENER   espalda recta hasta que el operador pulse Enter
  CIERRE             el operador tensa el arnés y los motores quedan amortiguados (como en debug)

Ley de control (pianista/postura.py), en las dos caderas (hip_pitch), cada 2 ms:
    e      = cabeceo_IMU - 0                    (0 = torso derecho)
    tau    = tau_gravedad + K·e + D·w           (w = giróscopo y; par por delante, motor_cmd.tau)
    q_ref  = q_cadera_medida + ∫ Ki·e dt        (consigna, motor_cmd.q)
y el motor aplica  kp·(q_ref - q) - kd·dq + tau.  Rodillas, tobillos y cintura: PD a lo medido.

Uso:
    python3 espalda_recta.py --robot --iface eth0          (en el PC del robot)
    python3 espalda_recta.py --sim [--visor] [--auto]      (MuJoCo; la grúa la mueve un operador simulado)
    python3 espalda_recta.py --sim --escena sim/escenas/silla_baja.xml --auto
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()      # añade manipulacion/ al path: robot_io (DDS) y robot_mujoco (simulador)


# =====================================================================================
# 1. VARIABLES (todo lo que se puede ajustar está aquí)
# =====================================================================================
CFG = CF.leer()                              # config/piano.yaml
CFG_CUERPO = CFG["cuerpo"]                   # ganancias, IMU, cortes (ver la ley de arriba)
CFG_ARNES = CFG["arranque"]                  # grúa simulada

HZ_LOWSTATE_MIN = 100        # Hz: menos que esto y no seguimos
TOL_DERECHO_DEG = 4.0        # fases 1-3: |cabeceo| para dar el torso por derecho (robot 2026-12-02: 0.3 y 1 se quedaban cortos; el operador pidió ±4)
T_DERECHO = 30.0             # s: fases 2-3, lo máximo que espero a que el control lo deje derecho
MAX_ANTES_CONTROL_DEG = 4.0  # fase 1: con más inclinación no se activa el control
PIERNA_SENTADO_MIN_DEG = 45  # fase 0: cadera y rodilla dobladas al menos esto (si no, no está sentado)
CRITERIO_MAX_DEG = 4.0       # fase 4: |cabeceo| máximo para dar la prueba por BIEN
PALABRA = "ESPALDA"          # fase 2: el operador la escribe antes del primer rt/lowcmd
T_AUTO = 2.0                 # s: en el sim con --auto, lo que tarda el "operador" en dar Enter
ESPEJO = [1, -1, -1, 1, -1, 1, -1]   # brazo izquierdo -> derecho

# Índices de motor del H1-2 (orden de unitree_hg): 0-5 pierna izq, 6-11 pierna der, 12 cintura, 13-26 brazos
CADERA = (1, 7)
RODILLA = (3, 9)
TOBILLO = (4, 10)


# =====================================================================================
# 2. FUNCIONES
# =====================================================================================
ARCHIVO_LOG = None          # main lo abre: datos/espalda_recta/<fecha>/log.txt


def log(*x):
    linea = " ".join([time.strftime("%H:%M:%S")] + [str(v) for v in x])
    print(linea, flush=True)
    if ARCHIVO_LOG is not None:
        ARCHIVO_LOG.write(linea + "\n")
        ARCHIVO_LOG.flush()


def log_archivo(*x):
    """Solo al log.txt (no a la pantalla: ahí está la línea del cabeceo en vivo)."""
    if ARCHIVO_LOG is not None:
        ARCHIVO_LOG.write(" ".join([time.strftime("%H:%M:%S")] + [str(v) for v in x]) + "\n")
        ARCHIVO_LOG.flush()


def paso(titulo, tu, robot):
    """Cabecera de cada fase: qué hace el operador y qué hace el robot."""
    print()
    log("=" * 78)
    log(f" {titulo}")
    log(f"   TÚ:     {tu}")
    log(f"   ROBOT:  {robot}")
    log("=" * 78)


def texto_cabeceo(c):
    """'+0.12 grados  DERECHO' / 'inclinado hacia ATRÁS' (+ = hacia delante)."""
    if abs(c) < TOL_DERECHO_DEG:
        donde = "DERECHO"
    else:
        donde = "inclinado hacia DELANTE" if c > 0 else "inclinado hacia ATRÁS"
    return f"cabeceo {c:+6.2f} grados  {donde:24s}"


# ---------------------------------------------------------------- lecturas
def cabeceo(estado):
    """Cabeceo del torso (grados) del cuaternión de la IMU; + = inclinado hacia delante."""
    from pianista.arranque import cabeceo as cab
    return cab(estado)


def alabeo(estado):
    return math.degrees(float(estado.rpy()[0]))


def piernas_deg(q):
    """Media izquierda/derecha de cadera, rodilla y tobillo, en grados: describe la silla."""
    media = lambda par: math.degrees((q[par[0]] + q[par[1]]) / 2)  # noqa: E731
    return {"cadera": media(CADERA), "rodilla": media(RODILLA), "tobillo": media(TOBILLO)}


def hz_lowcmd_ajeno(sim, segundos=1.5):
    """Mensajes/s de rt/lowcmd de OTRO programa. En modo debug nadie publica: tiene que dar 0."""
    if sim:
        return 0.0
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    n = [0]
    sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
    sub.Init(lambda m: n.__setitem__(0, n[0] + 1), 10)
    time.sleep(segundos)
    sub.Close()
    return n[0] / segundos


def check_mode(sim):
    """CheckMode del motion_switcher. Modo debug DE VERDAD = '' (con 'ai' el robot ignora
    rt/lowcmd sin dar ningún error)."""
    if sim:
        return ""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    c = MotionSwitcherClient()
    c.SetTimeout(3.0)
    c.Init()
    code, r = c.CheckMode()
    return (r or {}).get("name", "?") if code == 0 else f"error {code}"


# ---------------------------------------------------------------- operador
def esperar_operador(ctx, texto, t_auto=T_AUTO):
    """Espera Enter mostrando el cabeceo en vivo. Sim con --auto: espera t_auto s.
    Si el control corta mientras tanto, lanza RuntimeError."""
    if ctx["sim"] and ctx["auto"]:
        log(f"{texto}  [auto: sigo en {t_auto:.0f} s]")
        time.sleep(t_auto)
        return
    log(f"   >>> {texto}: pulsa Enter")
    hecho = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), hecho.set()), daemon=True).start()
    while not hecho.wait(0.2):
        cuerpo = ctx["cuerpo"]
        motores = "motores flojos" if cuerpo is None else "control activo"
        sys.stdout.write(f"\r       {texto_cabeceo(cabeceo(ctx['estado']))} ({motores})   ")
        sys.stdout.flush()
        if cuerpo is not None and cuerpo.fase() in ("AMORTIGUADO", "PARADO"):
            print()
            raise RuntimeError(f"el control cortó: {cuerpo.estado()}")
    print()


# ---------------------------------------------------------------- grúa (solo simulador)
def grua_subir_hasta_derecho(ctx):
    """Sim: recoge cable hasta |cabeceo| < TOL_DERECHO_DEG. Devuelve los cm recogidos."""
    paso, recogido = float(CFG_ARNES["enderezar_vel"]) * 0.02, 0.0
    while abs(cabeceo(ctx["estado"])) > TOL_DERECHO_DEG:
        if recogido >= float(CFG_ARNES["enderezar_max"]):
            raise RuntimeError(f"la grúa no lo endereza (cabeceo {cabeceo(ctx['estado']):+.2f})")
        ctx["robot"].grua("bajar", -paso)
        recogido += paso
        time.sleep(0.02)
    time.sleep(0.5)
    return 100 * recogido


def grua_aflojar(ctx):
    """Sim: baja la grúa hasta dejar el cable flojo. Devuelve (holgura m, carga, cabeceo máx.)."""
    holgura_obj = float(CFG_ARNES["holgura_final"])
    ctx["robot"].grua("bajar_hasta_flojo", holgura_obj, float(CFG_ARNES["bajada_vel"]))
    peor, t0 = 0.0, time.monotonic()
    while time.monotonic() - t0 < 30.0:
        peor = max(peor, abs(cabeceo(ctx["estado"])))
        carga, holgura, _ = ctx["robot"].grua("estado")
        if holgura >= holgura_obj - 1e-3 and carga <= float(CFG_ARNES["carga_floja"]):
            return holgura, carga, peor
        time.sleep(0.02)
    raise RuntimeError("la grúa no llegó a dejar el cable flojo")


def grua_tensar(ctx):
    """Sim: recoge cable hasta que lleve la fracción carga_cierre del peso."""
    paso, recogido = float(CFG_ARNES["enderezar_vel"]) * 0.02, 0.0
    tope = float(CFG_ARNES["holgura_final"]) + float(CFG_ARNES["enderezar_max"])
    while ctx["robot"].grua("estado")[0] < float(CFG_ARNES["carga_cierre"]) and recogido < tope:
        ctx["robot"].grua("bajar", -paso)
        recogido += paso
        time.sleep(0.02)


# ---------------------------------------------------------------- conexión
def conectar(ctx):
    """Robot: DDS en la interfaz. Sim: arranca MuJoCo con el robot sentado, amortiguado, brazos
    colgando y el arnés enganchado (el torso cae hasta que lo para el cable)."""
    from manip import robot_io as IO
    if ctx["sim"]:
        from robot_mujoco import RobotMujoco
        colgando = np.array(CFG_ARNES["brazos_colgando"], float)
        extra = {}
        if ctx.get("camara"):                # calibrar_manos.py: la D435 simulada y la verdad del teclado
            extra = {"camara": True, "hz_camara": 5.0, "cuerpos_extra": ctx.get("cuerpos_extra", [])}
        brazos = ctx.get("brazos_ini")       # mano_al_teclado.py: los del robot real (14), si no colgando
        brazos = np.asarray(brazos, float) if brazos is not None else np.concatenate([colgando, colgando * ESPEJO])
        ctx["robot"] = RobotMujoco(ctx["escena"], **({"camara": False} | extra), log=log, debug=True, visor=ctx["visor"],
                                   arnes_sentado={"brazos": brazos,
                                                  "holgura": CFG_ARNES["holgura_inicial"]})
    else:
        IO.iniciar_dds(False, ctx["iface"])
    ctx["estado"] = IO.Estado(ctx["robot"])
    if not ctx["estado"].esperar(5.0):
        raise RuntimeError("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
    if ctx["sim"]:
        time.sleep(2.5)


def cfg_con_ganancia(g):
    """Copia de config.cuerpo con las ganancias de piernas, cintura y lazo de la IMU (K, D) por g.
    La primera vez en el robot: g = 0.5 (más blando y con más margen para el retardo); luego 1."""
    import copy
    c = copy.deepcopy(CFG_CUERPO)
    if g != 1.0:
        for k in ("kp_piernas", "kd_piernas"):
            c[k] = [g * x for x in c[k]]
        for k in ("kp_cintura", "kd_cintura", "imu_kp", "imu_kd"):
            c[k] = g * float(c[k])
    return c


def crear_control(ctx):
    """El control del cuerpo sentado (pianista/cuerpo_sentado.py, su propio proceso a 500 Hz).
    `medido=True`: piernas sujetas DONDE ESTÁN (cualquier silla), no en ángulos fijos."""
    from pianista.cuerpo_sentado import CuerpoSentado
    from robot_mujoco import MASA_TORSO
    with open(ctx["escena"].replace(".xml", ".json")) as f:
        brazos_reposo = json.load(f)["brazos_reposo"]
    sentado = dict(CFG["sentado"], medido=True)
    g = ctx.get("ganancia", 1.0)
    if g != 1.0:
        log(f"  ganancias de piernas, cintura e IMU x{g}")
    cuerpo = CuerpoSentado(cfg_con_ganancia(g), sentado, brazos_reposo, ctx["escena"], MASA_TORSO,
                           robot=ctx["robot"], iface=ctx["iface"], log=log)
    ctx["estado"].cuerpo = cuerpo
    if ctx["robot"] is not None:
        ctx["robot"].cuerpo = cuerpo
    return cuerpo


# ---------------------------------------------------------------- fases
def fase0_leer(ctx):
    """Robot encendido, sentado y en debug: comprobar todo SIN publicar."""
    paso("FASE 0 de 4 · COMPROBAR (no se mueve nada)",
         "robot encendido, en modo debug, sentado en la silla, arnés enganchado y parada de emergencia a mano",
         "nada; solo leo los sensores y compruebo que se le puede mandar")
    conectar(ctx)
    est = ctx["estado"]
    n0 = est.n
    time.sleep(1.0)
    hz = est.n - n0
    ajeno = hz_lowcmd_ajeno(ctx["sim"])
    modo = check_mode(ctx["sim"])
    motores_ok = est.motores_ok()
    pier = piernas_deg(est.q())
    log(f"  rt/lowstate {hz} Hz · rt/lowcmd de otro programa {ajeno:.0f} Hz · CheckMode '{modo}' · "
        f"motores {'sin error' if motores_ok else 'CON ERROR'} · mode_machine {est.mode_machine()}")
    log(f"  piernas (la silla): cadera {pier['cadera']:+.0f}, rodilla {pier['rodilla']:+.0f}, "
        f"tobillo {pier['tobillo']:+.0f} grados · cabeceo {cabeceo(est):+.1f}, alabeo {alabeo(est):+.1f}")
    problemas = []
    if hz < HZ_LOWSTATE_MIN:
        problemas.append(f"rt/lowstate a {hz} Hz")
    if ajeno > 0:
        problemas.append("otro programa publica rt/lowcmd")
    if modo != "":
        problemas.append(f"CheckMode '{modo}': pon el modo debug (L2+R2)")
    if not motores_ok:
        problemas.append("motor con error")
    if abs(pier["cadera"]) < PIERNA_SENTADO_MIN_DEG or abs(pier["rodilla"]) < PIERNA_SENTADO_MIN_DEG:
        problemas.append("las piernas no están de sentado")
    ctx["resumen"]["fase0"] = {"hz": hz, "lowcmd_ajeno": ajeno, "checkmode": modo, "piernas_deg": pier}
    if problemas:
        raise RuntimeError("FASE 0: " + "; ".join(problemas) + ". No publico nada.")
    log("   Todo bien.")
    esperar_operador(ctx, "Cuando estés en la grúa con la parada de emergencia a mano")


def fase1_subir_arnes(ctx):
    paso("FASE 1 de 4 · SUBIR EL ARNÉS",
         f"sube la grúa DESPACIO hasta que el torso quede derecho (abajo debe decir DERECHO: "
         f"cabeceo entre -{TOL_DERECHO_DEG:.0f} y +{TOL_DERECHO_DEG:.0f})",
         "nada; los motores siguen flojos")
    if ctx["sim"]:
        if not ctx["auto"]:
            esperar_operador(ctx, "(sim) el operador simulado sube la grúa")
        cm = grua_subir_hasta_derecho(ctx)
        log(f"  la grúa recogió {cm:.1f} cm: cabeceo {cabeceo(ctx['estado']):+.2f} grados")
    else:
        esperar_operador(ctx, "Cuando diga DERECHO")
    c = cabeceo(ctx["estado"])
    ctx["resumen"]["fase1_cabeceo"] = c
    if abs(c) > MAX_ANTES_CONTROL_DEG:
        raise RuntimeError(f"el torso no está derecho ({c:+.1f} grados): vuelve a correrlo y endereza con la grúa en la fase 1")


def fase2_activar_control(ctx):
    paso("FASE 2 de 4 · ACTIVAR EL CONTROL",
         f"deja el arnés como está (tenso) y escribe {PALABRA} + Enter",
         "toma los motores suavemente y endereza el torso con las caderas; las piernas se quedan donde están")
    if ctx["sim"] and ctx["auto"]:
        log(f"   (sim) se da por escrita la palabra {PALABRA}")
    elif input(f"   >>> Escribe {PALABRA} para activar el control (otra cosa = cancelar): ").strip() != PALABRA:
        raise RuntimeError("cancelado por el operador")
    log("   Activando... espera, no toques la grúa")
    ctx["cuerpo"] = cuerpo = crear_control(ctx)
    cuerpo.arrancar()               # de lo medido a la postura (t_postura s) y luego el lazo de la IMU
    if not cuerpo.esperar("SENTADO", float(CFG_CUERPO["t_postura"]) + 10.0):
        raise RuntimeError(f"el control no llegó a SENTADO ({cuerpo.estado()})")
    derecho = cuerpo.esperar_derecho(tol_deg=TOL_DERECHO_DEG, timeout=T_DERECHO)
    s = cuerpo.estado()
    log(f"   Control ACTIVO: {texto_cabeceo(s['cabeceo_deg'])}")
    log_archivo(f"  rt/lowcmd {CFG_CUERPO['hz']:.0f} Hz, par gravedad {s['tau_gravedad']} N·m, ciclo {s['t_ciclo_ms']} ms, "
                f"derecho {derecho}")
    if not derecho:
        raise RuntimeError("con el arnés tenso el control no deja el torso derecho")


def fase3_aflojar_arnes(ctx):
    paso("FASE 3 de 4 · AFLOJAR EL ARNÉS",
         f"baja la grúa DESPACIO hasta que el cable quede flojo (~{100 * float(CFG_ARNES['holgura_final']):.0f} cm), "
         "SIN soltarlo. Si el torso se va (deja de decir DERECHO): sube la grúa y Ctrl+C",
         "sostiene el torso solo")
    peor = 0.0
    if ctx["sim"]:
        if not ctx["auto"]:
            esperar_operador(ctx, "(sim) el operador simulado baja la grúa")
        holgura, carga, peor = grua_aflojar(ctx)
        log(f"  cable flojo: {100 * holgura:.1f} cm de sobra, carga {100 * carga:.1f} %; cabeceo máx. al aflojar {peor:.2f}")
    else:
        esperar_operador(ctx, "Cuando el cable esté flojo y siga diciendo DERECHO")
    if not ctx["cuerpo"].esperar_derecho(tol_deg=TOL_DERECHO_DEG, timeout=T_DERECHO):
        raise RuntimeError(f"sin el arnés el torso no queda derecho ({ctx['cuerpo'].estado()})")
    log(f"   El robot se sostiene solo: {texto_cabeceo(cabeceo(ctx['estado']))}")
    ctx["resumen"]["fase3_cabeceo_max_aflojando"] = peor


def fase4_mantener(ctx):
    auto = ctx["sim"] and ctx["auto"]
    paso("FASE 4 de 4 · ESPALDA RECTA (sentado)",
         "nada: mira el cabeceo. Cuando quieras terminar, pulsa Enter",
         "mantiene la espalda recta" + (f" ({ctx['segundos']:.0f} s, sim)" if auto else ""))
    fin = threading.Event()
    if not auto:
        threading.Thread(target=lambda: (sys.stdin.readline(), fin.set()), daemon=True).start()
    cabeceos, t0 = [], time.monotonic()
    ctx["cabeceos"] = cabeceos            # si se corta con Ctrl+C, el resumen guarda lo medido hasta ahí
    while not fin.is_set() and (not auto or time.monotonic() - t0 < ctx["segundos"]):
        s = ctx["cuerpo"].estado()
        if s["fase"] != "SENTADO":
            raise RuntimeError(f"el control cortó: {s}")
        cabeceos.append(s["cabeceo_deg"])
        sys.stdout.write(f"\r       {texto_cabeceo(s['cabeceo_deg'])} {time.monotonic() - t0:5.0f} s   (Enter = terminar)   ")
        sys.stdout.flush()
        if len(cabeceos) % 50 == 0:   # cada 10 s, al log.txt
            log_archivo(f"  cabeceo {s['cabeceo_deg']:+.2f}  alabeo {s['alabeo_deg']:+.2f}  integral {s['integral_deg']:+.2f}  "
                        f"tau_g {s['tau_gravedad']}  tau_imu {s['tau_imu']:+.1f}")
        time.sleep(0.2)
    print()
    c = np.array(cabeceos)
    bien = len(c) > 0 and np.abs(c).max() < CRITERIO_MAX_DEG
    log(("   BIEN: " if bien else "   MAL:  ") + f"{len(c) * 0.2:.0f} s sentado, cabeceo medio {c.mean():+.2f}, "
        f"máx |{np.abs(c).max():.2f}| grados (criterio < {CRITERIO_MAX_DEG:.0f})")
    ctx["resumen"].update(cabeceo_medio=float(c.mean()), cabeceo_max=float(np.abs(c).max()), ok=bool(bien))
    return bien


def cierre(ctx):
    """Siempre: si el control está activo, tensar el arnés y AMORTIGUAR (nunca dejar de publicar
    con rigidez). Un Ctrl+C aquí amortigua ya."""
    cuerpo = ctx["cuerpo"]
    if cuerpo is None:
        return
    try:
        if cuerpo.fase() == "SENTADO":
            paso("CIERRE · TERMINAR",
                 "sube la grúa hasta que el cable quede TENSO y sostenga el torso",
                 "sigue sosteniendo; después de tu Enter afloja los motores (como en debug)")
            if ctx["sim"]:
                grua_tensar(ctx)
            else:
                try:
                    esperar_operador(ctx, "Cuando el arnés esté tenso (Ctrl+C = aflojo ya)")
                except KeyboardInterrupt:
                    pass
    finally:
        cuerpo.cerrar()
        log(f"   Motores flojos (amortiguados), {texto_cabeceo(cabeceo(ctx['estado'])).strip()}. Fin: el robot queda en el arnés.")


# =====================================================================================
# 3. MAIN
# =====================================================================================
def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="MuJoCo (dominio 1, lo)")
    g.add_argument("--robot", action="store_true", help="robot real (dominio 0)")
    ap.add_argument("--iface", default="eth0", help="robot: interfaz de la red de los motores")
    ap.add_argument("--escena", help="sim: otra escena (otra silla: sim/construir_escena.py --silla ...)")
    ap.add_argument("--visor", action="store_true", help="sim: abrir el visor de MuJoCo")
    ap.add_argument("--auto", action="store_true", help="sim: sin Enter (operador simulado)")
    ap.add_argument("--segundos", type=float, default=10.0, help="sim --auto: duración de la fase 4")
    ap.add_argument("--ganancia", type=float, default=1.0,
                    help="escala piernas, cintura e IMU (robot, primera vez: 0.5; luego 1)")
    return ap.parse_args()


def main():
    a = argumentos()
    ctx = {                                   # todo lo que comparten las fases
        "sim": a.sim, "auto": a.auto, "visor": a.visor, "iface": a.iface, "segundos": a.segundos, "ganancia": a.ganancia,
        "escena": os.path.abspath(a.escena) if a.escena else CF.ESCENA,
        "robot": None,                        # simulador (None en el robot real)
        "estado": None,                       # último rt/lowstate
        "cuerpo": None,                       # el control (proceso a 500 Hz que publica rt/lowcmd)
        "resumen": {"robot": bool(a.robot), "fecha": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    global ARCHIVO_LOG
    salida = os.path.join(RAIZ, "datos", "espalda_recta", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(salida, exist_ok=True)
    ARCHIVO_LOG = open(os.path.join(salida, "log.txt"), "w")
    ok = False
    try:
        fase0_leer(ctx)
        fase1_subir_arnes(ctx)
        fase2_activar_control(ctx)
        fase3_aflojar_arnes(ctx)
        ok = fase4_mantener(ctx)
    except KeyboardInterrupt:
        print()
        log("Ctrl+C")
    except RuntimeError as e:
        print()
        log(f"PARO: {e}")
    finally:
        cierre(ctx)
        if ctx["robot"] is not None:
            ctx["robot"].cerrar()
        ctx["resumen"]["escena"] = ctx["escena"]
        c = np.array(ctx.get("cabeceos", []), float)
        if len(c) and "cabeceo_max" not in ctx["resumen"]:
            ctx["resumen"].update(cabeceo_medio=float(c.mean()), cabeceo_max=float(np.abs(c).max()),
                                  fase4_segundos=0.2 * len(c), ok=None)
            log(f"fase 4 cortada: {0.2 * len(c):.0f} s, cabeceo medio {c.mean():+.2f}, máx |{np.abs(c).max():.2f}| grados")
        with open(os.path.join(salida, "resumen.json"), "w") as f:
            json.dump(ctx["resumen"], f, indent=1, ensure_ascii=False, default=str)
        log(f"-> {salida}")
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
