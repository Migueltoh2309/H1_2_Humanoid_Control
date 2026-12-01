#!/usr/bin/env python3
"""CALIBRAR BRAZOS Y MANOS — después de la espalda recta: encontrar el teclado, llevar las manos
encima SIN CHOCAR con el piano, medir dónde quedan los dedos y guardar la corrección para tocar.

Todo por rt/lowcmd en modo debug: los brazos se mandan al control del cuerpo (cuerpo_sentado), que
es el único que publica rt/lowcmd (500 Hz). El mismo código en MuJoCo y en el robot.
El operador activa cada fase con Enter.

  FASES 0-3  las de espalda_recta.py (leer, subir arnés, control del torso, aflojar arnés)
  FASE 4  BRAZOS AL REPOSO      de colgando a delante del pecho, por puntos de paso
  FASE 5  LOCALIZAR EL TECLADO  la D435 lo ve (plano de las teclas, canto, patrón de las negras) y la
                                cintura gira hacia él; se comprueba que la distancia sea SEGURA
  FASE 6  MANOS A 15 cm         encima de su primera posición (la ruta pasa alta: el brazo real va
                                por debajo de la consigna al moverse)
  FASE 7  MANOS A 5 cm          mirar que cada mano esté sobre sus teclas
  FASE 8  MEDIR LOS DEDOS       bajan a las teclas; la cámara mide el error lateral de las yemas y un
                                dedo baja despacio hasta que el táctil toca (altura); se replanifica
  FASE 9  GUARDAR Y RETIRAR     calibración en datos/calibracion_manos/; manos a 5 y 15 cm y reposo
  CIERRE                        brazos abajo, arnés tenso, amortiguar

La matemática de cada fase: docs/calibracion_brazos_matematica.pdf.

  python3 calibrar_manos.py --robot --iface eth0 [--cancion peces_en_el_rio_izq8]
  python3 calibrar_manos.py --sim [--visor] [--auto]
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
import espalda_recta as ER  # noqa: E402  (fases 0-3, conexión, operador)
from pianista import config as CF  # noqa: E402
from pianista import partitura as P  # noqa: E402
from pianista.plan import Planificador  # noqa: E402
from pianista.teclado import Teclado  # noqa: E402

log = ER.log

# =====================================================================================
# 1. VARIABLES
# =====================================================================================
CFG = ER.CFG
CANCION = "peces_en_el_rio_izq8"     # la que se va a tocar (decide la primera posición de cada mano)
# Distancia SEGURA del canto delantero de las teclas blancas al torso (marco del torso, m), del
# barrido herramientas/distancia_teclado.py: dentro de este rango cada mano alcanza sus teclas, la
# muñeca no queda en su tope y las holguras con el mueble y el cuerpo se cumplen
X_MIN, X_MAX = 0.45, 0.56          # recomendado: 0.50 (canto ~37.5 cm por delante del pecho)
Z_TOL = 0.03                          # m: altura de las teclas vista vs la de la config
H_PASO = float(CFG["tiempos"].get("altura_paso", 0.15))   # m: altura de paso de la ida y la vuelta
H_ENCIMA = 0.05                       # m: segunda parada, encima de las teclas
T_IDA = float(CFG["tiempos"]["preparacion"])               # s: reposo -> 15 cm
T_TRAMO = 1.0                         # s: 15 -> 5 cm, 5 cm -> teclas, y vuelta
CALIB_CAMARA = os.path.join(CF.MANIP, "datos", "calibracion")   # T_torso_cam (manipulación)
SALIDA = os.path.join(RAIZ, "datos", "calibracion_manos")


# =====================================================================================
# 2. FUNCIONES
# =====================================================================================
def preparar_escena(ctx):
    """El resto del programa (tocar.py, visión) lee la escena de CF.ESCENA."""
    CF.ESCENA = ctx["escena"]
    tk = Teclado(CFG["teclado"])
    ctx["camara"] = True
    ctx["cuerpos_extra"] = [tk.nombre_cuerpo(m) for m in tk.midis] + ["teclado", "torso_link"]


def fase4_brazos_reposo(ctx):
    ER.esperar_operador(ctx, "FASE 4 · BRAZOS AL REPOSO (de colgando a delante del pecho): mira que no rocen los muslos")
    cuerpo = ctx["cuerpo"]
    cuerpo.subir_brazos()
    n = len(CFG["cuerpo"].get("brazos_subida", [])) + 2
    t0, peor = time.monotonic(), 0.0
    while cuerpo.brazos() != "ARRIBA":
        peor = max(peor, abs(ER.cabeceo(ctx["estado"])))
        if time.monotonic() - t0 > n * float(CFG["cuerpo"]["t_tramo_brazos"]) + 5.0 or cuerpo.fase() != "SENTADO":
            raise RuntimeError(f"los brazos no llegaron al reposo ({cuerpo.estado()})")
        time.sleep(0.02)
    cuerpo.esperar_derecho()
    log(f"  brazos en el reposo; cabeceo máx. al subirlos {peor:.2f} grados")
    ctx["resumen"]["fase4_cabeceo_max"] = peor


def distancia_segura(r):
    """¿El teclado visto está donde se puede tocar sin chocar? r: lo que dio la cámara (marco del torso)."""
    problemas = []
    if not X_MIN <= r["x_frente"] <= X_MAX:
        problemas.append(f"canto a {100 * r['x_frente']:.1f} cm (seguro: {100 * X_MIN:.0f}-{100 * X_MAX:.0f} cm): "
                         + ("ALEJA" if r["x_frente"] < X_MIN else "ACERCA") + " el teclado")
    if abs(r["z_teclas"] - CFG["teclado"]["z_teclas"]) > Z_TOL:
        problemas.append(f"teclas a {100 * r['z_teclas']:+.1f} cm de la pelvis (config {100 * CFG['teclado']['z_teclas']:.0f}): "
                         + ("BAJA" if r["z_teclas"] > CFG["teclado"]["z_teclas"] else "SUBE") + " el parante")
    return problemas


def fase5_localizar_teclado(ctx):
    import tocar as T
    ER.esperar_operador(ctx, "FASE 5 · LOCALIZAR EL TECLADO con la cámara (la cintura girará hacia él, máx. 12 grados)")
    if not ctx["sim"]:
        from manip.fuentes import FuenteRealsense
        ctx["fuente"] = FuenteRealsense(emisor=True)
    else:
        ctx["fuente"] = ctx["robot"]
    a = SimpleNamespace(calib=CALIB_CAMARA, una_mano=None)
    info = T.secuencia2(ctx["fuente"], ctx["robot"], ctx["cuerpo"], CFG, a, ctx["partitura"], log)
    ctx["marco"] = (info.pop("Rk"), info.pop("tk"))
    r = info.get("final", info.get("inicial"))
    log(f"  teclado: canto a {100 * r['x_frente']:.1f} cm del torso, teclas {100 * r['z_teclas']:+.1f} cm sobre la pelvis, "
        f"guiñada {r['guinada_deg']:+.1f} grados")
    ctx["resumen"]["fase5_teclado"] = info
    problemas = distancia_segura(r)
    if problemas:
        raise RuntimeError("FASE 5: " + "; ".join(problemas))
    T.pausar_camara(ctx["robot"])


def crear_brazos_y_manos(ctx):
    """Brazo (trayectorias articulares -> el control del cuerpo, que las mezcla en su rt/lowcmd) y las
    dos manos por Modbus (dedos abiertos, pulgar recogido, FORCE_SET)."""
    from manip import cinematica as C
    from manip.brazo import Brazo
    from manip.compensacion import Compensador
    from manip.mano import Mano
    from pianista.interprete import ManoAsincrona
    cb = CFG["brazo"]
    if not ctx["sim"]:
        cb["rampa_entrada"] = max(float(cb["rampa_entrada"]), 12.0)
    ctx["comp"] = Compensador(ctx["escena"], cb["kp"]) if cb.get("compensar_gravedad") else None
    ctx["brazo"] = Brazo(ctx["estado"], cb, comp=ctx["comp"], robot=ctx["robot"])
    cm = CFG["mano"]
    inicial = [cm["abierto"]] * 4 + list(cm["pulgar"])
    ctx["manos"] = {}
    for lado in C.LADOS:
        mano = Mano(lado, ctx["sim"], velocidad=int(cm["velocidad"]),
                    cliente=ctx["robot"].cliente_mano(lado) if ctx["robot"] is not None else None)
        mano.poner_force_set([cm["force_set"]] * 4 + [300, 300])
        mano.mover(inicial)
        ctx["manos"][lado] = ManoAsincrona(mano, inicial)
    log("  rampa del peso de los brazos (0 -> 1)...")
    ctx["brazo"].rampa_entrada()
    ctx["reposo"] = {lado: ctx["brazo"].consigna(lado) for lado in C.LADOS}


def poses_altura(ctx, dz):
    pl, plan = ctx["pl"], ctx["plan"]
    return {lado: pl.pose(lado, p, dz=dz)[0] for lado, p in plan.p_ini.items()}


def fase6_manos_15cm(ctx):
    ER.esperar_operador(ctx, f"FASE 6 · MANOS a {100 * H_PASO:.0f} cm sobre su primera posición")
    ctx["pl"] = Planificador(CFG, marco=ctx["marco"])
    ctx["plan"] = ctx["pl"].planificar(ctx["partitura"])
    for lado, p in ctx["plan"].p_ini.items():
        log(f"  {lado}: primera posición p={p:g}; error de las yemas {[round(e, 1) for e in ctx['pl'].error_dedos(lado, p)]} mm")
    crear_brazos_y_manos(ctx)
    ctx["brazo"].mover(poses_altura(ctx, H_PASO), duracion=T_IDA)


def fase7_manos_5cm(ctx):
    ER.esperar_operador(ctx, f"FASE 7 · MANOS a {100 * H_ENCIMA:.0f} cm")
    ctx["brazo"].mover(poses_altura(ctx, H_ENCIMA), duracion=T_TRAMO)
    log("  MIRA que cada mano esté encima de las teclas que toca")


def fase8_medir_dedos(ctx):
    import tocar as T
    ER.esperar_operador(ctx, "FASE 8 · BAJAR A LAS TECLAS y MEDIR los dedos (cámara + un toque suave con el táctil)")
    ctx["brazo"].mover(ctx["plan"].q_ini, duracion=T_TRAMO)
    if ctx["comp"] is not None:
        for lado in ctx["reposo"]:
            ctx["brazo"].asentar(lado, segundos=0.4, veces=3)
    a = SimpleNamespace(calib=CALIB_CAMARA, una_mano=None)
    ctx["pl"], ctx["plan"], info = T.secuencia3(ctx["fuente"], ctx["robot"], ctx["brazo"], ctx["manos"], ctx["estado"],
                                                CFG, a, ctx["partitura"], ctx["pl"], ctx["plan"], ctx["comp"], log)
    ctx["resumen"]["fase8_manos"] = info
    residuo = max(abs(v["residuo_teclas_mm"]) for v in info["despues"].values())
    log(f"  corrección (mm, marco del teclado): {info['ajuste_mm']}; los dedos quedan a ≤ {residuo:.1f} mm del centro")
    if residuo > 3.0:
        raise RuntimeError(f"los dedos quedan a {residuo:.1f} mm del centro de sus teclas (> 3 mm)")


def fase9_guardar_y_retirar(ctx):
    os.makedirs(SALIDA, exist_ok=True)
    pl = ctx["pl"]
    datos = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "cancion": ctx["partitura"].titulo,
             "Rk": np.asarray(pl.Rk).tolist(), "tk": np.asarray(pl.tk_).tolist(),
             "ajuste_m": {lado: np.asarray(v).tolist() for lado, v in pl.ajuste.items()},
             "teclado": ctx["resumen"].get("fase5_teclado")}
    ruta = os.path.join(SALIDA, time.strftime("%Y%m%d_%H%M%S") + ".json")
    with open(ruta, "w") as f:
        json.dump(datos, f, indent=1, default=str)
    log(f"FASE 9 · calibración guardada en {ruta}; RETIRO las manos (5 cm, {100 * H_PASO:.0f} cm, reposo)")
    retirar(ctx)


def retirar(ctx):
    """Dedos abiertos -> 5 cm -> altura de paso -> reposo -> rampa de salida (la ida al revés)."""
    brazo = ctx.get("brazo")
    if brazo is None:
        return
    for m in ctx["manos"].values():
        m.poner(0, CFG["mano"]["abierto"])
    if ctx.get("plan") is not None:
        brazo.mover(poses_altura(ctx, H_ENCIMA), duracion=T_TRAMO)
        brazo.mover(poses_altura(ctx, H_PASO), duracion=T_TRAMO)
    brazo.mover(ctx["reposo"], duracion=T_IDA)
    brazo.rampa_salida(1.0)
    brazo.parar()
    for m in ctx["manos"].values():
        m.parar()
    ctx["brazo"] = None


def cierre(ctx):
    """Brazos fuera (si estaban), brazos abajo, arnés tenso y amortiguar (pianista/arranque.terminar)."""
    from pianista import arranque as ARR
    try:
        retirar(ctx)
    except Exception as e:      # noqa: BLE001
        log(f"retirar: {e}")
    if ctx["cuerpo"] is None:
        return
    if ctx["sim"]:
        ARR.terminar(ctx["cuerpo"], ctx["estado"], CFG, robot=ctx["robot"], log=log)
    else:
        if ctx["cuerpo"].fase() == "SENTADO" and ctx["cuerpo"].brazos() == "ARRIBA":
            ctx["cuerpo"].bajar_brazos()
        ER.cierre(ctx)


# =====================================================================================
# 3. MAIN
# =====================================================================================
def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--robot", action="store_true")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--cancion", default=CANCION)
    ap.add_argument("--escena", help="sim: otra escena (otra silla, teclado desplazado...)")
    ap.add_argument("--visor", action="store_true")
    ap.add_argument("--auto", action="store_true", help="sim: sin Enter")
    return ap.parse_args()


def main():
    a = argumentos()
    ctx = {"sim": a.sim, "auto": a.auto, "visor": a.visor, "iface": a.iface, "segundos": 0.0,
           "escena": os.path.abspath(a.escena) if a.escena else CF.ESCENA,
           "robot": None, "estado": None, "cuerpo": None, "fuente": None, "brazo": None, "manos": {},
           "partitura": P.cargar(a.cancion), "plan": None,
           "resumen": {"robot": bool(a.robot), "cancion": a.cancion, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}}
    preparar_escena(ctx)
    ok = False
    try:
        ER.fase0_leer(ctx)
        ER.fase1_subir_arnes(ctx)
        ER.fase2_activar_control(ctx)
        ER.fase3_aflojar_arnes(ctx)
        fase4_brazos_reposo(ctx)
        fase5_localizar_teclado(ctx)
        fase6_manos_15cm(ctx)
        fase7_manos_5cm(ctx)
        fase8_medir_dedos(ctx)
        fase9_guardar_y_retirar(ctx)
        ok = True
    except KeyboardInterrupt:
        print()
        log("Ctrl+C")
    except (RuntimeError, SystemExit) as e:
        log(f"PARO: {e}")
    finally:
        cierre(ctx)
        if ctx["robot"] is not None:
            ctx["robot"].cerrar()
        os.makedirs(SALIDA, exist_ok=True)
        with open(os.path.join(SALIDA, "ultimo_resumen.json"), "w") as f:
            json.dump(ctx["resumen"], f, indent=1, ensure_ascii=False, default=str)
        log("CALIBRACIÓN " + ("BIEN" if ok else "NO TERMINADA"))
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
