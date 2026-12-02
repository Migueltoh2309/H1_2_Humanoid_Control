#!/usr/bin/env python3
"""VER EL PIANO — el H1-2 sentado y con la espalda recta encuentra el teclado con la D435 de la cabeza.

La cámara: PROFUNDIDAD nativa (estéreo IR, alineada con IR1) + imagen IR1. No se usa el color: su campo
es más estrecho (no ve las 61 teclas) y la profundidad del estéreo IR no depende de la luz. El simulador
renderiza lo mismo (profundidad e IR1 de la D435, con la misma K) y el robot lo lee con pyrealsense2.

Qué se mide (pianista/vision.py), en el marco del torso (x delante, y a la izquierda, z arriba):
  plano de las teclas blancas (RANSAC) -> ALTURA e INCLINACIÓN; canto delantero -> DISTANCIA y GIRO;
  patrón de las teclas negras -> qué tecla es cuál (dónde está el Do4: el CENTRADO lateral).

No mueve brazos ni cintura: solo mira. Las fases (Enter entre cada una):
  FASES 0-3  las de espalda_recta.py: comprobar, subir arnés, control de la espalda, aflojar arnés
  FASE 4     VER EL PIANO: localizar el teclado, decir qué mover (acercar/alejar, subir/bajar, centrar,
             girar) y guardar la imagen. Enter = volver a mirar (después de mover el piano); FIN = terminar
  CIERRE     tensar el arnés y amortiguar
Con --solo-camara: NO se publica rt/lowcmd, solo se lee. En el robot puede correr A LA VEZ que
espalda_recta.py (otra terminal, con la espalda ya recta) o con el robot derecho en el arnés.

  python3 ver_piano.py --robot --iface eth0 --ganancia 0.5
  python3 ver_piano.py --robot --iface eth0 --solo-camara
  python3 ver_piano.py --sim [--visor] [--auto] [--escena sim/escenas/piano_desp.xml]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
import espalda_recta as ER  # noqa: E402  (fases 0-3, conexión, operador)
from pianista import config as CF  # noqa: E402
from pianista.teclado import Teclado  # noqa: E402

log = ER.log

# =====================================================================================
# 1. VARIABLES
# =====================================================================================
CFG = ER.CFG
TC = CFG["teclado"]
CALIB_CAMARA = os.path.join(CF.MANIP, "datos", "calibracion")   # T_torso_cam (manipulación, la del robot)
SALIDA = os.path.join(RAIZ, "datos", "ver_piano")
N_FOTOGRAMAS = 10                     # se fusionan (mediana por píxel): menos ruido y huecos
# Dónde puede estar el teclado (para buscarlo si no está donde dice la config): canto delantero y altura
# de las teclas en el marco del torso, m
BUSCAR_X = [0.40, 0.50, 0.60]
BUSCAR_Z = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
# Lo que hace falta para tocar (herramientas/distancia_teclado.py y config/piano.yaml)
X_MIN, X_MAX = 0.45, 0.56             # canto delantero de las blancas al torso (recomendado 0.50)
Z_TOL = 0.03                          # altura de las teclas vs config (z_teclas)
Y_TOL = 0.02                          # Do4 respecto de la línea media del robot
GIRO_TOL_DEG = 3.0                    # teclado paralelo al pecho
INCL_TOL_DEG = 3.0                    # teclas horizontales (respecto del torso)
REFINADOS = 2                         # pasadas con la imagen recortada a la franja de las teclas
MARGEN_DELANTE = 0.03                 # m delante del canto (el canto tiene que verse)
MARGEN_FONDO = 0.005                  # m antes del fondo de las blancas (ahí empieza el panel)
CONFIANZA_MIN = 0.05                  # patrón de negras: el mejor pico gana al segundo por esto


# =====================================================================================
# 2. FUNCIONES
# =====================================================================================
def preparar_escena(ctx):
    CF.ESCENA = ctx["escena"]
    tk = Teclado(TC)
    ctx["camara"] = True              # espalda_recta.conectar: la D435 simulada y la verdad del teclado
    ctx["cuerpos_extra"] = ["teclado", "torso_link"] + [tk.nombre_cuerpo(m) for m in tk.midis]


def cargar_calibracion(ruta):
    """T_torso_cam de manipulación (como manip.calibracion.cargar, sin importar la cinemática de la tesis,
    que en el robot no está)."""
    if os.path.isdir(ruta):
        ruta = os.path.join(ruta, "ultima.json")
    with open(ruta) as fh:
        d = json.load(fh)
    d["T_torso_cam"] = np.array(d["T_torso_cam"], float)
    return d


def abrir_camara(ctx):
    if ctx["fuente"] is not None:
        return
    if ctx["sim"]:
        ctx["fuente"] = ctx["robot"]
    else:
        from manip.fuentes import FuenteRealsense
        for intento in range(3):      # la primera imagen a veces no llega: calentar y, si no, reabrir
            try:
                fuente = FuenteRealsense(emisor=True)
            except Exception as e:    # noqa: BLE001
                raise RuntimeError(f"la D435 no abre (pyrealsense2): {e}")
            try:
                for _ in range(15):   # el auto-exposición se asienta: se tiran
                    fuente.fotograma(timeout=10.0)
                ctx["fuente"] = fuente
                break
            except RuntimeError as e:
                log(f"   la D435 no da imagen ({e}); la reabro ({intento + 1}/3)")
                try:
                    fuente.cerrar()
                except Exception:     # noqa: BLE001
                    pass
                time.sleep(2.0)
        else:
            raise RuntimeError("la D435 no da imagen: desconecta y conecta su USB")
    log("   cámara D435 abierta (profundidad + IR1)")


def tomar_fotogramas(ctx, n=N_FOTOGRAMAS):
    fs = []
    for _ in range(n):
        f = ctx["fuente"].fotograma(timeout=5.0, despues_de=time.monotonic())
        if f is None:
            raise RuntimeError("la D435 no da imagen")
        fs.append(f)
    return fs


def localizar(fs, T_torso_cam):
    """El teclado donde dice la config y, si no está ahí, buscándolo en una rejilla de distancias y
    alturas (la ventana del localizador es de +-10 cm en altura). Devuelve el mejor resultado."""
    from pianista.vision import LocalizadorTeclado
    candidatos = [(TC["x_frente"], TC["z_teclas"])] + [(x, z) for z in BUSCAR_Z for x in BUSCAR_X]
    mejor, errores = None, []
    for x, z in candidatos:
        try:
            r = LocalizadorTeclado(dict(TC, x_frente=x, z_teclas=z), T_torso_cam)(fs)
        except (RuntimeError, ValueError, TypeError) as e:
            errores.append(str(e))
            continue
        nota = r["puntos_blancas"] * min(1.0, max(r["confianza_lateral"], 0.0) + 0.5)
        if mejor is None or nota > mejor[0]:
            mejor = (nota, r)
        if (x, z) == candidatos[0] and r["confianza_lateral"] >= CONFIANZA_MIN:
            break                     # estaba donde dice la config: no hace falta buscar
    if mejor is None:
        raise RuntimeError("no encuentro el teclado en la imagen (" + (errores[0] if errores else "?") + ")")
    r = mejor[1]
    # refinado: la ventana del localizador va de 15 cm antes a 15 cm después de las teclas, y detrás está el
    # PANEL del teclado (rampa de ~10 grados, más grande que las teclas): si el teclado no está donde dice
    # la config, el plano salía mezclado teclas + panel (robot 2026-12-02: 8 grados de inclinación falsos).
    # Con la primera estimación se deja SOLO la franja de las teclas y se vuelve a localizar
    for _ in range(REFINADOS):
        x0 = r["x_frente"]
        fs_t = recortar(fs, T_torso_cam, x0 - MARGEN_DELANTE, x0 + TC["largo_blanca"] - MARGEN_FONDO)
        try:
            r2 = LocalizadorTeclado(dict(TC, x_frente=x0, z_teclas=r["z_teclas"]), T_torso_cam)(fs_t, extremos=True)
        except (RuntimeError, ValueError, TypeError):
            break
        r = r2
    # el marco (Rk, tk) respecto del teclado NOMINAL de la config (lo que usa el plan y dibujar), no del de
    # la búsqueda: c_do4 (torso) = Rk·c_nom + tk
    c_nom = np.array([TC["x_frente"], Teclado(TC).y(60), TC["z_teclas"]])
    return dict(r, tk=r["c_do4"] - r["Rk"] @ c_nom)


def recortar(fs, T_torso_cam, x0, x1):
    """Los fotogramas con la profundidad SOLO donde el punto (marco del torso) cae en x0 <= x <= x1."""
    import dataclasses
    from pianista.vision import nube
    out = []
    for f in fs:
        P, u, v = nube(f.prof, f.K_prof, T_torso_cam)
        dentro = (P[:, 0] >= x0) & (P[:, 0] <= x1)
        prof = np.zeros_like(f.prof)
        prof[v[dentro], u[dentro]] = f.prof[v[dentro], u[dentro]]
        out.append(dataclasses.replace(f, prof=prof))
    return out


def nivelar(r, estado):
    """Del marco del torso a uno NIVELADO (mismo origen y rumbo, z vertical) con el alabeo y el cabeceo de
    la IMU: altura, inclinación y distancia del teclado reales, esté como esté el torso (con el arnés no
    queda en 0, y tocando el control lo deja en 0). R_nivel = Ry(cabeceo)·Rx(alabeo) (ZYX sin la guiñada)."""
    import math
    al, ca, _ = [float(x) for x in estado.rpy()]
    cx, sx, cy, sy = math.cos(al), math.sin(al), math.cos(ca), math.sin(ca)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rn = Ry @ Rx
    Rk, tk = Rn @ r["Rk"], Rn @ r["tk"]
    c = Rn @ r["c_do4"]
    n = Rk[:, 2]
    out = dict(r, Rk=Rk, tk=tk, c_do4=c, x_frente=float(c[0]), y_do4=float(c[1]), z_teclas=float(c[2]),
               inclinacion_deg=math.degrees(math.acos(min(1.0, abs(float(n[2]))))),
               guinada_deg=math.degrees(math.atan2(Rk[1, 0], Rk[0, 0])),
               torso_deg=(math.degrees(ca), math.degrees(al)), Rn=Rn)
    return out


def que_mover(r):
    """Lo que tiene que hacer el operador con el piano (lista vacía = está bien)."""
    tk = Teclado(TC)
    y_nom = tk.y(60)
    m = []
    if r["x_frente"] < X_MIN:
        m.append(f"ALEJA el teclado {100 * (0.50 - r['x_frente']):.0f} cm del robot (canto de las blancas a 50 cm del torso)")
    elif r["x_frente"] > X_MAX:
        m.append(f"ACERCA el teclado {100 * (r['x_frente'] - 0.50):.0f} cm al robot (canto de las blancas a 50 cm del torso)")
    dz = r["z_teclas"] - TC["z_teclas"]
    if abs(dz) > Z_TOL:
        m.append(("BAJA" if dz > 0 else "SUBE") + f" el parante {100 * abs(dz):.0f} cm")
    dy = r["y_do4"] - y_nom
    if abs(dy) > Y_TOL:
        m.append(f"CORRE el teclado {100 * abs(dy):.0f} cm hacia la " + ("DERECHA" if dy > 0 else "IZQUIERDA")
                 + " del robot")
    if abs(r["guinada_deg"]) > GIRO_TOL_DEG:
        m.append(f"GIRA el teclado {abs(r['guinada_deg']):.0f} grados para dejarlo paralelo al pecho")
    if r["inclinacion_deg"] > INCL_TOL_DEG:
        m.append(f"las teclas están inclinadas {r['inclinacion_deg']:.1f} grados respecto del torso: nivela el parante "
                 "(o el torso no está derecho)")
    return m


def dibujar(f, r, T_torso_cam, ruta):
    """IR1 con el contorno del teclado encontrado (verde) y el Do4 (rojo)."""
    try:
        import cv2
    except ImportError:
        return None
    img = f.ir if f.ir is not None else np.clip(f.prof * 120, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_GRAY2BGR)
    tk = Teclado(TC)
    y_lo = tk.y(tk.midi_max) - 0.5 * tk.paso_blanca
    y_hi = tk.y(tk.midi_min) + 0.5 * tk.paso_blanca
    x0, z0, L = TC["x_frente"], TC["z_teclas"], TC["largo_blanca"]
    esquinas = np.array([[x0, y_lo, z0], [x0, y_hi, z0], [x0 + L, y_hi, z0], [x0 + L, y_lo, z0]])
    T_cam_torso = np.linalg.inv(T_torso_cam)

    def px(p_nom):
        p = r["Rk"] @ p_nom + r["tk"]
        c = T_cam_torso[:3, :3] @ p + T_cam_torso[:3, 3]
        uv = f.K_prof @ (c / c[2])
        return int(round(uv[0])), int(round(uv[1]))

    pts = np.array([px(p) for p in esquinas], np.int32)
    cv2.polylines(img, [pts], True, (0, 255, 0), 2)
    cv2.circle(img, px(np.array([x0, tk.y(60), z0])), 6, (0, 0, 255), -1)
    cv2.putText(img, f"canto {100 * r['x_frente']:.1f} cm  z {100 * r['z_teclas']:+.1f} cm  giro {r['guinada_deg']:+.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(ruta, img)
    return ruta


def mirar(ctx, n):
    """Una localización: fotogramas -> teclado -> qué mover; guarda imagen y datos."""
    calib = cargar_calibracion(CALIB_CAMARA)
    fs = tomar_fotogramas(ctx)
    base = os.path.join(ctx["salida"], f"vista_{n}")
    f = fs[-1]
    np.savez_compressed(base + ".npz", prof=f.prof, ir=f.ir if f.ir is not None else np.zeros(0), K=f.K_prof,
                        T_torso_cam=calib["T_torso_cam"])
    try:
        r = localizar(fs, calib["T_torso_cam"])
    except RuntimeError as e:
        log(f"   NO VEO EL TECLADO: {e}. Mira {base}.npz (lo que vio la cámara)")
        ctx["resumen"].setdefault("vistas", []).append({"n": n, "error": str(e)})
        return False
    r_torso = r
    r = nivelar(r, ctx["estado"])
    # el contorno se proyecta con el marco del TORSO (el de la cámara); el texto, con los valores nivelados
    dibujar(f, dict(r_torso, x_frente=r["x_frente"], z_teclas=r["z_teclas"], guinada_deg=r["guinada_deg"]),
            calib["T_torso_cam"], base + ".png")
    log(f"   TECLADO ENCONTRADO (calibración cámara-torso del {calib.get('fecha', '?')}; torso con cabeceo "
        f"{r['torso_deg'][0]:+.1f} y alabeo {r['torso_deg'][1]:+.1f} grados, medido como si estuviera derecho):")
    log(f"     distancia: canto de las blancas a {100 * r['x_frente']:.1f} cm del torso   (bien: {100 * X_MIN:.0f}-{100 * X_MAX:.0f})")
    log(f"     altura:    teclas a {100 * r['z_teclas']:+.1f} cm sobre la pelvis           (config: {100 * TC['z_teclas']:+.0f} +-{100 * Z_TOL:.0f})")
    dy = r["y_do4"] - Teclado(TC).y(60)
    log(f"     centrado:  teclado corrido {100 * abs(dy):.1f} cm a la " + ("IZQUIERDA" if dy > 0 else "DERECHA")
        + f" del robot              (bien: +-{100 * Y_TOL:.0f})")
    log(f"     giro {r['guinada_deg']:+.1f} grados, inclinación {r['inclinacion_deg']:.1f} grados, "
        f"confianza de qué tecla es cuál {r['confianza_lateral']:.2f} (mín. {CONFIANZA_MIN})")
    log_extra = {k: round(float(r[k]), 4) for k in ("x_frente", "y_do4", "z_teclas", "guinada_deg", "inclinacion_deg",
                                                    "confianza_lateral", "residuo_canto_mm")}
    log_extra.update(puntos=r["puntos"], puntos_blancas=r["puntos_blancas"])
    ER.log_archivo(f"   detalle: {log_extra}")
    if ctx["sim"]:
        from pianista.vision import verdad_sim
        with open(ctx["escena"].replace(".xml", ".json")) as fh:
            esc = json.load(fh)
        if "z_teclas_mundo" in esc:
            v = verdad_sim(ctx["robot"], TC, esc)
            e = 1000 * (r_torso["c_do4"] - v["c_do4"])
            log(f"     (sim) error de la cámara contra la verdad: x {e[0]:+.1f}  y {e[1]:+.1f}  z {e[2]:+.1f} mm, "
                f"giro {r_torso['guinada_deg'] - v['guinada_deg']:+.2f} grados (marco del torso)")
            log_extra["error_sim_mm"] = [round(float(x), 1) for x in e]
    mover = que_mover(r)
    if r["confianza_lateral"] < CONFIANZA_MIN:
        mover.append("no se sabe bien qué tecla es cuál: que se vea el teclado ENTERO (sin nada encima)")
    if mover:
        log("   MUEVE EL PIANO:")
        for x in mover:
            log(f"     - {x}")
    else:
        log("   EL PIANO ESTÁ BIEN PUESTO para tocar.")
    log(f"   imagen: {base}.png")
    ctx["resumen"].setdefault("vistas", []).append(dict(log_extra, n=n, mover=mover))
    ctx["ok"] = not mover
    return not mover


def fase0_solo_leer(ctx):
    """--solo-camara en el robot: solo LEE (rt/lowstate para la IMU y la D435). Puede correr a la vez que
    espalda_recta.py (que es quien publica rt/lowcmd y sostiene la espalda), o con el robot en el arnés."""
    ER.paso("FASE 0 · SOLO CÁMARA (no publico nada en rt/lowcmd)",
            "deja corriendo espalda_recta.py en su fase 4 (espalda recta) o el robot derecho en el arnés",
            "nada; solo leo la IMU y la cámara")
    ER.conectar(ctx)
    hz = ER.hz_lowcmd_ajeno(False)
    c = ER.cabeceo(ctx["estado"])
    log(f"   rt/lowcmd de otro programa: {hz:.0f} Hz " + ("(el control de la espalda está activo)" if hz > 0
        else "(nadie controla: el arnés sostiene)") + f"; {ER.texto_cabeceo(c).strip()}")
    if abs(c) > ER.TOL_DERECHO_DEG:
        log("   OJO: el torso no está derecho; la medida se nivela con la IMU, pero mejor enderézalo")
    ctx["resumen"]["solo_camara"] = {"lowcmd_ajeno_hz": hz, "cabeceo": c}


def fase4_ver_piano(ctx):
    ER.paso("FASE 4 · VER EL PIANO (la cámara de la cabeza; brazos y cintura quietos)",
            "nada encima del teclado, nadie delante de la cámara",
            "mira el teclado y dice si hay que moverlo" + (" (sigue sosteniendo la espalda)" if ctx["cuerpo"] else ""))
    abrir_camara(ctx)
    n = 0
    while True:
        n += 1
        mirar(ctx, n)
        if ctx["sim"] and ctx["auto"]:
            return
        r = input("   >>> Enter = volver a mirar (después de mover el piano) · escribe FIN para terminar: ").strip().upper()
        if r == "FIN":
            return


def cierre(ctx):
    if ctx["cuerpo"] is not None:
        ER.cierre(ctx)
    else:
        log("   Fin de la cámara. No publiqué nada en rt/lowcmd: el robot sigue como estaba.")


# =====================================================================================
# 3. MAIN
# =====================================================================================
def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="MuJoCo (dominio 1, lo)")
    g.add_argument("--robot", action="store_true", help="robot real (dominio 0)")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--escena", help="sim: otra escena (teclado desplazado: sim/escenas/piano_desp.xml)")
    ap.add_argument("--visor", action="store_true")
    ap.add_argument("--auto", action="store_true", help="sim: sin Enter")
    ap.add_argument("--ganancia", type=float, default=1.0, help="control de la espalda (robot: 0.5)")
    ap.add_argument("--solo-camara", action="store_true",
                    help="sin control (no publica rt/lowcmd): el arnés sostiene el torso derecho")
    return ap.parse_args()


def main():
    a = argumentos()
    ctx = {"sim": a.sim, "auto": a.auto, "visor": a.visor, "iface": a.iface, "segundos": 0.0, "ganancia": a.ganancia,
           "escena": os.path.abspath(a.escena) if a.escena else CF.ESCENA,
           "robot": None, "estado": None, "cuerpo": None, "fuente": None, "ok": False,
           "resumen": {"robot": bool(a.robot), "solo_camara": a.solo_camara, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}}
    ctx["salida"] = os.path.join(SALIDA, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(ctx["salida"], exist_ok=True)
    ER.ARCHIVO_LOG = open(os.path.join(ctx["salida"], "log.txt"), "w")
    preparar_escena(ctx)
    try:
        if a.solo_camara and a.robot:
            fase0_solo_leer(ctx)
        else:
            ER.fase0_leer(ctx)
            ER.fase1_subir_arnes(ctx)
        if not a.solo_camara:
            ER.fase2_activar_control(ctx)
            ER.fase3_aflojar_arnes(ctx)
        fase4_ver_piano(ctx)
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
        with open(os.path.join(ctx["salida"], "resumen.json"), "w") as f:
            json.dump(ctx["resumen"], f, indent=1, ensure_ascii=False, default=str)
        log(f"-> {ctx['salida']}")
    os._exit(0 if ctx["ok"] else 1)


if __name__ == "__main__":
    main()
