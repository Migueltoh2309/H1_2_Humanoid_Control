#!/usr/bin/env python3
"""DE PIE — el H1-2 PARADO mantiene el cuerpo derecho (plan B si no hay silla).

Usa el control de cuerpo de pie de manipulación (manip/cuerpo.py + manip/equilibrio.py, config en
tareas/manipulacion/config/cuerpo.yaml), el mismo que ya se probó allí, pero SOLO el control de
postura (como espalda_recta.py, de pie): los brazos se sostienen donde están (brazos_quietos), sin la
subida a la pose de reposo de manipulación. El modelo (simulador y compensación de gravedad) es el
del pianista: el H1-2 con las manos RH56DFTP (sim/escenas/de_pie.xml, sim/construir_escena.py
--de-pie). Todo por rt/lowcmd en modo debug: el mismo código en MuJoCo y en el robot. El operador
activa cada fase con Enter.

  FASE 0  LEER        robot COLGADO del arnés (pies unos cm sobre el suelo), en debug, amortiguado.
                      Solo lee: rt/lowstate, nadie más en rt/lowcmd, CheckMode = '', motores, IMU.
  FASE 1  POSTURA     colgado, las piernas van a la postura de pie (rodillas a 26 grados) en 3 s.
  FASE 2  BAJAR GRÚA  el operador baja la grúa DESPACIO (~1 cm/s). El control nota el contacto por el
                      par de las rodillas, mete el equilibrio en rampa y queda DE PIE. Los brazos no
                      se mueven: se sostienen como estaban al empezar la fase 1.
  FASE 3  MANTENER    de pie: inclinación, centro de presiones, par y temperatura en vivo. Enter = fin.
  CIERRE              el operador SUBE la grúa hasta que cuelgue (rodillas sin carga -> COLGADO) y se
                      amortigua.

Ley de control (manip/equilibrio.py): piernas PD a la postura de pie + compensación de gravedad del
cuerpo entero repartida entre los dos pies + ESTRATEGIA DE TOBILLO con la IMU:
    tau_tobillo = tau_g + K (inclinación del CdM + su integral lenta) + D d/dt (inclinación)
La matemática: docs/de_pie_matematica.pdf.

  python3 de_pie.py --robot --iface eth0
  python3 de_pie.py --sim [--visor] [--auto]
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

CF.usar_manipulacion()               # manip/ (cuerpo, equilibrio, robot_io) y sim/ (robot_mujoco, rutas)
import espalda_recta as ER  # noqa: E402  (lecturas, CheckMode, operador, log)

log = ER.log

# =====================================================================================
# 1. VARIABLES
# =====================================================================================
PALABRA = "DEPIE"                     # fase 1: el operador la escribe antes del primer rt/lowcmd
INCL_MAX_DEG = 3.0                    # fase 3: inclinación del centro de masas para dar BIEN
COP_MAX = 0.8                         # fase 3: centro de presiones (fracción del semipié) para dar BIEN
DQ_VIBRA = 0.3                        # fase 1: rad/s rms de las piernas: más es que vibra
T_DE_PIE_MAX = 180.0                  # s: fase 2, cuánto se espera a que quede de pie
# Vigilancia de los motores, en DOS niveles (pares máximos del URDF, h1_2_juntas.TAU_MAX):
#   AVISO  -> RETIRADA: el control SIGUE sosteniendo y se pide subir la grúa (amortiguar de pie lo tira al arnés)
#   PELIGRO -> AMORTIGUAR ya
TEMP_AVISO_C, TEMP_PELIGRO_C = 70, 80  # grados C en cualquier motor
FRAC_AVISO, T_AVISO = 0.6, 1.0         # fracción del par máximo sostenida más de T s
FRAC_PELIGRO, T_PELIGRO = 0.9, 0.3
ALABEO_TOBILLO_AVISO_DEG = 6.0         # |alabeo| de cualquier tobillo (junta) -> RETIRADA
# Postura de pie: rodillas dobladas RODILLA_DEG (manipulación: 26). Más dobladas = centro de masas más bajo
# y más margen para absorber. Cadera y tobillo se reparten el resto para que cadera + rodilla + tobillo = 0
# (torso vertical sobre los pies planos), en la misma proporción que la postura de manipulación (-0.20/-0.26)
RODILLA_DEG = 26.0                     # sim 2026-12-02: 34 da el mismo equilibrio y +50 % de par en el cabeceo del tobillo (que en el robot ya llegó a 57 % y 71 C)
NOMBRE_MOTOR = {4: "cabeceo tobillo izq", 5: "alabeo tobillo izq", 10: "cabeceo tobillo der",
                11: "alabeo tobillo der", 3: "rodilla izq", 9: "rodilla der", 1: "cadera izq", 7: "cadera der"}
SALIDA = os.path.join(RAIZ, "datos", "de_pie")
ESCENA_DE_PIE = os.path.join(RAIZ, "sim", "escenas", "de_pie.xml")   # H1-2 + RH56DFTP, de pie en el suelo


# =====================================================================================
# 2. FUNCIONES
# =====================================================================================
def cfg_cuerpo(ganancia, rodilla_deg=None):
    """config de manipulación (cuerpo.yaml), en modo debug. `ganancia` escala la rigidez de piernas y
    cintura (factor_kp_piernas: colgado Y de pie). Con ganancia < 1 el programa solo prueba la postura
    COLGADO (fase 1) y termina: de pie, reducirla hace que oscile o se vaya hacia delante (manipulación,
    2026-11-12)."""
    from manip.cuerpo import cargar_cfg
    c = cargar_cfg()
    c["modo"] = "debug"
    c["factor_kp_piernas"] = float(ganancia)
    c["permitir_apoyo"] = True
    c["postura_piernas"] = postura_piernas(rodilla_deg or RODILLA_DEG, c["postura_piernas"])
    c["brazos_quietos"] = True        # solo control de postura: los brazos se sostienen donde están
    # ALABEO sin integral y con tope. En el robot real (2026-12-01) un desvío de ~1 grado de la IMU llevó
    # la integral del alabeo a su tope (-36 N·m en los dos tobillos) y los dobló 15-17 grados de lado.
    # Sin ayuda de lado tampoco: con kp 40 en los tobillos las piernas se ladean como un paralelogramo
    # (sim: 6 grados en 1 s). El cabeceo queda igual (IMU + integral).
    if not os.environ.get("DE_PIE_ALABEO_VIEJO"):      # (solo para reproducir el fallo en el sim)
        c["imu_integral_alabeo"] = False
        c["par_imu_max_alabeo"] = 15.0
    return c


def escena_con_tabla(xml, alto):
    """Sim: la escena con una tabla de `alto` m bajo el pie derecho (suelo desigual). Se escribe junto
    a la original (las rutas de las mallas son relativas)."""
    if not alto:
        return xml
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "de_pie"))
    mujoco.mj_forward(m, d)
    b = m.body("right_ankle_roll_link").id
    p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([0.044, 0.0, 0.0])
    caja = (f'<geom name="tabla_pie_der" type="box" pos="{p[0]:.4f} {p[1]:.4f} {alto / 2:.4f}" '
            f'size="0.16 0.07 {alto / 2:.4f}" rgba="0.6 0.45 0.25 1" friction="1 0.005 0.0001"/>')
    with open(xml) as f:
        texto = f.read()
    i = texto.index("<worldbody>") + len("<worldbody>")
    salida = xml.replace(".xml", f"_tabla{int(round(1000 * alto))}mm.xml")
    with open(salida, "w") as f:
        f.write(texto[:i] + "\n    " + caja + texto[i:])
    return salida


def postura_piernas(rodilla_deg, base):
    """Las 12 juntas de las piernas con la rodilla a `rodilla_deg`, la cadera y el tobillo en la proporción de
    `base` (la de config) y cadera + rodilla + tobillo = 0."""
    b = list(base)
    k = math.radians(rodilla_deg)
    reparto = b[1] / (b[1] + b[4])                     # fracción de la cadera (manipulación: -0.20 / -0.46)
    cadera, tobillo = -k * reparto, -k * (1 - reparto)
    for o in (0, 6):
        b[o + 1], b[o + 3], b[o + 4] = cadera, k, tobillo
    return b


def cfg_desvio(c, grados):
    """Sim: un desvío de la IMU en alabeo equivale a pedir esa inclinación de referencia (el control
    cree que 'derecho' está `grados` más allá)."""
    if grados:
        ref = list(c.get("inclinacion_ref_deg", [0.0, 0.0]))
        ref[1] = float(ref[1]) + float(grados)
        c["inclinacion_ref_deg"] = ref
    return c


def tau_max():
    from pianista.cuerpo_sentado import _juntas
    return np.array(_juntas().TAU_MAX, float)


def conectar(ctx):
    """Robot: DDS. Sim: MuJoCo con el robot COLGADO del arnés (pies sobre el suelo), amortiguado."""
    from manip import robot_io as IO
    cfg = ctx["cfg"]
    if ctx["sim"]:
        from robot_mujoco import RobotMujoco
        ctx["robot"] = RobotMujoco(ctx["escena"], camara=False, visor=ctx["visor"], log=log, debug=True, arnes=True,
                                   alto_colgado=float(cfg["arnes"]["alto_colgado"]),
                                   masa_torso=float(cfg["masa_torso"]),
                                   adelanto_x=float(cfg["arnes"].get("adelanto_x", 0.0)))
    else:
        IO.iniciar_dds(False, ctx["iface"])
    ctx["estado"] = IO.Estado(ctx["robot"])
    if not ctx["estado"].esperar(5.0):
        raise RuntimeError("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
    if ctx["sim"]:
        time.sleep(2.0)


def temperaturas(estado):
    m, _ = estado.ultimo()
    t = []
    for i in range(27):
        x = m.motor_state[i].temperature
        t.append(int(max(x)) if hasattr(x, "__len__") else int(x))
    return np.array(t)


def nombre_motor(j):
    return f"motor {j}" + (f" ({NOMBRE_MOTOR[j]})" if j in NOMBRE_MOTOR else "")


class Retirada(Exception):
    """Un motor trabaja demasiado (nivel AVISO): parar la prueba con el control ACTIVO y subir la grúa."""


class Vigilante:
    """Par y temperatura de los motores (lo que el control no mira). revisar() -> (nivel, motivo):
    nivel 0 bien, 1 AVISO (retirada con el control activo), 2 PELIGRO (amortiguar ya)."""

    def __init__(self, ctx):
        self.ctx, self.lim = ctx, tau_max()
        self.desde = {1: None, 2: None}
        self.par_max = np.zeros(27)
        self.temp_max = np.zeros(27)

    def revisar(self):
        est = self.ctx["estado"]
        tau = np.abs(est.tau())
        temp = temperaturas(est)
        self.par_max = np.maximum(self.par_max, tau)
        self.temp_max = np.maximum(self.temp_max, temp)
        if temp.max() > TEMP_PELIGRO_C:
            return 2, f"{nombre_motor(int(temp.argmax()))} a {temp.max()} C"
        if temp.max() > TEMP_AVISO_C:
            return 1, f"{nombre_motor(int(temp.argmax()))} a {temp.max()} C"
        q = est.q()
        for j in (5, 11):
            if abs(math.degrees(q[j])) > ALABEO_TOBILLO_AVISO_DEG:
                return 1, f"{nombre_motor(j)} doblado {math.degrees(q[j]):+.1f} grados (> {ALABEO_TOBILLO_AVISO_DEG:.0f})"
        frac = tau / self.lim
        j = int(frac.argmax())
        ahora = time.monotonic()
        for nivel, umbral, t_min in ((2, FRAC_PELIGRO, T_PELIGRO), (1, FRAC_AVISO, T_AVISO)):
            if frac[j] > umbral:
                self.desde[nivel] = self.desde[nivel] or ahora
                if ahora - self.desde[nivel] > t_min:
                    return nivel, (f"{nombre_motor(j)} a {tau[j]:.0f} N·m ({100 * frac[j]:.0f} % de su máximo) "
                                   f"más de {t_min:g} s")
            else:
                self.desde[nivel] = None
        return 0, ""

    def resumen(self):
        frac = self.par_max / self.lim
        j = int(frac.argmax())
        return {"par_max_Nm": self.par_max.round(1).tolist(), "temp_max_C": self.temp_max.astype(int).tolist(),
                "peor_motor": j, "peor_frac_par": round(float(frac[j]), 3)}


def mostrar(ctx):
    e = ctx["cuerpo"].estado()
    log(f"  {e['fase']:10s} torso (IMU) {e['rpy_deg']} · incl. CdM {e['lean_deg']} · cop {e['cop']} · "
        f"par IMU {e['par_imu']} N·m · rodillas {e['frac_rodilla']} · ciclo {e['t_ciclo_ms']} ms")
    return e


def vigilar(ctx, segundos):
    """Espera `segundos` vigilando cortes del control y de los motores. False si hay que parar."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < segundos:
        e = ctx["cuerpo"].estado()
        if e["corte"]:
            raise RuntimeError(f"el control cortó: {e['corte']}")
        if not ctx["cuerpo"].proc.is_alive():
            raise RuntimeError("el proceso de control murió")
        nivel, motivo = ctx["vigilante"].revisar()
        if nivel == 2:
            ctx["cuerpo"].amortiguar()
            ctx["amortiguado"] = True
            raise RuntimeError(f"PELIGRO en los motores: {motivo} -> amortiguo YA")
        if nivel == 1:
            raise Retirada(f"aviso de los motores: {motivo}")
        tau = ctx["estado"].tau()
        ctx["muestras"].append({"t": time.monotonic(), "tau_tobillos": [float(tau[i]) for i in (4, 5, 10, 11)],
                                **{k: e[k] for k in ("fase", "rpy_deg", "lean_deg", "cop", "par_imu")}})
        time.sleep(0.1)


def esperar_enter(ctx, texto, t_auto=3.0):
    """Enter (robot) mientras vigila; sim --auto: t_auto s."""
    if ctx["sim"] and ctx["auto"]:
        log(f"{texto}  [auto: sigo en {t_auto:.0f} s]")
        vigilar(ctx, t_auto)
        return
    log(f"{texto}  -> Enter")
    hecho = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), hecho.set()), daemon=True).start()
    while not hecho.is_set():
        vigilar(ctx, 0.3)
        e = ctx["cuerpo"].estado()
        sys.stdout.write(f"\r    {e['fase']:10s} torso {e['rpy_deg']} incl. {e['lean_deg']} cop {e['cop']}     ")
        sys.stdout.flush()
    print()


# ---------------------------------------------------------------- fases
def fase0_leer(ctx):
    log("FASE 0 · LEER: robot COLGADO del arnés (pies unos cm sobre el suelo), en debug (no publico nada)")
    conectar(ctx)
    est = ctx["estado"]
    n0 = est.n
    time.sleep(1.0)
    hz = est.n - n0
    ajeno = ER.hz_lowcmd_ajeno(ctx["sim"])
    modo = ER.check_mode(ctx["sim"])
    ok_mot = est.motores_ok()
    temp = temperaturas(est)
    rpy = np.degrees(est.rpy()[:2])
    log(f"  rt/lowstate {hz} Hz · rt/lowcmd de otro programa {ajeno:.0f} Hz · CheckMode '{modo}' · "
        f"motores {'sin error' if ok_mot else 'CON ERROR'} · temperatura máx {temp.max()} C · "
        f"torso alabeo {rpy[0]:+.1f} cabeceo {rpy[1]:+.1f} grados")
    problemas = []
    if hz < ER.HZ_LOWSTATE_MIN:
        problemas.append(f"rt/lowstate a {hz} Hz")
    if ajeno > 0:
        problemas.append("otro programa publica rt/lowcmd")
    if modo != "":
        problemas.append(f"CheckMode '{modo}': pon el modo debug (L2+R2 o ReleaseMode)")
    if not ok_mot:
        problemas.append("motor con error")
    if temp.max() > TEMP_AVISO_C:
        problemas.append(f"motor caliente ({temp.max()} C)")
    ctx["resumen"]["fase0"] = {"hz": hz, "lowcmd_ajeno": ajeno, "checkmode": modo, "temp_max_C": int(temp.max())}
    if problemas:
        raise RuntimeError("FASE 0: " + "; ".join(problemas) + ". No publico nada.")
    ER.esperar_operador(ctx, "FASE 0 OK. Colgado del arnés, pies sin tocar el suelo, operador en la grúa, "
                             "parada de emergencia a mano")


def fase1_postura(ctx):
    from manip import robot_io as IO
    from manip.cuerpo import Cuerpo
    ER.esperar_operador(ctx, "FASE 1 · POSTURA DE PIE colgado: las piernas van a la postura de pie en 3 s")
    if not IO.confirmar(PALABRA, ctx["sim"], log=log):
        raise RuntimeError("cancelado")
    ctx["cuerpo"] = Cuerpo(ctx["cfg"], ctx["modelo"], robot=ctx["robot"], iface=ctx["iface"], log=log)
    if ctx["robot"] is not None:
        ctx["robot"].cuerpo = ctx["cuerpo"]
    ctx["vigilante"] = Vigilante(ctx)
    ctx["cuerpo"].arrancar()
    if not ctx["cuerpo"].esperar("COLGADO", float(ctx["cfg"]["t_postura"]) + 30.0):
        raise RuntimeError(f"no llegó a la postura: {ctx['cuerpo'].estado()}")
    n = len(ctx["muestras"])
    vigilar(ctx, 3.0)
    e = mostrar(ctx)
    tt = np.array([m["tau_tobillos"] for m in ctx["muestras"][n:]])
    if len(tt):
        log("  tobillos colgado en postura (N·m medio / máx |.|): "
            + ", ".join(f"{nm} {tt[:, k].mean():+.1f} / {np.abs(tt[:, k]).max():.1f}"
                        for k, nm in enumerate(("cabeceo izq", "alabeo izq", "cabeceo der", "alabeo der"))))
        ctx["resumen"]["tobillos_colgado_Nm"] = tt.mean(0).round(2).tolist()
    log(f"  colgado en postura: error de las piernas {e['err_piernas_deg']} grados, dq {e['dq_piernas']} rad/s"
        + ("  <-- VIBRA" if e["dq_piernas"] > DQ_VIBRA else ""))
    if e["dq_piernas"] > DQ_VIBRA:
        raise RuntimeError("las piernas vibran colgado")
    ctx["resumen"]["fase1"] = {"err_piernas_deg": e["err_piernas_deg"], "dq_piernas": e["dq_piernas"]}


def fase2_bajar_grua(ctx):
    a = ctx["cfg"]["arnes"]
    log("FASE 2 · BAJA LA GRÚA DESPACIO (~1 cm/s) hasta que los pies carguen y el cable quede FLOJO "
        "(sin soltarlo). Mira que no se vaya hacia delante ni atrás")
    if not ctx["sim"]:
        esperar_enter(ctx, "  Cuando estés listo para EMPEZAR A BAJAR la grúa (el programa detecta solo cuando pisa)")
    if ctx["sim"]:
        if not ctx["auto"]:
            esperar_enter(ctx, "  (sim) Enter y el operador simulado baja la grúa")
        log(f"  [operador simulado] endereza ({ctx['robot'].grua('enderezar'):+.2f} grados) y baja a "
            f"{100 * a['bajada_vel']:.0f} cm/s")
        if ctx.get("polea_y"):
            ctx["robot"].grua("desplazar_polea", 0.0, ctx["polea_y"])
            log(f"  [escenario] la grúa está {100 * ctx['polea_y']:+.0f} cm de lado: el robot cuelga desplazado")
            vigilar(ctx, 3.0)
        ctx["robot"].grua("bajar_hasta_flojo", float(a["holgura_final"]), float(a["bajada_vel"]))
    t0, fase_ant = time.monotonic(), None
    while ctx["cuerpo"].fase() != "DE_PIE":
        f = ctx["cuerpo"].fase()
        if f != fase_ant:
            log(f"  -> {f}")
            fase_ant = f
        if time.monotonic() - t0 > T_DE_PIE_MAX:
            raise RuntimeError(f"no quedó de pie en {T_DE_PIE_MAX:.0f} s")
        vigilar(ctx, 0.3)
    log("  -> DE_PIE (los brazos quietos)")
    vigilar(ctx, 2.0)
    mostrar(ctx)


def fase3_mantener(ctx):
    auto = ctx["sim"] and ctx["auto"]
    log("FASE 3 · MANTENER de pie " + (f"{ctx['segundos']:.0f} s" if auto else
                                        "(prueba un empujón suave en el pecho; Enter para terminar)"))
    n = len(ctx["muestras"])
    if auto:
        t0 = time.monotonic()
        while time.monotonic() - t0 < ctx["segundos"]:
            vigilar(ctx, 2.0)
            mostrar(ctx)
    else:
        esperar_enter(ctx, "  de pie")
    return evaluar(ctx, ctx["muestras"][n:])


def evaluar(ctx, mm):
    if not mm:
        return False
    lean = np.abs(np.array([m["lean_deg"] for m in mm]))
    rpy = np.array([m["rpy_deg"] for m in mm])
    cop = np.array([m["cop"] for m in mm])
    de_pie = all(m["fase"] == "DE_PIE" for m in mm)
    bien = de_pie and lean.max() < INCL_MAX_DEG and cop.max() < COP_MAX
    v = ctx["vigilante"].resumen()
    tt = np.abs(np.array([m["tau_tobillos"] for m in mm if "tau_tobillos" in m]))
    if len(tt):
        log(f"  tobillos (N·m máx): cabeceo izq {tt[:, 0].max():.0f} / der {tt[:, 2].max():.0f} de 60; "
            f"alabeo izq {tt[:, 1].max():.0f} / der {tt[:, 3].max():.0f} de 40")
    log(("  BIEN " if bien else "  MAL  ") + f"de pie {0.1 * len(mm):.0f} s: incl. del CdM máx "
        f"{lean.max(0).round(2).tolist()} grados (< {INCL_MAX_DEG:.0f}), torso {rpy.min(0).round(1).tolist()}.."
        f"{rpy.max(0).round(1).tolist()} grados, cop máx {cop.max():.2f} (< {COP_MAX}), "
        f"{'siempre DE_PIE' if de_pie else 'SALIÓ de DE_PIE'}")
    log(f"  motores: el que más trabajó, {v['peor_motor']} al {100 * v['peor_frac_par']:.0f} % de su par máximo; "
        f"temperatura máx {max(v['temp_max_C'])} C")
    ctx["resumen"].update(incl_max_deg=lean.max(0).tolist(), cop_max=float(cop.max()), siempre_de_pie=de_pie,
                          motores=v, ok=bool(bien))
    return bien


def cierre(ctx):
    """SUBIR la grúa hasta que cuelgue (el control vuelve solo a COLGADO) y amortiguar."""
    cuerpo = ctx["cuerpo"]
    if cuerpo is None:
        return
    try:
        if ctx.get("amortiguado") or cuerpo.fase() == "AMORTIGUADO":
            log("CIERRE · ya AMORTIGUADO (sin fuerza): lo sostiene solo el arnés. SUBE LA GRÚA hasta que cuelgue")
        elif cuerpo.fase() in ("APOYANDO", "DE_PIE", "INESTABLE"):
            log("CIERRE · SUBE LA GRÚA DESPACIO hasta que el robot CUELGUE (el control lo nota y vuelve a COLGADO)")
            if ctx["sim"]:
                subido = 0.0
                while cuerpo.fase() != "COLGADO" and subido < 0.15:
                    ctx["robot"].grua("bajar", -0.005)
                    subido += 0.005
                    time.sleep(0.5)
                log(f"  colgado tras subir {100 * subido:.1f} cm")
            else:
                t0 = time.monotonic()
                try:
                    while cuerpo.fase() != "COLGADO" and time.monotonic() - t0 < 120.0:
                        time.sleep(0.3)
                except KeyboardInterrupt:
                    pass
            log(f"  -> {cuerpo.fase()}")
        cuerpo.amortiguar()
        time.sleep(1.5)
    finally:
        cuerpo.cerrar()
        log("amortiguado (como en debug)")


# =====================================================================================
# 3. MAIN
# =====================================================================================
def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--robot", action="store_true")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--escena", help="sim: MJCF (por defecto sim/escenas/de_pie.xml: en el suelo, manos RH56DFTP)")
    ap.add_argument("--visor", action="store_true")
    ap.add_argument("--auto", action="store_true", help="sim: sin Enter")
    ap.add_argument("--segundos", type=float, default=15.0, help="sim --auto: duración de la fase 3")
    ap.add_argument("--polea-y", type=float, default=0.0,
                    help="sim (escenario): la grúa corrida de lado [m] antes de bajar (el robot cuelga desplazado)")
    ap.add_argument("--rodilla", type=float, default=None, help=f"grados de rodilla de pie (por defecto {RODILLA_DEG:.0f})")
    ap.add_argument("--desvio-imu", type=float, default=0.0,
                    help="sim (escenario): la IMU 've' el torso inclinado de lado estos grados de más (desvío del robot real)")
    ap.add_argument("--tabla-der", type=float, default=0.0,
                    help="sim (escenario): tabla de este alto [m] bajo el pie DERECHO (suelo desigual)")
    ap.add_argument("--ganancia", type=float, default=1.0,
                    help="rigidez de piernas y cintura. < 1 (p. ej. 0.5, la primera vez): SOLO la postura colgado "
                         "(fase 1) y termina, sin bajar la grúa; de pie siempre con 1")
    return ap.parse_args()


def main():
    a = argumentos()
    if not os.path.isfile(ESCENA_DE_PIE):
        raise SystemExit(f"falta {ESCENA_DE_PIE}: python3 sim/construir_escena.py --de-pie")
    ctx = {"modelo": ESCENA_DE_PIE,"sim": a.sim, "auto": a.auto, "visor": a.visor, "iface": a.iface, "segundos": a.segundos,
           "escena": os.path.abspath(a.escena) if a.escena else escena_con_tabla(ESCENA_DE_PIE, a.tabla_der),
           "polea_y": a.polea_y, "amortiguado": False,
           "cfg": cfg_desvio(cfg_cuerpo(a.ganancia, a.rodilla), a.desvio_imu), "robot": None, "estado": None, "cuerpo": None, "vigilante": None,
           "muestras": [], "resumen": {"robot": bool(a.robot), "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "ganancia_colgado": a.ganancia}}
    salida = os.path.join(SALIDA, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(salida, exist_ok=True)
    ER.ARCHIVO_LOG = open(os.path.join(salida, "log.txt"), "w")
    ok = False
    try:
        fase0_leer(ctx)
        fase1_postura(ctx)
        if ctx["cfg"]["factor_kp_piernas"] < 1.0:
            log(f"ganancia {ctx['cfg']['factor_kp_piernas']}: solo la prueba COLGADO (bien). Para ponerlo de pie, "
                "vuelve a correrlo con la ganancia 1 (de pie, reducida oscila)")
            ER.esperar_operador(ctx, "Mira la postura colgado; para terminar")
            ok = True
        else:
            fase2_bajar_grua(ctx)
            ok = fase3_mantener(ctx)
    except KeyboardInterrupt:
        print()
        log("Ctrl+C")
        if ctx["vigilante"] is not None and ctx["muestras"]:
            evaluar(ctx, [m for m in ctx["muestras"] if m["fase"] == "DE_PIE"])
    except Retirada as e:
        log(f"RETIRADA: {e}. El control SIGUE activo")
        if ctx["muestras"]:
            evaluar(ctx, [m for m in ctx["muestras"] if m["fase"] == "DE_PIE"])
    except RuntimeError as e:
        log(f"PARO: {e}")
    finally:
        cierre(ctx)
        if ctx["robot"] is not None:
            ctx["robot"].cerrar()
        with open(os.path.join(salida, "resumen.json"), "w") as f:
            json.dump(ctx["resumen"], f, indent=1, ensure_ascii=False, default=str)
        log(f"-> {salida}")
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
