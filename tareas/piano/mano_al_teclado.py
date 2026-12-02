#!/usr/bin/env python3
"""MANO AL TECLADO — el H1-2 sentado, con la espalda recta, lleva UNA mano encima del teclado SIN TOCARLO.

Parte de donde están los brazos DE VERDAD (se leen de rt/lowstate) y no de una pose fija. Todo por rt/lowcmd
(modo debug): los brazos se mandan al control del cuerpo (cuerpo_sentado), que es el único que publica.
El operador activa cada fase con Enter.

  FASES 0-3  las de espalda_recta.py (comprobar, subir arnés, control de la espalda, aflojar arnés)
  FASE 4  LEER LOS BRAZOS     ángulos de las 14 juntas y dónde está cada mano (cinemática directa). No mueve.
                              Con ellos, el punto de DESPEGUE de las braceras (la palma sube y se retira, IK)
  FASE 5  VER EL PIANO        la D435 localiza el teclado (ver_piano.py); tiene que estar a distancia segura
  FASE 6  PLANIFICAR          la pose de la mano (IK) a 15 y a 5 cm sobre su primera tecla y la holgura con el
                              teclado en TODA la ruta (modelo MuJoCo, antes de mover nada)
  FASE 7  BRAZOS AL REPOSO    desde lo medido, por el despegue, al reposo delante del pecho (los dos brazos)
  FASE 8  MANO A 15 cm        solo la mano elegida (pasando por 25 cm); la otra se queda en el reposo
  FASE 9  MANO A 5 cm         y se queda ahí: se mide la holgura real
  FASE 10 RETIRAR             5 -> 15 -> 25 cm -> reposo -> brazos abajo
  CIERRE                      arnés tenso y amortiguar
Durante todo el movimiento un vigilante mide la holgura (mano/brazo - teclado); si baja de HOLGURA_PARO se para.

  python3 mano_al_teclado.py --sim [--visor] [--auto] [--mano der|izq] [--escena sim/escenas/piano_robot.xml]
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
import espalda_recta as ER  # noqa: E402  (fases 0-3, conexión, operador)
import calibrar_manos as CM  # noqa: E402  (brazos al reposo, brazos y manos)
import ver_piano as V  # noqa: E402  (la cámara)
from pianista import partitura as P  # noqa: E402

log = ER.log

# =====================================================================================
# 1. VARIABLES
# =====================================================================================
CFG = ER.CFG
CANCION = CM.CANCION                  # decide sobre qué tecla va cada mano (su primera posición)
H_ALTA = 0.25                         # m: punto de paso alto (el brazo real va por debajo de la consigna:
                                      #    sim 2026-12-01, directo del reposo a 15 cm la mano pasó a 2.7 cm)
H_PASO = 0.15                         # m: primera parada sobre las teclas (las yemas)
H_ENCIMA = 0.05                       # m: segunda parada (se queda aquí)
T_IDA = float(CFG["tiempos"]["preparacion"])   # s: reposo -> 15 cm
T_TRAMO = 1.5                         # s: 15 -> 5 cm y vuelta
HOLGURA_PLAN = 0.02                   # m: holgura mínima en la ruta planificada (teclado; braceras y piernas
                                      #    desde que el brazo se despega)
HOLGURA_PARO = 0.01                   # m: si en el movimiento baja de esto, se para
MARGEN = 0.20                         # m: distancias que se miden (margen del detector de MuJoCo)
PIEZAS_BRAZO = ("shoulder", "elbow", "wrist", "hand", "thumb", "index", "middle", "ring", "little")
# Escena: el teclado donde lo vio la cámara del robot (2026-12-02) y la silla con BRACERAS, estimadas de los
# antebrazos apoyados (cinemática de la lectura real): apoyo a z +1.5 cm del torso, y +-28.5 cm, x -12..+20 cm
#   sim/construir_escena.py --salida piano_braceras --desplazar 0.037 0.034 0.014 3.7 --braceras 0.015 0.285 -0.12 0.20 0.06
ESCENA_ROBOT = os.path.join(RAIZ, "sim", "escenas", "piano_braceras.xml")
BRAZOS_REALES = os.path.join(RAIZ, "datos", "brazos_reales", "20261202_braceras.json")   # sim: brazos iniciales
# Despegar los brazos de las braceras: la palma SUBE y se RETIRA hacia el cuerpo (IK desde lo medido). Con
# las manos colgando delante de la bracera, doblar solo el codo llevaba los dedos en arco a 0.6 cm del teclado
# Dos puntos de paso (m en el torso, desde la palma medida: atrás, lado, arriba): 1) solo SUBIR (libera la mano
# de la cadera y la bracera: retirándola de una vez, el pulgar izquierdo quedó trabado contra la cadera y el codo
# no siguió, sim 2026-12-01); 2) subir más y retirar (con 12 cm el meñique pasaba a 1.7 cm de la bracera)
SUBIDA_PALMA = [(0.0, 0.0, 0.10), (-0.08, 0.0, 0.15)]
TOL_REPOSO = 0.10                     # rad: tras subir, cada junta del brazo a menos de esto del reposo


# =====================================================================================
# 2. FUNCIONES
# =====================================================================================
def grados(q):
    return "[" + ", ".join(f"{math.degrees(x):+.0f}" for x in q) + "]"


class Holgura:
    """Distancia mínima entre el brazo/mano y el teclado (mueble + teclas) con el modelo de MuJoCo: la
    pose del robot (pelvis + 27 juntas) se pone en el modelo y mj_collision con margen da los pares
    cercanos y su distancia. Sirve para la ruta PLANIFICADA y, en el sim, para vigilar la de verdad."""

    def __init__(self, escena):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(escena)
        self.d = mujoco.MjData(self.m)
        m = self.m
        col = lambda i: m.geom_contype[i] or m.geom_conaffinity[i]  # noqa: E731
        nb = lambda i: m.body(m.geom_bodyid[i]).name  # noqa: E731
        self.brazo = {i for i in range(m.ngeom) if col(i) and any(k in nb(i) for k in PIEZAS_BRAZO)}
        def cat(i):
            g, b = m.geom(i).name or "", nb(i)
            if g.startswith("psr_") or b.startswith("tecla_"):
                return "teclado"
            if g.startswith("bracera"):
                return "bracera"
            if any(k in b for k in ("hip", "knee")):
                return "piernas"
            return None
        self.obst = {i: cat(i) for i in range(m.ngeom) if col(i) and cat(i)}
        self.nb = nb
        m.geom_margin[list(self.brazo)] = MARGEN
        from pianista.cuerpo_sentado import _juntas
        J = _juntas()
        self.adr = [m.jnt_qposadr[m.joint(n).id] for n in J.NOMBRES]

    def poner(self, pelvis_pos, pelvis_quat, q27):
        self.d.qpos[:3], self.d.qpos[3:7] = pelvis_pos, pelvis_quat
        for a, v in zip(self.adr, q27):
            self.d.qpos[a] = v

    def medir_todo(self):
        """-> {categoría: (distancia mínima m, (pieza del brazo, obstáculo))} (teclado, bracera, piernas)."""
        mj, m, d = self.mj, self.m, self.d
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        out = {}
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if b in self.brazo:
                a, b = b, a
            if a in self.brazo and b in self.obst:
                k = self.obst[b]
                if k not in out or c.dist < out[k][0]:
                    out[k] = (float(c.dist), (self.nb(a), m.geom(b).name or self.nb(b)))
        return out

    def medir(self, cat="teclado"):
        """-> (distancia mínima m, (pieza del brazo, obstáculo)) con el teclado (u otra categoría)."""
        return self.medir_todo().get(cat, (MARGEN, None))


def pose_robot(ctx):
    """Pelvis (verdad del sim) y las 27 juntas medidas."""
    pos, quat = ctx["robot"].verdad("pelvis")
    return pos, quat, ctx["estado"].q()[:27]


def ruta_juntas(q_ini, q_fin, n=25):
    """Las poses intermedias de Brazo.mover (mínima sacudida en juntas: la recta en juntas)."""
    from manip.brazo import minima_sacudida
    return [q_ini + (q_fin - q_ini) * minima_sacudida(k / n) for k in range(n + 1)]


class Vigilante(threading.Thread):
    """Sim: mide la holgura de verdad a ~20 Hz y cuenta contactos reales con el teclado. Si baja de
    HOLGURA_PARO, `alarma` se enciende y las fases paran."""

    def __init__(self, ctx, holgura):
        super().__init__(daemon=True)
        self.ctx, self.h = ctx, holgura
        self.minimo, self.par, self.toques = MARGEN, None, 0
        self.otros = {}                # bracera / piernas, desde que los brazos se despegaron (ARRIBA)
        self.serie = []                # (t, brazos, holguras cm, q brazo izq): para revisar
        self.alarma = threading.Event()
        self.vivo = True

    def run(self):
        while self.vivo:
            try:
                self.h.poner(*pose_robot(self.ctx))
                todo = self.h.medir_todo()
                self.serie.append((time.monotonic(), self.ctx["cuerpo"].brazos() if self.ctx["cuerpo"] is not None else "-",
                                   {k: round(100 * v[0], 1) for k, v in todo.items()},
                                   [round(float(x), 3) for x in self.ctx["estado"].q()[13:20]]))
                dist, par = todo.get("teclado", (MARGEN, None))
                if self.ctx["cuerpo"] is not None and self.ctx["cuerpo"].brazos() == "ARRIBA":
                    for k in ("bracera", "piernas"):
                        if k in todo and todo[k][0] < self.otros.get(k, (MARGEN,))[0]:
                            self.otros[k] = (todo[k][0], todo[k][1], time.strftime("%H:%M:%S"), self.ctx["cuerpo"].brazos())
                if dist < self.minimo:
                    self.minimo, self.par = dist, par
                if dist < HOLGURA_PARO:
                    self.alarma.set()
                for _p, _f, b1, b2 in self.ctx["robot"].contactos(0.05):
                    if any(k in b1 + b2 for k in ("tecla_", "teclado", "psr_")) and any(k in b1 + b2 for k in PIEZAS_BRAZO):
                        self.toques += 1
                        self.alarma.set()
            except Exception:         # noqa: BLE001
                pass
            time.sleep(0.05)


def comprobar(ctx):
    """Para Brazo.mover(comprobar=...): si el vigilante se alarma, se corta el movimiento."""
    v = ctx.get("vigilante")
    if v is not None and v.alarma.is_set():
        raise RuntimeError(f"la mano/brazo se acercó a {100 * v.minimo:.1f} cm del teclado ({v.par}) o lo tocó")


# ---------------------------------------------------------------- fases
def fase4_leer_brazos(ctx):
    from manip import cinematica as C
    from manip.robot_io import INDICES
    ER.paso("FASE 4 · LEER LOS BRAZOS (no se mueve nada)",
            "nada", "leo los ángulos de los brazos: son la posición INICIAL del movimiento")
    q = ctx["estado"].q()
    ctx["q_brazos_ini"] = {}
    for lado in ("izq", "der"):
        qb = q[INDICES[lado]]
        ctx["q_brazos_ini"][lado] = qb
        p = C.punto(lado, qb, "palma")
        log(f"   brazo {lado}: juntas {grados(qb)} grados · palma en el torso x {100 * p[0]:+.0f}, y {100 * p[1]:+.0f}, "
            f"z {100 * p[2]:+.0f} cm")
    ctx["resumen"]["brazos_ini"] = {k: np.round(v, 4).tolist() for k, v in ctx["q_brazos_ini"].items()}
    # despegue: la palma sube y se retira (IK desde lo medido); el control del cuerpo sube los brazos por
    # lo medido -> este punto -> el reposo (sin abrir el hombro ni bajarlos al costado: ahí están las braceras)
    ctx["q_despegue"] = []
    for dp in SUBIDA_PALMA:
        q_desp = []
        for lado in ("izq", "der"):
            qb = ctx["q_brazos_ini"][lado]
            p = C.punto(lado, qb, "palma") + np.array(dp)
            semilla = ctx["q_despegue"][-1][:7] if lado == "izq" and ctx["q_despegue"] else \
                ctx["q_despegue"][-1][7:] if ctx["q_despegue"] else qb
            qd, ep, _eo, _ok = C.ik(lado, p, None, q0=semilla, nombre="palma", lim=C.limites(lado), iters=300)
            if ep > 0.01:
                raise RuntimeError(f"no encuentro cómo despegar el brazo {lado} de la bracera (IK a {1000 * ep:.0f} mm)")
            q_desp.append(qd)
        ctx["q_despegue"].append(np.concatenate(q_desp))
        log(f"   despegue {len(ctx['q_despegue'])}: palma {100 * dp[2]:.0f} cm arriba y {100 * -dp[0]:.0f} cm atrás · "
            f"juntas izq {grados(q_desp[0])}, der {grados(q_desp[1])}")
    ER.CFG_CUERPO["abrir_hombro"] = 0.0
    ER.CFG_CUERPO["brazos_subida"] = [q.tolist() for q in ctx["q_despegue"]]


def fase5_ver_piano(ctx):
    ER.paso("FASE 5 · VER EL PIANO (cámara de la cabeza)", "nada encima del teclado",
            "localiza el teclado y comprueba que esté a distancia segura")
    V.abrir_camara(ctx)
    calib = V.cargar_calibracion(V.CALIB_CAMARA)
    r = V.localizar(V.tomar_fotogramas(ctx), calib["T_torso_cam"])
    rn = V.nivelar(r, ctx["estado"])
    log(f"   teclado: canto a {100 * rn['x_frente']:.1f} cm, teclas a {100 * rn['z_teclas']:+.1f} cm, "
        f"giro {rn['guinada_deg']:+.1f} grados, confianza {r['confianza_lateral']:.2f}")
    if ctx["sim"]:
        from pianista.vision import verdad_sim
        with open(ctx["escena"].replace(".xml", ".json")) as fh:
            v = verdad_sim(ctx["robot"], CFG["teclado"], json.load(fh))
        e = 1000 * (r["c_do4"] - v["c_do4"])
        log(f"   (sim) error de la cámara: x {e[0]:+.1f}  y {e[1]:+.1f}  z {e[2]:+.1f} mm")
    graves = [x for x in V.que_mover(rn) if x.startswith(("ACERCA", "ALEJA", "SUBE", "BAJA"))]
    if graves or r["confianza_lateral"] < V.CONFIANZA_MIN:
        raise RuntimeError("el teclado no está donde se puede tocar: " + "; ".join(graves or ["confianza baja"]))
    ctx["marco"] = (r["Rk"], r["tk"])         # marco del TORSO: el del plan (tocando el torso está derecho)
    ctx["resumen"]["teclado"] = {k: round(float(rn[k]), 4) for k in ("x_frente", "y_do4", "z_teclas", "guinada_deg")}


def fase6_planificar(ctx):
    from pianista.plan import Planificador
    lado = ctx["mano"]
    ER.paso(f"FASE 6 · PLANIFICAR la mano {lado.upper()} (no se mueve nada)", "nada",
            "calcula las poses y la holgura con el teclado en toda la ruta")
    pl = Planificador(CFG, marco=ctx["marco"])
    plan = pl.planificar(ctx["partitura"])
    p = plan.p_ini[lado]
    q25, q15, q5 = (pl.pose(lado, p, dz=h)[0] for h in (H_ALTA, H_PASO, H_ENCIMA))
    ctx.update(pl=pl, plan=plan, q25={lado: q25}, q15={lado: q15}, q5={lado: q5})
    log(f"   mano {lado}: sobre la posición p={p:g} de '{ctx['partitura'].titulo}'")
    log(f"   a 25 cm: juntas {grados(q25)} (paso alto)")
    log(f"   a 15 cm: juntas {grados(q15)}")
    log(f"   a  5 cm: juntas {grados(q5)}")
    # ---- holgura de TODA la ruta planificada (modelo MuJoCo; piernas y torso como están ahora):
    #   los dos brazos: medido -> despegue -> reposo (el control del cuerpo) y la mano: reposo -> 25 -> 15 -> 5 cm
    from manip.robot_io import INDICES
    h = ctx["holgura"]
    pos, quat, q27 = pose_robot(ctx)
    q27 = q27.copy()
    with open(ctx["escena"].replace(".xml", ".json")) as fh:
        rep = json.load(fh)["brazos_reposo"]                          # el mismo que usa el control del cuerpo
    q_ini14 = np.concatenate([ctx["q_brazos_ini"]["izq"], ctx["q_brazos_ini"]["der"]])
    q_rep14 = np.concatenate([rep["izq"], rep["der"]])
    q_rep = np.array(rep[lado], float)
    idx = np.array(INDICES[lado]) - 13
    def mano(q7):
        q = q_rep14.copy()
        q[idx] = q7
        return q
    # (nombre, inicio 14, fin 14, categorías que cuentan): del medido al despegue, braceras y piernas no
    # cuentan (el brazo ESTÁ apoyado: distancia 0 al empezar); desde ahí, todo
    d1, d2 = ctx["q_despegue"]
    tramos = [("brazos: medido -> despegue 1", q_ini14, d1, ("teclado",)),
              ("brazos: despegue 1 -> 2", d1, d2, ("teclado", "bracera", "piernas")),
              ("brazos: despegue 2 -> reposo", d2, q_rep14, ("teclado", "bracera", "piernas")),
              ("mano: reposo -> 25 cm", mano(q_rep), mano(q25), ("teclado", "bracera", "piernas")),
              ("mano: 25 -> 15 cm", mano(q25), mano(q15), ("teclado", "bracera", "piernas")),
              ("mano: 15 -> 5 cm", mano(q15), mano(q5), ("teclado", "bracera", "piernas"))]
    peor_total = MARGEN
    for nombre, qa, qb, cats in tramos:
        peor = {}
        for qk in ruta_juntas(qa, qb):
            q27[13:27] = qk
            h.poner(pos, quat, q27)
            for k, (dist, pr) in h.medir_todo().items():
                if k in cats and dist < peor.get(k, (MARGEN,))[0]:
                    peor[k] = (dist, pr)
        txt = ", ".join(f"{k} {100 * peor[k][0]:.1f}" if k in peor else f"{k} >{100 * MARGEN:.0f}" for k in cats)
        log(f"   ruta {nombre:29s}: holgura mínima (cm) {txt}")
        ctx["resumen"].setdefault("holgura_plan_cm", {})[nombre] = {k: round(100 * v[0], 1) for k, v in peor.items()}
        for k, (dist, pr) in peor.items():
            if dist < peor_total:
                peor_total, peor_par = dist, (nombre, k, pr)
    if peor_total < HOLGURA_PLAN:
        raise RuntimeError(f"la ruta pasa a {100 * peor_total:.1f} cm ({peor_par}); mín. {100 * HOLGURA_PLAN:.0f} cm")
    log(f"   ruta SEGURA (holgura >= {100 * HOLGURA_PLAN:.0f} cm en todo el recorrido)")


def fase7_brazos_reposo(ctx):
    ER.paso("FASE 7 · BRAZOS AL REPOSO (desde donde están, por los puntos de paso)",
            "mira que los brazos no rocen los muslos ni el teclado",
            "sube los dos brazos delante del pecho")
    ER.esperar_operador(ctx, "Para subir los brazos")
    ctx["vigilante"] = Vigilante(ctx, Holgura(ctx["escena"]))
    ctx["vigilante"].start()
    subir(ctx)


def subir(ctx):
    """CM.fase4_brazos_reposo sin su propio Enter."""
    cuerpo = ctx["cuerpo"]
    cuerpo.subir_brazos()
    n = len(CFG["cuerpo"].get("brazos_subida", [])) + 2
    t0 = time.monotonic()
    while cuerpo.brazos() != "ARRIBA":
        comprobar(ctx)
        if time.monotonic() - t0 > n * float(CFG["cuerpo"]["t_tramo_brazos"]) + 5.0 or cuerpo.fase() != "SENTADO":
            raise RuntimeError(f"los brazos no llegaron al reposo ({cuerpo.estado()})")
        time.sleep(0.02)
    # ¿llegaron DE VERDAD? (un brazo trabado contra la cadera o la bracera se queda atrás de su consigna)
    with open(ctx["escena"].replace(".xml", ".json")) as fh:
        rep = json.load(fh)["brazos_reposo"]
    q_rep14 = np.concatenate([rep["izq"], rep["der"]])
    t0 = time.monotonic()
    while True:
        err = np.abs(ctx["estado"].q()[13:27] - q_rep14)
        if err.max() < TOL_REPOSO:
            break
        if time.monotonic() - t0 > 3.0:
            from pianista.cuerpo_sentado import _juntas
            j = int(np.argmax(err))
            raise RuntimeError(f"el brazo no llegó al reposo: {_juntas().NOMBRES[13 + j]} a {math.degrees(err[j]):.0f} grados "
                               "de su consigna (¿trabado contra la cadera o la bracera?)")
        time.sleep(0.05)
    log(f"   brazos en el reposo (error máx. {math.degrees(err.max()):.1f} grados); holgura mínima con el teclado hasta ahora "
        f"{100 * ctx['vigilante'].minimo:.1f} cm")


def fase8_mano_15(ctx):
    lado = ctx["mano"]
    ER.paso(f"FASE 8 · MANO {lado.upper()} A {100 * H_PASO:.0f} cm sobre sus teclas",
            "mira que la mano vaya por encima del teclado", f"mueve solo el brazo {lado}; el otro se queda")
    ER.esperar_operador(ctx, "Para mover la mano")
    CM.crear_brazos_y_manos(ctx)
    ctx["brazo"].mover(ctx["q25"], duracion=T_IDA, comprobar=lambda: comprobar(ctx))
    ctx["brazo"].mover(ctx["q15"], duracion=T_TRAMO, comprobar=lambda: comprobar(ctx))
    time.sleep(0.5)
    log(f"   mano a {100 * H_PASO:.0f} cm; holgura mínima hasta ahora {100 * ctx['vigilante'].minimo:.1f} cm")


def fase9_mano_5(ctx):
    lado = ctx["mano"]
    ER.paso(f"FASE 9 · MANO {lado.upper()} A {100 * H_ENCIMA:.0f} cm (se queda ahí)",
            "mira que la mano quede encima de sus teclas sin tocarlas", "baja la mano despacio")
    ER.esperar_operador(ctx, "Para bajarla")
    ctx["brazo"].mover(ctx["q5"], duracion=T_TRAMO, comprobar=lambda: comprobar(ctx))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0:
        comprobar(ctx)
        time.sleep(0.05)
    h = ctx["holgura"]
    h.poner(*pose_robot(ctx))
    dist, par = h.medir()
    log(f"   la mano está a {100 * dist:.1f} cm del teclado ({par[0]} - {par[1]})" if par else
        f"   la mano está a más de {100 * MARGEN:.0f} cm del teclado")
    ctx["resumen"]["holgura_5cm_cm"] = round(100 * dist, 1)
    if not (ctx["sim"] and ctx["auto"]):
        ER.esperar_operador(ctx, "Mano encima del teclado. Para retirarla")


def fase10_retirar(ctx):
    ER.paso("FASE 10 · RETIRAR", "nada", "mano a 15 cm, al reposo y los brazos abajo")
    retirar(ctx)


def retirar(ctx):
    brazo = ctx.get("brazo")
    if brazo is None:
        return
    for qs, t in ((ctx["q15"], T_TRAMO), (ctx["q25"], T_TRAMO), ({ctx["mano"]: ctx["reposo"][ctx["mano"]]}, T_IDA)):
        brazo.mover(qs, duracion=t)
    brazo.rampa_salida(1.0)
    brazo.parar()
    for m in ctx["manos"].values():
        m.parar()
    ctx["brazo"] = None


def cierre(ctx):
    try:
        retirar(ctx)
    except Exception as e:            # noqa: BLE001
        log(f"retirar: {e}")
    v = ctx.get("vigilante")
    CM.cierre(ctx)                    # brazos abajo, arnés tenso, amortiguar
    if v is not None:
        v.vivo = False
        log(f"   VIGILANTE: holgura mínima con el teclado en todo el movimiento {100 * v.minimo:.1f} cm"
            + (f" ({v.par[0]} - {v.par[1]})" if v.par else "") + f"; contactos con el teclado: {v.toques}")
        for k, (dist, par, t, est) in v.otros.items():
            log(f"   VIGILANTE: con los brazos arriba, holgura mínima con {k} {100 * dist:.1f} cm ({par[0]} - {par[1]}) a las {t} [{est}]")
        ctx["resumen"].update(holgura_min_cm=round(100 * v.minimo, 1), toques=v.toques)
        ctx["resumen"]["serie_vigilante"] = v.serie


# =====================================================================================
# 3. MAIN
# =====================================================================================
def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", required=True, help="por ahora SOLO simulador")
    ap.add_argument("--escena", default=ESCENA_ROBOT, help="por defecto: el teclado donde lo vio el robot real, con braceras")
    ap.add_argument("--brazos", default=BRAZOS_REALES,
                    help="sim: lectura del robot real (json con q de 27) para los brazos iniciales; 'colgando' = los del sim")
    ap.add_argument("--visor", action="store_true")
    ap.add_argument("--auto", action="store_true", help="sin Enter")
    ap.add_argument("--mano", choices=("der", "izq"), default="der")
    ap.add_argument("--cancion", default=CANCION)
    ap.add_argument("--ganancia", type=float, default=1.0)
    return ap.parse_args()


def main():
    a = argumentos()
    ctx = {"sim": True, "auto": a.auto, "visor": a.visor, "iface": "lo", "segundos": 0.0, "ganancia": a.ganancia,
           "escena": os.path.abspath(a.escena), "mano": a.mano,
           "robot": None, "estado": None, "cuerpo": None, "fuente": None, "brazo": None, "manos": {}, "comp": None,
           "partitura": P.cargar(a.cancion), "plan": None, "marco": None,
           "resumen": {"mano": a.mano, "escena": a.escena, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}}
    salida = os.path.join(RAIZ, "datos", "mano_al_teclado", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(salida, exist_ok=True)
    ER.ARCHIVO_LOG = open(os.path.join(salida, "log.txt"), "w")
    if a.brazos != "colgando":
        with open(a.brazos) as fh:
            ctx["brazos_ini"] = json.load(fh)["q"][13:27]
        ctx["resumen"]["brazos_de"] = a.brazos
    CM.preparar_escena(ctx)
    ctx["cuerpos_extra"] = ctx["cuerpos_extra"] + ["pelvis"]
    ok = False
    try:
        ER.fase0_leer(ctx)
        ctx["holgura"] = Holgura(ctx["escena"])
        fase4_leer_brazos(ctx)          # antes del control: los brazos como quedaron
        ER.fase1_subir_arnes(ctx)
        ER.fase2_activar_control(ctx)
        ER.fase3_aflojar_arnes(ctx)
        fase5_ver_piano(ctx)
        fase6_planificar(ctx)
        fase7_brazos_reposo(ctx)
        fase8_mano_15(ctx)
        fase9_mano_5(ctx)
        fase10_retirar(ctx)
        ok = True
    except KeyboardInterrupt:
        print()
        log("Ctrl+C")
    except (RuntimeError, SystemExit) as e:
        print()
        log(f"PARO: {e}")
    finally:
        cierre(ctx)
        if ctx["robot"] is not None:
            ctx["robot"].cerrar()
        with open(os.path.join(salida, "resumen.json"), "w") as f:
            json.dump(ctx["resumen"], f, indent=1, ensure_ascii=False, default=str)
        log(("MANO AL TECLADO: BIEN" if ok else "MANO AL TECLADO: NO TERMINADA") + f" -> {salida}")
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
