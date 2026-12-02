#!/usr/bin/env python3
"""Genera la escena del pianista para MuJoCo: sim/escenas/piano.xml (+ .json con lo nominal).

Robot: el MJCF del suelo de h1_2_sim2real (base flotante) con las manos Inspire RH56DFTP OFICIALES
(las de la tesis; pianista/manos.py), SENTADO en un banco:
  * keyframe `de_pie` = postura SENTADO (cadera -1.57, rodilla 1.57: es el nombre que busca
    RobotSimulado para la postura que sostiene su control interno; las piernas las sostiene
    ese PD, como el robot quieto) con los brazos en reposo (muñecas delante del pecho);
  * banco de config/piano.yaml (sentado.banco) bajo los muslos;
  * teclado Yamaha PSR-E323 (61 teclas, Do2-Do7 en MIDI, 5 octavas; mueble con sus medidas: caja_psr) delante, a la altura de la config: cada
    tecla es un cuerpo con bisagra atrás, muelle con precarga (empieza a bajar con fuerza_ini
    y llega al fondo con fuerza_fondo, en la punta) y tope a `recorrido`. Colisiones: los
    dedos de la Inspire son contype 2 / conaffinity 1 y el resto del robot 1 / 1; las teclas
    (1 / 8) chocan con todo el robot y no entre ellas ni con la caja; la caja (1 / 2) choca con
    el robot (con los dedos y, por su contype, con lo demás).
  * cámara "frente" para los vídeos;
  * la D435 de la cabeza como en las estaciones de manipulación: intrínsecos de la cámara real
    (manipulacion/config/estacion.yaml) y pose DESVIADA de la del URDF (construir_estacion.DESVIO):
    el programa no la conoce, la saca de la calibración cámara-torso de manipulación.

El teclado se coloca en el mundo con la pelvis NOMINAL (sentado: 0.629 m) y, si se pide, DESPLAZADO
(`--desplazar dx dy dz guiñada_grados`: el robot no se sienta siempre igual frente al teclado). El
programa NO lo sabe: lo localiza con la cámara (pianista/vision.py). La verdad queda en el .json
(`verdad_teclado`) solo para medir el error.

Uso:  python3 sim/construir_escena.py [--z-teclas 0.08] [--x-frente 0.40] [--desplazar 0.03 -0.04 0.01 4]
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402
from pianista import manos as MANOS  # noqa: E402
from pianista.teclado import Teclado, es_negra  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from rutas import ESCENA_ROBOT, MALLAS  # noqa: E402

SALIDA = os.path.join(AQUI, "escenas")


def f(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


def caja(padre, nombre, pos, medio, rgba, contype=1, conaffinity=1, **extra):
    a = {"name": nombre, "type": "box", "pos": f(pos), "size": f(medio), "rgba": rgba,
         "contype": str(contype), "conaffinity": str(conaffinity)}
    a.update({k: str(v) for k, v in extra.items()})
    return ET.SubElement(padre, "geom", a)


def z_pelvis_sentado(cfg):
    """Altura de la pelvis con las plantas en el suelo (FK del MJCF en la postura sentado)."""
    m = mujoco.MjModel.from_xml_path(ESCENA_ROBOT)
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
    s = cfg["sentado"]
    for lado in ("left", "right"):
        for j, v in (("hip_pitch", s["cadera"]), ("knee", s["rodilla"]), ("ankle_pitch", s["tobillo"])):
            d.qpos[m.jnt_qposadr[m.joint(f"{lado}_{j}_joint").id]] = v
    mujoco.mj_forward(m, d)
    z_min = np.inf
    for g in range(m.ngeom):
        b = m.body(int(m.geom_bodyid[g])).name
        if "ankle_roll" in b and (m.geom_contype[g] or m.geom_conaffinity[g]):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                z_min = min(z_min, ((d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g])[:, 2].min())
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                Rg = d.geom_xmat[g].reshape(3, 3)
                z_min = min(z_min, d.geom_xpos[g][2] - np.abs(Rg[2]) @ m.geom_size[g])
    return 1.0 - z_min


def alto_banco_auto(cfg, zp):
    """Silla distinta: el tablero a la altura de la cara de abajo de los muslos (lo más bajo de las
    piernas, sin pies ni espinillas, dentro del fondo del banco) con la pelvis a zp."""
    m = mujoco.MjModel.from_xml_path(ESCENA_ROBOT)
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, zp, 1, 0, 0, 0]
    s = cfg["sentado"]
    for lado in ("left", "right"):
        for j, v in (("hip_pitch", s["cadera"]), ("knee", s["rodilla"]), ("ankle_pitch", s["tobillo"])):
            d.qpos[m.jnt_qposadr[m.joint(f"{lado}_{j}_joint").id]] = v
    mujoco.mj_forward(m, d)
    x0, x1 = s["banco"]["x"]
    z_min = np.inf
    for g in range(m.ngeom):
        b = m.body(int(m.geom_bodyid[g])).name
        if not any(k in b for k in ("hip_yaw", "hip_pitch", "hip_roll")) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        P = (d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g]
        P = P[(P[:, 0] >= x0) & (P[:, 0] <= x1)]
        if len(P):
            z_min = min(z_min, P[:, 2].min())
    return float(z_min)


def brazos_reposo(cfg):
    q = {}
    for lado in C.LADOS:
        s = 1.0 if lado == "izq" else -1.0
        R = C.rotacion_agarre(lado, "arriba", 0.0, 0.0)
        qq, ep, eo, ok = C.ik(lado, cfg["reposo"][lado], R, nombre="muneca", iters=400)
        if not ok:
            raise SystemExit(f"reposo {lado} sin IK ({1000 * ep:.0f} mm, {eo:.0f} grados)")
        q[lado] = qq
        del s
    return q


def camaras_d435(raiz):
    """Las tres cámaras de la cabeza con los intrínsecos de la D435 real y la pose desviada."""
    import math
    import yaml
    from construir_estacion import CAMS, DESVIO, camara_desviada
    with open(os.path.join(CF.MANIP, "config", "estacion.yaml")) as fh:
        cam = yaml.safe_load(fh)["camara"]
    cc, ci = cam["color"], cam["ir"]
    cams = {c.get("name"): c for c in raiz.iter("camera") if c.get("name") in CAMS}
    pos0, R0, pos, R = camara_desviada(cams["robot_rgbd_camera"], DESVIO)
    for n, c in cams.items():
        p_c = np.array([float(v) for v in c.get("pos").split()])
        c.set("pos", f(pos + R @ (R0.T @ (p_c - pos0))))
        c.set("xyaxes", f(np.concatenate([R[:, 0], R[:, 1]])))
        fy, alto, ancho = (cc["fy"], cc["alto"], cc["ancho"]) if n == "robot_rgbd_camera" else (ci["fy"], ci["alto"], ci["ancho"])
        c.set("fovy", f"{math.degrees(2 * math.atan(alto / 2 / fy)):.4f}")
        c.set("resolution", f"{ancho} {alto}")
    return DESVIO


def error_mano(raiz, errores):
    """Monta cada mano distinta de como dice el modelo (tolerancia de montaje, verdad oculta):
    {lado: (dx, dy, dz, ang)} en mm/grados, en el marco de la muñeca (ang: giro en el eje x de la
    muñeca, el del antebrazo)."""
    for lado, (dx, dy, dz, ang) in errores.items():
        a = MANOS.ANCHO[lado]
        hb = next(b for b in raiz.iter("body") if b.get("name") == f"{a}_hand_base_link")
        p = np.array([float(v) for v in hb.get("pos").split()]) + np.array([dx, dy, dz]) / 1000.0
        hb.set("pos", f(p))
        q = np.array([float(v) for v in hb.get("quat", "1 0 0 0").split()])
        r = np.radians(ang) / 2
        qr = np.array([np.cos(r), np.sin(r), 0.0, 0.0])        # giro en x de la muñeca, antes del montaje
        w1, x1, y1, z1 = qr
        w2, x2, y2, z2 = q
        hb.set("quat", f([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]))


def caja_psr(teclado, tc, tk, xf, zt):
    """Mueble del teclado: Yamaha PSR-E323 (61 teclas de tamaño normal, Do1-Do6 en su manual = MIDI 36-96).
    Medidas del fabricante (manual): 945 x 369 x 132 mm (ancho x fondo x alto), 4.9 kg. Lo demás
    (la cara de las blancas a `alto_teclas` del suelo del mueble, el labio delante de las teclas, la forma
    del panel) es aproximado: el panel de atrás sube en rampa hasta los 132 mm con los dos altavoces, la
    pantalla y los botones (solo vista). Choca con el robot (1 / 2) solo lo que hace de mueble."""
    m = tc["mueble"]
    W, D, H = m["ancho"], m["fondo"], m["alto"]
    L, g = tc["largo_blanca"], tc["grosor"]
    y_hi = tk.y(tk.midi_min) + 0.5 * tk.paso_blanca
    y_lo = tk.y(tk.midi_max) - 0.5 * tk.paso_blanca
    yc = 0.5 * (y_hi + y_lo)
    x0 = xf - m["labio"]                       # frente del mueble
    x1 = x0 + D                                 # fondo
    zb = zt - m["alto_teclas"]                  # suelo del mueble
    negro, gris = "0.10 0.10 0.11 1", "0.18 0.18 0.19 1"
    col = dict(contype=1, conaffinity=2)
    # bandeja bajo las teclas (deja sitio al recorrido de la punta)
    z_ban = zt - g - tc["recorrido"] - 0.004
    caja(teclado, "psr_bandeja", [0.5 * (x0 + xf + L), yc, 0.5 * (zb + z_ban)],
         [0.5 * (xf + L - x0), 0.5 * W, 0.5 * (z_ban - zb)], negro, **col)
    # mejillas a los lados de las teclas
    z_mej = zt + m["alto_mejillas"]
    for sy, ya, yb in ((1, y_hi + 0.002, yc + 0.5 * W), (-1, yc - 0.5 * W, y_lo - 0.002)):
        caja(teclado, f"psr_mejilla_{sy}", [0.5 * (x0 + xf + L), 0.5 * (ya + yb), 0.5 * (zb + z_mej)],
             [0.5 * (xf + L - x0), 0.5 * (yb - ya), 0.5 * (z_mej - zb)], negro, **col)
    # fieltro rojo detrás de las teclas
    caja(teclado, "psr_fieltro", [xf + L + 0.003, 0.5 * (y_hi + y_lo), zt - 0.004],
         [0.003, 0.5 * (y_hi - y_lo), 0.008], "0.55 0.05 0.06 1", contype=0, conaffinity=0)
    # cuerpo de atrás: de la cara de las blancas + 2 cm (detrás de las teclas) en rampa hasta H
    xa = xf + L + 0.006
    z_a, z_f = zt + 0.020, zb + H
    caja(teclado, "psr_lomo", [0.5 * (xa + x1), yc, 0.5 * (zb + z_a)], [0.5 * (x1 - xa), 0.5 * W, 0.5 * (z_a - zb)],
         negro, **col)
    ang = np.arctan2(z_f - z_a, x1 - xa)
    largo = np.hypot(x1 - xa, z_f - z_a)
    esp = 0.5 * (z_f - z_a) + 0.004             # medio grosor de la placa en rampa (rellena hasta el lomo)
    q = [np.cos(-ang / 2), 0, np.sin(-ang / 2), 0]          # giro en y: x sube hacia el fondo
    nz = np.array([-np.sin(ang), 0, np.cos(ang)])           # normal de la rampa
    c = np.array([0.5 * (xa + x1), yc, 0.5 * (z_a + z_f)]) - esp * nz
    panel = ET.SubElement(teclado, "body", {"name": "psr_panel", "pos": f(c), "quat": f(q)})
    caja(panel, "psr_rampa", [0, 0, 0], [0.5 * largo, 0.5 * W, esp], gris, **col)
    # lo de encima del panel (solo vista), en el marco de la rampa: z = cara de arriba
    zs = esp + 0.0015
    vis = dict(contype=0, conaffinity=0)
    for sy in (-1, 1):                         # altavoces (rejilla)
        ET.SubElement(panel, "geom", {"name": f"psr_altavoz_{sy}", "type": "cylinder", "size": "0.052 0.0015",
                                      "pos": f([0.01, sy * 0.33, zs]), "rgba": "0.04 0.04 0.04 1", **{k: "0" for k in vis}})
        ET.SubElement(panel, "geom", {"name": f"psr_aro_{sy}", "type": "cylinder", "size": "0.056 0.0010",
                                      "pos": f([0.01, sy * 0.33, zs - 0.0006]), "rgba": "0.45 0.45 0.47 1",
                                      **{k: "0" for k in vis}})
    caja(panel, "psr_pantalla_marco", [0.012, 0.0, zs], [0.034, 0.068, 0.0012], "0.03 0.03 0.03 1", **vis)
    caja(panel, "psr_pantalla", [0.012, 0.0, zs + 0.0004], [0.026, 0.058, 0.0012], "0.55 0.63 0.52 1", **vis)
    caja(panel, "psr_encendido", [0.03, 0.215, zs], [0.008, 0.011, 0.0025], "0.65 0.65 0.68 1", **vis)
    for i in range(2):                          # volumen
        caja(panel, f"psr_volumen_{i}", [0.03 - 0.022 * i, 0.185, zs], [0.007, 0.008, 0.002], "0.55 0.55 0.58 1", **vis)
    for i in range(6):                          # botones a la izquierda de la pantalla
        for j in range(2):
            caja(panel, f"psr_boton_{i}_{j}", [0.03 - 0.024 * j, 0.150 - 0.017 * i, zs],
                 [0.007, 0.0065, 0.002], "0.70 0.70 0.72 1" if j else "0.80 0.80 0.82 1", **vis)
    for i in range(4):                          # teclado numérico a la derecha
        for j in range(3):
            caja(panel, f"psr_num_{i}_{j}", [0.035 - 0.017 * i, -0.090 - 0.017 * j, zs],
                 [0.0065, 0.0065, 0.002], "0.75 0.75 0.77 1", **vis)
    for i in range(3):                          # categorías (voz / estilo / canción)
        caja(panel, f"psr_categoria_{i}", [-0.03, -0.040 + 0.040 * i, zs], [0.006, 0.014, 0.002],
             "0.85 0.85 0.87 1", **vis)
    # soporte en X (solo vista): dos tubos cruzados de lado a lado bajo el mueble, brazos y pies hacia el fondo
    xs, w = 0.5 * (x0 + x1) + 0.04, 0.30
    tubo = dict(type="capsule", size="0.014", rgba="0.15 0.15 0.16 1", contype="0", conaffinity="0")
    zr = zb - 0.015
    for i, sy in enumerate((-1, 1)):
        ET.SubElement(teclado, "geom", {"name": f"soporte_x_{i}", "fromto": f([xs, yc + sy * w, 0.02, xs, yc - sy * w, zr]), **tubo})
        ET.SubElement(teclado, "geom", {"name": f"soporte_pie_{i}", "fromto": f([xs - 0.18, yc + sy * w, 0.015, xs + 0.18, yc + sy * w, 0.015]), **tubo})
        ET.SubElement(teclado, "geom", {"name": f"soporte_brazo_{i}", "fromto": f([xs - 0.13, yc + sy * w, zr, xs + 0.13, yc + sy * w, zr]), **tubo})


def construir(cfg, salida="piano", desplazar=(0.0, 0.0, 0.0, 0.0), errores_mano=None, silla=None, braceras=None):
    """`silla` = (cadera, rodilla, pies_arriba): OTRA silla. Piernas en esa postura con la planta
    paralela al suelo (tobillo = -(cadera + rodilla)), los pies `pies_arriba` m por encima del suelo
    (0: apoyados) y el banco a la altura de la cara de abajo de los muslos."""
    if silla is not None:
        import copy
        cfg = copy.deepcopy(cfg)
        c, r, dz = silla
        cfg["sentado"].update(cadera=float(c), rodilla=float(r), tobillo=-(float(c) + float(r)))
    tc = cfg["teclado"]
    tk = Teclado(tc)
    zp = z_pelvis_sentado(cfg) + 0.002
    if silla is not None:
        zp += float(silla[2])
        cfg["sentado"]["banco"]["alto"] = round(alto_banco_auto(cfg, zp), 4)
    arbol = ET.parse(ESCENA_ROBOT)
    raiz = arbol.getroot()
    raiz.set("model", "h1_2_piano")
    comp = raiz.find("compiler")
    comp.set("meshdir", os.path.relpath(MALLAS, SALIDA) + "/")
    for k in raiz.findall("keyframe"):
        raiz.remove(k)
    MANOS.injertar(raiz)                    # las RH56DFTP oficiales (las de la tesis)
    desvio = camaras_d435(raiz)
    error_mano(raiz, errores_mano or {})
    mundo = raiz.find("worldbody")
    raiz.find("visual/global").set("azimuth", "-150")

    # ---- banco
    b = cfg["sentado"]["banco"]
    x0, x1 = b["x"]
    alto = b["alto"]
    banco = ET.SubElement(mundo, "body", {"name": "banco", "pos": f([0.5 * (x0 + x1), 0, 0])})
    caja(banco, "banco_tablero", [0, 0, alto - 0.02], [0.5 * (x1 - x0), 0.5 * b["ancho"], 0.02],
         "0.45 0.30 0.18 1", friction="1.0 0.005 0.0001")
    for sx in (-1, 1):
        for sy in (-1, 1):
            caja(banco, f"banco_pata_{sx}_{sy}", [sx * (0.5 * (x1 - x0) - 0.03), sy * (0.5 * b["ancho"] - 0.03),
                                                  0.5 * (alto - 0.04)],
                 [0.02, 0.02, 0.5 * (alto - 0.04)], "0.35 0.22 0.12 1", contype=0, conaffinity=0)

    # ---- braceras de la silla real (marco del torso: origen en la pelvis): (z de apoyo, y del centro, x0, x1, ancho)
    if braceras is not None:
        zb, yb, bx0, bx1, ancho = (float(v) for v in braceras)
        for lado, sy in (("izq", 1), ("der", -1)):
            br = ET.SubElement(mundo, "body", {"name": f"bracera_{lado}", "pos": f([0.5 * (bx0 + bx1), sy * yb, zp + zb - 0.015])})
            caja(br, f"bracera_{lado}", [0, 0, 0], [0.5 * (bx1 - bx0), 0.5 * ancho, 0.015], "0.25 0.25 0.28 1",
                 friction="1.0 0.005 0.0001")
            caja(br, f"bracera_{lado}_poste", [0, 0, -0.5 * (zp + zb - 0.03)], [0.015, 0.015, 0.5 * (zp + zb - 0.03)],
                 "0.2 0.2 0.2 1", contype=0, conaffinity=0)

    # ---- teclado (en el mundo: marco del torso + pelvis nominal)
    zt = tc["z_teclas"] + zp
    xf = tc["x_frente"]
    L, Ln, g = tc["largo_blanca"], tc["largo_negra"], tc["grosor"]
    th_max = tc["recorrido"] / L
    masa = 0.03
    tau_g = masa * 9.81 * 0.5 * L
    k = (tc["fuerza_fondo"] - tc["fuerza_ini"]) * L / th_max
    th_pre = (tc["fuerza_ini"] * L + tau_g) / k
    # desplazamiento (verdad oculta): giro de `guiñada` alrededor del canto delantero del Do4 y
    # traslación (dx, dy, dz), en el mundo
    dx, dy, dz, gui = (float(v) for v in desplazar)
    c4 = np.array([xf, tk.y(60), zt])
    ps = np.radians(gui)
    Rz = np.array([[np.cos(ps), -np.sin(ps), 0], [np.sin(ps), np.cos(ps), 0], [0, 0, 1]])
    pos_t = c4 - Rz @ c4 + [dx, dy, dz]
    teclado = ET.SubElement(mundo, "body", {"name": "teclado", "pos": f(pos_t),
                                            "quat": f([np.cos(ps / 2), 0, 0, np.sin(ps / 2)])})
    caja_psr(teclado, tc, tk, xf, zt)
    for m in tk.midis:
        negra = es_negra(m)
        y = tk.y(m)
        if negra:
            h = tc["alto_negra"] - 0.001
            zc = zt + 0.001 + 0.5 * h            # por encima de las blancas (no se tocan)
            medio = [0.5 * Ln, 0.5 * tc["ancho_negra"], 0.5 * h]
            rgba = "0.05 0.05 0.05 1"
            largo = Ln
        else:
            zc = zt - 0.5 * g
            medio = [0.5 * L, 0.5 * (tk.paso_blanca - tc["hueco"]), 0.5 * g]
            rgba = "0.95 0.95 0.92 1"
            largo = L
        cuerpo = ET.SubElement(teclado, "body", {"name": tk.nombre_cuerpo(m), "pos": f([xf + L, y, zc])})
        # muelle de CADA tecla para la MISMA fuerza en su punta (fuerza_ini -> fuerza_fondo en `recorrido`),
        # como un teclado real: con el muelle de la blanca, la negra (más corta, 95 mm) pedía ~2.7 veces
        # más fuerza donde apoya el dedo y la RH56 (FORCE_SET 400) se quedaba en 7 de 10 mm (2026-11-16)
        th_k = tc["recorrido"] / largo
        k_k = (tc["fuerza_fondo"] - tc["fuerza_ini"]) * largo / th_k
        pre_k = (tc["fuerza_ini"] * largo + masa * 9.81 * 0.5 * largo) / k_k
        ET.SubElement(cuerpo, "joint", {"name": f"bisagra_{m}", "type": "hinge", "axis": "0 -1 0",
                                        "range": f"0 {th_k:.5f}",
                                        "stiffness": f"{k_k:.5f}", "springref": f"{-pre_k:.5f}",
                                        "damping": "0.002", "armature": "0.0001"})
        caja(cuerpo, f"tecla_geom_{m}", [-0.5 * largo, 0, 0], medio, rgba, contype=1, conaffinity=8,
             mass=f"{masa}", friction="0.8 0.005 0.0001")
    ET.SubElement(mundo, "camera", {"name": "frente", "mode": "fixed", "pos": "1.55 0.55 1.35",
                                    "xyaxes": "-0.34 0.94 0 -0.45 -0.16 0.88", "fovy": "45"})
    ET.SubElement(mundo, "camera", {"name": "teclas", "mode": "fixed", "pos": f([xf + 0.20, 0.0, zt + 0.45]),
                                    "xyaxes": "0 1 0 -0.85 0 0.53", "fovy": "60"})

    os.makedirs(SALIDA, exist_ok=True)
    xml = os.path.join(SALIDA, salida + ".xml")
    arbol.write(xml, encoding="utf-8", xml_declaration=True)

    # ---- keyframe: sentado + brazos en reposo (con el modelo ya completo)
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, zp, 1, 0, 0, 0]
    s = cfg["sentado"]
    for lado in ("left", "right"):
        for j, v in (("hip_pitch", s["cadera"]), ("knee", s["rodilla"]), ("ankle_pitch", s["tobillo"])):
            d.qpos[m.jnt_qposadr[m.joint(f"{lado}_{j}_joint").id]] = v
    qb = brazos_reposo(cfg)
    for lado in C.LADOS:
        for n, v in zip(C.NOMBRES_JUNTAS[lado], qb[lado]):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    kf = ET.SubElement(raiz, "keyframe")
    ET.SubElement(kf, "key", {"name": "de_pie", "qpos": f(d.qpos), "ctrl": f(np.zeros(m.nu))})
    arbol.write(xml, encoding="utf-8", xml_declaration=True)
    with open(xml) as fh:
        texto = fh.read()
    with open(xml, "w") as fh:
        fh.write(texto.replace("<mujoco", "<!-- GENERADO por tareas/piano/sim/construir_escena.py: no editar a mano -->\n<mujoco", 1))
    mujoco.MjModel.from_xml_path(xml)          # comprobación
    info = {"z_pelvis_nominal": zp, "sentado": {k: v for k, v in cfg["sentado"].items()}, "z_teclas_mundo": zt, "teclado": tc, "rigidez": k, "precarga": th_pre,
            "brazos_reposo": {l_: qb[l_].tolist() for l_ in C.LADOS},
            # SOLO para medir el error de la localización (el programa no lo usa)
            "verdad_teclado": {"dx": dx, "dy": dy, "dz": dz, "guinada_deg": gui},
            "braceras": None if braceras is None else [float(v) for v in braceras],
            "verdad_camara_desvio": desvio, "verdad_error_mano": errores_mano or {}}
    with open(os.path.join(SALIDA, salida + ".json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return xml, info


def construir_de_pie(salida="de_pie"):
    """El robot DE PIE en el suelo (sin banco ni teclado) con las MISMAS manos que el pianista
    (RH56DFTP, MANOS.injertar): la escena de de_pie.py, para el simulador y para el modelo de la
    compensación de gravedad (también en el robot real: ahí no está el mjcf de h1_2_sim2real).
    El keyframe `de_pie` es el de la escena del suelo, pasado junta a junta por nombre (las manos
    nuevas tienen otras juntas: quedan abiertas, q = 0)."""
    m0 = mujoco.MjModel.from_xml_path(ESCENA_ROBOT)
    k0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_KEY, "de_pie")
    q0 = m0.key_qpos[k0].copy()
    arbol = ET.parse(ESCENA_ROBOT)
    raiz = arbol.getroot()
    raiz.set("model", "h1_2_de_pie_rh56")
    raiz.find("compiler").set("meshdir", os.path.relpath(MALLAS, SALIDA) + "/")
    for k in raiz.findall("keyframe"):
        raiz.remove(k)
    MANOS.injertar(raiz)
    os.makedirs(SALIDA, exist_ok=True)
    xml = os.path.join(SALIDA, salida + ".xml")
    arbol.write(xml, encoding="utf-8", xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(xml)
    q = m.qpos0.copy()
    for j in range(m.njnt):
        nombre = m.joint(j).name
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7] = q0[:7]
        elif mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, nombre) >= 0:
            q[m.jnt_qposadr[j]] = q0[m0.jnt_qposadr[m0.joint(nombre).id]]
    kf = ET.SubElement(raiz, "keyframe")
    ET.SubElement(kf, "key", {"name": "de_pie", "qpos": f(q), "ctrl": f(np.zeros(m.nu))})
    arbol.write(xml, encoding="utf-8", xml_declaration=True)
    with open(xml) as fh:
        texto = fh.read()
    with open(xml, "w") as fh:
        fh.write(texto.replace("<mujoco", "<!-- GENERADO por tareas/piano/sim/construir_escena.py --de-pie: no editar a mano -->\n<mujoco", 1))
    m = mujoco.MjModel.from_xml_path(xml)       # comprobación
    if not MANOS.es_rh56(m):
        raise SystemExit("la escena de pie no lleva las RH56DFTP")
    return xml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--de-pie", action="store_true",
                    help="solo la escena de de_pie.py: robot de pie en el suelo con las RH56DFTP (sim/escenas/de_pie.xml)")
    ap.add_argument("--z-teclas", type=float, help="altura de las blancas en el marco del torso")
    ap.add_argument("--x-frente", type=float, help="canto delantero de las blancas (marco del torso)")
    ap.add_argument("--salida", default="piano")
    ap.add_argument("--desplazar", type=float, nargs=4, default=(0.0, 0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ", "GUI"),
                    help="mueve el teclado (m, m, m, grados de guiñada) sin que el programa lo sepa")
    ap.add_argument("--error-mano", nargs=5, action="append", default=[], metavar=("LADO", "DX", "DY", "DZ", "ANG"),
                    help="mano montada distinta del modelo (izq|der, mm, mm, mm, grados en el eje del antebrazo)")
    ap.add_argument("--silla", type=float, nargs=3, metavar=("CADERA", "RODILLA", "PIES_ARRIBA"),
                    help="otra silla: ángulos de cadera y rodilla (rad) y pies sobre el suelo (m); el banco va solo")
    ap.add_argument("--braceras", type=float, nargs=5, metavar=("Z", "Y", "X0", "X1", "ANCHO"),
                    help="braceras de la silla (marco del torso, m): z de apoyo, y del centro, x de atrás y de delante, ancho")
    a = ap.parse_args()
    if a.de_pie:
        print(construir_de_pie())
        return
    cfg = CF.leer()
    if a.z_teclas is not None:
        cfg["teclado"]["z_teclas"] = a.z_teclas
    if a.x_frente is not None:
        cfg["teclado"]["x_frente"] = a.x_frente
    errores = {x[0]: tuple(float(v) for v in x[1:]) for x in a.error_mano}
    xml, info = construir(cfg, a.salida, a.desplazar, errores, a.silla, a.braceras)
    print(f"{xml}\n  pelvis sentado {info['z_pelvis_nominal']:.3f} m, teclas a {info['z_teclas_mundo']:.3f} m del suelo, "
          f"muelle {info['rigidez']:.3f} N·m/rad con precarga {info['precarga']:.3f} rad, "
          f"banco a {info['sentado']['banco']['alto']:.3f} m")


if __name__ == "__main__":
    main()
