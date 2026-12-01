"""MANOS: las Inspire RH56DFTP OFICIALES del H1-2 del laboratorio, las mismas de la tesis (faja).

El fragmento MJCF lo genera `h1_2_scenes/scripts/build_manos_rh56.py` (mallas de
h1_2_inspire_description de h1_2_utec, acople medido de las falanges). `injertar` cambia en la
escena del robot (la de h1_2_sim2real, con las manos viejas de h1_2_description) las manos por
las RH56DFTP, igual que `h1_2_algoritms/aprendizaje/escena_faja.manos_rh56` en la tesis.

Registros Modbus -> juntas (el simulador, `ManoSim`, hace lo mismo):
    [meñique, anular, medio, índice, flexión del pulgar, rotación del pulgar]
    q = (1 - registro/1000) * máximo   (1000 = abierta, q = 0)
"""
import copy
import os
import xml.etree.ElementTree as ET

import mujoco

_REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
DIR_RH56 = os.path.join(_REPO, "h1_2_scenes", "meshes", "inspire_rh56dftp")
FRAGMENTO = os.path.join(DIR_RH56, "manos_rh56.xml")

ANCHO = {"izq": "left", "der": "right"}
DEDOS = ["little", "ring", "middle", "index"]                 # registros 0..3
DOF = [("little_1_joint", 1.517), ("ring_1_joint", 1.517), ("middle_1_joint", 1.517),
       ("index_1_joint", 1.517), ("thumb_1_joint", 0.624), ("thumb_swing_joint", 1.2)]
# actuadores de posición como en la tesis (escena_faja.RH56_ACT): kp 2, fuerza ~6 N / ~12 N
ACT = [("thumb_swing_joint", 0.6), ("thumb_1_joint", 0.6)] + [(f"{f}_1_joint", 0.35) for f in DEDOS]


def a_rad(k, registro):
    return (1.0 - min(max(registro, 0), 1000) / 1000.0) * DOF[k][1]


def junta(lado, k):
    return f"{ANCHO[lado]}_{DOF[k][0]}"


def distal(lado, k):
    """cuerpo de la falange que toca la tecla (dedo k: 0 meñique ... 3 índice)."""
    return f"{ANCHO[lado]}_{DEDOS[k]}_2"


def resto_mano(lado):
    """cuerpos de la mano que no son los 4 dedos (palma y pulgar)."""
    a = ANCHO[lado]
    return [f"{a}_hand_base_link", f"{a}_thumb_swing", f"{a}_thumb_1", f"{a}_thumb_2", f"{a}_thumb_3"]


def poner(m, d, lado, registros):
    """qpos de una mano con sus 6 registros, falanges acopladas incluidas (las <equality joint>
    del modelo: q_dep = polinomio(q_actuada)). Para vistas y medidas cinemáticas."""
    for k, r in enumerate(registros):
        d.qpos[m.jnt_qposadr[m.joint(junta(lado, k)).id]] = a_rad(k, r)
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or m.eq_obj2id[e] < 0:
            continue
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        if not m.joint(j1).name.startswith(ANCHO[lado] + "_"):
            continue
        x = d.qpos[m.jnt_qposadr[j2]]
        c = m.eq_data[e][:5]
        d.qpos[m.jnt_qposadr[j1]] = sum(c[i] * x ** i for i in range(5))


def injertar(raiz):
    """Cambia en el árbol MJCF `raiz` las manos de h1_2_description (L_/R_) por las RH56DFTP."""
    if not os.path.isfile(FRAGMENTO):
        raise SystemExit(f"falta {FRAGMENTO}: python3 h1_2_scenes/scripts/build_manos_rh56.py --src ...")
    frag = ET.parse(FRAGMENTO).getroot()
    asset = raiz.find("asset")
    for msh in frag.find("asset"):
        msh = copy.deepcopy(msh)
        msh.set("file", os.path.join(DIR_RH56, msh.get("file")))
        asset.append(msh)
    vieja = ("L_", "R_")
    for a in ("left", "right"):
        w = next(b for b in raiz.iter("body") if b.get("name") == f"{a}_wrist_yaw_link")
        for b in [b for b in w.findall("body") if b.get("name", "").startswith(vieja)]:
            w.remove(b)
        for g in [g for g in w.findall("geom") if (g.get("mesh") or "").endswith("hand_base_link")]:
            w.remove(g)
        for g in w.findall("geom"):            # muñeca con el anillo adaptador de 10 mm
            if g.get("mesh") == "wrist_yaw_link":
                g.set("mesh", "rh56_wrist_yaw_link")
        hb = copy.deepcopy(next(b for b in frag.find("worldbody") if b.get("name") == f"{a}_hand_base_link"))
        for j in hb.iter("joint"):
            j.set("armature", "0.0005")
            j.set("damping", "0.02")
        for g in hb.iter("geom"):
            if g.get("contype") == "0":
                continue                       # visual (por color)
            g.attrib.pop("rgba", None)
            g.set("group", "3")                # colisión: no se dibuja (la visual va encima)
            g.set("contype", "2")
            g.set("conaffinity", "1")
            g.set("friction", "1.5 0.01 0.001")
            g.set("condim", "4")
        w.append(hb)
    for act in raiz.findall("actuator"):
        for x in [x for x in act if (x.get("joint") or "").startswith(vieja)]:
            act.remove(x)
    act = raiz.findall("actuator")[-1]
    for a in ("left", "right"):
        for jn, fr in ACT:
            j = next(x for x in frag.iter("joint") if x.get("name") == f"{a}_{jn}")
            ET.SubElement(act, "position", {"name": f"{a}_{jn}", "joint": f"{a}_{jn}", "kp": "2.0",
                                            "forcerange": f"-{fr} {fr}", "ctrllimited": "true",
                                            "ctrlrange": j.get("range")})
    eq = raiz.find("equality")
    if eq is None:
        eq = ET.SubElement(raiz, "equality")
    for e in [e for e in eq.findall("joint") if (e.get("joint1") or "").startswith(vieja)]:
        eq.remove(e)
    for e in frag.find("equality"):
        e = copy.deepcopy(e)
        e.set("solref", "0.005 1")
        eq.append(e)
    contacto = raiz.find("contact")
    if contacto is None:
        contacto = ET.SubElement(raiz, "contact")
    for e in [e for e in contacto.findall("exclude") if (e.get("body2") or "").startswith(vieja)]:
        contacto.remove(e)
    for a in ("left", "right"):
        hb = next(b for b in raiz.iter("body") if b.get("name") == f"{a}_hand_base_link")
        for b in hb.iter("body"):
            if b is not hb:
                ET.SubElement(contacto, "exclude", {"body1": f"{a}_hand_base_link", "body2": b.get("name")})
                ET.SubElement(contacto, "exclude", {"body1": f"{a}_wrist_yaw_link", "body2": b.get("name")})


def modelo_robot_rh56():
    """El MJCF del robot (sin piano) con las RH56DFTP, compilado: para medir los dedos."""
    from rutas import ESCENA_ROBOT, MALLAS   # manipulación en sys.path (config.usar_manipulacion)
    arbol = ET.parse(ESCENA_ROBOT)
    raiz = arbol.getroot()
    raiz.find("compiler").set("meshdir", MALLAS + "/")
    injertar(raiz)
    return mujoco.MjModel.from_xml_string(ET.tostring(raiz, encoding="unicode"))


def es_rh56(m):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_index_1_joint") >= 0

