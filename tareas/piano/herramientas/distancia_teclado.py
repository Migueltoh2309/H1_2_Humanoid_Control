#!/usr/bin/env python3
"""¿A qué distancia del robot va el teclado? Barrido de x_frente (canto delantero de las blancas, en
el marco del torso) para una canción, solo con el modelo (cinemática; sin simular la física).

Por cada distancia:
  1. ALCANCE: el plan de la canción (digitación + IK de cada posición de mano): ¿llega cada mano?,
     error de las yemas sobre sus teclas y margen a los límites articulares;
  2. HOLGURAS a lo largo de los movimientos de los brazos, con las mismas rutas que hace el programa:
       subida      colgando -> abrir hombro -> puntos de paso -> reposo   (cuerpo_sentado.subir_brazos)
       a 15 cm     reposo -> 15 cm encima de la primera posición          (tocar.py, altura_paso)
       a 5 cm      15 cm -> 5 cm encima
       bajada      5 cm -> sobre las teclas (q_ini)
       tocando     cada posición de la pieza
     distancia mínima de brazos y manos a: el MUEBLE del teclado, las TECLAS (desde lo que no es yema)
     y el CUERPO propio (torso, pelvis, muslos). Cada tramo se recorre en el espacio articular con
     mínima sacudida (la ruta es la recta en q; el perfil de tiempo no cambia los puntos).

Criterio (docs/calibracion_brazos_matematica.pdf): en los tramos de ida (subida, a 15 cm, a 5 cm) el
brazo real va hasta 5 cm por debajo de la consigna, así que el mueble tiene que quedar a >= 5 cm; en
la bajada y tocando, >= 1.5 cm (mueble y teclas sin ser yema); cuerpo >= 2 cm siempre.

Uso:  python3 herramientas/distancia_teclado.py [--cancion peces_en_el_rio_izq8] [--x 0.36 0.40 ...]
"""
import argparse
import copy
import json
import os
import sys

import mujoco
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "sim"))
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()
from pianista import partitura as P  # noqa: E402
from pianista.plan import Planificador  # noqa: E402
import construir_escena as CE  # noqa: E402

BRAZO = ("shoulder_yaw", "elbow", "wrist", "hand", "thumb", "index", "middle", "ring", "little")
YEMAS = ("index_2", "middle_2", "ring_2", "little_2")
CUERPO = ("torso_link", "pelvis", "hip_", "knee")
ESPEJO = np.array([1, -1, -1, 1, -1, 1, -1], float)
UMBRAL = {"subida": 0.05, "a 15 cm": 0.05, "a 5 cm": 0.05, "bajada": 0.015, "tocando": 0.015}
UMBRAL_CUERPO = 0.02
HOLGURA = 0.30                       # m: hasta dónde se miden distancias


def minjerk(x):
    return x ** 3 * (10 - 15 * x + 6 * x * x)


class Medidor:
    """Distancias mínimas brazo/mano -> mueble, teclas (sin yema) y cuerpo, con el detector de
    colisiones de MuJoCo y un margen grande en los geoms del brazo (mj_geomDistance da 0 espurios)."""

    def __init__(self, xml):
        self.m = m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, 0)
        self.k0 = self.d.qpos.copy()
        col = lambda i: m.geom_contype[i] or m.geom_conaffinity[i]  # noqa: E731
        nb = lambda i: m.body(m.geom_bodyid[i]).name  # noqa: E731
        self.nb = nb
        self.robot = {i for i in range(m.ngeom) if col(i) and any(k in nb(i) for k in BRAZO)}
        self.no_yema = {i for i in self.robot if not any(nb(i).endswith(y) for y in YEMAS)}
        self.mueble = {i for i in range(m.ngeom) if col(i) and (m.geom(i).name or "").startswith(("psr_", "soporte"))}
        self.teclas = {i for i in range(m.ngeom) if col(i) and nb(i).startswith("tecla_")}
        self.cuerpo = {i for i in range(m.ngeom) if col(i) and any(k in nb(i) for k in CUERPO) and i not in self.robot}
        m.geom_margin[list(self.robot)] = HOLGURA
        from pianista.cuerpo_sentado import _juntas
        J = _juntas()
        self.adr = {"izq": [m.joint(J.NOMBRES[i]).qposadr[0] for i in J.IZQ],
                    "der": [m.joint(J.NOMBRES[i]).qposadr[0] for i in J.DER]}

    def medir(self, q):
        """q = {'izq': 7, 'der': 7} -> (mueble, teclas sin yema, cuerpo, par del mínimo al mueble)."""
        m, d = self.m, self.d
        d.qpos[:] = self.k0
        for lado, v in q.items():
            d.qpos[self.adr[lado]] = v
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        best = {"mueble": (HOLGURA, None), "teclas": (HOLGURA, None), "cuerpo": (HOLGURA, None)}
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if b in self.robot and a not in self.robot:
                a, b = b, a
            if a not in self.robot:
                continue
            for clave, conj, filtro in (("mueble", self.mueble, self.robot), ("teclas", self.teclas, self.no_yema),
                                        ("cuerpo", self.cuerpo, self.robot)):
                if b in conj and a in filtro and c.dist < best[clave][0]:
                    best[clave] = (float(c.dist), (self.nb(a), m.geom(b).name or self.nb(b)))
        return best


def ruta(puntos, n=30):
    """Recta articular entre puntos de paso (cada tramo con mínima sacudida: mismos puntos)."""
    out = []
    for a, b in zip(puntos, puntos[1:]):
        for k in range(1, n + 1):
            s = minjerk(k / n)
            out.append({lado: a[lado] + (b[lado] - a[lado]) * s for lado in a})
    return out


def frente_torso(xml):
    """x del frente del torso (malla de torso_link) a la altura de las teclas, en el marco del torso."""
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_kinematics(m, d)
    tb, pel = m.body("torso_link").id, d.xpos[m.body("pelvis").id]
    xs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == tb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            Pw = (d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g]
            xs.append(Pw[:, 0].max() - pel[0])
    return max(xs)


def evaluar(cfg, cancion, x):
    cfg = copy.deepcopy(cfg)
    cfg["teclado"]["x_frente"] = float(x)
    nombre = f"_distancia_{int(round(1000 * x))}"
    xml, info = CE.construir(cfg, nombre)
    pl = Planificador(cfg)
    part = P.cargar(cancion)
    res = {"x": x}
    try:
        plan = pl.planificar(part)
    except Exception as e:      # noqa: BLE001
        res["alcance"] = f"NO: {e}"
        return res, xml
    posiciones = {lado: sorted({a.p for a in plan.digitacion.de(lado, fantasmas=True)}) for lado in ("izq", "der")} \
        if hasattr(plan, "digitacion") else {lado: [p] for lado, p in plan.p_ini.items()}
    errs, margen, ok = [], [], True
    for lado, ps in posiciones.items():
        lo, hi = pl.lim[lado] if hasattr(pl, "lim") else (None, None)
        for p in ps:
            q, ep, eo, bien = pl.pose(lado, p)
            ok &= bool(bien)
            errs += [abs(e) for e in pl.error_dedos(lado, p)]
            if lo is not None:
                margen.append(float(np.min(np.minimum(q - lo, hi - q))))
    res["alcance"] = "sí" if ok else "NO"
    res["error_yemas_mm"] = float(max(errs)) if errs else None
    res["margen_limites_deg"] = float(np.degrees(min(margen))) if margen else None
    res["posiciones"] = {k: [float(p) for p in v] for k, v in posiciones.items()}

    med = Medidor(xml)
    reposo = {k: np.array(v, float) for k, v in info["brazos_reposo"].items()}
    colg = np.array(cfg["arranque"]["brazos_colgando"], float)
    cc = cfg["cuerpo"]
    pasos = [np.array(p, float) for p in cc.get("brazos_subida", [])]
    abrir = float(cc.get("abrir_hombro", 0.0))
    p0 = {"izq": colg, "der": colg * ESPEJO}
    p1 = {"izq": colg.copy(), "der": (colg * ESPEJO).copy()}
    p1["izq"][1] = max(p1["izq"][1], abrir)
    p1["der"][1] = min(p1["der"][1], -abrir)
    subida = [p0, p1] + [{"izq": p, "der": p * ESPEJO} for p in pasos] + [reposo]
    h = float(cfg["tiempos"].get("altura_paso", 0.15))
    alto = {lado: pl.pose(lado, p, dz=h)[0] for lado, p in plan.p_ini.items()}
    arriba = {lado: pl.pose(lado, p, dz=0.05)[0] for lado, p in plan.p_ini.items()}
    tramos = {"subida": ruta(subida), "a 15 cm": ruta([reposo, alto]), "a 5 cm": ruta([alto, arriba]),
              "bajada": ruta([arriba, dict(plan.q_ini)])}
    tocar = [{lado: pl.pose(lado, p)[0] for lado in ("izq", "der") for p in [posiciones[lado][0]]}]
    for lado, ps in posiciones.items():
        for p in ps[1:]:
            tocar.append(dict(tocar[0], **{lado: pl.pose(lado, p)[0]}))
    tramos["tocando"] = tocar
    res["tramos"] = {}
    for nombre_t, qs in tramos.items():
        peor = {"mueble": (HOLGURA, None), "teclas": (HOLGURA, None), "cuerpo": (HOLGURA, None)}
        for q in qs:
            b = med.medir(q)
            for k in peor:
                if b[k][0] < peor[k][0]:
                    peor[k] = b[k]
        res["tramos"][nombre_t] = {k: {"m": v[0], "par": v[1]} for k, v in peor.items()}
    res["frente_torso"] = frente_torso(xml)
    bien = res["alcance"] == "sí"
    for t, v in res["tramos"].items():
        bien &= v["mueble"]["m"] >= UMBRAL[t] and v["cuerpo"]["m"] >= UMBRAL_CUERPO
        if t in ("bajada", "tocando"):
            bien &= v["teclas"]["m"] >= UMBRAL[t]
    res["ok"] = bool(bien)
    return res, xml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cancion", default="peces_en_el_rio_izq8")
    ap.add_argument("--x", type=float, nargs="+", default=[0.36, 0.40, 0.42, 0.45, 0.48, 0.52, 0.56, 0.60])
    a = ap.parse_args()
    cfg = CF.leer()
    filas = []
    for x in a.x:
        res, xml = evaluar(cfg, a.cancion, x)
        for ext in (".xml", ".json"):
            try:
                os.remove(xml.replace(".xml", ext))
            except OSError:
                pass
        filas.append(res)
        mm = lambda v: f"{1000 * v:5.0f}" if v < HOLGURA else "  >300"  # noqa: E731
        if "tramos" not in res:
            print(f"x {x:.2f}: alcance {res['alcance']}", flush=True)
            continue
        t = res["tramos"]
        print(f"x {x:.2f} (canto a {100 * (x - res['frente_torso']):4.1f} cm del pecho): alcance {res['alcance']}, "
              f"yemas ±{res['error_yemas_mm']:.1f} mm, límites {res['margen_limites_deg']:.0f}° · mueble mm "
              + " ".join(f"{k} {mm(v['mueble']['m'])}" for k, v in t.items())
              + f" · teclas sin yema bajada {mm(t['bajada']['teclas']['m'])} tocando {mm(t['tocando']['teclas']['m'])}"
              + f" · cuerpo {mm(min(v['cuerpo']['m'] for v in t.values()))} -> {'BIEN' if res['ok'] else 'no'}", flush=True)
    sal = os.path.join(RAIZ, "datos", "distancia_teclado.json")
    os.makedirs(os.path.dirname(sal), exist_ok=True)
    with open(sal, "w") as f:
        json.dump({"cancion": a.cancion, "filas": filas}, f, indent=1, default=str)
    print(f"-> {sal}")


if __name__ == "__main__":
    main()
