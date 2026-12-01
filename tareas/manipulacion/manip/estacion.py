"""Geometría de la estación (sección 4) a partir de config/estacion.yaml.

Todo en el marco "suelo" (origen en el suelo bajo la pelvis, x adelante, y izquierda,
z arriba). `a_torso()` pasa al marco de torso_link, que es el de la cinemática de la tesis
y el de la salida de la percepción: es el mismo desplazado `torso_z` hacia arriba (el
robot está de pie y no gira; la inclinación de ~1 grado del torso la absorbe la
calibración cámara-torso, que se mide en torso_link).
"""
from dataclasses import dataclass

import math

import numpy as np

LETRAS = ("A", "B", "C", "D")


@dataclass
class Rect:
    """Rectángulo horizontal: centro (x, y) y medidas (fondo en x, ancho en y)."""
    cx: float
    cy: float
    fondo: float
    ancho: float

    def contiene(self, x, y, margen=0.0):
        x, y = np.asarray(x), np.asarray(y)
        return (np.abs(x - self.cx) <= self.fondo / 2 - margen) & (np.abs(y - self.cy) <= self.ancho / 2 - margen)

    def esquinas(self):
        fx, fy = self.fondo / 2, self.ancho / 2
        return np.array([[self.cx - fx, self.cy + fy], [self.cx + fx, self.cy + fy],
                         [self.cx + fx, self.cy - fy], [self.cx - fx, self.cy - fy]])


class Estacion:
    def __init__(self, cfg, d=None, bandejas=True):
        self.cfg = cfg
        r, me = cfg["robot"], cfg["mesa"]
        self.con_bandejas = bool(bandejas)
        self.pecho_x = float(r["pecho_x"])
        self.torso_z = float(r["torso_z"])
        self.d = float(me["d"] if d is None else d)
        self.z_mesa = float(me["altura"])
        self.grosor = float(me["grosor"])
        self.x_borde = self.pecho_x + self.d                      # borde cercano del tablero
        self.tablero = Rect(self.x_borde + me["fondo"] / 2, 0.0, me["fondo"], me["ancho"])
        z = cfg["zona_recogida"]
        self.zona = Rect(self.x_borde + z["centro_desde_borde"], 0.0, z["fondo"], z["ancho"])
        # nivel 1: donde pueden estar las dianas (más que la zona de recogida: las X reales llegan a
        # 31 cm del borde y a 22 cm de la línea media)
        rd = cfg.get("dianas", {}).get("region")
        if rd:
            (xa, xb), (ya, yb) = rd["x_desde_borde"], rd["y"]
            self.zona_dianas = Rect(self.x_borde + (xa + xb) / 2, (ya + yb) / 2, xb - xa, yb - ya)
        else:
            self.zona_dianas = Rect(self.zona.cx, self.zona.cy, self.zona.fondo, self.zona.ancho)
        b = cfg["bandejas"]
        self.bandeja_lado = float(b["lado"])
        self.bandejas, self.bandeja_alto, self.bandeja_color = {}, {}, {}
        for letra in LETRAS:
            p = b["por_letra"][letra]
            y = b["y"] if p["lado"] == "izq" else -b["y"]
            self.bandejas[letra] = Rect(self.x_borde + float(p["x"]), y, b["lado"], b["lado"])
            self.bandeja_alto[letra] = float(p["alto"])
            self.bandeja_color[letra] = list(p["color"])
        # la pared más alta: la altura que tiene que salvar la mano cargada por encima de las bandejas
        self.bandeja_borde = max(self.bandeja_alto.values())
        if not bandejas:
            # nivel 1 real (fotos 2026-11-11): las bandejas no están en la mesa
            self.bandejas, self.bandeja_borde = {}, 0.0
        a = cfg["aruco"]
        self.aruco_lado = float(a["lado"])
        m_ = float(a["margen_esquina"])
        t = self.tablero
        x0, x1 = t.cx - t.fondo / 2 + m_, t.cx + t.fondo / 2 - m_
        y0, y1 = t.cy + t.ancho / 2 - m_, t.cy - t.ancho / 2 + m_
        # en el orden de la config: cerca-izq, lejos-izq, lejos-der, cerca-der
        self.aruco_esquinas = dict(zip(a["esquinas"], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))

    def ajustar(self, medidos, max_mm=60.0, max_deg=5.0, log=print):
        """La mesa como está DE VERDAD respecto del torso: el robot nunca queda exactamente donde dice
        la config (al bajarlo de la grúa aterriza con ~1 cm y ~1 grado de diferencia). Con los ArUco
        de las esquinas medidos (`medidos` = {id: (x, y)} en el marco del torso) se ajusta un
        movimiento rígido en planta config -> medido y se mueven tablero, zona, bandejas y marcadores.
        Devuelve (dx, dy, grados, residuo_mm) o None si no hay bastantes o el ajuste no es creíble."""
        ids = [i for i in medidos if i in self.aruco_esquinas]
        if len(ids) < 2:
            return None
        B = np.array([medidos[i][:2] for i in ids], dtype=float)
        # el carrito es simétrico y se puede colocar girado 180 grados (nueva_mesa_bandeja.jpeg y las
        # fotos de 2026-11-11 lo tienen de los dos modos): cada id pasa a la esquina opuesta. Si así encaja mucho
        # mejor, se cambia la asignación (el tablero, la zona y la región de dianas no cambian)
        t = self.tablero
        girado = {i: (2 * t.cx - x, 2 * t.cy - y) for i, (x, y) in self.aruco_esquinas.items()}
        e_cfg = np.max(np.linalg.norm(np.array([self.aruco_esquinas[i] for i in ids]) - B, axis=1))
        e_gir = np.max(np.linalg.norm(np.array([girado[i] for i in ids]) - B, axis=1))
        if e_gir < 0.5 * e_cfg and e_cfg > 0.1:
            log(f"mesa: los ArUco de las esquinas están girados 180 grados respecto de la config "
                f"({1000 * e_cfg:.0f} -> {1000 * e_gir:.0f} mm): se usa la asignación girada")
            self.aruco_esquinas = girado
            self.girada_180 = True
        A = np.array([self.aruco_esquinas[i] for i in ids], dtype=float)
        ca, cb = A.mean(axis=0), B.mean(axis=0)
        H = (A - ca).T @ (B - cb)
        th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        t = cb - R @ ca
        res = float(1000 * np.max(np.linalg.norm((A @ R.T + t) - B, axis=1)))
        mueve = float(1000 * np.max(np.linalg.norm((A @ R.T + t) - A, axis=1)))
        if mueve < 15.0 and abs(math.degrees(th)) < 1.0:
            # la medida tiene un sesgo de ~6.5 mm en x (con el robot exactamente en su sitio da +6.1:
            # marcadores vistos muy oblicuos): por debajo de esto mete más error del que quita
            log(f"mesa: medida a {mueve:.0f} mm y {math.degrees(th):+.2f} grados de la config (residuo {res:.0f} mm): "
                "se queda la de la config")
            return None
        if mueve > max_mm or abs(math.degrees(th)) > max_deg or res > 15.0:
            log(f"mesa: ajuste no creíble ({mueve:.0f} mm, {math.degrees(th):.1f} grados, residuo {res:.0f} mm): "
                "se queda la de la config")
            return None

        def mover(r):
            r.cx, r.cy = (R @ np.array([r.cx, r.cy]) + t).tolist()
        for r in [self.tablero, self.zona, self.zona_dianas] + list(self.bandejas.values()):
            mover(r)
        self.aruco_esquinas = {i: tuple((R @ np.array(p) + t).tolist()) for i, p in self.aruco_esquinas.items()}
        self.x_borde = self.tablero.cx - self.tablero.fondo / 2
        self.ajuste = (float(t[0]), float(t[1]), math.degrees(th), res)
        return self.ajuste

    def lado_bandeja(self, letra):
        """'izq' o 'der': de qué lado del robot está la bandeja."""
        return "izq" if self.bandejas[letra].cy > 0 else "der"

    def a_torso(self, p):
        """Punto(s) del marco suelo al de torso_link."""
        p = np.array(p, dtype=float)
        p[..., 2] -= self.torso_z
        return p

    def a_suelo(self, p):
        p = np.array(p, dtype=float)
        p[..., 2] += self.torso_z
        return p

    def resumen(self):
        return {
            "d": self.d, "x_borde": self.x_borde, "z_mesa": self.z_mesa, "torso_z": self.torso_z,
            "tablero": vars(self.tablero), "zona": vars(self.zona),
            "bandejas": {k: dict(vars(v), alto=self.bandeja_alto[k]) for k, v in self.bandejas.items()},
            "aruco_esquinas": {int(k): list(v) for k, v in self.aruco_esquinas.items()},
        }
