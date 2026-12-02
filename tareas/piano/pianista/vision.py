"""VISIÓN: dónde está el teclado respecto del robot, con la D435 de la cabeza (secuencia 2).

El robot no se sienta siempre igual frente al teclado (banco, operador, cómo cede el cuerpo), así que el
plan no puede fiarse de la pose nominal de config/piano.yaml. Con los brazos en el reposo (las manos
delante del teclado, sin taparlo) la cámara ve las 61 teclas en la imagen de IR1 (campo ancho; el
color solo ve una parte) y su PROFUNDIDAD NATIVA (estéreo IR), que no depende de la luz.

  1. profundidad -> nube en torso_link con la calibración cámara-torso (manipulación:
     herramientas/calibrar.py; la única fuente de la pose de la cámara);
  2. plano de las teclas blancas: RANSAC con la normal cerca de la vertical, en una ventana alrededor
     de lo nominal (+-10 cm de alto) -> ALTURA e INCLINACIÓN;
  3. canto delantero: el borde de las blancas más cercano al robot, por franjas de 1 cm a lo largo
     del teclado, y una recta robusta (RANSAC + mínimos cuadrados) -> DISTANCIA y GUIÑADA;
  4. a lo largo del teclado: dónde hay TECLAS NEGRAS (puntos 6-20 mm por encima del plano, en la
     franja del fondo donde están) y correlación con el modelo del teclado (anchos y posiciones de
     las 25 negras) -> qué tecla es cuál (DESPLAZAMIENTO LATERAL). El patrón 2-3 se repite cada
     octava (16.45 cm); las dos puntas del teclado lo hacen único: se busca en +-20 cm y la
     confianza es cuánto gana el mejor pico al segundo;
  5. resultado: el marco del teclado (el nominal de config, en el que se planifica) -> torso_link
     de verdad: p_torso = Rk p + tk. Es el `marco` del Planificador.
"""
import math

import numpy as np

from .teclado import Teclado, es_negra


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def nube(prof, K, T, paso=1, zmin=0.2, zmax=1.6):
    h, w = prof.shape
    v, u = np.mgrid[0:h:paso, 0:w:paso]
    z = prof[v, u]
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    u, v, z = u[ok], v[ok], z[ok]
    Pc = np.column_stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    return Pc @ T[:3, :3].T + T[:3, 3], u, v


def fusionar(fotogramas):
    """Mediana por píxel de la profundidad de varios fotogramas (robot quieto): menos ruido y huecos."""
    if len(fotogramas) == 1:
        return fotogramas[0].prof
    Z = np.stack([np.where(np.isfinite(f.prof) & (f.prof > 0), f.prof, np.nan) for f in fotogramas])
    with np.errstate(all="ignore"):
        return np.nan_to_num(np.nanmedian(Z, axis=0), nan=0.0).astype(np.float32)


def _plano_ransac(P, rng, iters=300, tol=0.003, cos_min=0.995, punto=None, cerca_tol=0.006):   # <= 5.7 grados: el panel del PSR-E323 (rampa de ~9 grados, más grande que las teclas) no cuenta
    best, n_best = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        if n[2] < cos_min:
            continue
        d = -n @ a
        if punto is not None and abs(n @ punto + d) > cerca_tol:     # tiene que pasar cerca de lo ya localizado
            continue
        k = int(np.count_nonzero(np.abs(P @ n + d) < tol))
        if k > n_best:
            best, n_best = (n, d), k
    n, d = best
    for _ in range(2):                                 # refinado por mínimos cuadrados
        dentro = np.abs(P @ n + d) < tol
        Q = P[dentro]
        c = Q.mean(0)
        w, V = np.linalg.eigh(np.cov((Q - c).T))
        n = V[:, 0] * (1 if V[2, 0] > 0 else -1)
        d = -n @ c
    return n, d, np.abs(P @ n + d) < tol


def _recta_robusta(y, x, rng, iters=200, tol=0.002):
    """x = a + b y, RANSAC y mínimos cuadrados con los de dentro."""
    best, nb = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(y), 2, replace=False)
        if abs(y[j] - y[i]) < 0.05:
            continue
        b = (x[j] - x[i]) / (y[j] - y[i])
        a = x[i] - b * y[i]
        k = int(np.count_nonzero(np.abs(x - a - b * y) < tol))
        if k > nb:
            best, nb = (a, b), k
    a, b = best
    dentro = np.abs(x - a - b * y) < tol
    b, a = np.polyfit(y[dentro], x[dentro], 1)
    return a, b, dentro


class LocalizadorTeclado:
    def __init__(self, cfg_teclado, T_torso_cam, busqueda_lateral=0.20, semilla=0):
        self.tc = cfg_teclado
        self.tk = Teclado(cfg_teclado)
        self.T = np.asarray(T_torso_cam, float)
        self.busqueda = float(busqueda_lateral)
        self.rng = np.random.default_rng(semilla)
        tk = self.tk
        # punto de referencia en el marco nominal: el canto delantero del Do4, en la cara de arriba
        self.c_nom = np.array([cfg_teclado["x_frente"], tk.y(60), cfg_teclado["z_teclas"]])
        self.negras = [(tk.y(m), m) for m in tk.midis if es_negra(m)]
        self.y_extremos = (tk.y(tk.midi_max) - 0.5 * tk.paso_blanca, tk.y(tk.midi_min) + 0.5 * tk.paso_blanca)

    def __call__(self, fotogramas, cerca=None, ventana=0.015, excluir=(), extremos=False):
        """-> dict con Rk, tk (marco nominal -> torso), la pose y medidas de calidad. `cerca`: dónde se
        espera el Do4 (torso; de una localización anterior): el patrón de negras solo se busca a
        +-`ventana` de ahí. `excluir`: tramos (y0, y1) del marco nominal donde están las MANOS: los dedos
        quedan a 6-20 mm sobre las teclas (la altura de una negra) y se confundían con negras."""
        tc, tk = self.tc, self.tk
        f = fotogramas[-1]
        prof = fusionar(fotogramas)
        import os
        if os.environ.get("PIANO_DEPURAR_VISION"):
            self._n_dep = getattr(self, "_n_dep", 0) + 1
            np.savez(os.environ["PIANO_DEPURAR_VISION"].replace(".npz", f"_{self._n_dep}.npz"), prof=prof, K=f.K_prof,
                     T=self.T, cerca=np.array(cerca if cerca is not None else np.nan), excluir=np.array(excluir).reshape(-1, 2))
        P, u, v = nube(prof, f.K_prof, self.T)
        xf, zt, L = tc["x_frente"], tc["z_teclas"], tc["largo_blanca"]
        y_lo, y_hi = self.y_extremos
        roi = (P[:, 0] > xf - 0.15) & (P[:, 0] < xf + L + 0.15) & (P[:, 1] > y_lo - 0.25) & (P[:, 1] < y_hi + 0.25) & \
              (np.abs(P[:, 2] - zt) < 0.10)
        P = P[roi]
        if len(P) < 2000:
            raise RuntimeError(f"la cámara apenas ve la zona del teclado ({len(P)} puntos)")
        # ---- 2. plano de las blancas
        # con las manos encima tapando blancas, el plano a veces salía por las negras, las mejillas y los
        # dedos (7 mm más alto): con una localización anterior, el plano tiene que pasar a <= 6 mm de ella
        n, d, dentro = _plano_ransac(P, self.rng, punto=None if cerca is None else np.asarray(cerca, float))
        B = P[dentro]
        # ---- 3. canto delantero: por franjas de 1 cm a lo largo de y, el x mínimo de las blancas
        ys, xs = [], []
        for y0 in np.arange(B[:, 1].min(), B[:, 1].max(), 0.01):
            s = B[(B[:, 1] >= y0) & (B[:, 1] < y0 + 0.01), 0]
            if len(s) >= 15:
                ys.append(y0 + 0.005)
                xs.append(np.percentile(s, 1.0))
        ys, xs = np.array(ys), np.array(xs)
        if len(ys) < 20:
            raise RuntimeError("no se ve el canto delantero de las teclas")
        a, b, ok = _recta_robusta(ys, xs, self.rng)
        gui = math.atan2(-b, 1.0)            # x = a + b y: la normal del canto gira -b
        # ---- marco medido (provisional, sin el lateral): eje x hacia el fondo, y a lo largo
        Rg = _rot_z(gui)
        ez = n
        ey = Rg[:, 1] - (Rg[:, 1] @ ez) * ez
        ey /= np.linalg.norm(ey)
        ex = np.cross(ey, ez)
        R = np.column_stack([ex, ey, ez])
        # un punto del canto (a la altura del Do4 nominal) sobre el plano
        y_ref = self.c_nom[1]
        p0 = np.array([a + b * y_ref, y_ref, 0.0])
        p0[2] = -(n[0] * p0[0] + n[1] * p0[1] + d) / n[2]
        Q = (P - p0) @ R                     # coordenadas del teclado medido (sin lateral)
        # ---- 4. teclas negras: 6-20 mm por encima, en la franja del fondo
        Ln = tc["largo_negra"]
        franja = (Q[:, 0] > L - Ln + 0.01) & (Q[:, 0] < L - 0.01)
        alto = Q[:, 2]
        negro = franja & (alto > 0.006) & (alto < 0.020)
        blanco = franja & (np.abs(alto) < 0.003)
        paso = 0.001
        eje = np.arange(y_lo - 0.30, y_hi + 0.30, paso)
        hn, _ = np.histogram(Q[negro, 1] + y_ref, bins=np.append(eje, eje[-1] + paso))
        hb, _ = np.histogram(Q[blanco, 1] + y_ref, bins=np.append(eje, eje[-1] + paso))
        tot = hn + hb
        obs = np.where(tot > 0, hn / np.maximum(tot, 1), np.nan)   # fracción negra por mm (nan: no visto)
        # solo donde HAY teclas: a lo ancho de las blancas vistas delante de las negras. Fuera, el mueble
        # (las mejillas del PSR-E323 sobresalen ~12 mm, la altura de una negra) se confundía con negras
        Qb = (B - p0) @ R
        delante = Qb[(Qb[:, 0] > 0.003) & (Qb[:, 0] < L - Ln - 0.005), 1]
        d_extremos = None
        if len(delante) > 100:
            b0, b1 = np.percentile(delante, [0.2, 99.8]) + y_ref
            obs[(eje < b0 - 0.002) | (eje > b1 + 0.002)] = np.nan
            # `extremos` (ver_piano.py): si se ven LAS DOS puntas (el ancho visto es el de las 36 blancas), su
            # centro dice la octava; el patrón de negras se repite cada 16.45 cm y a veces ganaba la de al lado
            if extremos and abs((b1 - b0) - (y_hi - y_lo)) < 0.03:
                d_extremos = 0.5 * (b0 + b1) - 0.5 * (y_lo + y_hi)
        for y0, y1 in excluir:
            obs[(eje >= y0) & (eje <= y1)] = np.nan
        # modelo: +1 en una negra, -1 en blanco dentro del teclado, nada fuera
        half = 0.5 * tc["ancho_negra"]
        desps = np.arange(-self.busqueda, self.busqueda + 1e-9, paso)
        punt = np.full(len(desps), -np.inf)
        visto = np.isfinite(obs)
        o = np.where(visto, obs, 0.0) - 0.5
        for i, dlt in enumerate(desps):
            mod = np.zeros(len(eje))
            dentro_t = (eje >= y_lo + dlt) & (eje <= y_hi + dlt)
            mod[dentro_t] = -1.0
            for yn, _m in self.negras:
                mod[np.abs(eje - (yn + dlt)) <= half] = 1.0
            k = visto & (mod != 0)
            punt[i] = float(np.sum(o[k] * mod[k])) if k.any() else -np.inf
            if cerca is not None and abs(p0[1] + R[1, 1] * dlt - float(cerca[1])) > ventana:
                punt[i] = -np.inf
            if d_extremos is not None and abs(dlt - d_extremos) > 0.04:      # media octava = 8 cm
                punt[i] = -np.inf
        i0 = int(np.argmax(punt))
        # el segundo mejor pico, lejos del primero (más de media negra)
        lejos = (np.abs(desps - desps[i0]) > 0.02) & np.isfinite(punt)
        segundo = float(np.max(punt[lejos])) if lejos.any() else 0.0
        dl = desps[i0]
        if 0 < i0 < len(desps) - 1 and np.isfinite(punt[i0 - 1:i0 + 2]).all():   # interpolación parabólica del pico
            y1, y2, y3 = punt[i0 - 1], punt[i0], punt[i0 + 1]
            den = y1 - 2 * y2 + y3
            if den < 0:
                dl += 0.5 * (y1 - y3) / den * paso
        # ---- 5. marco nominal -> torso: el Do4 nominal cae en p0 + R·(0, dl, 0)
        c_est = p0 + R @ np.array([0.0, dl, 0.0])
        Rk = R
        tk_ = c_est - Rk @ self.c_nom
        return {"Rk": Rk, "tk": tk_, "c_do4": c_est, "guinada_deg": math.degrees(gui),
                "inclinacion_deg": math.degrees(math.acos(min(1.0, float(n[2])))),
                "x_frente": float(c_est[0]), "y_do4": float(c_est[1]), "z_teclas": float(c_est[2]),
                "lateral_m": float(dl), "confianza_lateral": float((punt[i0] - segundo) / max(abs(punt[i0]), 1e-9)),
                "puntos": int(len(P)), "extremos": d_extremos is not None, "puntos_blancas": int(dentro.sum()), "franjas_canto": int(ok.sum()),
                "residuo_canto_mm": float(1000 * np.std(xs[ok] - a - b * ys[ok]))}


def verdad_sim(robot, cfg_teclado, info_escena):
    """Solo simulador: el mismo resultado con la verdad de terreno (para medir el error)."""
    from pianista.teclado import Teclado
    tk = Teclado(cfg_teclado)
    c_mundo_nom = np.array([cfg_teclado["x_frente"], tk.y(60), info_escena["z_teclas_mundo"]])
    pos_t, q_t = robot.verdad("teclado")
    pos_s, q_s = robot.verdad("torso_link")

    def R(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Rt, Rs = R(q_t), R(q_s)
    c_mundo = pos_t + Rt @ c_mundo_nom
    c_torso = Rs.T @ (c_mundo - pos_s)
    Rk = Rs.T @ Rt
    c_nom = np.array([cfg_teclado["x_frente"], tk.y(60), cfg_teclado["z_teclas"]])
    return {"Rk": Rk, "tk": c_torso - Rk @ c_nom, "c_do4": c_torso,
            "guinada_deg": math.degrees(math.atan2(Rk[1, 0], Rk[0, 0]))}
