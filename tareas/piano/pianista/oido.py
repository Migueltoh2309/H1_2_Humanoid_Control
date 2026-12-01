"""OÍDO: qué notas sonaron, cuándo, y cómo se comparan con la partitura. Y el audio.

  * En el simulador, `OidoSim` lee el ángulo de cada tecla (verdad de terreno, 250 Hz) y da una
    nota cuando la punta baja más de `umbral_nota` (con histéresis), como el contacto de un
    teclado digital. En el robot, el oído será el MIDI del teclado (pendiente: `OidoMidi`).
  * `evaluar`: empareja las notas tocadas con las de la partitura (misma tecla, en orden, con un
    desfase global que se estima con la mediana) y da aciertos, notas que faltan, notas de más
    y el error de tiempo.
  * `sintetizar`: WAV de lo tocado (y de la partitura) para escucharlo.
"""
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np

from .teclado import nombre


@dataclass
class Sonada:
    midi: int
    t: float          # inicio (s, reloj de la pieza)
    fin: float
    hondo: float      # hundimiento máximo (m)


class OidoSim:
    def __init__(self, robot, teclado, hz=250.0, al_sonar=None, dedos=None):
        """`dedos`: {lado: (cuerpo de la palma, [cuerpo de la 1.ª falange de cada dedo])} (nombres
        en robot.cuerpos): registra el ángulo REAL de cada dedo (para repetir la tirada tal cual)."""
        self.robot, self.tk, self.hz = robot, teclado, float(hz)
        self.dedos = {lado: (robot.cuerpos.index(b), [robot.cuerpos.index(f) for f in fs])
                      for lado, (b, fs) in (dedos or {}).items()}
        self.serie_dedos = []    # (t, ángulos [lado][dedo]) en rad desde la mano abierta
        self.al_sonar = al_sonar      # callback(midi) al empezar cada nota (p. ej. Altavoz.sonar)
        self.idx = {m: robot.cuerpos.index(teclado.nombre_cuerpo(m)) for m in teclado.midis}
        self.largo = {m: (teclado.largo_negra if (m % 12) in (1, 3, 6, 8, 10) else teclado.largo_blanca)
                      for m in teclado.midis}
        self.umbral, self.suelta = float(teclado.umbral_nota), 0.5 * float(teclado.umbral_nota)
        self.t0 = None
        self.sonadas, self.abiertas = [], {}
        self.reposo = self._hundimiento()
        self.vivo = False
        self.serie = []          # (t, hundimientos) para depurar

    @staticmethod
    def _R(qw):
        w, x, y, z = qw
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def _rel_dedos(self, V):
        return {lado: [self._R(V[b, 3:]).T @ self._R(V[f, 3:]) for f in fs] for lado, (b, fs) in self.dedos.items()}

    def _angulos(self, V):
        rel = self._rel_dedos(V)
        out = []
        for lado in sorted(rel):
            for R0, R in zip(self.rel0[lado], rel[lado]):
                c = (np.trace(R0.T @ R) - 1.0) / 2.0
                out.append(float(np.arccos(np.clip(c, -1.0, 1.0))))
        return out

    def _hundimiento(self, V=None):
        V = self.robot.verdades() if V is None else V
        out = {}
        for m, i in self.idx.items():
            w, _, qy, _ = V[i, 3:]
            out[m] = 2.0 * np.arctan2(-qy, w) * self.largo[m]
        return out

    def empezar(self, t0):
        """`t0`: instante (monotonic) del primer tiempo de la pieza."""
        self.t0 = t0
        V = self.robot.verdades()
        self.reposo = self._hundimiento(V)
        self.rel0 = self._rel_dedos(V)          # dedos abiertos (registro 1000) = ángulo 0
        self.vivo = True
        self.hilo = threading.Thread(target=self._bucle, daemon=True, name="oido")
        self.hilo.start()

    def _bucle(self):
        per = 1.0 / self.hz
        t_sig = time.monotonic()
        while self.vivo:
            t = time.monotonic() - self.t0
            V = self.robot.verdades()
            h = self._hundimiento(V)
            if self.dedos:
                self.serie_dedos.append((t, self._angulos(V)))
            fila = []
            for m, v in h.items():
                d = v - self.reposo[m]
                fila.append(d)
                if m in self.abiertas:
                    s = self.abiertas[m]
                    s.hondo = max(s.hondo, d)
                    if d < self.suelta:
                        s.fin = t
                        self.sonadas.append(s)
                        del self.abiertas[m]
                elif d > self.umbral:
                    self.abiertas[m] = Sonada(m, t, np.nan, d)
                    if self.al_sonar:
                        self.al_sonar(m)
            self.serie.append((t, fila))
            t_sig += per
            time.sleep(max(0.0, t_sig - time.monotonic()))

    def parar(self):
        self.vivo = False
        self.hilo.join(timeout=1.0)
        t = time.monotonic() - self.t0
        for s in self.abiertas.values():
            s.fin = t
            self.sonadas.append(s)
        self.abiertas = {}
        self.sonadas.sort(key=lambda s: s.t)
        return self.sonadas


def evaluar(partitura, sonadas, tol=0.25):
    """Emparejamiento en orden (programación dinámica tipo alineamiento) entre las notas de la
    partitura y las tocadas: coinciden si son la misma tecla. Luego el desfase global (mediana)
    y, con él, cuántas caen a menos de `tol` s de su sitio."""
    A = [n.midi for n in partitura.notas]
    B = [s.midi for s in sonadas]
    n, m = len(A), len(B)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (0 if A[i - 1] == B[j - 1] else 2))
    pares, i, j = [], n, m
    while i > 0 and j > 0:
        if A[i - 1] == B[j - 1] and D[i, j] == D[i - 1, j - 1]:
            pares.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    pares.reverse()
    dt = np.array([sonadas[j].t - partitura.notas[i].t for i, j in pares]) if pares else np.array([])
    desfase = float(np.median(dt)) if len(dt) else 0.0
    err = dt - desfase
    a_tiempo = int(np.sum(np.abs(err) <= tol))
    return {
        "notas": n, "tocadas": m, "emparejadas": len(pares), "a_tiempo": a_tiempo,
        "faltan": [f"{nombre(A[i])}@{partitura.notas[i].t:.2f}" for i in sorted(set(range(n)) - {p[0] for p in pares})],
        "sobran": [f"{nombre(B[j])}@{sonadas[j].t:.2f}" for j in sorted(set(range(m)) - {p[1] for p in pares})],
        "desfase_s": round(desfase, 4),
        "error_tiempo_mediana_ms": round(1000 * float(np.median(np.abs(err))), 1) if len(err) else None,
        "error_tiempo_max_ms": round(1000 * float(np.max(np.abs(err))), 1) if len(err) else None,
        "acierto": round(a_tiempo / max(n, 1), 3),
        "duracion_media_ms": round(1000 * float(np.mean([s.fin - s.t for s in sonadas])), 1) if sonadas else None,
    }


def frecuencia(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def sintetizar(notas, ruta, fs=44100, cola=1.0, pico=0.3):
    """notas: [(midi, t_ini, t_fin)] -> WAV mono de 16 bits (piano sencillo: 8 armónicos, los
    agudos más débiles y que se apagan antes). `pico`: nivel máximo (0-1). Bajo a propósito: con la
    salida del sistema amplificada (>100%) o varias notas a la vez, a tope satura y suena desafinado."""
    if not notas:
        return
    t_fin = max(f for _, _, f in notas) + cola
    t0 = min(0.0, min(t for _, t, _ in notas))
    y = np.zeros(int((t_fin - t0) * fs) + 1)
    for m, ti, tf in notas:
        dur = max(tf - ti, 0.05) + 0.3
        t = np.arange(int(dur * fs)) / fs
        f0 = frecuencia(m)
        s = sum((1.0 / k ** 1.6) * np.exp(-t * (1.5 + 1.2 * k)) * np.sin(2 * np.pi * k * f0 * t)
                for k in range(1, 9) if k * f0 < 0.45 * fs)
        env = np.exp(-t * 1.2) * np.minimum(1.0, t / 0.004)
        suelta = np.clip(1.0 - (t - (tf - ti)) / 0.3, 0.0, 1.0)
        s = s * env * suelta
        i0 = int((ti - t0) * fs)
        y[i0:i0 + len(s)] += s[:len(y) - i0]
    y *= pico / max(1e-9, np.max(np.abs(y)))
    with wave.open(ruta, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((y * 32767).astype(np.int16).tobytes())
