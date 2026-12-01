"""ALTAVOZ: suena cada nota en vivo cuando el oído la detecta (MuJoCo no tiene audio).

Prepara un WAV corto por tecla (el mismo timbre que `oido.sintetizar`) y lo reproduce con el
reproductor del sistema (paplay / aplay / pw-play) en un proceso aparte. Latencia típica
~30-80 ms; es para escucharlo, la evaluación usa los instantes del oído, no el audio.
"""
import os
import shutil
import subprocess
import tempfile

from .oido import sintetizar


class Altavoz:
    def __init__(self, midis, duracion=0.6):
        self.cmd = next((c for c in ("paplay", "aplay", "pw-play") if shutil.which(c)), None)
        self.dir = tempfile.mkdtemp(prefix="piano_")
        self.wav = {}
        if self.cmd is None:
            return
        for m in midis:
            ruta = os.path.join(self.dir, f"{m}.wav")
            sintetizar([(m, 0.0, duracion)], ruta, cola=0.4, pico=0.22)   # bajo: se solapan
            self.wav[m] = ruta

    @property
    def activo(self):
        return self.cmd is not None

    def sonar(self, m):
        if m in self.wav:
            extra = ["-q"] if self.cmd == "aplay" else []
            subprocess.Popen([self.cmd, *extra, self.wav[m]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def cerrar(self):
        shutil.rmtree(self.dir, ignore_errors=True)
