#!/usr/bin/env python3
"""Vídeo con sonido de una tirada: se reproduce lo REGISTRADO (brazos medidos a 200 Hz, órdenes
de dedo enviadas, teclas que sonaron) sobre la escena del piano y se le pone tocado.wav.

Es una reproducción cinemática (no vuelve a simular): brazos = rt/lowstate medido; dedos = la
rampa de la Inspire a SPEED_SET desde cada orden enviada; teclas = abajo mientras sonaron.

Uso:  python3 herramientas/video.py datos/tiradas/noche_de_paz_<fecha> [--fps 30] [--vista arriba|diagonal|lado]
      -> <tirada>/video.mp4
"""
import argparse
import csv
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402
from pianista.teclado import Teclado  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402
from pianista import manos as MANOS  # noqa: E402

VISTAS = {"arriba": dict(lookat=[0.45, 0.03, 0.72], distance=1.0, azimuth=180, elevation=-55),
          "diagonal": dict(lookat=[0.38, 0.0, 0.76], distance=1.3, azimuth=140, elevation=-35),
          "lado": dict(lookat=[0.35, 0.0, 0.78], distance=1.3, azimuth=90, elevation=-25)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tirada")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--vista", default="arriba", choices=list(VISTAS))
    ap.add_argument("--ancho", type=int, default=1280)
    ap.add_argument("--alto", type=int, default=720)
    a = ap.parse_args()
    cfg = CF.leer()
    tk = Teclado(cfg["teclado"])
    reg = np.load(os.path.join(a.tirada, "registro.npz"))
    t_reg, q_med = reg["t"], reg["q_med"]
    ordenes = reg["ordenes"]
    notas = list(csv.DictReader(open(os.path.join(a.tirada, "notas.csv"))))
    m = mujoco.MjModel.from_xml_path(CF.ESCENA)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(a.ancho, 640), max(a.alto, 480)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("de_pie").id)
    if "pelvis" in reg:
        d.qpos[:7] = reg["pelvis"]
    qadr = lambda n: m.jnt_qposadr[m.joint(n).id]  # noqa: E731
    brazo = {lado: [qadr(n) for n in C.NOMBRES_JUNTAS[lado]] for lado in C.LADOS}
    th_max = cfg["teclado"]["recorrido"] / cfg["teclado"]["largo_blanca"]
    vel = 1000.0 / 0.6
    estado = {(lado, r): 1000.0 for lado in C.LADOS for r in range(4)}
    objetivo = dict(estado)
    k_ord = 0
    pulgar_flex, pulgar_rot = cfg["mano"]["pulgar"]
    rend = mujoco.Renderer(m, a.alto, a.ancho)
    cam = mujoco.MjvCamera()
    for k, v in VISTAS[a.vista].items():
        setattr(cam, k, v) if k != "lookat" else cam.lookat.__setitem__(slice(None), v)
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mudo = os.path.join(a.tirada, "video_mudo.mp4")
    gen = imageio_ffmpeg.write_frames(mudo, (a.ancho, a.alto), fps=a.fps, codec="libx264",
                                      pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    gen.send(None)
    t0, t1 = float(t_reg[0]), float(t_reg[-1])
    dt = 1.0 / a.fps
    for t in np.arange(t0, t1, dt):
        i = int(np.clip(np.searchsorted(t_reg, t), 0, len(t_reg) - 1))
        for j, lado in enumerate(C.LADOS):
            d.qpos[brazo[lado]] = q_med[i, 7 * j:7 * j + 7]
        while k_ord < len(ordenes) and ordenes[k_ord, 0] <= t:
            _, _, lado_i, r, v = ordenes[k_ord]
            objetivo[(C.LADOS[int(lado_i)], int(r))] = float(v)
            k_ord += 1
        for key, obj in objetivo.items():
            estado[key] += float(np.clip(obj - estado[key], -vel * dt, vel * dt))
        for lado in C.LADOS:
            MANOS.poner(m, d, lado, [estado[(lado, r)] for r in range(4)] + [pulgar_flex, pulgar_rot])
        for mm in tk.midis:
            d.qpos[qadr(f"bisagra_{mm}")] = 0.0
        for n in notas:
            if float(n["t_ini"]) - 0.03 <= t <= float(n["t_fin"]):
                d.qpos[qadr(f"bisagra_{n['midi']}")] = th_max
        mujoco.mj_kinematics(m, d)
        rend.update_scene(d, cam)
        gen.send(rend.render())
    gen.close()
    salida = os.path.join(a.tirada, "video.mp4" if a.vista == "arriba" else f"video_{a.vista}.mp4")
    wav = os.path.join(a.tirada, "tocado.wav")
    retraso = int(round(-1000 * t0))         # el WAV empieza en t = 0 (primer tiempo)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mudo, "-i", wav, "-af",
                    f"adelay={retraso}|{retraso}", "-c:v", "copy", "-c:a", "aac", "-shortest", salida], check=True)
    os.remove(mudo)
    print(f"-> {salida} ({t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
