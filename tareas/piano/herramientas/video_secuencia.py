#!/usr/bin/env python3
"""Vídeo con sonido de una tirada ENTERA: arranque con el arnés (estabilidad), detección del teclado
con la D435 y giro de cintura, medición de la mano, la pieza y el cierre.

Necesita una tirada grabada con `tocar.py --sim --grabar`. La grabación es el qpos entero del
simulador a 30 Hz, con dedos, teclas y estado del arnés. El vídeo se reconstruye de ahí:
  * dibuja el cable del arnés (naranja tenso, gris flojo);
  * pone el nombre de la fase y la última línea del registro (log.json);
  * enseña en vivo el cabeceo de la IMU, la carga del cable y el ángulo de la cintura;
  * en la detección, un recuadro con la imagen IR de la D435 y, encima, el canto del teclado tal como
    lo estimó la cámara;
  * sonido: las notas que sonaron (notas.csv), sincronizadas.
La preparación y el cierre van a `--rapido` (×2 por defecto) y la pieza a tiempo real.

    python3 herramientas/video_secuencia.py datos/tiradas/<tirada> [--rapido 2] [--ancho 1280 --alto 720]
    -> <tirada>/video_secuencia.mp4
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from pianista import config as CF  # noqa: E402
from pianista.oido import sintetizar  # noqa: E402
from pianista.teclado import Teclado  # noqa: E402

CF.usar_manipulacion()
from arnes import Arnes  # noqa: E402  (manipulacion/sim)

FUENTE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FUENTE_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
VISTA_GENERAL = dict(lookat=[0.15, 0.0, 0.95], distance=2.6, azimuth=150.0, elevation=-14.0)
VISTA_TECLADO = dict(lookat=[0.40, 0.0, 0.72], distance=1.25, azimuth=205.0, elevation=-58.0)

# fases: (patrón al principio o dentro de la línea del registro, título, vista)
FASES = [
    ("[1] sentado", "1 · Estabilidad: sentado y amortiguado, el arnés lo sujeta", "general"),
    ("[2] enderezado", "1 · Estabilidad: la grúa lo endereza", "general"),
    ("[3] control de orientación", "1 · Estabilidad: control de orientación con la IMU (rt/lowcmd)", "general"),
    ("[4] arnés flojo", "1 · Estabilidad: arnés flojo, se sostiene solo", "general"),
    ("[5] brazos", "1 · Brazos al reposo", "teclado"),
    ("[2] secuencia 2", "2 · Detección del teclado con la D435", "teclado"),
    ("[2.2]", "2 · Giro de cintura hacia el teclado", "teclado"),
    ("[2.3]", "2 · Lazo visual: vuelve a mirar", "teclado"),
    ("[3.1]", "3 · Medir la mano: dedos con la cámara", "teclado"),
    ("[3.2]", "3 · Medir la mano: altura por toque (táctil)", "teclado"),
    ("[3.3]", "3 · Mano corregida", "teclado"),
    ("tocando", "♪ ", "teclado"),
    ("[cierre]", "Cierre: brazos abajo, arnés tenso, amortiguar", "general"),
]


def mezcla(a, b, s):
    s = s * s * (3 - 2 * s)
    return {k: (np.asarray(a[k]) + (np.asarray(b[k]) - np.asarray(a[k])) * s) for k in a}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tirada")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--ancho", type=int, default=1280)
    ap.add_argument("--alto", type=int, default=720)
    ap.add_argument("--rapido", type=float, default=2.0, help="velocidad de la preparación y el cierre")
    ap.add_argument("--salida")
    a = ap.parse_args()
    T = a.tirada
    sim = np.load(os.path.join(T, "simulacion.npz"))
    reg = np.load(os.path.join(T, "registro.npz"))
    lg = json.load(open(os.path.join(T, "log.json")))
    inf = json.load(open(os.path.join(T, "informe.json")))
    notas = list(csv.DictReader(open(os.path.join(T, "notas.csv")))) if os.path.isfile(os.path.join(T, "notas.csv")) else []
    cfg = CF.leer()
    tk = Teclado(cfg["teclado"])
    escena = str(reg["escena"]) if "escena" in reg else CF.ESCENA
    m = mujoco.MjModel.from_xml_path(escena)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(a.ancho, 640), max(a.alto, 480)
    d = mujoco.MjData(m)
    rend = mujoco.Renderer(m, a.alto, a.ancho)
    ir_w, ir_h = 384, 288
    rend_ir = mujoco.Renderer(m, ir_h, ir_w)
    cam_ir = m.camera("robot_ir_left").id
    arn = Arnes(mujoco, m, d)
    peso = float(np.sum(m.body_mass[1:])) * 9.81
    cintura = int(m.jnt_qposadr[m.joint("torso_joint").id])
    torso = m.body("torso_link").id

    ts, Q, A = sim["t"], sim["qpos"], sim["arnes"]
    t0p = float(lg["t0_pieza"])
    lineas = [(float(t), s) for t, s in lg["lineas"]]
    fases = []
    for t, s in lineas:
        for pat, tit, vista in FASES:
            if s.startswith(pat):
                fases.append((t, tit + (inf["cancion"] if pat == "tocando" else ""), vista))
                break
    subt = [(t, s) for t, s in lineas if s.startswith("[") or s.startswith("tocando")]
    imu = reg["postura_imu"] if "postura_imu" in reg else np.zeros((0, 4))
    dur_pieza = max([float(n["t_fin"]) for n in notas], default=0.0) + 1.0
    # tramo de la pieza a tiempo real (con un poco antes y después)
    lento0, lento1 = t0p - 3.0, t0p + dur_pieza + 1.0
    # instantes de cada fotograma (reloj de la tirada)
    t, tf = ts[0], ts[-1]
    instantes = []
    while t <= tf:
        instantes.append(t)
        t += (1.0 if lento0 <= t <= lento1 else a.rapido) / a.fps
    instantes = np.array(instantes)
    # el canto del teclado según la cámara (marco del torso, antes y después del giro de cintura)
    tec = inf.get("teclado") or {}
    est = {k: tec.get(k) for k in ("inicial", "final")}

    def canto(e):
        if not e:
            return None
        g = math.radians(e["guinada_deg"])
        c = np.array([e["x_frente"], e["y_do4"], e["z_teclas"]])
        ey = np.array([-math.sin(g), math.cos(g), 0.0])
        y_lo = tk.y(tk.midi_max) - 0.5 * tk.paso_blanca - tk.y(60)
        y_hi = tk.y(tk.midi_min) + 0.5 * tk.paso_blanca - tk.y(60)
        return [c + ey * s for s in np.linspace(y_lo, y_hi, 30)], c

    f_t = ImageFont.truetype(FUENTE_B, 30)
    f_s = ImageFont.truetype(FUENTE, 20)
    f_d = ImageFont.truetype(FUENTE, 22)
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    salida = a.salida or os.path.join(T, "video_secuencia.mp4")
    mudo = salida.replace(".mp4", "_mudo.mp4")
    gen = imageio_ffmpeg.write_frames(mudo, (a.ancho, a.alto), fps=a.fps, codec="libx264", quality=8,
                                      macro_block_size=8)
    gen.send(None)
    cam = mujoco.MjvCamera()
    vistas = {"general": VISTA_GENERAL, "teclado": VISTA_TECLADO}
    vista_act, vista_ant, t_cambio_vista = "general", "general", -1e9
    print(f"{len(instantes)} fotogramas ({len(instantes) / a.fps:.0f} s de vídeo)...")
    for n, t in enumerate(instantes):
        i = int(np.clip(np.searchsorted(ts, t), 0, len(ts) - 1))
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        fa = [f for f in fases if f[0] <= t]
        fase = fa[-1] if fa else (ts[0], FASES[0][1], "general")
        if fase[2] != vista_act:
            vista_ant, vista_act, t_cambio_vista = vista_act, fase[2], t
        v = mezcla(vistas[vista_ant], vistas[vista_act], min(1.0, (t - t_cambio_vista) / 2.0))
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v["lookat"], v["distance"], v["azimuth"], v["elevation"]
        rend.update_scene(d, camera=cam)
        ae = A[i]
        if np.isfinite(ae[0]) and ae[4] > 0:
            arn.pulley, arn.largo, arn.enganchado = ae[:3].copy(), float(ae[3]), True
            arn.dibujar(rend.scene)
        img = Image.fromarray(rend.render())
        dr = ImageDraw.Draw(img, "RGBA")
        # título de la fase y velocidad
        dr.rectangle([0, 0, a.ancho, 52], fill=(0, 0, 0, 150))
        dr.text((18, 9), fase[1], font=f_t, fill=(255, 255, 255))
        rap = not (lento0 <= t <= lento1)
        if rap:
            dr.text((a.ancho - 70, 12), f"×{a.rapido:g}", font=f_t, fill=(255, 210, 80))
        # subtítulo: la última línea del registro
        ss = [s for ts_, s in subt if ts_ <= t]
        if ss:
            s = ss[-1]
            s = s.split("; {")[0]
            s = (s[:118] + "…") if len(s) > 120 else s
            dr.rectangle([0, a.alto - 40, a.ancho, a.alto], fill=(0, 0, 0, 150))
            dr.text((18, a.alto - 33), s, font=f_s, fill=(230, 230, 230))
        # datos en vivo
        datos = []
        if len(imu):
            k = int(np.clip(np.searchsorted(imu[:, 0], t), 0, len(imu) - 1))
            if abs(imu[k, 0] - t) < 0.5:
                datos.append(f"cabeceo IMU  {math.degrees(imu[k, 1]):+6.2f}°")
        if np.isfinite(ae[0]):
            datos.append(f"carga del cable  {100 * ae[5] / peso:4.0f} %")
        datos.append(f"cintura  {math.degrees(d.qpos[cintura]):+6.2f}°")
        if t >= t0p:
            dr_t = t - t0p
            datos.append(f"pieza  {dr_t:5.1f} s")
        y = 66
        dr.rectangle([12, 60, 330, 60 + 30 * len(datos) + 8], fill=(0, 0, 0, 120))
        for s in datos:
            dr.text((22, y), s, font=f_d, fill=(255, 255, 255))
            y += 30
        # recuadro de la D435 (IR) durante la detección y la medida de la mano
        if fase[1].startswith("2 ") or fase[1].startswith("3 "):
            rend_ir.update_scene(d, camera=cam_ir)
            ir = Image.fromarray(rend_ir.render()).convert("L").convert("RGB")
            di = ImageDraw.Draw(ir)
            e = est["final"] if any(s.startswith("[2.3]") for ts_, s in lineas if ts_ <= t) or fase[1].startswith("3 ") \
                else (est["inicial"] if any(s.startswith("[2.1]") for ts_, s in lineas if ts_ <= t) else None)
            r = canto(e)
            if r is not None:
                pts, c4 = r
                R, p = d.xmat[torso].reshape(3, 3), d.xpos[torso]
                Rc, pc = d.cam_xmat[cam_ir].reshape(3, 3), d.cam_xpos[cam_ir]
                f = 0.5 * ir_h / math.tan(math.radians(m.cam_fovy[cam_ir]) / 2)

                def px(q):
                    w = R @ q + p
                    c = Rc.T @ (w - pc)                       # cámara de MuJoCo: mira a -z
                    return (ir_w / 2 + f * c[0] / -c[2], ir_h / 2 - f * c[1] / -c[2])
                di.line([px(q) for q in pts], fill=(40, 255, 60), width=3)
                x, y_ = px(c4)
                di.ellipse([x - 5, y_ - 5, x + 5, y_ + 5], outline=(255, 60, 60), width=3)
            img.paste(ir, (a.ancho - ir_w - 14, 64))
            dr = ImageDraw.Draw(img, "RGBA")
            dr.rectangle([a.ancho - ir_w - 14, 64 + ir_h, a.ancho - 14, 64 + ir_h + 28], fill=(0, 0, 0, 160))
            dr.text((a.ancho - ir_w - 6, 66 + ir_h), "D435 IR · verde: teclado detectado", font=f_s,
                    fill=(255, 255, 255))
        gen.send(np.ascontiguousarray(np.asarray(img)))
        if n % 300 == 0:
            print(f"  {n}/{len(instantes)}", flush=True)
    gen.close()
    # sonido: cada nota en su instante del vídeo (la pieza va a tiempo real)
    tv = np.arange(len(instantes)) / a.fps
    def a_video(tt):
        return float(np.interp(tt, instantes, tv))
    sonidos = [(int(nn["midi"]), a_video(t0p + float(nn["t_ini"])), a_video(t0p + float(nn["t_fin"]))) for nn in notas]
    wav = salida.replace(".mp4", ".wav")
    if sonidos:
        sintetizar(sonidos, wav, cola=1.0, pico=0.3)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mudo, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                        salida], check=True)
        os.remove(mudo)
        os.remove(wav)
    else:
        os.replace(mudo, salida)
    print(f"-> {salida}")


if __name__ == "__main__":
    main()
