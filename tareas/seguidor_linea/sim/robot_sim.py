#!/usr/bin/env python3
"""El H1-2 simulado en una pista del reto, SIN ROS. Habla con el seguidor exactamente
como el robot real:

  rt/lowstate (DDS, 500 Hz)     IMU, juntas y motores, como el robot       (dominio 1, lo)
  servicio RPC "loco"           LocoClient.SetVelocity / Move / StopMove / GetFsmId
  camara D435 (IR izquierda)    memoria compartida (seguidor/memoria_sim.py): lo que en el
                                robot hace pyrealsense2 en el mismo PC, sin red

Por dentro reutiliza el simulador de h1_2_sim2real (MuJoCo, la marcha con la politica de
unitree_rl_gym y los procesos DDS y loco del SDK de Unitree); lo unico nuevo es que no
hay nodo de ROS 2: la fisica corre aqui, la camara en un proceso propio.

    python3 sim/robot_sim.py --nivel 1                    # camina con la politica (por defecto)
    python3 sim/robot_sim.py --nivel 3 --marcha ninguna   # quieto (calibrar la camara, percepcion)
    python3 sim/robot_sim.py --nivel 2 --viewer           # con el visor de MuJoCo
    python3 sim/robot_sim.py --nivel 1 --profundidad      # ademas la profundidad (calibrar_camara.py)

Imprime "SIM LISTO" cuando ya hay fotogramas. Ctrl+C o SIGTERM para cerrarlo.
Entorno: source scripts/entorno_sin_ros.sh
"""
import argparse
import math
import multiprocessing as mp
import os
import signal
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.normpath(os.path.join(AQUI, ".."))
S2R = os.environ.get("H12_S2R", os.path.normpath(os.path.join(RAIZ, "..", "..", "h1_2_sim2real")))
if not os.path.isdir(S2R):
    S2R = os.path.expanduser("~/humanoid_ws/src/h1_2_sim2real")
os.environ.setdefault("H12_S2R_COMUN", os.path.join(S2R, "comun"))
for p in (RAIZ, os.path.join(S2R, "src", "h1_2_sim2real")):
    if p not in sys.path:
        sys.path.insert(0, p)

CAMPOS_CMD = ["lc_t", "lc_q", "lc_dq", "lc_kp", "lc_kd", "lc_tau", "lc_mode",
              "arm_t", "arm_q", "arm_dq", "arm_kp", "arm_kd", "arm_tau", "arm_w",
              "loco_v", "loco_t_fin", "fsm"]


def proceso_camara(modelo, nombre_shm, nq, cerrojo, hz, emisor, profundidad):
    """IR izquierda de la D435 (640x480, mono8) y, si se pide, su profundidad en metros,
    renderizadas con el qpos de la fisica y dejadas en la memoria compartida."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import numpy as np

    from h1_2_sim2real.compartido import Compartido
    from h1_2_sim2real.procesos import _preparar_hijo, _ritmo, patron_emisor
    from h1_2_sim2real.robot_simulado import info_camara
    from seguidor.memoria_sim import MemoriaSim

    _preparar_hijo()
    sh = Compartido(nombre_shm, nq)
    v = sh.v
    mem = MemoriaSim(hijo=True)
    m = mujoco.MjModel.from_xml_path(modelo)
    d = mujoco.MjData(m)
    c = info_camara(m, "robot_ir_left")
    if c is None:
        raise RuntimeError("el modelo no tiene la camara robot_ir_left")
    fy = (c["h"] / 2.0) / math.tan(math.radians(c["fovy"]) / 2.0)
    K = (fy, fy, c["w"] / 2.0, c["h"] / 2.0)
    patron = 1.0 + 0.8 * patron_emisor(c["h"], c["w"], semilla=7) if emisor else None
    r = mujoco.Renderer(m, height=c["h"], width=c["w"])
    print(f"[camara] IR izquierda {c['w']}x{c['h']} a {hz} Hz, K = {tuple(round(k, 1) for k in K)}, "
          f"emisor {'encendido' if emisor else 'apagado'}{', con profundidad' if profundidad else ''}", flush=True)
    n, t_log = 0, time.monotonic()
    for _ in _ritmo(1.0 / hz):
        with cerrojo:
            if v["parar"][0]:
                break
            if v["qpos_n"][0] == 0:
                continue
            d.qpos[:] = v["qpos"]
        mujoco.mj_forward(m, d)
        t = time.monotonic()
        r.disable_depth_rendering()
        r.update_scene(d, camera=c["id"])
        rgb = r.render()
        gris = ((rgb[..., 0].astype(np.uint16) * 77 + rgb[..., 1].astype(np.uint16) * 150
                 + rgb[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)        # luminancia BT.601
        if patron is not None:
            gris = np.clip(gris * patron, 0, 255).astype(np.uint8)
        prof = None
        if profundidad:
            r.enable_depth_rendering()
            r.update_scene(d, camera=c["id"])
            prof = r.render().astype(np.float32)
        if mem.tapada():         # una mano delante: sigue habiendo fotogramas, casi negros y sin textura
            gris = np.clip(12 + 3 * np.random.randn(*gris.shape), 0, 255).astype(np.uint8)
            if prof is not None:
                prof[:] = 0.0
        mem.escribir(t, gris, K, prof)
        n += 1
        if time.monotonic() - t_log > 30.0:
            print(f"[camara] {n / (time.monotonic() - t_log):.1f} fotogramas/s", flush=True)
            n, t_log = 0, time.monotonic()
    r.close()
    mem.cerrar()
    sh.cerrar()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nivel", type=int, default=None)
    ap.add_argument("--modelo", default=None, help="MJCF (manda sobre --nivel)")
    ap.add_argument("--marcha", choices=["politica", "cinematica", "ninguna"], default="politica")
    ap.add_argument("--semilla", type=int, default=-1, help="marcha cinematica: signo de la deriva")
    ap.add_argument("--fsm", type=int, default=201, help="FSM del servicio loco (201 = como con L2+UP)")
    ap.add_argument("--hz-camara", type=float, default=15.0)
    ap.add_argument("--hz-lowstate", type=float, default=500.0)
    ap.add_argument("--emisor", choices=["on", "off"], default="on")
    ap.add_argument("--profundidad", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    modelo = a.modelo or os.path.join(RAIZ, "sim", "pistas", f"pista_nivel{a.nivel}.xml")
    if not os.path.isfile(modelo):
        sys.exit(f"no existe {modelo}: python3 sim/construir_pistas.py, o --modelo")

    from h1_2_sim2real.compartido import Compartido
    from h1_2_sim2real.procesos import proceso_dds, proceso_loco
    from h1_2_sim2real.robot_simulado import RobotSimulado
    from seguidor.memoria_sim import MemoriaSim

    marcha = None
    if a.marcha == "cinematica":
        marcha = dict(retardo=0.30, tau=0.35, deriva_deg=2.0, cadencia=1.43, roll_deg=1.5, pitch_deg=0.8,
                      z_mm=8.0, semilla=None if a.semilla < 0 else a.semilla)
    sim = RobotSimulado(modelo, "auto", "", marcha=marcha, politica=a.marcha == "politica",
                        log=lambda s: print(f"[sim] {s}", flush=True))
    nq = sim.model.nq
    nombre = f"h12_s2r_sinros_{os.getpid()}"
    sh = Compartido(nombre, nq, crear=True)
    v = sh.v
    v["int_q"][:], v["int_kp"][:], v["int_kd"][:] = sim.q_interno, sim.kp, sim.kd
    v["fsm"][0] = a.fsm
    mem = MemoriaSim(crear=True)
    ctx = mp.get_context("spawn")
    cerrojo = ctx.Lock()
    hijos = [ctx.Process(target=proceso_dds, name="h12_dds", daemon=True,
                         args=(nombre, nq, cerrojo, 1, "lo", a.hz_lowstate, 100.0, False)),
             ctx.Process(target=proceso_loco, name="h12_loco", daemon=True,
                         args=(nombre, nq, cerrojo, 1, "lo", a.fsm)),
             ctx.Process(target=proceso_camara, name="h12_camara", daemon=True,
                         args=(modelo, nombre, nq, cerrojo, a.hz_camara, a.emisor == "on", a.profundidad))]
    for p in hijos:
        p.start()
    print("[sim] pids " + " ".join(f"{p.name}={p.pid}" for p in hijos), flush=True)
    print(f"[sim] {os.path.basename(modelo)} · marcha {a.marcha} · FSM {a.fsm} · DDS dominio 1 en lo "
          f"(rt/lowstate {a.hz_lowstate:.0f} Hz + servicio loco) · camara en memoria compartida · SIN ROS", flush=True)

    viewer = None
    if a.viewer:
        import mujoco
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = sim.pelvis
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 4.0, -30.0, 0.0

    parar = {"si": False}
    signal.signal(signal.SIGINT, lambda *_: parar.__setitem__("si", True))
    signal.signal(signal.SIGTERM, lambda *_: parar.__setitem__("si", True))
    k_qpos = max(1, int(round(1.0 / (sim.dt * 60.0))))       # qpos para la camara a 60 Hz
    k_gt = max(1, int(round(1.0 / (sim.dt * 100.0))))        # verdad de terreno a 100 Hz
    k_view = max(1, int(round(1.0 / (sim.dt * 30.0))))
    tick, t_sig, t0 = 0, time.monotonic(), time.monotonic()
    atraso_s, listo, t_log, sim_t_log = 0.0, False, t0, 0.0
    try:
        while not parar["si"]:
            ahora = time.monotonic()
            with cerrojo:
                c = {k: v[k].copy() for k in CAMPOS_CMD}
            sim.paso(ahora, c)
            tick += 1
            q, dq, tau = sim.estado_motores()
            quat, rpy, gyro, acc = sim.imu()
            with cerrojo:
                v["tick"][0] = tick
                v["q"][:], v["dq"][:], v["tau"][:] = q, dq, tau
                v["quat"][:], v["rpy"][:], v["gyro"][:], v["acc"][:] = quat, rpy, gyro, acc
                if tick % k_qpos == 0:
                    v["qpos"][:] = sim.data.qpos
                    v["qpos_n"][0] += 1
            if tick % k_gt == 0:
                pos, qw = sim.pose_base()
                w, x, y, z = qw
                mem.verdad(pos[0], pos[1], pos[2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            if not listo and mem.cab[0] > 0:
                listo = True
                print("SIM LISTO", flush=True)
            if viewer is not None and tick % k_view == 0:
                if viewer.is_running():
                    with sim.cerrojo:
                        viewer.sync()
                else:
                    viewer = None
            t_sig += sim.dt
            espera = t_sig - time.monotonic()
            if espera > 0:
                time.sleep(espera)
            elif espera < -0.25:          # la fisica no llega al tiempo real: se resincroniza
                atraso_s += -espera
                t_sig = time.monotonic()
            if ahora - t_log > 30.0:
                rt = (tick * sim.dt - sim_t_log) / (ahora - t_log)
                print(f"[sim] {rt * 100:.0f} % del tiempo real"
                      + (f" (perdidos {atraso_s:.1f} s)" if atraso_s else ""), flush=True)
                t_log, sim_t_log = ahora, tick * sim.dt
            for p in hijos:
                if not p.is_alive() and not parar["si"]:
                    print(f"[sim] el proceso {p.name} murio (codigo {p.exitcode}): cierro", flush=True)
                    parar["si"] = True
    finally:
        with cerrojo:
            v["parar"][0] = 1.0
        for p in hijos:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
        if viewer is not None:
            viewer.close()
        mem.cerrar()
        sh.cerrar()
        print(f"[sim] cerrado ({tick * sim.dt:.1f} s simulados en {time.monotonic() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
