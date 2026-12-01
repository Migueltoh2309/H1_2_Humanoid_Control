#!/usr/bin/env python3
"""PUESTA EN MARCHA del pianista en el H1-2 REAL, POR ETAPAS (las 1-6; las 7-11 son tocar.py con
--hasta / --al-aire / --factor: scripts/puesta_en_marcha.sh y docs/PUESTA_EN_MARCHA.md).

Cada etapa prueba UNA cosa nueva sobre lo ya probado; no se pasa a la siguiente hasta que la
anterior sale bien. Con los mismos mensajes que tocar.py (rt/lowstate, rt/lowcmd, Modbus, D435).
Al acabar una etapa que publica (Enter, Ctrl+C o un corte) el cuerpo AMORTIGUA (y antes, si el
arnés estaba flojo, se pide tensarlo).

  1. leer     solo ESCUCHA: rt/lowstate (frecuencia, mode_machine, motores con error, juntas en sus
              límites, temperatura, cuaternión de la IMU), que NADIE más publique rt/lowcmd (modo
              debug), postura sentado medida y el signo del cabeceo (con la grúa: el operador
              endereza el torso y el cabeceo tiene que ir de + a 0).
  2. manos    solo Modbus de las dos RH56DFTP (el cuerpo sigue amortiguado): estado y errores,
              FORCE_SET, cada dedo a medio cerrar y vuelta (seguimiento), pulgar a su pose de tocar y
              el táctil de las yemas (robot: aprieta tú una yema y mira cómo sube).
  3. camara   solo la D435 + la calibración cámara-torso: localiza el teclado (sin mover nada). El
              teclado está horizontal, así que la INCLINACIÓN que da la cámara tiene que coincidir con el
              cabeceo de la IMU: comprueba la calibración. Guarda profundidad e IR.
  4. sujetar  primer rt/lowcmd: la postura MEDIDA con rigidez al 10 %, sin IMU ni compensación: no se
              mueve nada; empujando una rodilla con la mano tiene que volver (el robot acepta nuestro
              LowCmd: CRC, modo, mode_machine). Arnés TENSO.
  5. postura  secuencia 1 sin brazos: enderezar con la grúa, control de orientación (IMU), aflojar el
              arnés; --ganancia 0.5 primero (con el arnés), luego 1. Mira cabeceo, par y ciclo.
  6. brazos   secuencia 1 completa: además, los brazos de colgando al reposo y, tras unos segundos,
              de vuelta (la ruta al revés); arnés tenso y amortiguar.

Robot:      python3 herramientas/puesta_en_marcha.py --etapa leer --robot --iface eth0
Simulador:  python3 herramientas/puesta_en_marcha.py --etapa brazos --sim --auto
            (la grúa la mueve el operador simulado; --auto: sin Enter)
Registro:   datos/puesta_en_marcha/<etapa>_<fecha>/ (resumen.json, y lo de cada etapa)
"""
import argparse
import copy
import json
import math
import os
import sys
import threading
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
from pianista import config as CF  # noqa: E402

CF.usar_manipulacion()

ETAPAS = ("leer", "manos", "camara", "sujetar", "postura", "brazos")
DEDOS = ("menique", "anular", "medio", "indice")


class Prueba:
    def __init__(self, a):
        self.a = a
        self.cfg = CF.leer()
        self.robot = self.estado = self.cuerpo = self.fuente = None
        self.res = {"etapa": a.etapa, "robot": bool(a.robot), "fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": None}
        self.salida = os.path.join(RAIZ, "datos", "puesta_en_marcha", f"{a.etapa}_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(self.salida, exist_ok=True)

    # ------------------------------------------------------------ utilidades
    def log(self, *x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    def enter(self, texto, t_auto=3.0):
        """Robot: espera Enter enseñando el cabeceo (Ctrl+C corta). Sim con --auto: t_auto s."""
        if self.a.sim and self.a.auto:
            self.log(f"[auto] {texto} -> sigo en {t_auto:.0f} s")
            time.sleep(t_auto)
            return
        self.log(f"{texto}  [Enter]")
        hecho = threading.Event()
        threading.Thread(target=lambda: (sys.stdin.readline(), hecho.set()), daemon=True).start()
        while not hecho.wait(0.25):
            if self.estado is not None:
                sys.stdout.write(f"\r    cabeceo IMU {self.cabeceo():+6.2f} grados"
                                 + (f"  {self.cuerpo.fase()}" if self.cuerpo is not None else "") + "   ")
                sys.stdout.flush()
            if self.cuerpo is not None and self.cuerpo.fase() in ("AMORTIGUADO", "PARADO"):
                print()
                raise RuntimeError(f"el control cortó: {self.cuerpo.estado()}")
        print()

    def cabeceo(self):
        from pianista.arranque import cabeceo
        return cabeceo(self.estado)

    def otro_lowcmd(self, segundos=1.5):
        """Robot: mensajes/s de rt/lowcmd de OTRO programa (en modo debug, nadie publica)."""
        if self.a.sim:
            return 0.0
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        n = [0]
        sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        sub.Init(lambda m: n.__setitem__(0, n[0] + 1), 10)
        time.sleep(segundos)
        sub.Close()
        return n[0] / segundos

    # ------------------------------------------------------------ conexión
    def conectar(self, camara=False):
        from manip import robot_io as IO
        if self.a.sim:
            from robot_mujoco import RobotMujoco
            ar = self.cfg["arranque"]
            colg = np.array(ar["brazos_colgando"], float)
            self.robot = RobotMujoco(CF.ESCENA, camara=camara, hz_camara=5.0, log=self.log, debug=True, visor=self.a.visor,
                                     arnes_sentado={"brazos": np.concatenate([colg, colg * [1, -1, -1, 1, -1, 1, -1]]),
                                                    "holgura": ar["holgura_inicial"]})
            if camara:
                self.fuente = self.robot
        else:
            IO.iniciar_dds(False, self.a.iface)
        self.estado = IO.Estado(self.robot)
        if not self.estado.esperar(5.0):
            raise RuntimeError("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
        if self.a.sim:            # amortiguado, cae hasta el cable: que se quede quieto
            time.sleep(2.0)

    def crear_cuerpo(self, cfg_cuerpo, sentado=None):
        from manip import robot_io as IO
        from pianista.cuerpo_sentado import CuerpoSentado
        from robot_mujoco import MASA_TORSO
        hz = self.otro_lowcmd()
        if hz > 0:
            raise RuntimeError(f"OTRO programa publica rt/lowcmd ({hz:.0f} Hz): el robot NO está en modo debug "
                               "(L2+R2) o hay otro control corriendo. No se publica nada.")
        if not IO.confirmar("PIANO", self.a.sim, log=self.log):
            raise RuntimeError("cancelado")
        with open(CF.ESCENA.replace(".xml", ".json")) as f:
            reposo = json.load(f)["brazos_reposo"]
        self.cuerpo = CuerpoSentado(cfg_cuerpo, sentado or self.cfg["sentado"], reposo, CF.ESCENA, MASA_TORSO,
                                    robot=self.robot, iface=self.a.iface, log=self.log)
        self.estado.cuerpo = self.cuerpo
        if self.robot is not None:
            self.robot.cuerpo = self.cuerpo

    def cerrar(self):
        if self.cuerpo is not None:
            try:
                from pianista import arranque as ARR
                if self.cuerpo.fase() == "SENTADO":
                    ARR.terminar(self.cuerpo, self.estado, self.cfg, robot=self.robot, log=self.log)
                else:
                    self.cuerpo.cerrar()
            except Exception as e:      # noqa: BLE001
                self.log(f"cierre: {e}; amortiguo")
                self.cuerpo.cerrar()
        if self.fuente is not None and self.robot is None:
            self.fuente.cerrar()
        if self.robot is not None:
            self.robot.cerrar()

    def enderezar(self):
        """Con el cuerpo amortiguado: la grúa endereza el torso (sim: el operador simulado)."""
        if self.a.sim:
            a = self.cfg["arranque"]
            paso, recogido = float(a["enderezar_vel"]) * 0.02, 0.0
            while abs(self.cabeceo()) > float(a["enderezar_tol_deg"]) and recogido < float(a["enderezar_max"]):
                self.robot.grua("bajar", -paso)
                recogido += paso
                time.sleep(0.02)
            time.sleep(1.0)
        else:
            self.enter("OPERADOR: sube la grúa hasta dejar el torso DERECHO (el cabeceo tiene que ir hacia 0)")

    # ------------------------------------------------------------ 1. leer
    def leer(self):
        sys.path.insert(0, os.path.normpath(os.path.join(CF.MANIP, "..", "..", "h1_2_sim2real", "comun")))
        import h1_2_juntas as J
        e = self.estado
        n0, t0 = e.n, time.monotonic()
        time.sleep(2.0)
        hz = (e.n - n0) / (time.monotonic() - t0)
        m, _ = e.ultimo()
        mm = int(m.mode_machine)
        malos = [J.NOMBRES[i] for i in range(27) if int(m.motor_state[i].motorstate) != 0]
        quat = np.array(m.imu_state.quaternion, float)
        q = e.q()
        fuera = [(J.NOMBRES[i], round(math.degrees(q[i]), 1)) for i in range(27)
                 if not (J.LIMITES[i][0] - 0.05 <= q[i] <= J.LIMITES[i][1] + 0.05)]
        temp = [int(max(m.motor_state[i].temperature)) if hasattr(m.motor_state[i].temperature, "__len__")
                else int(m.motor_state[i].temperature) for i in range(27)]
        otro = self.otro_lowcmd()
        s = self.cfg["sentado"]
        sent = {"cadera": (q[1] + q[7]) / 2, "rodilla": (q[3] + q[9]) / 2, "tobillo": (q[4] + q[10]) / 2}
        dif = {k: math.degrees(v - s[k]) for k, v in sent.items()}
        checks = [
            (f"rt/lowstate a {hz:.0f} Hz", hz > 150),
            (f"mode_machine {mm} (config {self.cfg['cuerpo']['mode_machine']}; el control usa el del robot)", True),
            (f"rt/lowcmd de OTRO programa: {otro:.0f} Hz (modo debug: 0)", otro == 0),
            ("motores con error: " + (", ".join(malos) or "ninguno"), not malos),
            (f"IMU: norma del cuaternión {np.linalg.norm(quat):.3f}", abs(np.linalg.norm(quat) - 1) < 0.05),
            ("juntas fuera de límites: " + (str(fuera) if fuera else "ninguna"), not fuera),
            (f"temperatura máxima {max(temp)} C ({J.NOMBRES[int(np.argmax(temp))]})", max(temp) < 70),
            ("sentado medido (grados respecto de config): " + ", ".join(f"{k} {v:+.1f}" for k, v in dif.items()),
             all(abs(v) < 15 for v in dif.values())),
        ]
        ok = True
        for texto, bien in checks:
            self.log(("  OK   " if bien else "  MAL  ") + texto)
            ok &= bien
        c0 = self.cabeceo()
        self.log(f"cabeceo del torso (IMU) amortiguado: {c0:+.2f} grados (sentado y amortiguado cae HACIA DELANTE: +)")
        self.res.update(hz=hz, mode_machine=mm, otro_lowcmd=otro, motores_error=malos, fuera=fuera, temp_max=max(temp),
                        sentado_dif_deg=dif, cabeceo_amortiguado=c0)
        self.enderezar()
        c1 = self.cabeceo()
        signo = c0 > 1.0 and abs(c1) < abs(c0) - 0.5
        self.log(("  OK   " if signo else "  MAL  ") + f"signo del cabeceo: {c0:+.2f} -> {c1:+.2f} grados al enderezar")
        self.res["cabeceo_enderezado"] = c1
        return ok and signo

    # ------------------------------------------------------------ 2. manos
    def manos(self):
        from manip import cinematica as C
        from manip.mano import Mano
        cm = self.cfg["mano"]
        ok = True
        for lado in C.LADOS:
            mano = Mano(lado, self.a.sim, velocidad=int(cm["velocidad"]),
                        cliente=self.robot.cliente_mano(lado) if self.robot is not None else None)
            est = mano.estado()
            self.log(f"{lado}: estado {est}")
            mano.poner_force_set([cm["force_set"]] * 4 + [300, 300])
            mano.mover([cm["abierto"]] * 4 + list(cm["pulgar"]))
            time.sleep(2.0)
            a0 = np.array(mano.angulos(), float)
            seg = {}
            for k, dedo in enumerate(DEDOS):
                obj = [-1] * 6
                obj[k] = 500
                mano.mover(obj)
                time.sleep(1.2)
                a1 = float(mano.angulos()[k])
                obj[k] = cm["abierto"]
                mano.mover(obj)
                time.sleep(1.2)
                a2 = float(mano.angulos()[k])
                seg[dedo] = (a1, a2)
                bien = abs(a1 - 500) < 40 and abs(a2 - cm["abierto"]) < 40
                ok &= bien
                self.log(f"  {'OK ' if bien else 'MAL'} {lado} {dedo}: a 500 llega a {a1:.0f}, vuelve a {a2:.0f}")
            pul = np.array(mano.angulos(), float)[4:]
            bien = np.all(np.abs(pul - np.array(cm["pulgar"], float)) < 60)
            ok &= bool(bien)
            self.log(f"  {'OK ' if bien else 'MAL'} {lado} pulgar en {pul.round(0).tolist()} (config {cm['pulgar']}: "
                     "recogido y sin oponer)")
            mano.tactil_reposo(DEDOS)
            if self.a.sim:
                tac = {d: round(mano.tactil(d), 1) for d in DEDOS}
                self.log(f"  {lado} táctil de las yemas en reposo (sobre su ruido): {tac}")
            else:
                self.enter(f"APRIETA con tu dedo la yema del ÍNDICE {lado.upper()} (unos segundos) y suelta")
                t0, mx = time.monotonic(), 0.0
                while time.monotonic() - t0 < 4.0:
                    mx = max(mx, mano.tactil("indice"))
                    time.sleep(0.05)
                bien = mx > float(self.cfg["medir_mano"]["umbral_tactil"])
                ok &= bien
                self.log(f"  {'OK ' if bien else 'MAL'} {lado} táctil del índice al apretar: {mx:.0f} "
                         f"(umbral del toque {self.cfg['medir_mano']['umbral_tactil']})")
            self.res[f"mano_{lado}"] = {"estado": str(est), "abierto": a0.tolist(), "seguimiento": seg}
        return ok

    # ------------------------------------------------------------ 3. cámara
    def camara(self):
        from manip import calibracion as CAL
        from pianista.vision import LocalizadorTeclado
        calib = CAL.cargar(self.a.calib)
        self.enderezar()          # la visión busca las teclas casi horizontales en el torso (<= 5.7 grados)
        self.log(f"calibración cámara-torso {calib.get('fecha')} ({self.a.calib})")
        if self.fuente is None:
            from manip.fuentes import FuenteRealsense
            self.fuente = FuenteRealsense(emisor=True)
        fs = []
        for _ in range(int(self.cfg["orientar"]["fotogramas"])):
            f = self.fuente.fotograma(timeout=5.0, despues_de=time.monotonic())
            if f is None:
                raise RuntimeError("la D435 no da imagen")
            fs.append(f)
        f = fs[-1]
        np.savez_compressed(os.path.join(self.salida, "d435.npz"), prof=f.prof, ir=f.ir if f.ir is not None else 0,
                            K_prof=f.K_prof, T_torso_cam=calib["T_torso_cam"])
        if f.ir is not None:
            from PIL import Image
            Image.fromarray(np.asarray(f.ir).astype(np.uint8)).save(os.path.join(self.salida, "ir.png"))
        r = LocalizadorTeclado(self.cfg["teclado"], calib["T_torso_cam"])(fs)
        tc = self.cfg["teclado"]
        cab = self.cabeceo()
        self.log(f"teclado visto (marco del torso): canto en x {r['x_frente']:.3f} (config {tc['x_frente']}), Do4 en "
                 f"y {r['y_do4']:+.3f} (config {tc['y_do4']}), teclas a z {r['z_teclas']:.3f} (config {tc['z_teclas']}), "
                 f"guiñada {r['guinada_deg']:+.2f} grados")
        self.log(f"  calidad: {r['puntos_blancas']} puntos de blancas, canto en {r['franjas_canto']} franjas "
                 f"(residuo {r['residuo_canto_mm']:.2f} mm), confianza lateral {r['confianza_lateral']:.2f}")
        # el teclado está horizontal: lo inclinado que lo ve la cámara (en el torso) es el cabeceo del torso
        dif = r["inclinacion_deg"] - abs(cab)
        bien_c = r["confianza_lateral"] > 0.05 and r["franjas_canto"] >= 20
        bien_i = abs(dif) < 1.5
        self.log(("  OK   " if bien_c else "  MAL  ") + "localización (confianza > 0.05, canto visto)")
        self.log(("  OK   " if bien_i else "  MAL  ") + f"calibración: la cámara ve las teclas inclinadas "
                 f"{r['inclinacion_deg']:.2f} grados y la IMU da el torso a {cab:+.2f} (diferencia {dif:+.2f}; "
                 "si pasa de ~1.5, recalibrar cámara-torso o el teclado no está horizontal)")
        self.res["teclado"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()
                               if k not in ("Rk", "tk", "c_do4")}
        self.res["cabeceo_imu"] = cab
        return bien_c and bien_i

    # ------------------------------------------------------------ 4. sujetar
    def sujetar(self):
        q = self.estado.q()
        sentado = {"cadera": float((q[1] + q[7]) / 2), "rodilla": float((q[3] + q[9]) / 2),
                   "tobillo": float((q[4] + q[10]) / 2)}
        cfg = copy.deepcopy(self.cfg["cuerpo"])
        g = 0.1
        for k in ("kp_piernas", "kp_brazos"):
            cfg[k] = [g * x for x in cfg[k]]
        cfg["kp_cintura"] *= g
        cfg.update(imu_kp=0.0, imu_kd=0.0, imu_ki=0.0, compensar_gravedad=False, t_postura=1.0)
        self.log(f"rt/lowcmd con la postura MEDIDA {', '.join(f'{k} {math.degrees(v):.1f}' for k, v in sentado.items())} "
                 "grados, rigidez al 10 %, sin IMU")
        self.crear_cuerpo(cfg, sentado)
        q0 = self.estado.q().copy()
        self.cuerpo.arrancar()
        if not self.cuerpo.esperar("SENTADO", 5.0):
            raise RuntimeError(f"no llega a SENTADO: {self.cuerpo.estado()}")
        self.enter("Sujetando (10 %). EMPUJA una rodilla con la mano y suelta: tiene que volver despacio", t_auto=3.0)
        mov = float(np.degrees(np.max(np.abs(self.estado.q()[:13] - q0[:13]))))
        s = self.cuerpo.estado()
        bien = mov < 5.0 and s["n_pub"] > 0 and not s["corte"]
        self.log(("  OK   " if bien else "  MAL  ") + f"piernas y cintura se movieron {mov:.1f} grados como mucho; "
                 f"{s['n_pub']} rt/lowcmd publicados, ciclo {s['t_ciclo_ms']} ms")
        self.res.update(sujetar_mov_deg=mov, cuerpo=s)
        self.cuerpo.cerrar()
        self.cuerpo = None
        return bien

    # ------------------------------------------------------------ 5 / 6. postura, brazos
    def postura(self, brazos=False):
        from pianista import arranque as ARR
        cfg = copy.deepcopy(self.cfg["cuerpo"])
        g = float(self.a.ganancia)
        if g != 1.0:
            for k in ("kp_piernas", "kd_piernas"):
                cfg[k] = [g * x for x in cfg[k]]
            for k in ("kp_cintura", "kd_cintura", "imu_kp", "imu_kd"):
                cfg[k] = g * float(cfg[k])
            self.log(f"ganancias de piernas, cintura e IMU x{g}")
        cfg_t = dict(self.cfg, cuerpo=cfg)
        self.crear_cuerpo(cfg)
        inf = ARR.arrancar(self.cuerpo, self.estado, cfg_t, robot=self.robot, log=self.log, brazos=brazos)
        cabs, t0 = [], time.monotonic()
        dur = self.a.segundos
        self.log(f"sentado y derecho {'con los brazos en el reposo' if brazos else 'con los brazos colgando'}: "
                 f"{'Enter para terminar' if not (self.a.sim and self.a.auto) else f'{dur:.0f} s'}")
        hilo_fin = threading.Event()
        if not (self.a.sim and self.a.auto):
            threading.Thread(target=lambda: (sys.stdin.readline(), hilo_fin.set()), daemon=True).start()
        while not hilo_fin.is_set() and (not (self.a.sim and self.a.auto) or time.monotonic() - t0 < dur):
            s = self.cuerpo.estado()
            cabs.append(s["cabeceo_deg"])
            if s["fase"] != "SENTADO":
                raise RuntimeError(f"el control cortó: {s}")
            if len(cabs) % 10 == 0:
                self.log(f"  cabeceo {s['cabeceo_deg']:+.2f}  integral {s['integral_deg']:+.2f}  tau_g {s['tau_gravedad']}  "
                         f"tau_imu {s['tau_imu']:+.1f}  ciclo {s['t_ciclo_ms']} ms")
            time.sleep(0.2)
        c = np.array(cabs)
        bien = len(c) > 0 and float(np.max(np.abs(c))) < 1.0
        self.log(("  OK   " if bien else "  MAL  ") + f"cabeceo sentado: medio {c.mean():+.2f}, máx |{np.abs(c).max():.2f}| grados")
        self.res.update(arranque=inf, cabeceo_medio=float(c.mean()), cabeceo_max=float(np.abs(c).max()), ganancia=g)
        return bien and (not brazos or inf.get("cabeceo_max_brazos_deg", 99) < 2.0)

    # ------------------------------------------------------------ todo
    def correr(self):
        e = self.a.etapa
        ok = False
        try:
            self.conectar(camara=(e == "camara"))
            self.log(f"rt/lowstate: mode_machine {self.estado.mode_machine()}, rpy "
                     f"{[round(float(x), 3) for x in self.estado.rpy()]}")
            if e == "leer":
                ok = self.leer()
            elif e == "manos":
                ok = self.manos()
            elif e == "camara":
                ok = self.camara()
            elif e == "sujetar":
                ok = self.sujetar()
            elif e == "postura":
                ok = self.postura(brazos=False)
            elif e == "brazos":
                ok = self.postura(brazos=True)
        except KeyboardInterrupt:
            self.log("Ctrl+C")
        except RuntimeError as x:
            self.log(f"ERROR: {x}")
        finally:
            self.cerrar()
        self.res["ok"] = bool(ok)
        with open(os.path.join(self.salida, "resumen.json"), "w") as f:
            json.dump(self.res, f, indent=1, ensure_ascii=False, default=str)
        sig = {"leer": "manos", "manos": "camara", "camara": "sujetar", "sujetar": "postura (--ganancia 0.5, luego 1)",
               "postura": "brazos", "brazos": "teclado (scripts/puesta_en_marcha.sh robot teclado)"}[e]
        self.log(f"\nETAPA {e}: {'BIEN -> siguiente: ' + sig if ok else 'NO SUPERADA: no pases a la siguiente'}"
                 f"\n  -> {self.salida}")
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", choices=ETAPAS, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--robot", action="store_true")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--auto", action="store_true", help="sim: sin Enter")
    ap.add_argument("--visor", action="store_true", help="sim: con el visor de MuJoCo")
    ap.add_argument("--ganancia", type=float, default=1.0, help="postura/brazos: escala piernas, cintura e IMU")
    ap.add_argument("--segundos", type=float, default=8.0, help="sim --auto: cuánto se queda sentado")
    ap.add_argument("--calib", default=os.path.join(CF.MANIP, "datos", "calibracion"))
    a = ap.parse_args()
    ok = Prueba(a).correr()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
