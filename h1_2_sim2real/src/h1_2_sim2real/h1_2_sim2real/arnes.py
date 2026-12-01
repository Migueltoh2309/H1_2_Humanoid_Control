"""El arnés del laboratorio: la grúa de la que cuelga el H1-2 en las pruebas (solo simulador).

Portado de src/tareas/manipulacion/sim/arnes.py (que viene de h1_2_sim_mujoco, SimRobot.gantry):
una polea fija encima del robot, el cable del cabrestante hasta el gancho y dos correas que abrazan
el cuello (encima de la placa superior del torso, una a cada lado) y suben junto a la cabeza hasta el
gancho, en V. Es una cuerda: SOLO TIRA, y queda floja en cuanto las piernas cargan el peso.

  * de lado el robot cuelga del gancho y de frente/atrás oscila alrededor de la línea de las correas;
  * con el cable tenso el robot es un péndulo bajo la polea, que lo endereza;
  * rozamiento de las correas en el cuello y del cable en la polea (amortiguamiento).

La grúa se maneja con un largo OBJETIVO de cable; el largo real lo sigue a VELOCIDAD (como un
cabrestante: no da tirones). Teclas en sim_node/robot_simulado.tecla.

La fuerza va por qfrc_applied (mj_applyFT), NO por xfrc_applied: el viewer pasivo borra
xfrc_applied en cada sync() (ahí pone los empujones con el ratón).
"""
import numpy as np

RIGIDEZ, AMORTIGUAMIENTO = 50000.0, 2000.0   # cable + correas [N/m, N s/m]: 1.5 cm de estirado con 77 kg
CUELLO = np.array([0.0, 0.0, 0.49])           # donde abrazan las correas [m, marco de torso_link]
SEPARACION = 0.05                             # cada correa a +-y del cuello [m]
LARGO_CORREA, LARGO_CABLE = 0.43, 0.5         # correa cuello-gancho y cable gancho-polea al enganchar [m]
ALTO_GANCHO = float(np.sqrt(LARGO_CORREA ** 2 - SEPARACION ** 2))
AMORT_BALANCEO, AMORT_GIRO = 20.0, 5.0        # [N s/m] en el cuello y [N m s/rad] del giro
VELOCIDAD = 0.03                              # subir / bajar la grúa [m/s] (aterrizar despacio)
PASO_TECLA = 0.01                             # cada pulsación (o repetición al mantenerla) [m]


class Arnes:
    def __init__(self, mujoco, model, data, cuerpo="torso_link"):
        self.mj, self.m, self.d = mujoco, model, data
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cuerpo)
        self.peso = float(np.sum(model.body_mass[1:])) * float(-model.opt.gravity[2])
        self.enganchado = False
        self.tension = 0.0
        self._qf = None
        self._estirado_ant = None
        self._vel = np.zeros(6)
        self.polea = None
        self.largo = self.objetivo = LARGO_CABLE

    # ------------------------------------------------------------ geometría
    def cuello(self, lado=0.0):
        """Donde abraza una correa (lado +1 izq, -1 der; 0: entre las dos), marco mundo."""
        R = self.d.xmat[self.torso].reshape(3, 3)
        return self.d.xpos[self.torso] + R @ (CUELLO + [0.0, lado * SEPARACION, 0.0])

    def gancho(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        c, eje = self.cuello(), R[:, 1]
        arriba = self.polea - c
        arriba = arriba - (arriba @ eje) * eje       # el gancho solo gira alrededor de la línea de las correas
        n = np.linalg.norm(arriba)
        return c + ALTO_GANCHO * (arriba / n if n > 1e-6 else R[:, 2])

    # ------------------------------------------------------------ grúa
    def enganchar(self, estirado=0.0):
        """Polea encima del cuello y el cable justo tenso (+ `estirado`): no levanta nada hasta subir."""
        self.polea = self.cuello() + [0.0, 0.0, ALTO_GANCHO + LARGO_CABLE]
        self.largo = self.objetivo = LARGO_CABLE - estirado
        self._estirado_ant = None
        self.enganchado = True

    def colgar(self, subir=0.0):
        """Enganchado cargando todo el peso y luego sube `subir` m (al arrancar: colgado de la grúa)."""
        self.enganchar(self.peso / RIGIDEZ)
        self.objetivo = self.largo - subir

    def mover(self, metros):
        """+ baja (suelta cable), - sube (recoge cable). Lo recorre a VELOCIDAD."""
        if self.enganchado:
            self.objetivo = max(self.objetivo + metros, 0.05)

    def quitar(self):
        self.enganchado = False

    def carga(self):
        """Fracción del peso que lleva el cable (0 = el robot se sostiene solo)."""
        return self.tension / self.peso if self.peso > 0 else 0.0

    def resumen(self):
        if not self.enganchado:
            return "arnes QUITADO (robot libre)"
        return f"arnes: carga {100 * self.carga():3.0f}% del peso, cable {self.largo:.2f} m"

    # ------------------------------------------------------------ física (antes de cada mj_step)
    def aplicar(self, dt):
        d, m = self.d, self.m
        if self._qf is not None:
            d.qfrc_applied -= self._qf           # solo lo que puso el propio arnés
            self._qf = None
        self.tension = 0.0
        if not self.enganchado:
            return
        dl = self.objetivo - self.largo          # el cabrestante va hacia el objetivo a VELOCIDAD
        self.largo += float(np.clip(dl, -VELOCIDAD * dt, VELOCIDAD * dt))
        g = self.gancho()
        cable = self.polea - g
        u = cable / np.linalg.norm(cable)
        estirado = float(np.linalg.norm(cable) - self.largo)
        ritmo = 0.0 if self._estirado_ant is None else (estirado - self._estirado_ant) / dt
        self._estirado_ant = estirado
        tension = max(0.0, RIGIDEZ * estirado + AMORTIGUAMIENTO * ritmo) if estirado > 0.0 else 0.0
        self.tension = tension
        if tension <= 0.0:
            return
        self.mj.mj_objectVelocity(m, d, self.mj.mjtObj.mjOBJ_BODY, self.torso, self._vel, 0)
        c, com = self.cuello(), d.xipos[self.torso]
        v_c = self._vel[3:] + np.cross(self._vel[:3], c - com)
        balanceo = -AMORT_BALANCEO * (v_c - (u @ v_c) * u)
        f = tension * u + balanceo
        par = np.cross(g - com, tension * u) + np.cross(c - com, balanceo) - AMORT_GIRO * self._vel[:3]
        qf = np.zeros(m.nv)
        self.mj.mj_applyFT(m, d, f, par, com, self.torso, qf)
        d.qfrc_applied += qf
        self._qf = qf

    # ------------------------------------------------------------ visor
    def dibujar(self, scn):
        """Polea, cable, gancho y las dos correas (naranja con el cable tenso, gris flojo)."""
        mj = self.mj
        if not self.enganchado or scn.ngeom + 8 > scn.maxgeom:
            return
        R = self.d.xmat[self.torso].reshape(3, 3)
        g = self.gancho()
        tenso = np.linalg.norm(self.polea - g) >= self.largo
        if not tenso:                       # el gancho cuelga del cable, por encima de la cabeza
            g = self.polea - [0.0, 0.0, self.largo]
            g[2] = max(g[2], self.cuello()[2] + 0.32)
        color = (1.0, 0.5, 0.0, 1.0) if tenso else (0.6, 0.6, 0.6, 1.0)

        def poner(tipo, tam, a, b=None, rgba=color):
            geom = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(geom, tipo, np.full(3, tam), np.asarray(a, float) if b is None else np.zeros(3),
                            np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
            if b is not None:
                mj.mjv_connector(geom, tipo, tam, np.asarray(a, float), np.asarray(b, float))
            scn.ngeom += 1

        cap, esf = mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_SPHERE
        poner(esf, 0.04, self.polea, rgba=(0.2, 0.2, 0.2, 1.0))
        poner(cap, 0.004, self.polea, g)
        poner(esf, 0.02, g, rgba=(0.8, 0.1, 0.1, 1.0))
        for lado in (1.0, -1.0):            # cada correa sube junto a la cabeza
            junto = self.d.xpos[self.torso] + R @ (CUELLO + [0.0, 0.085 * lado, 0.17])
            poner(cap, 0.01, self.cuello(lado), junto)
            poner(cap, 0.01, junto, g)
