#!/usr/bin/env python3
"""Genera docs/control_pianista.pdf: diagrama de bloques y algoritmos de control del pianista H1-2.

    dot -Tpng -Gdpi=220 docs/figuras/X.dot -o docs/figuras/X.png   (bloques, postura, secuencia)
    python3 docs/informe_control.py
"""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

AQUI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(AQUI, "figuras")
D = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", D + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", D + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVI", D + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", D + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

ss = getSampleStyleSheet()
N = ParagraphStyle("n", parent=ss["Normal"], fontName="DV", fontSize=9.5, leading=13.5, spaceAfter=5)
T = ParagraphStyle("t", parent=N, fontName="DVB", fontSize=20, leading=25, alignment=TA_CENTER, spaceAfter=6)
ST = ParagraphStyle("st", parent=N, fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#4b5563"))
H1 = ParagraphStyle("h1", parent=N, fontName="DVB", fontSize=14, leading=18, spaceBefore=10, spaceAfter=6,
                    textColor=colors.HexColor("#1f2937"))
H2 = ParagraphStyle("h2", parent=N, fontName="DVB", fontSize=11, leading=15, spaceBefore=7, spaceAfter=3,
                    textColor=colors.HexColor("#374151"))
EQ = ParagraphStyle("eq", parent=N, fontName="DVM", fontSize=9, leading=13, leftIndent=18,
                    backColor=colors.HexColor("#f3f4f6"), borderPadding=5, spaceBefore=3, spaceAfter=8)
B = ParagraphStyle("b", parent=N, leftIndent=12, bulletIndent=2, spaceAfter=2)
CAP = ParagraphStyle("cap", parent=N, fontName="DVI", fontSize=8.5, alignment=TA_CENTER,
                     textColor=colors.HexColor("#4b5563"))


def p(t, s=N):
    return Paragraph(t, s)


def bl(items):
    return [Paragraph(x, B, bulletText="•") for x in items]


def fig(nombre, ancho, cap):
    from PIL import Image as PI
    ruta = os.path.join(FIG, nombre)
    w, h = PI.open(ruta).size
    return KeepTogether([Image(ruta, width=ancho, height=ancho * h / w), p(cap, CAP), Spacer(1, 6)])


def tabla(filas, anchos, cab=True):
    t = Table(filas, colWidths=anchos, repeatRows=1 if cab else 0)
    est = [("FONT", (0, 0), (-1, -1), "DV", 8.5), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if cab:
        est += [("FONT", (0, 0), (-1, 0), "DVB", 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb"))]
    t.setStyle(TableStyle(est))
    return t


def celda(x):
    return Paragraph(x, ParagraphStyle("c", parent=N, fontSize=8.5, leading=11, spaceAfter=0))


def pie(c, doc):
    c.saveState()
    c.setFont("DV", 8)
    c.setFillColor(colors.HexColor("#6b7280"))
    c.drawString(2 * cm, 1.2 * cm, "H1-2 pianista · control y algoritmos · 2026-11-16")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    c.restoreState()


def main():
    salida = os.path.join(AQUI, "control_pianista.pdf")
    doc = SimpleDocTemplate(salida, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="H1-2 pianista: control y algoritmos",
                            author="tareas/piano")
    W = A4[0] - 4 * cm
    s = []
    s += [Spacer(1, 1.5 * cm), p("El H1-2 toca el piano sentado", T),
          p("Diagrama de bloques y algoritmos de control · tareas/piano", ST), Spacer(1, 0.8 * cm)]
    s += [p("El humanoide Unitree H1-2 se sienta en un banco con las manos Inspire RH56DFTP de la tesis "
            "y toca melodías en un teclado de 61 teclas (Do2–Do7). Todo funciona en el simulador MuJoCo "
            "con los <b>mismos mensajes que el robot real</b>:"),
          *bl(["<b>rt/lowstate</b>: encoders e IMU del torso.",
               "<b>rt/lowcmd</b>: cuerpo entero a 500 Hz, en modo debug.",
               "<b>rt/arm_sdk</b>: los brazos.",
               "<b>Modbus</b>: los registros de las manos."]),
          p("Un mismo lanzador (<font name='DVM'>scripts/tocar.sh sim|robot</font>) hace todo el proceso. "
            "El camino del robot real está escrito pero <b>no se ha probado todavía</b>."),
          Spacer(1, 0.3 * cm)]
    s += [fig("secuencia.png", W, "Figura 1. La secuencia completa, de amortiguado a amortiguado.")]
    s += [p("Resultados en el simulador (escena con el teclado desplazado 1.5 cm, -3 cm, 1 cm y 2°, y "
            "las dos manos montadas distintas de como dice el modelo; el programa no sabe ninguna de las dos "
            "cosas):", N),
          tabla([["Pieza", "Tempo", "Notas a tiempo", "Error de tiempo máx."],
                 ["Noche de paz", "corchea = 120", "46/46, 0 de más", "65 ms"],
                 ["Cascabel (Jingle Bells)", "negra = 80", "51/51, 0 de más", "56 ms"],
                 ["Para Elisa (teclas negras)", "semicorchea = 60", "35/35, 0 de más", "48 ms"]],
                [5.5 * cm, 3.4 * cm, 4 * cm, 4 * cm]),
          Spacer(1, 4),
          p("Sin la detección ni la medición de la mano, en la misma escena Cascabel sale 40/51 con 38 notas "
            "de más, y con el teclado desplazado Noche de paz sale 2/46.", N),
          PageBreak()]

    from PIL import Image as PI
    PI.open(os.path.join(FIG, "bloques.png")).rotate(90, expand=True).save(os.path.join(FIG, "bloques_vertical.png"))
    alto_util = A4[1] - 3.6 * cm - 2.4 * cm
    w_r, h_r = PI.open(os.path.join(FIG, "bloques_vertical.png")).size
    esc = min(W / w_r, alto_util / h_r)
    s += [p("1. Diagrama de bloques", H1),
          KeepTogether([Image(os.path.join(FIG, "bloques_vertical.png"), width=w_r * esc, height=h_r * esc),
                        p("Figura 2. Bloques del sistema (girado). Las líneas discontinuas son realimentación "
                          "(encoders e IMU) y el lazo visual de la cintura.", CAP)]),
          PageBreak(),
          p("El trabajo se reparte en cuatro capas:"),
          *bl(["<b>Secuencias de preparación</b> (1, 2 y 3): dejan al robot estable, orientado al teclado y con "
               "la mano medida.",
               "<b>Plan</b>: se calcula entero antes de tocar. Si algo no se puede tocar, lo dice antes de "
               "mover nada.",
               "<b>Tiempo real</b>: tres bloques. BRAZO a 200 Hz, MANOS por Modbus y CUERPO a 500 Hz, este en "
               "su propio proceso para que la planificación no le quite el GIL.",
               "<b>Robot</b>: el simulado o el real."]),
          PageBreak()]

    s += [p("2. Secuencia 1 · Arranque y estabilidad", H1),
          p("La FSM de Unitree no tiene «sentado». El robot va en <b>modo debug</b> (L2+R2): nadie más "
            "sostiene el cuerpo, y el bloque CUERPO publica <font name='DVM'>rt/lowcmd</font> de los 27 motores "
            "(mode 1, q, dq, kp, kd, tau, mode_machine del lowstate, CRC). La secuencia "
            "(<font name='DVM'>pianista/arranque.py</font>) es una máquina de estados:"),
          tabla([["Paso", "Qué hace", "Criterio para seguir", "Sim"],
                 [celda("1 Amortiguado"), celda("Sentado, brazos colgando, arnés al cuello; el torso cae hasta que "
                                                "lo para el cable"), celda("cabeceo quieto"), celda("+9.6°, cable 16 %")],
                 [celda("2 Enderezar"), celda("La grúa recoge cable (en el robot, el operador, que ve el cabeceo "
                                              "de la IMU)"), celda("|cabeceo| < 1°"), celda("2.1 cm, cable 32 %")],
                 [celda("3 Control ON"), celda("Piernas: de lo medido a la postura sentado (mínima sacudida, 2 s); "
                                               "luego entra el lazo de la IMU (rampa de 1 s)"),
                  celda("SENTADO y |e| < 0.3° durante 1 s"), celda("−0.27°")],
                 [celda("4 Aflojar"), celda("La grúa baja hasta dejar 5 cm de cable flojo"),
                  celda("carga < 1 % y derecho"), celda("pico 0.65°")],
                 [celda("5 Brazos"), celda("De colgando al reposo por puntos de paso: abrir el hombro → muñeca al "
                                           "costado → palma abajo → reposo"), celda("brazos ARRIBA"),
                  celda("pico 0.26°")]],
                [2.4 * cm, 7.6 * cm, 4.2 * cm, 2.8 * cm]),
          Spacer(1, 6),
          p("El <b>cierre</b> hace lo mismo al revés: cintura al centro, brazos abajo por la ruta inversa, la "
            "grúa vuelve a tensar el cable y solo entonces se amortigua. Si algo falla a mitad de la pieza "
            "se intenta lo mismo."),
          p("2.1 Ley de control de la postura sentado", H2),
          p("Sentado, el banco carga los muslos y las plantas están en el suelo. Lo que hay que sostener es el "
            "<b>cuerpo de arriba</b> (pelvis, torso, brazos y manos: 48 kg) colgado de las dos caderas. "
            "Cuando los brazos van al teclado, su centro de masas se adelanta. De pie el actuador que "
            "equilibra es el tobillo; <b>sentado es la cadera (hip_pitch)</b>."),
          p("<b>Solo se corrige el cabeceo.</b> Con el muslo horizontal, el eje de hip_roll queda vertical y "
            "ninguna junta de la cadera inclina la pelvis de lado. El alabeo lo sostienen los dos muslos "
            "apoyados, y la cintura (torso_joint) solo gira en guiñada."),
          p("En cada ciclo (500 Hz), con e = cabeceo del torso (IMU) − 0 y ω = giróscopo en y, para las dos "
            "hip_pitch:"),
          p("τ_ff  = τ_g(q, IMU) + f·(K·e + D·ω)          (motor_cmd.tau)<br/>"
            "q_c   = q_sentado + f·∫ Ki·e dt               (motor_cmd.q, integral con tope ±8°)<br/>"
            "motor:  τ = kp·(q_c − q) + kd·(0 − q̇) + τ_ff    (kp 200, kd 5)", EQ),
          *bl(["<b>τ_g, compensación de gravedad por modelo.</b> El MJCF se pone en la postura medida: "
               "encoders más la orientación de la IMU, con la pelvis = torso·Rz(−cintura). Se calcula el "
               "momento del peso del cuerpo de arriba alrededor del eje de cada cadera, "
               "τ = ½·a·((c − p) × m·g). El cuerpo de arriba es el padre de la junta. Comprobado en el sim: "
               "modelo −3.6 N·m, medido −4.4 N·m.",
               "<b>K·e + D·ω</b>: rigidez y amortiguamiento del cabeceo absoluto. El PD de la cadera solo ve el "
               "ángulo relativo al muslo, y el muslo también cede sobre el banco.",
               "<b>Integral sobre la consigna</b>: lleva el cabeceo a 0 en régimen y absorbe lo que el modelo "
               "no sabe (masas, el banco, el muslo no horizontal: en el sim, unos −3°).",
               "<b>f</b>: rampa de 0 a 1 al activar. <b>Cortes</b>: sin rt/lowstate durante 0.1 s, o "
               "inclinación > 15° → amortiguar (kp y τ a 0 en 1 s, solo kd)."]),
          fig("postura.png", W, "Figura 3. Lazo de postura en las caderas."),
          p("<b>Sintonía</b>, barrido con los dos brazos estirados al frente en 1 s:"),
          *bl(["Ki 2 con D 15 oscilaba a 1.4 Hz (±3°).",
               "<b>K 500 · D 50 · Ki 0.5</b>: media +0.02°, pico −1.9° al levantar los brazos, sin oscilación.",
               "Con K 800 el pico baja a −1.5°. No se usó para dejar margen al retardo del robot real.",
               "Sin IMU (solo PD), el torso queda 3.3° hacia atrás y se va 2.7° al estirar los brazos."]),
          p("<b>Mezcla de rt/arm_sdk.</b> El bloque CUERPO recibe el mismo <font name='DVM'>LowCmd_</font> que "
            "BRAZO publicaría en FSM 201 y lo mezcla (cintura + brazos) con su propia consigna, según el peso "
            "de motor_cmd[27]. Si deja de llegar 0.5 s, el peso cae a 0 en 1 s, como el control de Unitree."),
          PageBreak()]

    s += [p("3. Secuencia 2 · Detección del teclado y orientación", H1),
          p("3.1 Localización con la D435 (pianista/vision.py)", H2),
          p("Con los brazos en el reposo, la cámara ve las 61 teclas en la imagen de <b>IR1</b> sin que las "
            "manos las tapen. IR1 tiene el campo ancho; el color solo ve una parte. Se usa su "
            "<b>profundidad nativa</b> (estéreo IR), que no depende de la luz:"),
          *bl(["<b>Nube de puntos</b>: mediana por píxel de 5 fotogramas, pasada al torso con "
               "T_torso_cam. Esa transformación sale de la calibración mano-ojo AX = YB con ArUco "
               "(manipulación), y es la única fuente de la pose de la cámara.",
               "<b>Plano de las teclas blancas</b>: RANSAC (300 hipótesis, tolerancia 3 mm, normal cerca de la "
               "vertical) y mínimos cuadrados con los inliers. Da la <b>altura y la inclinación</b>.",
               "<b>Canto delantero</b>: por franjas de 1 cm a lo largo del teclado, el percentil 1 de x de las "
               "blancas. Una recta robusta (RANSAC + mínimos cuadrados) da la <b>distancia y la guiñada</b>.",
               "<b>Qué tecla es cuál</b>: perfil 1D a lo largo del teclado de la fracción de puntos "
               "6–20 mm por encima del plano (las negras), correlado con el modelo (+1 en negra, −1 en blanca) "
               "en ±20 cm, con interpolación parabólica del pico. El patrón 2-3 se repite cada octava "
               "(16.45 cm), pero las dos puntas lo hacen único. Confianza = ventaja del mejor pico sobre el "
               "segundo.",
               "<b>Resultado</b>: el marco (Rk, tk) del teclado nominal al torso, p_torso = Rk·p + tk. Es el "
               "marco en el que se planifica todo."]),
          p("<b>Error en el sim</b> (verdad del simulador; la D435 con los intrínsecos reales y la pose "
            "desviada que solo conoce la calibración): 0.3–0.5 mm en distancia, 0.1–0.2 mm de lado, "
            "0.00–0.03° de guiñada y 1.0–1.5 mm de más en altura. Unos 1.5 mm de esa altura vienen de la "
            "profundidad renderizada."),
          p("3.2 Orientar el cuerpo: giro de cintura con lazo visual (pianista/orientar.py)", H2),
          p("Con el teclado movido, el plan es muy sensible al lateral, porque las melodías están en la línea "
            "media, donde ningún brazo llega con holgura. Por eso el robot gira la cintura hasta que la línea "
            "media del torso apunta al punto de referencia del teclado:"),
          p("ψ = atan2(p_y, p_x),   p = Rk·p_ref + tk     (p_ref: la línea media nominal en el punto de toque)<br/>"
            "antes de moverse: ¿se puede tocar con el marco girado Rz(−ψ)·(Rk, tk)?  si no: ψ ± 0.5°, ±1°, …<br/>"
            "girar ψ (mínima sacudida, ≤ 0.3 rad/s) → volver a localizar → repetir hasta error lateral < 2 mm", EQ),
          p("La cámara va en el torso y gira con él, así que tras cada giro el marco medido ya está en el torso "
            "nuevo: es un PBVS de un grado de libertad. En el sim, con el teclado desplazado 3 cm, −5 cm, 1.5 cm "
            "y 4°, la cintura giró −5.66° y el error lateral residual fue de 0.0 mm."),
          p("3.3 Medir la mano sobre el teclado (pianista/medir_mano.py)", H2),
          p("El modelo del brazo (cinemática de la tesis y tabla de yemas) no es el robot: la mano puede estar "
            "montada distinta, hay holguras y el brazo cede. Medio dedo de error lateral ya pulsa la tecla "
            "vecina. Con la mano en su primera posición (siempre una de blancas):"),
          *bl(["<b>Lateral (D435)</b>: se vuelve a localizar el teclado en la misma imagen. Los dedos son lo "
               "que sobresale 3.5–40 mm sobre las blancas, en la franja delantera sin negras. Su perfil lateral "
               "se correlaciona en ±25 mm con los 4 dedos donde el plan cree que están (FK con encoders más la "
               "tabla de yemas). Precisión: unos 1.5 mm.",
               "<b>Altura por toque</b>: un dedo baja a SPEED_SET 40 hasta que el táctil de la yema pasa de 25 "
               "cuentas, antes de que la tecla se mueva (la precarga la sujeta). La yema según el modelo en ese "
               "instante es la referencia. FORCE_ACT no sirvió: en el sim es la fuerza del motor del dedo.",
               "<b>Ajuste por mano</b> en el marco del teclado: (0, −error lateral, H − altura). El plan lo "
               "suma a todos los objetivos de esa mano, se replanifica y se vuelve a medir."]),
          p("Mano izquierda montada 10 mm corrida: de +12.4 a −0.3 mm del centro de sus teclas."),
          PageBreak()]

    s += [p("4. Plan de la pieza", H1),
          p("4.1 Digitación por programación dinámica (pianista/digitacion.py)", H2),
          p("El estado es (posición izquierda, posición derecha, mano que tocó la nota anterior). Una "
            "<b>posición</b> p está en unidades de tecla blanca:"),
          *bl(["<b>Entera</b>: los 4 dedos sobre las blancas p…p+3.",
               "<b>Media</b> (p = 0.5, 1.5, …): la mano adelantada 5 cm y 12 mm más alta, con los dedos sobre "
               "las negras. En este teclado cada negra está en la frontera de sus blancas, y su separación "
               "(23.5 mm) es la de los dedos."]),
          p("Cada nota la toca una mano desde una posición que la tenga bajo un dedo y que la IK alcance. "
            "Restricciones:"),
          p("las manos no se cruzan:  p_izq + 3 ≤ p_der − 2<br/>"
            "un cambio cabe si  T = max(t_min, 1.875·d / v_lat) ≤ ventana,   d = hypot(|Δp|·paso, adelante)<br/>"
            "ventana (misma mano) = (t_sig − anticipo) − (t_ant + sostener_mín + anticipo_soltar)<br/>"
            "coste: 1 + 0.2·|Δp| por cambio (+0.3 blanca↔negra), 0.05 por alternar manos", EQ),
          p("<b>Apartarse</b>: si la mano que toca necesita sitio, la otra se retira a la posición libre más "
            "cercana si le da tiempo. El plan genera ese movimiento aunque no haya nota."),
          p("4.2 Poses: cinemática inversa", H2),
          *bl(["<b>IK por mínimos cuadrados amortiguados con límites</b> (la de la tesis): "
               "Δq = Jᵀ(JJᵀ + λ²I)⁻¹·W·e, con λ = 0.02, peso de la orientación 0.3 y paso ≤ 0.25 rad. Los "
               "límites son los del bloque BRAZO más 5 mm de margen y una reserva de 0.02 rad en el hombro "
               "para la compensación de gravedad.",
               "<b>Objetivo</b>: las yemas centrales sobre sus teclas, a 6 mm de flotar, con la muñeca palma "
               "abajo, elevación −15° y azimut 10° hacia dentro. Si la IK no llega, el azimut prueba ±3° y ±6°. "
               "Así se pasó de tolerar 1 cm de lateral a tolerar ±4 cm y ±4°.",
               "<b>Minimax lateral</b>: se corre la mano para que el peor dedo quede lo más centrado posible en "
               "su tecla (el paso de las yemas de la RH56 no es uniforme).",
               "<b>Centrado por dedo</b>: entre notas, un Δq de mínima sacudida centra el dedo que va a pulsar."]),
          p("4.3 Trayectorias y órdenes de dedo", H2),
          *bl(["<b>Cambios de posición</b>: mínima sacudida en articulares, x³(10 − 15x + 6x²), con una subida "
               "de 12 mm a mitad de camino. Se programan lo más tarde posible y la nota anterior se acorta si "
               "hace falta.",
               "<b>Dedos</b>: consigna de posición (ANGLE_SET) que baja flotar + recorrido + 12 mm, con la fuerza "
               "limitada por FORCE_SET 400 gf. Se ordena 105 ms antes de la nota (latencia de la mano) y se "
               "suelta 65 ms antes de su final. Una tecla repetida necesita al menos 0.18 s entre soltar y "
               "pulsar."]),
          p("5. Ejecución en tiempo real", H1),
          tabla([["Bloque", "Mensaje / ritmo", "Ley"],
                 [celda("BRAZO"), celda("rt/arm_sdk · 200 Hz · peso en motor_cmd[27]"),
                  celda("PD articular (kp 120, kd 10) + compensación de gravedad en la consigna "
                        "(q_c = q + g(q)/kp + lazo); antes de tocar, ajuste integral con los encoders (asentar)")],
                 [celda("MANOS"), celda("Modbus · un hilo por mano"),
                  celda("ANGLE_SET (SPEED_SET 700) + FORCE_SET; se escribe el estado completo de los 6 DOF en "
                        "cada cambio")],
                 [celda("CUERPO"), celda("rt/lowcmd · 500 Hz · proceso propio"),
                  celda("Piernas y cintura: PD a la postura sentado; caderas: ley de la sección 2.1; mezcla "
                        "rt/arm_sdk; cortes")],
                 [celda("Oído (solo sim)"), celda("hundimiento de cada tecla · 250 Hz"),
                  celda("umbral 6 mm con histéresis; emparejado con la partitura (desfase global por mediana)")]],
                [2.5 * cm, 4.5 * cm, 10 * cm]),
          Spacer(1, 6),
          p("6. Pendiente para el robot real", H1),
          *bl(["Probar la secuencia 1 en el robot (<font name='DVM'>herramientas/sentado.py --robot</font>) y "
               "ajustar las ganancias de la IMU con el retardo real.",
               "Calibración cámara-torso con el ArUco sobre la RH56; la actual se hizo con las manos viejas.",
               "Umbral y velocidad de lectura del táctil real; latencia real de los dedos.",
               "Velocidad: adelantar la mano para las negras (5 cm) cuesta unos 0.39 s. Para Elisa sale al 20 % "
               "del tempo habitual.",
               "Medir de nuevo durante la pieza (en las pausas) para corregir si algo se mueve."])]
    doc.build(s, onFirstPage=pie, onLaterPages=pie)
    print(salida)


if __name__ == "__main__":
    main()
