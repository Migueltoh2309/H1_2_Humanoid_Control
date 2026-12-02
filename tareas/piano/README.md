# Pianista H1-2 — el humanoide toca villancicos sentado

El H1-2, **sentado en un banco**, toca la melodía de un villancico en un **teclado de 5 octavas**
(61 teclas, Do2-Do7, tamaño normal) con las dos manos **Inspire RH56DFTP oficiales**, las mismas
de la tesis (faja): `pianista/manos.py` las injerta en la escena desde
`h1_2_scenes/meshes/inspire_rh56dftp/` (generado por `h1_2_scenes/scripts/build_manos_rh56.py`). Los brazos van por `rt/arm_sdk` y
los dedos por los registros Modbus de la mano, como en manipulación. **Mismos comandos en el
simulador y en el robot**; hoy solo está probado en el simulador (MuJoCo sin ROS, el backend de
`../manipulacion/sim/robot_mujoco.py`).

**Estado (2026-11-16, simulador, manos RH56DFTP):**
- **Noche de paz:** 46/46 notas y ninguna de más, error de tiempo mediana 16 ms y máximo 40 ms, a 120 corcheas/min (73% de su tempo habitual).
- **Cascabel** (estribillo de *Jingle Bells*): 51/51 notas y ninguna de más, mediana 3 ms y máximo 68 ms, a negra = 80 (67%).
- **Para verlo:** `--visor` simula sin visor y al terminar repite la tirada en el visor de MuJoCo, a tiempo real y con sonido (`herramientas/repetir.py`: brazos, ángulo real de cada dedo y hundimiento real de cada tecla). MuJoCo no tiene audio; el sonido sale por `paplay`. Con el visor abierto durante la simulación (`--visor-directo`) la física se retrasa hasta 0.2-0.3 s y la tirada sale mal (22/46): dedos entre dos teclas y notas dobles.
- `repetir.py --comprobar` mide si algún dedo se mete en una tecla o toca dos a la vez. En la tirada de referencia, ningún dedo toca dos teclas y como mucho entra 0.9 mm (la blandura del contacto).

```text
piano/
├── tocar.py                 PROGRAMA PRINCIPAL (--sim; --cancion; --tempo / --factor; --solo-plan; --fijar)
├── pianista/
│   ├── teclado.py           notas (C4 / Do4 / Sib3), geometría de las 61 teclas
│   ├── partitura.py         canciones/*.yaml -> notas con instante y duración (comprueba los compases)
│   ├── digitacion.py        qué mano, posición y dedo para cada nota (programación dinámica, 2 manos)
│   ├── plan.py              IK de cada posición, trayectorias de brazo, órdenes de dedo con su instante
│   ├── interprete.py        lo reproduce en tiempo real: BRAZO (rt/arm_sdk) + MANO (Modbus) de manipulación
│   ├── oido.py              qué teclas sonaron (sim: ángulo de cada tecla), evaluación y WAV
│   ├── altavoz.py           sonido en vivo de cada nota (paplay / aplay / pw-play)
│   ├── manos.py             las RH56DFTP oficiales: injerto en la escena y registros -> juntas
│   └── config.py
├── canciones/               noche_de_paz.yaml · cascabel.yaml (formato NOTA:DURACIÓN, '|' = compás)
├── config/piano.yaml        sentado, teclado, manos, tiempos, brazo
├── config/dedos.yaml        GENERADO: yemas en el marco de la muñeca por registro (medir_dedos.py)
├── sim/construir_escena.py  sim/escenas/piano.xml: robot sentado + banco + Yamaha PSR-E323 (mueble 945x369x132 mm, soporte en X) con teclas con muelle
├── herramientas/            repetir (visor + sonido) · sentado (cuerpo solo, sim o robot) · medir_dedos · probar_tecla · velocidad · video · holgura
├── scripts/                 entorno.sh · barrido_tempo.sh
├── tests/                   9 pruebas (notas, partituras, digitación, plan; sin simulador)
└── datos/tiradas/           una carpeta por tirada: informe.json, notas.csv, tocado.wav, partitura.wav, registro.npz, video.mp4
```

## Uso

Todo de principio a fin con **un solo lanzador** y los comandos del robot (rt/lowstate, rt/lowcmd,
rt/arm_sdk, Modbus de las manos). En el simulador van por la memoria del sim; en el robot, por DDS y
Modbus TCP.

```bash
./scripts/tocar.sh sim   [CANCION] [argumentos]    # secuencias 1-2-3, pieza y cierre en MuJoCo
./scripts/tocar.sh sim cascabel --visor            # al terminar, la repite en el visor con sonido
./scripts/tocar.sh sim noche_de_paz --visor-directo --sonido   # todo en directo
./scripts/tocar.sh robot noche_de_paz --iface eth0 # H1-2 REAL (SIN PROBAR; el procedimiento, en el script)
```

Las diferencias entre el simulador y el robot son solo estas:

| | `sim` | `robot` |
|---|---|---|
| Cámara | D435 simulada | D435 por pyrealsense2 (`manip.fuentes.FuenteRealsense`) |
| Grúa | la mueve el operador simulado | la mueve el operador; el programa enseña el cabeceo de la IMU y espera Enter |
| Oído y verdad de terreno | sí, para medir aciertos y errores | no hay: se guardan los comandos, la IMU y las medidas |

En los dos casos el programa pide teclear `PIANO` antes de mover nada; sin terminal, solo se acepta
en el simulador.

**Cierre (nuevo):** antes se amortiguaba directamente. Ahora la cintura vuelve al centro, los brazos
bajan por la ruta de subida al revés, la grúa vuelve a tensar el arnés y solo entonces se amortigua.
Si algo falla a mitad de la pieza, se intenta lo mismo.

**Vídeo de la secuencia entera** (estabilidad, detección, medida de la mano, pieza y cierre):
- `./scripts/tocar.sh sim noche_de_paz --grabar --salida datos/tiradas/X` guarda el qpos entero a
  30 Hz (`simulacion.npz`) y el registro con su instante (`log.json`).
- `python3 herramientas/video_secuencia.py datos/tiradas/X` hace el vídeo: fases, datos en vivo (IMU,
  carga del cable, cintura), recuadro IR con el teclado detectado y sonido. La preparación va a ×2.
- Ya hechos: `videos/villancicos_secuencia_completa.mp4` (Noche de paz + Cascabel, teclado desplazado y
  manos mal montadas).

**Documento:** `docs/control_pianista.pdf`, con el diagrama de bloques y los algoritmos de control.
Se genera con `docs/informe_control.py`; los diagramas están en `docs/figuras/*.dot`.

Herramientas sueltas:

```bash
source scripts/entorno.sh
python3 sim/construir_escena.py                    # una vez (o tras cambiar config/piano.yaml: teclado, banco)
python3 herramientas/medir_dedos.py                # una vez (o tras cambiar mano.elevacion / azimut / pulgar)
python3 tocar.py --solo-plan --cancion noche_de_paz   # digitación y plan, sin mover nada
python3 tocar.py --sim --cancion noche_de_paz [--visor]       # --visor: al terminar la repite en MuJoCo con sonido
python3 herramientas/repetir.py datos/tiradas/<tirada> [--lento 2] [--comprobar]
python3 tocar.py --sim --cancion cascabel
python3 tocar.py --sim --cancion noche_de_paz --tempo 130          # o --factor 0.9
python3 tocar.py --sim --fijar tiempos.t_cambio_min=0.18           # probar un parámetro sin editar la config
python3 herramientas/video.py datos/tiradas/<tirada> [--vista arriba|diagonal|lado]   # vídeo con sonido
python3 herramientas/velocidad.py                  # lo que pide cada canción y el tempo máximo
python3 herramientas/probar_tecla.py               # yemas frente a sus teclas y una pulsación por dedo
python3 -m pytest tests -q
```

Para añadir un villancico basta un `.yaml` en `canciones/`, en Do mayor y solo con teclas blancas
por ahora. El formato es `G4:1.5 A4:0.5 G4:1 E4:3 | ...`, con la duración en la `unidad` de la
canción. Los compases se comprueban al cargar. `herramientas/velocidad.py` dice a qué tempo es
tocable.

## Cambio a las manos RH56DFTP de la tesis (2026-11-16)

Las primeras tiradas se hicieron con la mano Inspire vieja de h1_2_description. Con la RH56DFTP
oficial cambió esto:
- **Yemas:** separación de 25.5 / 22.8 / 23.6 mm, menos uniforme que la de la vieja; los dedos miden 17-19 mm de ancho, frente a teclas de 22 mm. `medir_dedos` toma de lado el centro de la almohadilla, no el vértice más bajo. El plan centra los 4 dedos a la vez con el peor error mínimo, y queda ±3 mm.
- **Codo contra el torso:** la mano es 2.5 cm más larga, así que la muñeca queda más atrás y el codo derecho tocaba el torso cerca del centro. El brazo no llegaba y la mano quedaba 5-10 mm corrida, con lo que pulsaba la tecla vecina. Ahora el teclado está a **`x_frente` 0.45** (antes 0.40). `herramientas/holgura.py` mide la holgura brazo-cuerpo en cada posición.
- **Rebote del brazo:** con la mano más pesada, el brazo se pasaba al desplazarse de lado (+13 mm de alto y 9 mm de lado) y la mano caía sobre 3-4 teclas. Ahora **`brazo.kd` = 10** (antes 2.5), lo mismo que se vio en la tesis con la faja (kd ×4). En el robot real hay que calibrar kd.
- **Pulsación más lenta:** a `SPEED_SET` 1000 el dedo caía de golpe (18 mm en ~0.1 s). Ahora `mano.velocidad` = 700, con las órdenes adelantadas: `anticipo_pulsar` 0.105, `anticipo_soltar` 0.065 y `t_repetir` 0.18. A 500 ya no caben los cambios de posición a estos tempos.
- **Dedo centrado nota a nota:** antes de cada pulsación, la mano se corre ≤ 3 mm para centrar en su tecla el dedo que va a pulsar (`Planificador.pose_dedo`; `tiempos.centrar_dedo`). Lo hace después de soltar la anterior y termina `asentar_dedo` = 0.04 s antes de pulsar. Sin esto, el meñique (19 mm de ancho) pisaba el borde de la tecla vecina y no hundía la suya.
- Antes de tocar, `Brazo.asentar` corrige con los encoders el desvío estático, y la IK deja 0.02 rad de reserva en el hombro para la compensación de gravedad (`brazo.reserva_hombro`).
- Cambio compartido: `ManoSim` (h1_2_sim2real/robot_simulado.py) reconoce la RH56DFTP (`{left,right}_*_1_joint`), además de la vieja. Con la vieja funciona igual: las 35 pruebas de manipulación pasan.

## Cuerpo sentado y postura con la IMU (modo debug, 2026-11-16)

Por defecto (`cuerpo.modo: debug`; `--cuerpo interno` para el modo anterior) el programa manda el
robot **como en modo debug (L2+R2)**. La FSM de Unitree no tiene "sentado", así que nadie más
sostiene el cuerpo.

- **Comandos:** `pianista/cuerpo_sentado.py` publica `rt/lowcmd` de cuerpo entero a 500 Hz en su
  propio proceso. Es el `LowCmd_` de unitree_hg: 27 motores, mode 1, q dq kp kd tau,
  `mode_machine` leído del `rt/lowstate`, con CRC. Lee `rt/lowstate` (encoders e IMU del torso).
  - **Brazos y cintura:** el bloque BRAZO publica su `rt/arm_sdk` igual que siempre, y este bloque
    lo mezcla con el peso de `motor_cmd[27]`, como el control de Unitree en FSM 201.
  - **Simulador:** escribe en la memoria del robot simulado.
  - **Robot real:** usa DDS en la interfaz `--iface`.
- **Control de postura** (`pianista/postura.py`, en las dos `hip_pitch`):
  - **Ley de control:** `tau = tau_g + K·e + D·ω` y consigna `q_cadera = q_sentado + ∫Ki·e`.
    `e` es el cabeceo del torso según la IMU (referencia 0: derecho) y `ω` el giróscopo en y.
  - **`tau_g`:** compensación de gravedad con el modelo de la escena. Es el momento del peso del
    cuerpo de arriba (pelvis, torso, brazos y manos: 48 kg) alrededor de cada cadera, calculado con
    la postura medida y la orientación de la IMU. Crece cuando los brazos se adelantan.
  - **Validación del signo:** el modelo da -3.6 N·m; el simulador mide -4.4 N·m.
- **Solo se corrige el cabeceo:** con el muslo horizontal, el eje de `hip_roll` queda vertical.
  Así ninguna junta de la cadera inclina la pelvis de lado; el alabeo lo sostienen los dos muslos
  apoyados en el banco. Se vigila igualmente: el corte salta a 15°.
- **Cortes de seguridad:** si deja de llegar `rt/lowstate` 0.1 s, o el torso pasa de 15°, el
  bloque amortigua. La rigidez y el par bajan a 0 en 1 s y quedan solo los kd.

### Resultados en el simulador

| | sin IMU (`interno`) | con IMU (`debug`) |
|---|---|---|
| torso en reposo | -3.3 a -3.6° (hacia atrás) | 0.00° |
| tocando Noche de paz | -2.52° de media (los brazos lo adelantan 0.8°) | -0.01° de media, máx 0.05° |
| brazos estirados al frente | se va 2.7° | +0.02° de media, pico -1.9° al levantarlos en 1 s |
| notas | 46/46 | 46/46 (Noche de paz) y 51/51 (Cascabel) |

**Ajuste de ganancias:** con Ki 2 y D 15 el torso oscilaba a 1.4 Hz (±3°). Se quedó en K 500 /
D 50 / Ki 0.5, sin oscilación. Con K 800 el pico baja a 1.5°, pero se deja margen para el retardo
y la blandura del robot real.

### Secuencia de arranque con el arnés (`pianista/arranque.py`)

Es la misma en el simulador y en el robot. En el robot, cada paso de la grúa lo hace el operador:
el programa enseña el cabeceo de la IMU y espera Enter.

1. Sentado en el banco, modo debug, motores amortiguados, brazos colgando y el arnés enganchado al
   cuello. Amortiguado, el torso cae hasta que lo para el cable: en el sim, 9.6° hacia delante con
   el cable llevando el 16% del peso.
2. **Enderezar con el arnés:** la grúa recoge cable hasta que la IMU da el torso derecho. En el sim
   recoge 2.1 cm y el cable pasa a llevar el 32% del peso.
3. **Control de orientación:** arranca `cuerpo_sentado` con el cable aún tenso. Primero lleva las
   piernas a la postura sentado, luego entra el lazo de la IMU. Los brazos se quedan donde están.
4. **Aflojar:** la grúa baja hasta dejar 5 cm de cable flojo, con carga 0%. El arnés ya no afecta y
   el control sostiene el cuerpo solo. En el sim, el pico de cabeceo al aflojar es 0.65°.
5. **Brazos:** suben de colgando al reposo por puntos de paso: abrir el hombro, subir la muñeca al
   lado del cuerpo, palma abajo a la altura del pecho, reposo. En el sim, el pico de cabeceo es
   0.26°. Comprobado con el modelo: al menos 5 cm de holgura con piernas, banco y teclado. La recta
   directa metía el pulgar 2.8 cm en la cadera.

   Solo entonces se mezcla `rt/arm_sdk`, y `tocar.py` lleva los brazos a la posición de tocar.

Resultado con la secuencia: Noche de paz 46/46 y Cascabel 51/51, con el torso tocando a 0.00° de
media y 0.03° como máximo.

El arnés sentado del simulador es el de manipulación (`sim/arnes.py`): `RobotMujoco(arnes_sentado=...)`
lo engancha al cuello sin colgar al robot. `herramientas/sentado.py --sim|--robot` hace solo esta
secuencia, sin tocar.

## Teclas negras (2026-11-16)

En este teclado cada negra está en la frontera entre sus dos blancas: media blanca más
(`teclado.indice`; Do#4 = 0.5).

**Posiciones de la mano:**
- **Entera:** la mano delante, cada dedo sobre una blanca, como antes.
- **Media** (0.5, 1.5, …): la mano **adelantada 5 cm** y 12 mm más alta, cada dedo sobre una negra.
  La separación de dos negras vecinas (23.5 mm) es la misma que la de las blancas y la de los dedos
  de la RH56. Donde no hay negra (Mi-Fa, Si-Do) ese dedo no toca nada. La yema apoya a 25 mm del canto
  de la negra (`mano.toque_negra`).
- **Adelantada no toca blancas:** entre dos negras quedan ~10 mm de blanca y la yema mide 17.

**Digitación** (misma programación dinámica):
- Pasar de blancas a negras es un cambio de posición, con el tiempo de la distancia lateral y la de
  adelantar: `t_cambio(..., adelante)`.
- **Apartarse** (nuevo): si la mano que toca necesita sitio, la otra se retira a la posición libre más
  cercana, si le da tiempo. El plan genera ese movimiento aunque no haya nota (`Asignacion.fantasma`).
  Hacía falta para que la derecha entrara a las negras con la izquierda cerca.

**Arreglos que hubo que hacer:**
- **Medir la mano siempre en blancas** (secuencia 3, en la posición entera más cercana). Si la pieza
  empezaba en negras, el toque medía la altura de la negra (12 mm más), la mano subía eso en toda la
  pieza y no sonaba nada.
- **Muelle de las negras** (escena): con el muelle de la blanca, la negra, más corta (95 mm), pedía
  ~2.7 veces más fuerza donde apoya el dedo. La RH56, limitada por `FORCE_SET`, la dejaba en 7 de 10 mm
  y las notas sonaban tarde. Ahora cada tecla tiene la misma fuerza en la punta (0.5 → 1 N), como un
  teclado real.

**Canciones nuevas:**
- `escala_re`: escala de Re mayor, con Fa# y Do#.
- `para_elisa`: el tema de Para Elisa (Beethoven, dominio público), con Mi5 y Re#5 alternando y Sol#4.

| Canción | Escena | Resultado |
|---|---|---|
| Escala de Re mayor, negra = 60 | nominal | 17/17, máx 63 ms |
| Para Elisa, semicorchea = 60 | nominal | 35/35, máx 66 ms |
| Para Elisa | teclado desplazado + manos mal montadas | 35/35, máx 48 ms |
| Noche de paz / Cascabel (regresión) | teclado desplazado + manos mal montadas | 46/46 / 51/51 |

**Velocidad: es el límite.**
- Adelantar o retroceder la mano 5 cm lleva ~0.39 s con el pico de velocidad de los cambios laterales
  (`tiempos.v_lateral` 0.25 m/s).
- El Mi5–Re#5 alterno de Para Elisa solo lo alcanza la derecha. Un pianista lo toca con dos dedos sin
  mover la mano, pero las yemas de la RH56 no caben en el trozo de Mi que queda entre las negras. Así
  que la mano va adelante y atrás en cada nota.
- Por eso Para Elisa sale como mucho a semicorchea = 60, el 20% del tempo habitual, y la escala a
  negra = 60.

## Secuencia 2: el teclado con la cámara (2026-11-16)

El robot no se sienta siempre igual frente al teclado, así que el plan no puede fiarse de la pose de
`config/piano.yaml`. Por defecto (`--teclado camara`), al terminar la secuencia 1 `tocar.py` hace
esto (`pianista/orientar.py`):

1. **Localizar** (`pianista/vision.py`):
   - **Qué ve:** con los brazos en el reposo, la D435 ve las 61 teclas en la imagen de IR1 sin que
     las manos las tapen. IR1 tiene el campo ancho; el color solo ve una parte.
   - **Puntos:** la profundidad nativa (estéreo IR, mediana de 5 fotogramas) pasa a una nube de
     puntos en el marco del torso con la calibración cámara-torso de manipulación
     (`herramientas/calibrar.py`).
   - **Altura e inclinación:** plano de las teclas blancas por RANSAC.
   - **Distancia y guiñada:** recta robusta al canto delantero.
   - **Qué tecla es cuál:** correlación de las teclas negras (sobresalen 12 mm) con el modelo del
     teclado. El patrón se repite cada octava, pero las dos puntas lo hacen único.
2. **Orientar:**
   - **Giro:** la cintura (`torso_joint`, guiñada) gira hasta que la línea media del torso apunta al
     teclado.
   - **Comprobación previa:** antes de moverse, el planificador comprueba con el marco girado que la
     pieza se puede tocar. Si no se puede, prueba giros cercanos.
   - **Lazo visual:** la cámara gira con el torso, así que tras girar vuelve a localizar y corrige
     hasta que el error lateral baja de 2 mm.
3. El plan se hace con el marco de la última localización.

**Azimut de la muñeca por posición:** antes, la muñeca tenía un azimut fijo respecto del teclado y
el plan era muy frágil. Noche de paz solo se podía tocar con el teclado entre -2 y -1 cm de lateral,
y no con 2° de guiñada, porque la melodía está en la línea media, donde ningún brazo llega con
holgura. Ahora, si la IK no llega en una posición, el planificador prueba ±3° y ±6° de azimut
(`mano.azimut_alternativas`); el lateral de cada dedo se centra igual. Con eso las dos canciones se
pueden tocar con ±4 cm de lateral y de distancia, ±3 cm de altura y ±4° de guiñada.

**Escena:**
- La D435 tiene los intrínsecos de la real y la pose desviada de manipulación; el programa no la
  conoce y la saca de la calibración.
- El teclado se puede desplazar sin que el programa lo sepa:
  `python3 sim/construir_escena.py --salida piano_desp --desplazar 0.03 -0.05 0.015 4`, y luego
  `tocar.py --escena sim/escenas/piano_desp.xml`. La verdad queda en el .json, solo para medir el
  error.

**Resultados** (simulador):

| teclado desplazado (dx, dy, dz, guiñada) | error de la cámara (x, y, z) | cintura | Noche de paz | Cascabel |
|---|---|---|---|---|
| 0, 0, 0, 0° | 0.5, -0.2, 1.2 mm; 0.00° | +0.06° | 46/46 | 51/51 |
| 1.5, -3, 1 cm, 2° | 0.3, -0.2, 1.2 mm; 0.02° | -3.2° (residuo 0.2 mm) | 46/46 | 51/51 |
| 3, -5, 1.5 cm, 4° | 0.4, -0.1, 1.0 mm; 0.03° | -5.7° (residuo 0.0 mm) | 46/46 | 51/51 |

Sin la cámara (`--teclado nominal`), con el teclado desplazado 1.5 cm, -3 cm, 1 cm y 2°, Noche de paz sale 2/46: toca las teclas vecinas.

La altura sale entre 1 y 1.5 mm más alta de lo real: unos 1.5 mm vienen de la profundidad
renderizada y el resto del ajuste del plano. Por eso `mano.pulsar_extra` subió de 8 a 12 mm: el
meñique derecho en el Do5 se quedaba al borde del umbral de la nota.

**Pendiente:**
- **Robot real:** fuente de imagen pyrealsense2 (`manip.fuentes.FuenteRealsense`) y calibración
  cámara-torso hecha con las manos RH56. La de la tesis se hizo con el ArUco en el dorso de las
  manos viejas.
- **Visual servoing de las manos:** ver los dedos sobre las teclas y corregir el error del brazo.
  En el sim el brazo es exacto; en el robot será lo siguiente.

## Secuencia 3: medir la mano sobre el teclado (2026-11-16)

La secuencia 2 dice dónde está el **teclado**; esta mide dónde quedan de verdad los **dedos**. El
modelo del brazo no es el robot: la mano puede estar montada unos mm o grados distinta, hay holguras
y el brazo cede. Con medio dedo de error lateral ya se pulsa la tecla vecina.

Por defecto (`--medir-mano`), con las manos en su primera posición y flotando (`pianista/medir_mano.py`):

1. **Lateral con la D435.**
   - En la misma imagen se vuelve a localizar el teclado, porque el cuerpo puede haberse movido. En
     modo `interno`, sin control de postura, adelantar los brazos inclina el torso 0.8° y la cámara
     ve las teclas 6 mm más altas.
   - Los dedos son lo que sobresale 3.5-40 mm sobre las blancas en la franja delantera, donde no hay
     teclas negras.
   - Su perfil a lo largo del teclado se correlaciona con los 4 dedos donde el plan cree que están
     (cinemática + encoders + tabla de yemas). El desplazamiento es el error lateral de la mano.
2. **Altura por toque.**
   - Un dedo baja despacio (`SPEED_SET` 40) hasta que el táctil de la yema de la RH56DFTP pasa de 25
     cuentas. La tecla todavía no se ha movido: en el sim, el táctil vale ~35 con la tecla quieta y la
     tecla no baja hasta ~190, por la precarga del muelle.
   - Con el ángulo del dedo en ese instante, la altura de la yema según el modelo pasa a ser la
     referencia. Corrige a la vez el error del modelo de la mano y el de altura de la cámara.
   - `FORCE_ACT` no sirve en el sim: es la fuerza del motor del dedo, y sube desde que empieza a
     moverse.
3. **Ajuste por mano** en el marco del teclado: `Planificador(ajuste=...)` lo suma a todos los
   objetivos de esa mano y el centrado de cada dedo lo tiene en cuenta. Después se replanifica, se
   vuelven a colocar las manos y se mide lo que queda.

**Escena de prueba.** `sim/construir_escena.py --error-mano izq 2 -2 -10 0 --error-mano der 3 3 6 4`
monta cada mano distinta de como dice el modelo (mm y grados en el marco de la muñeca). El programa
no lo sabe. La izquierda queda unos 10 mm corrida de lado; la derecha, sobre todo más baja.

| Escena | Sin medir la mano | Midiendo la mano |
|---|---|---|
| manos mal montadas, Noche de paz | 46/46, **7 notas de más** (teclas vecinas) | 46/46, 0 de más; izq. de +11.5 a +1.6 mm, der. de -4.2 a -0.1 mm |
| manos mal montadas + teclado desplazado, Cascabel | **40/51, 38 de más** | **51/51**; izq. de +12.4 a -0.3 mm |
| manos mal montadas + teclado desplazado, Noche de paz | | 46/46; cintura -3.3°, izq. de +12.9 a +1.7 mm |
| sin errores, Noche de paz | 46/46 | 46/46 (mide +1.4 / -0.9 mm con verdad 0: precisión ~1.5 mm) |

**En el robot real:** comprobar el umbral del táctil real y sus tiempos (el táctil es lento de leer)
y cuánto tarda la secuencia. Ahora mide una sola vez, antes de tocar.

## Puesta en marcha en el robot real, por etapas (2026-11-17)

`scripts/puesta_en_marcha.sh robot ETAPA --iface eth0` tiene once etapas. La guía completa, con criterios y qué hacer si algo va mal, está en **`docs/PUESTA_EN_MARCHA.md`**. Todas están ensayadas en el sim (`... sim ETAPA`).

1. `leer`: solo escucha.
2. `manos`: Modbus de las manos.
3. `camara`: D435 y calibración.
4. `sujetar`: primer `rt/lowcmd`, al 10 %.
5. `postura`: secuencia 1 sin brazos, con `--ganancia 0.5` y luego 1.
6. `brazos`: secuencia 1 completa.
7. `teclado`: secuencia 2 (`tocar.py --hasta teclado`).
8. `mano`: secuencia 3, el primer toque (`--hasta mano`).
9. `aire`: la pieza 5 cm por encima (`--al-aire 0.05`).
10. `lenta`: a mitad de tempo (`--factor 0.5`).
11. `pieza`.

Las etapas 1–6 están en `herramientas/puesta_en_marcha.py`.

En el robot, `tocar.py` espera Enter entre paso y paso (`--pasos`). Ctrl+C cierra siempre ordenado: retira los brazos, tensa el arnés y amortigua.

**Visión con las manos encima del teclado (secuencia 3).** Antes, a veces relocalizaba el teclado corrido 13–37 mm (1–1.5 teclas). La causa era que los dedos quedan a la altura de una negra y que el plano salía por encima de las blancas. Ahora la relocalización:
- busca solo cerca de lo que dio la secuencia 2: el plano a ≤ 6 mm y el patrón de negras a ±15 mm;
- no cuenta la zona de las manos.

Con eso salió bien en 4 de 4 tiradas. `[3.0]` en el registro muestra cuánto se separa la relocalización de la secuencia 2.

**Choques con el teclado** (`herramientas/choques.py`). En la ida al teclado, las yemas pasaban a 11 mm del canto del mueble: el brazo real va por debajo de la consigna mientras se mueve. Ahora la ida y la vuelta pasan por 15 cm encima (`tiempos.altura_paso`), y no hay nada a menos de 21 mm. Detalle en `docs/PUESTA_EN_MARCHA.md`.

## Qué se sabe de humanoides tocando el piano (búsqueda del 2026-11-15)

- **WABOT-2** (Waseda, 1984) es el referente clásico: lee la partitura, toca un órgano electrónico y acompaña a un cantante adaptando el tempo. Era una máquina construida para eso, con dedos y pies propios, no un humanoide de uso general.
- **RoboPianist** (Google/Berkeley, CoRL 2023) es solo simulación: dos manos Shadow (44 actuadores) aprenden por refuerzo unas 150 piezas. Su métrica es acertar la nota en su instante (precisión/F1), no las notas por segundo.
- **Robots de solenoides:** uno de 15 solenoides llega a ~8 teclas/s. Un pianista humano rápido llega a ~20 notas/s.
- **Inspire y Unitree:** el SDK de la Inspire tiene un ejemplo `inspire_humanoid_piano`, y hay demos del H1 con la Inspire escribiendo en un teclado de ordenador. No encontré números publicados de un H1/H1-2 tocando el piano ni un vídeo oficial.
- **Mano RH56DFX, medida independiente** (Tan, Xie y Correll, arXiv 2603.08988, 2026):
  - 66 ms de latencia de la orden al sensor, con el dedo moviéndose a toda velocidad mientras tanto, y lazo a ~163 Hz;
  - subida de 0.18-0.30 s y asentamiento de 0.27-0.43 s para 500 registros del índice (SPEED 100-1000);
  - a velocidad alta la fuerza se pasa mucho de FORCE_SET (hasta +1618%).
- **Hojas de datos de los vendedores:** cerrar la mano entera lleva 0.8 s en la RH56DFX y 0.4 s en la RH56BFX.

**Qué velocidad esperar del H1-2.** Pulsar una tecla pide bajar la yema ~2.4 cm, unos 150 registros. Con la latencia, eso es ~0.15 s por pulsación y ~0.3 s por ciclo pulsar-soltar del mismo dedo. Entonces:
- **Dedos:** alternando dedos, las notas pueden seguirse cada ~0.15-0.2 s (5-6 notas/s).
- **Misma tecla repetida:** necesita ~0.3-0.4 s.
- **Cambio de posición del brazo:** es lo que manda. Cada mano cubre 4 blancas seguidas (ver abajo), y en cuanto la melodía sale de ese rango hay que desplazar el brazo, que con kp ≤ 150 tarda ≥ 0.25 s en llegar y asentarse.

Un villancico **lento**, con corcheas de 0.5 s, está dentro y con margen.

## Decisiones y medidas

- **Sentado:** cadera -1.57, rodilla 1.57, tobillo 0 deja las plantas en el suelo con la pelvis a 0.631 m, y el banco mide 40 cm. En el sim el robot se asienta 9 mm más abajo y se inclina 3.6° hacia atrás. El programa lo mide (verdad de terreno) y planifica en el marco del teclado, así que la inclinación no importa.
- **Teclado:** cara de las blancas a 0.71 m del suelo y canto delantero a 40 cm de la pelvis. El Do central queda 10.6 cm a la izquierda de la línea media, y la frontera Sol4|La4 en el centro.
- **Mano:** palma abajo, dedos 15° hacia abajo y **10° hacia dentro**. Sin ese giro la izquierda no pasa de y = +8 cm por el tope de alabeo del hombro (0.10 rad hacia dentro), y la derecha igual. Con él llegan a ±1 cm de la línea media.
- **Las 4 yemas caen sobre 4 blancas seguidas:** el paso entre yemas medido es 23.2 / 23.4 / 20.7 mm, frente a 23.5 mm por tecla, y el error lateral es ≤ 2.3 mm. El pulgar no toca: va doblado y sin oponer (`pulgar: [0, 1000]`). Con la rotación opuesta colgaba 8 cm por debajo de las yemas y chocaba con el teclado.
- **Pulsar:** la consigna baja la yema `flotar + recorrido + 8 mm`, pasado el fondo de la tecla. FORCE_SET 400 gf limita la fuerza, y la tecla baja 11 mm, hasta el fondo. Es la consigna 830-865 según el dedo.
- **Digitación:** programación dinámica con las dos manos a la vez (estado: posición de cada mano y quién tocó la anterior). Con una división fija entre graves y agudos, el final de Noche de paz era imposible: la izquierda no llegaba a pasar de Re4 a Do4 en una corchea.
- **Tiempos:**
  - la orden de pulsar sale 80 ms antes de la nota y la de soltar 50 ms antes de su final;
  - una tecla repetida se suelta ≥ 0.15 s antes de volver a pulsarla: con 0.06 s se perdían las repetidas de Cascabel, porque la consigna de la Inspire es una rampa desde la consigna anterior;
  - los cambios de posición se hacen con mínima sacudida en articulares, ≥ 0.25 s y a ≤ 0.25 m/s de pico, con la mano subiendo 12 mm, y terminan 0.1 s antes de la nota si cabe.

**Problemas encontrados en el sim:**
- **Colisiones:** las falanges de la Inspire son `contype 2 / conaffinity 1`. Con teclas 2 / 1 los dedos las atravesaban. Ahora las teclas son 1 / 8 y la caja 1 / 2.
- **Límites de la IK:** el BRAZO de manipulación recorta las consignas a 0.03 rad de los límites del URDF. La IK dejaba la muñeca en su tope de cabeceo (0.46), el recorte corría las yemas 5-8 mm y la derecha pulsaba la tecla vecina. Ahora la IK usa los mismos límites con margen.

## Velocidad: lo medido en el simulador

| Canción | Tempo | Resultado |
|---|---|---|
| Noche de paz | 120 corcheas/min (corchea 0.5 s) | 46/46, error de tiempo mediana 4 ms, máx 58 ms |
| Noche de paz | 130 | 46/46, máx 111 ms |
| Noche de paz | ≥ 133 (habitual: 150-180) | sin digitación: el compás 9 (Re Re Fa Re Si) abarca 5 blancas y obliga a cambiar de posición en una semicorchea |
| Noche de paz | 165, cambio ≥ 0.15-0.18 s | 44-45/46, notas equivocadas: el brazo no llega |
| Cascabel | negra = 80 | 51/51, máx 58 ms |
| Cascabel | negra = 90 | 51/51, máx 96 ms |
| Cascabel | negra ≥ 92 (habitual: 110-130) | sin digitación con la config actual; con cambio ≥ 0.15 s a 120: 47/51 |

En el simulador el **límite es el brazo** (desplazar la mano de lado), no los dedos. Para ir más
rápido:
1. usar el pulgar como quinto dedo, con 5 blancas por posición;
2. medir en el robot la respuesta real del brazo a cambios laterales de 2-5 cm;
3. arreglos que eviten saltos rápidos de posición.

## Pendiente (para el robot real)

1. **Sentarlo:** el control de cuerpo sentado ya está hecho (modo debug, `rt/lowcmd`, postura por la IMU; ver arriba), pero solo se ha probado en el simulador. En el robot real falta:
   - el primer arranque con `herramientas/sentado.py --robot`, con la secuencia del arnés;
   - medir la postura real en que quedan los brazos colgando (los puntos de paso parten de ahí);
   - comprobar la masa del torso (27.8 kg con baterías) y la blandura real del banco;
   - revisar las ganancias con el retardo real.
2. **Calibrar el teclado en el marco del torso.** Hoy se usa la verdad de terreno del sim. Opciones: tocar 3 teclas conocidas (por la fuerza del dedo o la nota MIDI), o ArUco sobre el teclado con la D435.
3. **Oído real:** leer el MIDI del teclado (USB-MIDI, `OidoMidi`) para evaluar igual que en el sim y cerrar el lazo (si una nota no sonó, bajar la mano).
4. **Medir en la mano real:** la latencia de escritura Modbus TCP, el tiempo de pulsar 150 registros y el de soltar y volver a pulsar. Ajustar `anticipo_pulsar`, `t_repetir` y `force_set` (ojo con el sobrepaso de fuerza a velocidad alta: tecla y dedo).
5. ~~Teclas negras~~ hechas en el sim (ver "Teclas negras"). Falta hacerlas más rápidas: adelantar la mano es lo que limita.
6. Más villancicos (Campana sobre campana, Los peces en el río, El tamborilero) y acompañamiento con la mano izquierda (acordes de 2 notas).

## Espalda recta en cualquier silla (2026-11-30)

`./scripts/espalda_recta.sh robot|sim` (`espalda_recta.py`): el robot sentado mantiene el torso derecho, por fases
que activa el operador con Enter. Todo va por `rt/lowcmd`, en modo debug.

| Fase | Qué pasa |
|---|---|
| 0 | Solo lee. Comprueba `CheckMode` = `''`, que nadie más publica `rt/lowcmd` y los motores, y mide las piernas (la silla). |
| 1 | Aviso: LEVANTA el arnés hasta que el torso quede derecho. |
| 2 | ACTIVA el control del torso. |
| 3 | Aviso: QUITA carga al arnés. |
| 4 | Mantiene la postura; Enter termina. |
| Cierre | TENSA el arnés y amortigua. |

Con `sentado.medido`, las piernas se sujetan **donde las midió el robot**, no en los ángulos nominales. El lazo de la
IMU lleva las caderas hasta dejar el torso derecho.

Probado en el sim con 4 sillas, todas con cabeceo máx. 0.26°:
- la nominal, banco 40 cm;
- una baja, banco 31 cm, rodilla 120°;
- una alta, banco 43 cm, muslo inclinado hacia abajo;
- pies colgando 5 cm, banco 45 cm.

Las sillas se generan con `sim/construir_escena.py --silla CADERA RODILLA PIES_ARRIBA --salida silla_x`.

**En el robot real (2026-12-01).** Primera prueba con `--ganancia 0.5`: el control sostuvo el torso derecho.
- El código se copia al PC del robot con `./scripts/instalar_en_robot.sh`, que lo deja en `~/MiTo_pruebas/pianista` y usa el python `/home/unitree/utec/manipulacion/.venv`.
- Se corre por SSH, con `--iface eth0`.
- Antes, `CheckMode` tiene que dar `''`. Ese día L2+R2 lo dejó en `'ai'`, y se liberó con `ReleaseMode()`.

Cada corrida guarda `log.txt` y `resumen.json`. La matemática y el procedimiento están en `docs/espalda_recta_matematica.pdf`.

## De pie: solo control de postura, con las manos RH56DFTP (2026-12-01)

`./scripts/de_pie.sh robot|sim` (`de_pie.py`) es el plan B sin silla: el robot de pie mantiene el cuerpo
derecho, como la espalda recta pero parado. Usa el control de pie de manipulación (`manip/cuerpo.py` +
`manip/equilibrio.py`), con dos cambios:

- **Modelo con las manos del pianista.** `sim/escenas/de_pie.xml` (`sim/construir_escena.py --de-pie`) es el
  robot en el suelo con las RH56DFTP. Es 1.58 kg más pesado que el de manipulación, con las manos viejas. Se usa
  en el simulador y para la compensación de gravedad, también en el robot real. Allí no está el `mjcf/` de
  `h1_2_sim2real`; `instalar_en_robot.sh` genera la escena antes de copiar.
- **Brazos quietos** (`brazos_quietos` en la config de `cuerpo.py`; en manipulación sigue desactivado). Los
  brazos se sostienen donde estaban al empezar la fase 1, sin subir a la pose de reposo de manipulación.

Sim (30 s de pie): inclinación del CdM máx. 0.12°, torso entre -0.5° y +0.2°, cop 0.09, el tobillo
izquierdo (motor 4) al 32 % de su par máximo.
