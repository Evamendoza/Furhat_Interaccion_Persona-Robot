# Furhat offline en español

Asistente para el robot social **Furhat** que conversa en español **sin internet** y reconoce
emociones y caras con la cámara. Todo funciona dentro de la red local: el PC hace el
reconocimiento de voz, ejecuta Llama y genera la voz; el Furhat pone la cara, los gestos y el sonido.

| Parte | Tecnología |
|---|---|
| Oído | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper `small`/`base`) + detector de voz Silero |
| Cerebro | Llama a través de [Ollama](https://ollama.com) (local) |
| Voz | [Piper](https://github.com/rhasspy/piper) en el PC, o una voz offline (Acapela) del robot |
| Vista | OpenCV: YuNet para encontrar la cara, visión clásica (Haar, Sobel, perfiles) para las emociones |
| Quién eres | SFace de OpenCV (o LBPH programado a mano con NumPy si no está el modelo) |
| Cuerpo | Furhat, mediante la [Remote API](https://docs.furhat.io/remote-api/) |

## Requisitos

- Ubuntu 22.04 o posterior (probado con PipeWire) y Python 3.10+.
- Un PC con tarjeta NVIDIA es recomendable (Whisper y Llama van mucho más rápido), pero no obligatorio.
- Un robot Furhat en la misma red que el PC (opcional: sin robot, habla por los altavoces del PC).
- Unos 10 GB libres para los modelos.

## 1. Instalación (una sola vez, con internet)

```bash
git clone https://github.com/TU_USUARIO/furhat-offline.git
cd furhat-offline
bash instalar.sh
```

Te pedirá la contraseña de Ubuntu. Instala las librerías del sistema, Ollama, un entorno de
Python propio (carpeta `entorno/`) y descarga los modelos con `descargar_modelos.py`:

- Voz Piper en español (`es_ES-davefx-medium`).
- Whisper `small` y `base`.
- Llama `llama3.1:8b`, `llama3.2` y `llama3.2:1b`.
- YuNet (detector de caras) y SFace (reconocedor de caras) de OpenCV.

Si algo se corta, vuelve a ejecutarlo: lo que ya está descargado se salta.
Al terminar ya puedes desconectar internet.

## 2. Preparar el robot

1. Conecta el Furhat y el PC a la **misma red** (no hace falta que tenga internet).
2. En la interfaz web del Furhat, arranca la skill **Remote API**.
3. Para usar su cámara, activa **Camera feed** en la misma web.
4. Indica la IP del robot: cambia `IP_ROBOT` al principio de `furhat_emociones.py`,
   o pásala al arrancar: `FURHAT_IP=192.168.1.50 ./ejecutar_emociones.sh`.

## 3. Arrancar

```bash
./ejecutar_emociones.sh                    # conversación + emociones + reconocimiento de caras
./ejecutar.sh                              # solo conversación, sin cámara
FURHAT_SIN_ROBOT=1 ./ejecutar_emociones.sh # probar sin robot (webcam y altavoces del PC)
```

Al arrancar, guarda silencio un segundo para que calibre el micrófono y mira a la cámara
**con cara normal** unos segundos para que aprenda tu cara neutra.
En la ventana de vídeo: **C** = recalibrar, **Esc** = salir. Di "adiós" para terminar.

## Qué sabe hacer

- **Conversar** con Llama. Empieza a hablar en cuanto tiene la primera frase y prepara el audio
  de la siguiente mientras dice la anterior.
- **Emociones**: detecta alegría, tristeza, sorpresa y enfado. `MATRIZ_EMOCIONES` relaciona cada
  emoción con el estado interno del robot, su expresión, la luz, el gesto, lo que dice y cómo
  tiene que hablar Llama. El robot no copia las emociones negativas: ante el enfado se calma,
  ante la tristeza se muestra empático.
- **Reconocer a las personas** y saludarlas por su nombre (ver abajo).
- **Grado en Robótica de la USC (Lugo)**: contesta, sin pasar por Llama, de qué va el grado,
  las asignaturas de cada curso, las optativas, quién da cada asignatura y su correo.
  Los datos están en `PROFESORES` y `ASIGNATURAS` (guías docentes 2026-2027).
- **Villancicos**: "cántame un villancico" o "canta Los peces en el río". Canturrea con Piper,
  con campanillas y luz roja. Para que cante de verdad, pon grabaciones `.wav` en `canciones/`
  con el nombre del villancico en el archivo (por ejemplo `los_peces_en_el_rio.wav`).
- **Chistes** ("cuéntame un chiste") y **frases célebres de Rajoy** ("dime una frase de Rajoy").
  Después, "otro" u "otra" pide uno más. No repite hasta agotar la lista.

## Reconocer quién eres

Cada persona es una carpeta dentro de `caras/` con fotos de su cara. Lo más fácil es hacerlas
con el propio programa (25 fotos; mueve un poco la cabeza y pon distintas caras):

```bash
./ejecutar_emociones.sh --registrar Eva
```

Mejor con la misma cámara y luz que se usarán luego. Las carpetas que empiezan por `_`
(por ejemplo `caras/_desconocidos/`) son caras de otra gente que solo sirven para que el robot
no las confunda contigo.

> ⚠️ `caras/` está en `.gitignore`: son datos personales y no deben subirse al repositorio.

## Opciones principales (al principio de `furhat_emociones.py`)

| Opción | Para qué sirve |
|---|---|
| `IP_ROBOT` / `USAR_ROBOT` | IP del Furhat; `False` = probar solo en el PC |
| `MICROFONO` | `"Default Source"`, `"pipewire"`, `"default"` o un número de `sd.query_devices()` |
| `VOZ` | `"auto"` (voz offline del robot si la hay, si no Piper), `"robot"` o `"piper"` |
| `MODELOS_LLM` | Modelos de Llama por orden de preferencia; usa el primero que esté descargado |
| `MODELOS_WHISPER_GPU` / `_CPU` | Igual para Whisper, según haya tarjeta gráfica o no |
| `SEGUNDOS_SILENCIO_FIN` / `_A_MEDIAS` / `_PREGUNTA` | Cuánto espera antes de darte por terminado |
| `SENSIBILIDAD_VOZ` | Bájala (0.3) si no te oye; súbela (0.7) si salta con ruidos |
| `FUENTE_CAMARA` | `"auto"`, `"furhat"` o `"pc"` |
| `UMBRAL_EMOCION` | Súbelo si ve emociones que no hay; bájalo si no detecta nada |
| `SIMILITUD_SFACE` | Súbelo (0.5) si confunde a otros contigo; bájalo (0.33) si no te reconoce |
| `PROMPT_SISTEMA` | La personalidad del robot |

Variables de entorno: `FURHAT_IP`, `FURHAT_SIN_ROBOT=1`, `FURHAT_SIN_VISION=1`.

## Problemas frecuentes

- **Se queda en "Calibrando el micrófono"**: cambia `MICROFONO` por `"pipewire"` o `"default"`.
- **No te escucha**: habla cerca del portátil (usa el micrófono del PC, no el del robot) y revisa
  en Configuración → Sonido → Entrada que no esté silenciado.
- **El robot no suena**: el PC y el robot tienen que estar en la misma red y el cortafuegos debe
  dejar pasar el puerto 8000 (`sudo ufw allow 8000`).
- **"no acepta órdenes en el puerto 54321"**: arranca la skill Remote API en la web del robot.
- **No llegan imágenes de la cámara**: activa *Camera feed* en la web del Furhat, o usa
  `FUENTE_CAMARA = "pc"`. Por la wifi de un móvil el vídeo va con retraso: mejor un router o cable.
- **No conecta con Ollama**: `sudo systemctl start ollama`.
- **Sin cascadas de Haar**: `entorno/bin/pip install "opencv-python<5"`.

## Estructura

```
furhat_emociones.py    programa principal
descargar_modelos.py   descarga los modelos (lo llama instalar.sh)
instalar.sh            instalación completa en Ubuntu
ejecutar.sh            arranca solo la conversación
ejecutar_emociones.sh  arranca conversación + visión
requirements.txt       librerías de Python
```
