# -*- coding: utf-8 -*-
"""
Furhat OFFLINE en español que conversa Y reconoce emociones por la cara.

Une asistente_furhat.py y Procesado_imagen.py en un solo programa.

  Vista:   la cara se busca con el detector de caras de OpenCV (YuNet, cv2.FaceDetectorYN),
           que además da la posición de los ojos, la nariz y las comisuras; si no está su
           modelo, se usa la cascada de Haar. Las emociones se miden con VISIÓN ARTIFICIAL
           CLÁSICA: cascada de Haar para la sonrisa y medidas geométricas y de gradientes
           (Sobel, umbrales, perfiles de intensidad) comparadas con tu cara neutra, que se
           calibra al principio.
  Grado:   GuiaGrado contesta sobre el Grado en Robótica de la USC (Lugo): de qué va,
           asignaturas de cada curso, optativas, quién da cada asignatura y su correo.
  Matriz:  MATRIZ_EMOCIONES relaciona emoción detectada -> estado interno del robot ->
           cara (expresión), luz, gesto, estrategia de diálogo y frase de respuesta.
  Oído:    faster-whisper (reconocimiento de voz local, micrófono del PC)
  Cerebro: Llama a través de Ollama (local)
  Voz:     Piper (local, en el PC) o una voz Acapela instalada en el robot
  Cuerpo:  Furhat, controlado por la Remote API dentro de la red local

Mejoras de velocidad:
  - Usa el mejor modelo de Llama que esté descargado, con respaldo a los pequeños.
  - Furhat empieza a hablar en cuanto Llama termina la PRIMERA frase.
  - Mientras el robot dice una frase, el PC ya prepara el audio de la siguiente.
  - Si el robot tiene voz offline (Acapela) en español, la usa automáticamente.
  - Pone el portátil en modo rendimiento y avisa si va con batería.
  - Usa la tarjeta gráfica NVIDIA para Whisper si la hay.
  - Muestra cuánto tarda cada parte para ver dónde está el cuello de botella.

Escucha:
  - Detecta la voz con Silero (red neuronal) en vez de por volumen.
  - Te deja hacer pausas, esperando más si acabas en "y", "pero", etc.
  - Micrófono siempre abierto: no se come la primera sílaba.
  - Whisper "small" en la tarjeta gráfica.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # que Whisper nunca intente conectarse
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # ventana de vídeo de OpenCV en Ubuntu (Wayland)

import atexit
import functools
import itertools
import json
import queue
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
import wave
from collections import deque
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd

# =====================================================================
# CONFIGURACIÓN: cambia aquí lo que necesites
# =====================================================================
# Se pueden cambiar sin tocar el código:  FURHAT_IP=192.168.1.50 ./ejecutar_emociones.sh
IP_ROBOT = os.environ.get("FURHAT_IP", "10.176.160.65")   # IP del Furhat
USAR_ROBOT = os.environ.get("FURHAT_SIN_ROBOT", "") == ""  # FURHAT_SIN_ROBOT=1 = probar solo en el PC

# Micrófono: un número de sd.query_devices() o parte de su nombre.
# Con el nombre no importa si los números cambian al reiniciar.
# En tu PC: "alsa_input" o "Default Source".
MICROFONO = "Default Source"

# Voz:
#   "auto"  = usa una voz offline (Acapela) del robot en español si la tiene; si no, Piper
#   "robot" = siempre la voz del robot indicada en VOZ_ROBOT
#   "piper" = siempre Piper (voz generada en el PC)
VOZ = "auto"
VOZ_ROBOT = None              # nombre exacto de la voz del robot (None = elegir sola)
LIPSYNC = True

# Modelo de lenguaje: se prueba el primero; si no está descargado, el siguiente.
# De mejor a más básico:
#   llama3.1:8b  = el mejor (descárgalo con: ollama pull llama3.1:8b)
#   llama3.2     = 3B, bueno y rápido
#   qwen2.5:1.5b / llama3.2:1b = los básicos, para ordenadores lentos
MODELOS_LLM = ["llama3.1:8b", "llama3.2", "qwen2.5:1.5b", "llama3.2:1b"]
OLLAMA_HOST = "http://localhost:11434"
MAX_TOKENS_RESPUESTA = 80     # respuestas cortas = respuestas rápidas
OPCIONES_LLM = {"temperature": 0.7, "num_predict": MAX_TOKENS_RESPUESTA, "num_ctx": 2048}

# Whisper: se prueba el primero; si no está descargado, el siguiente.
# Con tarjeta gráfica "small" es casi igual de rápido que "base" y entiende mejor.
MODELOS_WHISPER_GPU = ["small", "base"]
MODELOS_WHISPER_CPU = ["base", "small"]
# Frase de ejemplo que orienta a Whisper (español de España, puntuación, el nombre "Furhat")
PISTA_WHISPER = "Hola, Furhat. ¿Qué tal estás? Bien, gracias. Oye, cuéntame algo de Rajoy."

MODO_RENDIMIENTO = True       # pone Ubuntu en modo "Rendimiento" mientras funciona

# --- Visión: reconocimiento de emociones (solo visión artificial clásica) ---
USAR_VISION = os.environ.get("FURHAT_SIN_VISION", "") == ""   # FURHAT_SIN_VISION=1 = sin cámara
# Detector de caras:
#   "auto"  = el detector de caras de OpenCV (YuNet) si está su modelo; si no, cascada de Haar
#   "yunet" = siempre YuNet (cv2.FaceDetectorYN): más preciso con giros, poca luz y gafas,
#             y da los ojos y la boca sin cascadas extra
#   "haar"  = siempre la cascada de Haar (Viola-Jones) de antes
# Modelo de YuNet (descárgalo con internet y ponlo en modelos/yunet/):
#   https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
DETECTOR_CARAS = "auto"
CONFIANZA_CARA = 0.8          # 0-1: confianza mínima de YuNet para aceptar una cara
# "auto" = cámara del Furhat si USAR_ROBOT es True, si no la webcam del PC; "furhat"; "pc"
FUENTE_CAMARA = "auto"
CAMARA_PC = 0                 # número de la webcam del PC
PUERTO_CAMARA_FURHAT = 3000   # la cámara del robot (actívala en su web: "Camera feed")
MOSTRAR_VIDEO = True          # ventana con la cara, las zonas medidas y la emoción
FPS_VISION = 12               # imágenes por segundo que se analizan
FOTOGRAMAS_CALIBRACION = 30   # ~2,5 s mirando a la cámara con cara normal (tecla C = recalibrar)
UMBRAL_EMOCION = 1.8          # cuánto tiene que cambiar tu cara respecto a la neutra
SEGUNDOS_VOTACION = 0.8       # ventana para suavizar (la emoción tiene que mantenerse)
REACCIONAR_A_EMOCIONES = True  # el robot comenta en voz alta la emoción que ve
SEGUNDOS_EMOCION_ESTABLE = 1.5  # cuánto tiene que durar una emoción para comentarla
SEGUNDOS_ENTRE_COMENTARIOS = 20
SEGUNDOS_REPETIR_COMENTARIO = 60  # no comenta otra vez la misma emoción antes de esto
CAMBIAR_PERSONAJE = False     # True = además cambia de personaje ("personaje" en la matriz)

# --- Reconocimiento de caras (quién eres): SFace de OpenCV (o LBPH hecho a mano) ---
# Base de datos: una carpeta por persona dentro de "caras/", con fotos de su cara:
#     caras/Eva/1.jpg, caras/Eva/2.jpg...   caras/Martín/foto.png...
# Para hacer las fotos con la cámara:   ./ejecutar_emociones.sh --registrar Eva
USAR_RECONOCIMIENTO = True
CARPETA_CARAS = Path(__file__).resolve().parent / "caras"
# Cómo se reconoce a la persona:
#   "auto"  = SFace (cv2.FaceRecognizerSF, el reconocedor de caras de OpenCV que va con YuNet)
#             si está su modelo; si no, LBPH
#   "sface" = siempre SFace: MUCHO más fiable distinguiendo "eres tú" de "es otra persona"
#   "lbph"  = siempre LBPH hecho a mano (visión clásica, sin redes neuronales)
# Modelo de SFace (~37 MB, ponlo en modelos/sface/):
#   https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
RECONOCEDOR_CARAS = "auto"
SIMILITUD_SFACE = 0.40        # 0-1: parecido mínimo con tus fotos para decir tu nombre (SFace).
                              # OpenCV recomienda 0.363. Súbelo (0.5) si confunde a otros
                              # contigo; bájalo (0.33) si no te reconoce.
UMBRAL_RECONOCIMIENTO = None  # solo LBPH: distancia máxima para aceptar a alguien (None = la
                              # calcula sola con la base de datos). Mira la "dist" en la ventana:
                              # súbela si no te reconoce, bájala si confunde a desconocidos.
SALUDAR_CONOCIDOS = True      # el robot dice "¡Ah, eres Eva!" al reconocerte
SALUDAR_DESCONOCIDOS = True   # a alguien que no conoce le dice "Hola, no te conozco..."
SEGUNDOS_RESALUDAR = 300      # no vuelve a saludar a la misma persona antes de esto
FOTOS_REGISTRO = 25           # fotos que hace --registrar

CARPETA = Path(__file__).resolve().parent
CARPETA_MODELOS = CARPETA / "modelos"
VOZ_PIPER = CARPETA_MODELOS / "piper" / "es_ES-davefx-medium.onnx"
MODELO_YUNET = CARPETA_MODELOS / "yunet" / "face_detection_yunet_2023mar.onnx"
MODELO_SFACE = CARPETA_MODELOS / "sface" / "face_recognition_sface_2021dec.onnx"
CARPETA_AUDIO = CARPETA / "audio_respuestas"
PUERTO_HTTP = 8000

FRECUENCIA = 16000

# --- Cuándo das por terminada tu frase ---------------------------------
# El robot empieza a transcribir y a pensar la respuesta en cuanto haces una pausa
# corta (SEGUNDOS_ADELANTAR), "por si acaso". Si sigues hablando, lo descarta.
# Así puede esperarte más tiempo sin tardar más en contestar.
SEGUNDOS_ADELANTAR = 0.3
SEGUNDOS_SILENCIO_FIN = 1.0           # pausa normal para darte por terminado
SEGUNDOS_SILENCIO_PREGUNTA = 0.6      # si lo que has dicho acaba en "?" o "!"
SEGUNDOS_SILENCIO_A_MEDIAS = 1.8      # si acabas en "y", "pero", "eh", "porque"...
SEGUNDOS_MAX_FRASE = 30

# --- Detección de voz (Silero, la red neuronal que trae faster-whisper) ---
SENSIBILIDAD_VOZ = 0.5     # 0-1. Bájala (0.3) si no te oye; súbela (0.7) si salta con ruidos
UMBRAL_VOLUMEN_MAX = 0.03  # tope del umbral de volumen
VENTANA = 512              # muestras por ventana de análisis (32 ms a 16 kHz)
SEG_VENTANA = VENTANA / FRECUENCIA

PALABRAS_A_MEDIAS = {
    "y", "e", "o", "u", "ni", "pero", "que", "porque", "pues", "entonces", "como", "aunque",
    "si", "cuando", "donde", "eh", "em", "ehm", "mm", "mmm", "este", "bueno", "o sea",
    "de", "del", "al", "la", "el", "los", "las", "un", "una", "unos", "unas", "a", "en",
    "con", "sin", "para", "por", "sobre", "mi", "tu", "su", "lo", "le", "se", "me", "te",
    "más", "muy", "estoy", "quiero", "creo",
}

# Frases que Whisper se inventa a veces con ruido. Si aparecen DENTRO de un trozo, se descarta:
ALUCINACIONES = ("subtítulos realizados", "subtitulos realizados", "amara.org",
                 "gracias por ver el", "suscríbete al canal", "suscribete al canal")
# ...y estas solo si son TODO el trozo (para no borrar "¿te gusta la música?")
ALUCINACIONES_ENTERAS = {"música", "musica", "gracias", "aplausos", "risas", "silencio"}

PALABRAS_SALIDA = ("adiós", "adios", "hasta luego", "apágate", "apagate")

PROMPT_SISTEMA = (
    "Eres Furhat, un robot social amable que conversa en español de España. "
    "Responde siempre en español, de forma muy breve y natural (una o dos frases cortas), "
    "como si hablaras en voz alta. No uses listas, emojis, asteriscos ni formato."
)

# Se rellenan en configurar_microfono(): cuántos canales y a qué frecuencia graba el micrófono
CANALES_MIC = 1
FRECUENCIA_MIC = FRECUENCIA


def configurar_microfono():
    """Elige el micrófono y busca un número de canales y una frecuencia que acepte."""
    global CANALES_MIC, FRECUENCIA_MIC

    if MICROFONO is None:
        indice = sd.default.device[0]
    elif isinstance(MICROFONO, int):
        indice = MICROFONO
    else:
        candidatos = [i for i, d in enumerate(sd.query_devices())
                      if MICROFONO.lower() in d["name"].lower() and d["max_input_channels"] > 0]
        if not candidatos:
            print(sd.query_devices())
            sys.exit(f"No encuentro ningún micrófono que contenga '{MICROFONO}'. "
                     "Pon en MICROFONO un número o nombre de la lista de arriba.")
        indice = candidatos[0]

    info = sd.query_devices(indice)
    maximo = int(info["max_input_channels"])
    frecuencias = [FRECUENCIA, int(info["default_samplerate"]), 48000, 44100]
    for frec in dict.fromkeys(frecuencias):
        for canales in dict.fromkeys([1, 2, maximo]):
            if canales < 1 or canales > maximo:
                continue
            try:
                sd.check_input_settings(device=indice, channels=canales,
                                        samplerate=frec, dtype="float32")
            except Exception:
                continue
            sd.default.device = (indice, sd.default.device[1])
            CANALES_MIC, FRECUENCIA_MIC = canales, frec
            print(f"Micrófono: [{indice}] {info['name']} ({canales} canal/es, {frec} Hz)")
            return
    sys.exit(f"El micrófono [{indice}] {info['name']} no acepta ninguna configuración. Prueba con otro.")


def a_mono_16k(audio):
    """Convierte lo grabado a mono y a 16 kHz, que es lo que necesita Whisper."""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if FRECUENCIA_MIC != FRECUENCIA:
        n = int(len(audio) * FRECUENCIA / FRECUENCIA_MIC)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


# =====================================================================
# Utilidades de red y audio
# =====================================================================
class ServidorSilencioso(SimpleHTTPRequestHandler):
    """Sirve los WAV por HTTP sin ensuciar la salida con un log por cada petición."""

    def log_message(self, *args):
        pass


def iniciar_servidor_audio():
    """Sirve los WAV por HTTP para que el robot los descargue por la red local."""
    CARPETA_AUDIO.mkdir(exist_ok=True)
    manejador = functools.partial(ServidorSilencioso, directory=str(CARPETA_AUDIO))
    servidor = ThreadingHTTPServer(("0.0.0.0", PUERTO_HTTP), manejador)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()


def ip_del_pc(ip_destino):
    """IP de este PC en la red donde está el robot (no envía nada a internet)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((ip_destino, 9))
        return s.getsockname()[0]
    finally:
        s.close()


class Microfono:
    """Micrófono siempre abierto: así no se pierde el principio de lo que dices
    por tardar en abrirlo cada vez. Entrega ventanas de 32 ms a 16 kHz en mono."""

    def __init__(self):
        self.cola = queue.Queue()
        self.resto = np.zeros(0, dtype=np.float32)
        self.stream = sd.InputStream(samplerate=FRECUENCIA_MIC, channels=CANALES_MIC,
                                     dtype="float32", blocksize=int(0.02 * FRECUENCIA_MIC),
                                     callback=self._recibir)
        self.stream.start()

    def _recibir(self, datos, frames, tiempo, estado):
        self.cola.put(datos.copy())

    def vaciar(self):
        """Descarta lo grabado mientras el robot hablaba (para que no se oiga a sí mismo)."""
        try:
            while True:
                self.cola.get_nowait()
        except queue.Empty:
            pass
        self.resto = np.zeros(0, dtype=np.float32)

    def ventana(self):
        while len(self.resto) < VENTANA:
            try:
                datos = self.cola.get(timeout=4)
            except queue.Empty:
                sys.exit(
                    "\nEl micrófono no envía audio (se queda colgado).\n"
                    "Cambia MICROFONO al principio del archivo y prueba otra vez, por ejemplo:\n"
                    '  MICROFONO = "Default Source"\n'
                    '  MICROFONO = "pipewire"\n'
                    '  MICROFONO = "default"'
                )
            self.resto = np.concatenate([self.resto, a_mono_16k(datos)])
        v, self.resto = self.resto[:VENTANA], self.resto[VENTANA:]
        return v


class DetectorVoz:
    """Probabilidad de que una ventana de 32 ms sea voz humana, con la red Silero.
    Distingue voz de ruidos (teclas, golpes, ventilador) mucho mejor que el volumen."""

    def __init__(self):
        self.sesion = None
        try:
            import onnxruntime
            from faster_whisper.utils import get_assets_path
            opciones = onnxruntime.SessionOptions()
            opciones.inter_op_num_threads = opciones.intra_op_num_threads = 1
            opciones.log_severity_level = 4
            ruta = Path(get_assets_path()) / "silero_vad_v6.onnx"
            self.sesion = onnxruntime.InferenceSession(
                str(ruta), sess_options=opciones, providers=["CPUExecutionProvider"])
            print("Detector de voz: Silero.")
        except Exception as e:
            print(f"No puedo cargar el detector de voz Silero ({e}). Uso solo el volumen.")
        self.reiniciar()

    def reiniciar(self):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.contexto = np.zeros(64, dtype=np.float32)

    def __call__(self, ventana):
        if self.sesion is None:
            return None
        entrada = np.concatenate([self.contexto, ventana])[None, :].astype(np.float32)
        salida, self.h, self.c = self.sesion.run(None, {"input": entrada, "h": self.h, "c": self.c})
        self.contexto = ventana[-64:]
        return float(np.ravel(salida)[0])


def calibrar_ruido(mic, segundos=1.5):
    """Mide el ruido de fondo para fijar un umbral mínimo de volumen.
    Quien decide si es voz es Silero; este umbral solo descarta lo muy flojo."""
    print("Calibrando el micrófono: guarda silencio un momento...")
    mic.vaciar()
    niveles = [float(np.sqrt(np.mean(mic.ventana() ** 2)))
               for _ in range(int(segundos / SEG_VENTANA))]
    # La mediana no se estropea por un golpe suelto
    ruido = float(np.median(niveles))
    # Tiene tope para que, si calibras con ruido, no deje de oír a quien habla bajito
    umbral = min(max(ruido * 2.0, 0.002), UMBRAL_VOLUMEN_MAX)
    print(f"Ruido de fondo: {ruido:.4f}   umbral mínimo de volumen: {umbral:.4f}")
    if ruido > 0.02:
        print("AVISO: hay bastante ruido de fondo (¿alguien hablando, música, ventilador?).")
    return umbral


def silencio_necesario(texto):
    """Cuánto silencio esperar según cómo suena lo que has dicho hasta ahora."""
    t = texto.strip().lower()
    if not t:
        return SEGUNDOS_SILENCIO_FIN
    if t.endswith((",", "...", "…", "-")):
        return SEGUNDOS_SILENCIO_A_MEDIAS
    palabras = re.findall(r"[a-záéíóúüñ]+", t)
    if palabras and (palabras[-1] in PALABRAS_A_MEDIAS or " ".join(palabras[-2:]) in PALABRAS_A_MEDIAS):
        return SEGUNDOS_SILENCIO_A_MEDIAS
    if t.endswith(("?", "!", "?»", "!»")):
        return SEGUNDOS_SILENCIO_PREGUNTA
    return SEGUNDOS_SILENCIO_FIN


def escuchar(mic, detector, umbral, empezar_turno, en_espera=None, avisar_hablando=None):
    """Graba desde que empiezas a hablar hasta que te callas y devuelve un Turno
    con lo que has dicho ya transcrito y la respuesta ya en marcha.

    En cuanto haces una pausa corta, empezar_turno() transcribe y pide la respuesta
    en segundo plano. Si vuelves a hablar, se cancela y se empieza de nuevo después.

    en_espera(): se llama mientras nadie habla; si devuelve True es que el robot ha dicho
    algo (por ejemplo, un comentario sobre tu cara) y se vuelve a escuchar desde cero.
    avisar_hablando(bool): avisa a la visión de si estás hablando (al hablar mueves la boca)."""
    avisar = avisar_hablando or (lambda _: None)
    try:
        return _escuchar(mic, detector, umbral, empezar_turno, en_espera, avisar)
    finally:
        avisar(False)


def _escuchar(mic, detector, umbral, empezar_turno, en_espera, avisar):
    """Bucle de escucha. La lógica es sutil (pausas, adelantar transcripción, cortes):
    conviene tocarla solo con el micrófono a mano para poder probar los cambios."""
    mic.vaciar()
    detector.reiniciar()
    previo = []                     # ~0,5 s antes de empezar, para no comerse la primera sílaba
    grabado, hablando = [], False
    seguidas = silencio = 0
    ultima_voz = 0                  # índice (en grabado) de la última ventana con voz
    turno = None
    umbral_seguir = max(SENSIBILIDAD_VOZ - 0.15, 0.05)

    while True:
        v = mic.ventana()
        nivel = float(np.sqrt(np.mean(v ** 2)))
        p = detector(v)
        if p is None:  # sin Silero: solo volumen
            p = 1.0 if nivel > umbral * 1.5 else 0.0

        if not hablando:
            previo = (previo + [v])[-16:]
            # Hacen falta ~100 ms seguidos de voz para empezar: un golpe suelto no cuenta
            seguidas = seguidas + 1 if (p >= SENSIBILIDAD_VOZ and nivel > umbral) else 0
            if seguidas >= 3:
                hablando, grabado, ultima_voz, silencio = True, list(previo), len(previo), 0
                avisar(True)
                print("  (te escucho...)")
            elif seguidas == 0 and en_espera and en_espera():
                # El robot ha hablado: descarta lo que se haya oído mientras tanto
                mic.vaciar()
                detector.reiniciar()
                previo = []
            continue

        grabado.append(v)
        if p >= umbral_seguir:
            silencio, ultima_voz = 0, len(grabado)
            if turno:               # habías hecho una pausa, pero sigues hablando
                turno.cancelar()
                turno = None
            continue

        silencio += 1
        segundos_silencio = silencio * SEG_VENTANA
        demasiado_largo = len(grabado) * SEG_VENTANA > SEGUNDOS_MAX_FRASE

        if turno is None and (segundos_silencio >= SEGUNDOS_ADELANTAR or demasiado_largo):
            # Recorta el silencio del final (Whisper va más rápido y se inventa menos cosas)
            audio = np.concatenate(grabado[:ultima_voz + 5])
            turno = empezar_turno(audio)
            turno.fin_voz = time.time() - segundos_silencio

        if turno is None:
            continue                # pausa todavía muy corta
        if not turno.texto_listo.is_set():
            if demasiado_largo:
                turno.texto_listo.wait()
            else:
                continue            # sigue escuchando mientras Whisper termina

        if not turno.texto:         # era ruido, tos, un golpe...: a esperar otra vez
            if segundos_silencio >= SEGUNDOS_SILENCIO_FIN or demasiado_largo:
                turno.cancelar()
                turno, hablando, seguidas, previo = None, False, 0, []
                avisar(False)
            continue

        if demasiado_largo or segundos_silencio >= silencio_necesario(turno.texto):
            return turno


def reproducir_en_pc(ruta):
    with wave.open(str(ruta), "rb") as wf:
        datos = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if wf.getnchannels() > 1:
            datos = datos.reshape(-1, wf.getnchannels())
        sd.play(datos, wf.getframerate())
        sd.wait()


def limpiar_texto(texto):
    """Quita del texto de Llama el formato que no se puede leer en voz alta
    (asteriscos, emojis, markdown) y normaliza espacios."""
    texto = re.sub(r"[*_#`>\[\]]", "", texto)
    texto = re.sub(r"[\U00010000-\U0010FFFF]", "", texto)  # emojis
    return re.sub(r"\s+", " ", texto).strip()


# =====================================================================
# Oído
# =====================================================================
def transcribir(whisper, audio, gpu=False):
    if len(audio) < FRECUENCIA * 0.25:
        return ""
    # Sube el volumen si hablas bajito o lejos del micrófono
    pico = float(np.max(np.abs(audio)))
    if 0 < pico < 0.5:
        audio = audio * (0.5 / pico)
    segmentos, _ = whisper.transcribe(
        audio, language="es",
        beam_size=5 if gpu else 2,       # más opciones = entiende mejor (en GPU casi no cuesta)
        temperature=0.0,                 # sin reintentos: siempre igual de rápido
        vad_filter=False,                # ya lo hace Silero al escuchar
        condition_on_previous_text=False,
        initial_prompt=PISTA_WHISPER,
        without_timestamps=True,
    )
    partes = []
    for s in segmentos:
        if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
            continue                     # Whisper no estaba seguro de que fuera voz
        texto = s.text.strip()
        limpio = re.sub(r"[^\w\s.]", "", texto.lower()).strip(" .")
        if (texto and limpio not in ALUCINACIONES_ENTERAS
                and not any(a in texto.lower() for a in ALUCINACIONES)):
            partes.append(texto)
    texto = " ".join(partes).strip()
    if texto.strip(" .,¿?¡!") in ("", PISTA_WHISPER.strip(" .")):
        return ""
    return texto


class Oido:
    """Whisper, con paso automático al procesador si la tarjeta gráfica falla."""

    def __init__(self):
        self.whisper, self.gpu = cargar_whisper()
        self.cerrojo = threading.Lock()

    def transcribir(self, audio):
        try:
            return transcribir(self.whisper, audio, self.gpu)
        except RuntimeError as e:
            with self.cerrojo:
                if self.gpu:
                    print(f"Whisper falla en la tarjeta gráfica ({e}). Paso al procesador.")
                    self.whisper, self.gpu = cargar_whisper(solo_cpu=True)
            return transcribir(self.whisper, audio, self.gpu)


# =====================================================================
# Cerebro: Llama en streaming, frase a frase
# =====================================================================
FIN_FRASE = re.compile(r'[.!?…]+["»”)]*\s')


def generar_frases(cliente, mensajes, cola, cancelado):
    """Lee la respuesta de Llama según se genera y mete cada frase completa en la cola.
    Si se cancela (porque sigues hablando), corta la conexión y Ollama deja de generar."""
    buffer, stream = "", None
    try:
        stream = cliente.chat(
            model=MODELO_LLM, messages=mensajes, stream=True, keep_alive="30m",
            options=OPCIONES_LLM,
        )
        for trozo in stream:
            if cancelado.is_set():
                return
            buffer += trozo["message"]["content"]
            while True:
                m = FIN_FRASE.search(buffer)
                if not m:
                    break
                frase, buffer = buffer[:m.end()], buffer[m.end():]
                frase = limpiar_texto(frase)
                if frase:
                    cola.put(frase)
        resto = limpiar_texto(buffer)
        if resto:
            cola.put(resto)
    except Exception as e:
        if not cancelado.is_set():
            cola.put(e)
    finally:
        if stream is not None and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                pass
        cola.put(None)  # señal de fin


def es_despedida(texto):
    return any(p in texto.lower() for p in PALABRAS_SALIDA)


# =====================================================================
# Repertorio: villancicos, chistes y frases de Rajoy (no pasan por Llama,
# que se los inventa). Se eligen al azar sin repetir hasta agotar la lista.
# =====================================================================
# Cada villancico: (palabras para reconocerlo, título, estrofas). Letras tradicionales.
VILLANCICOS = [
    (("peces", "rio", "beben"), "Los peces en el río", [
        ["La Virgen se está peinando", "entre cortina y cortina,",
         "los cabellos son de oro", "y el peine de plata fina."],
        ["Pero mira cómo beben los peces en el río,", "pero mira cómo beben por ver a Dios nacido.",
         "Beben y beben y vuelven a beber,", "los peces en el río por ver a Dios nacer."],
    ]),
    (("campana",), "Campana sobre campana", [
        ["Campana sobre campana,", "y sobre campana una,",
         "asómate a la ventana,", "verás al Niño en la cuna."],
        ["Belén, campanas de Belén,", "que los ángeles tocan,", "¿qué nuevas me traéis?"],
    ]),
    (("marimorena", "ande", "nochebuena"), "La Marimorena", [
        ["Ande, ande, ande, la Marimorena,", "ande, ande, ande, que es la Nochebuena."],
        ["En el portal de Belén", "hay estrellas, sol y luna,",
         "la Virgen y San José", "y el Niño que está en la cuna."],
        ["Ande, ande, ande, la Marimorena,", "ande, ande, ande, que es la Nochebuena."],
    ]),
    (("burra", "chocolate"), "Hacia Belén va una burra", [
        ["Hacia Belén va una burra, rin, rin,", "yo me remendaba, yo me remendé,",
         "yo me eché un remiendo, yo me lo quité,", "cargada de chocolate."],
        ["María, María, ven acá corriendo,", "que el chocolatillo se lo están comiendo."],
    ]),
    (("borriquito", "arre", "burro"), "Arre borriquito", [
        ["Arre borriquito, arre burro, arre,", "anda más deprisa, que llegamos tarde."],
        ["Arre borriquito, vamos a Belén,", "que mañana es fiesta y al otro también."],
    ]),
    (("noche de paz", "paz"), "Noche de paz", [
        ["Noche de paz, noche de amor,", "todo duerme en derredor."],
        ["Entre los astros que esparcen su luz,", "bella anunciando al niñito Jesús.",
         "Brilla la estrella de paz,", "brilla la estrella de paz."],
    ]),
    # Canción con derechos de autor (Hugo Blanco, 1975): sin letra en el repositorio.
    # Para que la cante, pon una grabación tuya en canciones/ (p. ej. burrito_sabanero.wav).
    (("burrito", "sabanero", "tuqui", "tuki"), "El burrito sabanero", []),
]

# Frases célebres (reales) de Mariano Rajoy. Puedes añadir más.
FRASES_RAJOY = [
    "Es el vecino el que elige al alcalde, y es el alcalde el que quiere que sean los vecinos el alcalde.",
    "Un vaso es un vaso, y un plato es un plato.",
    "It's very difficult todo esto.",
    "Somos sentimientos y tenemos seres humanos.",
    "Los españoles son muy españoles y mucho españoles.",
    "Cuanto peor, mejor para todos, y cuanto peor para todos, mejor. Mejor para mí el suyo, beneficio político.",
    "Haré todo lo que pueda y un poco más de lo que pueda, si es que eso es posible. Y haré todo lo "
    "posible, e incluso lo imposible, si también lo imposible es posible.",
    "Lo que nosotros hemos hecho, cosa que no hizo usted, es engañar a la gente.",
    "Hay que fabricar máquinas que nos permitan seguir fabricando máquinas, porque lo que no va a "
    "hacer nunca una máquina es fabricar máquinas.",
    "Ya sabemos que la cerámica de Talavera no es cosa menor. Dicho de otra forma, es cosa mayor.",
    "Los catalanes hacen cosas.",
    "Exportar es positivo, porque vendes lo que produces.",
    "¡Viva el vino!",
]

CHISTES = [
    ("¿Qué le dice un pez a otro?", "Nada, nada."),
    ("¿Qué hace una abeja en el gimnasio?", "¡Zumba!"),
    ("¿Por qué las focas miran siempre hacia arriba?", "¡Porque ahí están los focos!"),
    ("¿Qué le dice una iguana a su hermana gemela?", "Somos iguanitas."),
    ("¿Cuál es el café más peligroso del mundo?", "El ex preso."),
    ("¿Qué le dice un semáforo a otro?", "No me mires, que me estoy cambiando."),
    ("Mamá, mamá, en el colegio me llaman despistado.", "Niño, que esta no es tu casa."),
    ("¿Qué le dice el número uno al número diez?", "Para ser como yo, tienes que ser sincero."),
    ("¿Cómo se dice pañuelo en japonés?", "Saka moko."),
    ("¿Cómo se despiden los químicos?", "Ácido un placer."),
    ("¿Qué le dice un techo a otro?", "Techo de menos."),
    ("¿Qué hace un perro con un taladro?", "Taladrando."),
    ("¿Qué le dice una impresora a otra?", "¿Esa hoja es tuya o es impresión mía?"),
    ("¿Por qué el libro de matemáticas está triste?", "Porque tiene muchos problemas."),
    ("¿Qué le dice una uva verde a una morada?", "¡Respira, respira!"),
    ("¿Por qué los robots nunca tienen miedo?", "Porque tienen nervios de acero."),
    ("¿Cuál es el colmo de un electricista?",
     "Que su mujer se llame Luz y sus hijos le sigan la corriente."),
    ("¿Qué le dice una pared a otra?", "Nos vemos en la esquina."),
    ("Camarero, este filete tiene muchos nervios.", "Normal, es la primera vez que se lo comen."),
    ("¿Qué le dice el cero al ocho?", "¡Bonito cinturón!"),
    ("¿Cuál es el animal más antiguo?", "La cebra, porque está en blanco y negro."),
    ("¿Por qué el esqueleto no fue a la fiesta?", "Porque no tenía cuerpo para ir."),
]

# Si pones grabaciones .wav en esta carpeta (por ejemplo "los_peces_en_el_rio.wav"),
# las usa en vez de cantar con la voz sintética. El nombre del archivo sirve para elegirlas.
CARPETA_CANCIONES = CARPETA / "canciones"

PIDE_CANCION = re.compile(r"\bcant(a|ar|ame|as|e|es|ale|anos|arme|arnos|arias|aras)\b|villancico|cancion")
PIDE_CHISTE = re.compile(r"chiste|algo gracioso|algo divertido|hazme reir|hacerme reir|me hagas reir")
PIDE_RAJOY = re.compile(r"\bra(j|h|ll|y)o(y|i)s?\b|\bmariano\b")   # Whisper a veces escribe "Rahoy"
PIDE_OTRO = re.compile(r"^(y |venga |vale |pues )?(otro|otra|uno mas|una mas|mas|sigue|otra vez|repite)\b")
RESPUESTA_SI = re.compile(r"^(pues |bueno |vale |venga )?(si|vale|venga|claro|dale|ok|okay|va|por favor|vamos)\b")
# "cántame EL tamborilero", "el villancico DE los peces": pides uno concreto
# (si dices "cántame UN villancico" o "cántame ALGO", vale cualquiera)
PIDE_UNO_CONCRETO = re.compile(r"\b(cant\w*|villancico|cancion)\s+(el|la|los|las|de|del)\s+\w{3,}")
# Palabras del título que no sirven para distinguir un villancico de otro
PALABRAS_COMUNES_TITULO = {"el", "la", "los", "las", "en", "de", "del", "una", "un", "va", "sobre", "hacia"}
# "¿Quién soy?", "¿me conoces?", "¿sabes cómo me llamo?"... (ya sin tildes ni signos)
PIDE_QUIEN_SOY = re.compile(r"\bquien soy\b|\bme (conoces|reconoces)\b|\bcomo me llamo\b"
                            r"|\bsabes mi nombre\b|\bquien (es|esta) (delante|aqui)\b")
PUNTOS_SEGURO = 5   # con esta puntuación basta decir el título, sin "cántame"


def _parecidas(a, b):
    """Dos palabras casi iguales (Whisper a veces se come o cambia una letra)."""
    import difflib
    return a == b or (len(a) > 3 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def puntuar_villancico(texto, villancico):
    """Cuánto se parece lo que dices a ese villancico (0 = nada)."""
    claves, titulo, _ = villancico
    t = normalizar(texto)
    palabras = t.split()
    puntos = 0
    if normalizar(titulo).replace(" ", "") in t.replace(" ", ""):
        puntos += 5                                     # has dicho el título entero
    for clave in claves:
        if f" {clave} " in f" {t} ":
            puntos += 2
    for p in normalizar(titulo).split():
        if p not in PALABRAS_COMUNES_TITULO and any(_parecidas(p, q) for q in palabras):
            puntos += 1
    return puntos


def buscar_villancico(texto):
    """El villancico que más se parece a lo que dices y su puntuación, o (None, 0)."""
    mejor, puntos = None, 0
    for v in VILLANCICOS:
        p = puntuar_villancico(texto, v)
        if p > puntos:
            mejor, puntos = v, p
    return (mejor, puntos) if puntos >= 2 else (None, 0)


def normalizar(texto):
    """Minúsculas y sin tildes ni signos, para reconocer lo que pides."""
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^a-zñ0-9 ]", " ", t).split())


class Repertorio:
    """Decide si lo que dices es una petición de canción, chiste o frase de Rajoy,
    y prepara los pasos. Baraja cada lista para no repetir hasta haberlo usado todo."""

    def __init__(self):
        self.chistes = []
        self.frases_rajoy = []
        self.villancicos = []
        self.ultimo = None          # "chiste", "cancion" o "rajoy": para entender "otro" / "otra"
        self.ofrecido = None        # lo que el robot acaba de ofrecer ("¿te cuento un chiste?")
        self.guia = GuiaGrado()     # preguntas sobre el Grado en Robótica (asignaturas, profesores)

    def _siguiente(self, lista, origen):
        """Devuelve el siguiente elemento barajado sin repetir hasta agotar la lista."""
        if not lista:
            lista.extend(random.sample(origen, len(origen)))
        return lista.pop()

    def que_pide(self, texto):
        t = normalizar(texto)
        if PIDE_RAJOY.search(t):
            return "rajoy"
        if PIDE_CHISTE.search(t):
            return "chiste"
        if PIDE_CANCION.search(t):
            return "cancion"
        # Solo el título ("los peces en el río"), o justo después de cantar ("sí, el del burrito")
        _, puntos = buscar_villancico(t)
        if puntos >= PUNTOS_SEGURO or (puntos and self.ultimo == "cancion"):
            return "cancion"
        if self.ultimo and len(t.split()) <= 4 and PIDE_OTRO.search(t):
            return self.ultimo
        if self.ofrecido and len(t.split()) <= 5 and RESPUESTA_SI.search(t):
            return self.ofrecido
        return None

    def disponibles(self):
        """Villancicos que puede cantar (con letra o con grabación en canciones/)."""
        return [v for v in VILLANCICOS if v[2] or self.grabacion(v)]

    def elegir_villancico(self, texto):
        """El que pides; si no pides ninguno, uno al azar; None si pides uno que no se sabe."""
        pedido, _ = buscar_villancico(texto)
        if pedido:
            return pedido
        if PIDE_UNO_CONCRETO.search(normalizar(texto)):
            return None
        return self._siguiente(self.villancicos, self.disponibles())

    def elegir_frase_rajoy(self):
        return self._siguiente(self.frases_rajoy, FRASES_RAJOY)

    def elegir_chiste(self):
        return self._siguiente(self.chistes, CHISTES)

    def grabacion(self, villancico):
        """Busca en canciones/ una grabación .wav de ese villancico (por el nombre del archivo)."""
        if not CARPETA_CANCIONES.is_dir():
            return None
        for a in sorted(CARPETA_CANCIONES.glob("*.wav")):
            nombre = f' {normalizar(a.stem.replace("_", " ").replace("-", " "))} '
            if any(f" {clave} " in nombre for clave in villancico[0]) or normalizar(villancico[1]) in nombre:
                return a
        return None


# =====================================================================
# Guía del Grado en Robótica (2ª edición) de la USC, campus de Lugo.
# Contesta SIN pasar por Llama (que se inventaría nombres): quién da cada asignatura,
# su curso y cuatrimestre, el correo del profesor, las asignaturas de cada curso,
# las optativas, qué asignaturas da un profesor y de qué va el grado.
# Datos: web del grado y guías docentes 2026-2027 de la USC.
#   https://www.usc.gal/es/estudios/grados/ingenieria-arquitectura/grado-robotica-2a-edicion
# Para actualizar un profesor, cambia PROFESORES y la lista "profes" de su asignatura.
# =====================================================================
EYC = "Electrónica y Computación"
AREA_IA = "Ciencia de la Computación e Inteligencia Artificial"

PROFESORES = {
    "Patricia Eva Tato Sánchez del Valle": {
        "correo": "patricia.tato@usc.es", "depto": "Ingeniería Agroforestal",
        "alias": ("patricia tato", "tato", "patricia eva", "sanchez del valle")},
    "Efrén Arias Jordán": {
        "correo": "efren.arias@usc.es", "depto": EYC,
        "alias": ("efren", "efren arias", "arias jordan")},
    "Miguel Ernesto Vázquez Méndez": {
        "correo": "miguelernesto.vazquez@usc.es", "depto": "Matemática Aplicada",
        "alias": ("miguel ernesto", "vazquez mendez", "ernesto vazquez")},
    "Juan Bosco Ferreiro Darriba": {
        "correo": None, "depto": "Matemática Aplicada",
        "alias": ("juan bosco", "ferreiro darriba", "bosco ferreiro")},
    "Duarte": {
        "correo": None, "depto": "Matemática Aplicada",
        "alias": ("duarte",)},
    "Daniel Alfonso Castro Pereiro": {
        "correo": "daniel.castro@usc.es", "depto": EYC,
        "alias": ("daniel castro", "castro pereiro", "daniel alfonso")},
    "Roberto Iglesias Rodríguez": {
        "correo": "roberto.iglesias.rodriguez@usc.es", "depto": EYC,
        "alias": ("roberto iglesias", "iglesias")},
    "Daniel Nagy": {
        "correo": "daniel.nagy@usc.es", "depto": EYC,
        "alias": ("daniel nagy", "nagy", "nagi")},
    "Óscar García Lorenzo": {
        "correo": "oscar.garcia@usc.es", "depto": EYC,
        "alias": ("oscar garcia", "garcia lorenzo")},
    "Miguel Yermo García": {
        "correo": "miguel.yermo@usc.es", "depto": EYC,
        "alias": ("miguel yermo", "yermo", "llermo")},
    # Sin departamento ni correo confirmados: depto None = no se dice
    "Francisco Javier García Polo": {
        "correo": None, "depto": None,
        "alias": ("garcia polo", "francisco javier garcia", "javier garcia polo")},
    "Juan Antonio Corrales Ramón": {
        "correo": None, "depto": None,
        "alias": ("juan antonio corrales", "corrales ramon", "corrales")},
    "Xosé Ramón Fernández Vidal": {
        "correo": None, "depto": None,
        "alias": ("xose ramon", "jose ramon fernandez", "fernandez vidal")},
    "Iñaki Rañó Noal": {
        "correo": None, "depto": None,
        "alias": ("inaki", "rano noal", "inaki rano")},
    "Marcos Boullón Magán": {
        "correo": None, "depto": None,
        "alias": ("marcos boullon", "boullon", "bouyon", "boullon magan")},
    "Francisco Manuel Marey": {
        "correo": None, "depto": None,
        "alias": ("marey", "francisco marey", "francisco manuel marey")},
}

NOTA_SIN_PROFESOR = "En la guía docente del curso veintiséis veintisiete todavía no aparece el nombre del profesor."


def _asig(nombre, curso, cuatri, depto=None, profes=(), area=None, nota=None, alias=(),
          optativa=False, antes=()):
    return {"nombre": nombre, "curso": curso, "cuatri": cuatri, "depto": depto,
            "profes": tuple(profes), "area": area, "nota": nota, "optativa": optativa,
            "antes": tuple(antes),
            "alias": tuple(dict.fromkeys((normalizar(nombre),) + tuple(alias)))}


ASIGNATURAS = [
    # ---- Primer curso ----
    _asig("CAD: Expresión gráfica normalizada", 1, 1, "Ingeniería Agroforestal",
          ["Patricia Eva Tato Sánchez del Valle"],
          alias=("cad", "expresion grafica", "grafica normalizada", "dibujo tecnico")),
    _asig("Fundamentos de programación", 1, 1, EYC, ["Efrén Arias Jordán"],
          alias=("programacion",)),
    _asig("Matemáticas I", 1, 1, "Matemática Aplicada", ["Miguel Ernesto Vázquez Méndez"],
          alias=("matematicas i",)),
    _asig("Matemáticas II", 1, 1, "Matemática Aplicada", antes=["Juan Bosco Ferreiro Darriba"],
          nota="En cursos anteriores la coordinaba Juan Bosco Ferreiro Darriba, pero en la guía "
               "del curso veintiséis veintisiete todavía no aparece el profesor.",
          alias=("matematicas ii",)),
    _asig("Física I", 1, 1, "Física Aplicada", alias=("fisica i",)),
    _asig("Física II", 1, 2, "Física Aplicada", alias=("fisica ii",)),
    _asig("Algorítmica y estructuras de datos", 1, 2, EYC, ["Efrén Arias Jordán"],
          alias=("algoritmica", "estructuras de datos", "estructura de datos", "algoritmos")),
    _asig("Electrónica digital", 1, 2, EYC, area="Electrónica"),
    _asig("Estadística", 1, 2, "Estadística, Análisis Matemático y Optimización"),
    _asig("Proyectos integrados I", 1, 2, EYC, area=AREA_IA, alias=("proyectos integrados i",)),
    # ---- Segundo curso ----
    _asig("Matemáticas III", 2, 1, "Matemática Aplicada", ["Duarte"],
          alias=("matematicas iii",)),
    _asig("Fundamentos de automática", 2, 1, EYC, area="Electrónica", alias=("automatica",)),
    _asig("Mecanismos y sensores", 2, 1, "Ingeniería Agroforestal",
          alias=("mecanismos", "sensores")),
    _asig("Plataformas software en robótica", 2, 1, EYC, ["Daniel Alfonso Castro Pereiro"],
          alias=("plataformas software", "plataformas de software", "plataforma software")),
    _asig("Tecnología eléctrica", 2, 1, EYC, area="Electrónica"),
    _asig("Automatización", 2, 2, EYC, area="Electrónica"),
    _asig("Percepción y procesado de señales", 2, 2, EYC, area="Lenguajes y Sistemas Informáticos",
          alias=("percepcion", "procesado de senales", "procesamiento de senales", "senales")),
    _asig("Proyectos integrados II", 2, 2, EYC, ["Roberto Iglesias Rodríguez"],
          alias=("proyectos integrados ii",)),
    _asig("Sistemas empotrados", 2, 2, EYC,
          alias=("empotrados", "sistemas embebidos", "embebidos")),
    _asig("Teoría de control", 2, 2, EYC, ["Daniel Nagy"], alias=("control",)),
    # ---- Tercer curso ----
    _asig("Agentes inteligentes", 3, 1, EYC, ["Francisco Javier García Polo"]),
    _asig("Redes y comunicaciones", 3, 1, EYC, ["Óscar García Lorenzo", "Miguel Yermo García"],
          alias=("redes", "comunicaciones")),
    _asig("Robótica industrial", 3, 1, EYC, ["Juan Antonio Corrales Ramón"]),
    _asig("Visión artificial", 3, 1, EYC, ["Xosé Ramón Fernández Vidal"], area=AREA_IA,
          alias=("vision por computador", "vision por ordenador")),
    _asig("Aprendizaje automático", 3, 2, EYC, area=AREA_IA, alias=("machine learning",)),
    _asig("Computación distribuida para sistemas multirrobot", 3, 2, EYC, area=AREA_IA,
          alias=("computacion distribuida", "multirrobot", "multi robot", "sistemas multirrobot")),
    _asig("Robótica adaptativa", 3, 2, EYC, ["Roberto Iglesias Rodríguez"]),
    # ---- Cuarto curso ----
    _asig("Robótica aérea", 4, 1, EYC, ["Roberto Iglesias Rodríguez", "Iñaki Rañó Noal", "Francisco Javier García Polo"]),
    _asig("Robótica de servicios", 4, 1, EYC, ["Marcos Boullón Magán"], area=AREA_IA, alias=("robotica de servicio",)),
    _asig("Robótica móvil", 4, 1, EYC, area=AREA_IA),
    _asig("Proyectos integrados III", 4, 2, profes=["Francisco Manuel Marey"],
          alias=("proyectos integrados iii",)),
    _asig("Prácticas externas", 4, 2,
          nota="Son doce créditos en empresas con convenio con la universidad.",
          alias=("practicas en empresa", "practicas en empresas", "practicas")),
    _asig("Trabajo fin de grado", 4, 2,
          nota="Son doce créditos y se puede presentar cuando ya has aprobado doscientos "
               "veintiocho créditos.",
          alias=("trabajo de fin de grado", "tfg")),
    # ---- Optativas (30 créditos) ----
    _asig("Economía del sistema agroalimentario y forestal", None, 1, optativa=True,
          alias=("economia",)),
    _asig("Fundamentos de emprendimiento y gestión empresarial", None, 1, optativa=True,
          alias=("emprendimiento", "gestion empresarial")),
    _asig("Interacción persona-robot", None, 1, optativa=True,
          nota="Es justo lo que estamos haciendo tú y yo ahora mismo.",
          alias=("interaccion persona robot", "interaccion humano robot", "interaccion")),
    _asig("Electrónica industrial", None, 1, optativa=True),
    _asig("Agricultura inteligente", None, 1, optativa=True),
    _asig("Plataformas robotizadas de uso agroforestal", None, 1, optativa=True,
          alias=("plataformas robotizadas",)),
    _asig("Calidad y pruebas en robótica", None, 1, optativa=True, alias=("calidad y pruebas",)),
    _asig("Servicios web de sensores", None, 1, optativa=True, alias=("servicios web",)),
    _asig("Simulación gráfica con CAD de sistemas robotizados", None, 1, "Ingeniería Agroforestal",
          ["Patricia Eva Tato Sánchez del Valle"], optativa=True,
          alias=("simulacion grafica", "simulacion con cad", "simulacion")),
    _asig("Robótica aplicada al medio forestal y natural", None, 2, optativa=True,
          alias=("medio forestal", "robotica forestal")),
    _asig("Smart water", None, 2, optativa=True),
    _asig("Teledetección mediante drones y satélites", None, 2, optativa=True,
          alias=("teledeteccion", "drones", "satelites")),
    _asig("Visión artificial avanzada", None, 2, optativa=True),
    _asig("Agentes conversacionales", None, 2, optativa=True,
          nota="Trata de robots y programas que conversan, como yo."),
    _asig("Gestión de datos para robótica", None, 2, optativa=True, alias=("gestion de datos",)),
    _asig("Tecnología y resistencia de materiales", None, 2, optativa=True,
          alias=("resistencia de materiales", "materiales")),
    _asig("Dispositivos y ecosistemas robotizados", None, None, optativa=True,
          alias=("dispositivos y ecosistemas", "ecosistemas robotizados")),
]
ASIGNATURA_POR_NOMBRE = {a["nombre"]: a for a in ASIGNATURAS}

# Si dices solo "matemáticas", "física" o "proyectos integrados", contesta por todas
GRUPOS_ASIGNATURAS = {
    "matematicas": ("matemáticas", ["Matemáticas I", "Matemáticas II", "Matemáticas III"]),
    "fisica": ("física", ["Física I", "Física II"]),
    "proyectos integrados": ("proyectos integrados", ["Proyectos integrados I", "Proyectos integrados II",
                                                      "Proyectos integrados III"]),
}

ORDINAL = {1: "primer", 2: "segundo", 3: "tercer", 4: "cuarto"}
ORDINAL_SOLO = {1: "primero", 2: "segundo", 3: "tercero", 4: "cuarto"}
CUATRI = {1: "primer cuatrimestre", 2: "segundo cuatrimestre"}

# Datos generales del grado: (expresión que lo pide, frases que se dicen)
DATOS_GRADO = [
    (r"salidas|en que (puedo|se puede|podre) trabajar|de que (se )?trabaja|empleo|futuro|trabajo de",
     ["Sus salidas son la robotización de procesos productivos, tanto en la industria como en los servicios.",
      "El título pone el acento en automatizar a medida para cada empresa y en mantener esa maquinaria "
      "a largo plazo."]),
    (r"plazas|nota|corte",
     ["Hay cincuenta plazas de nuevo ingreso.",
      "La nota media de acceso fue de ocho con noventa y dos en el curso veinticuatro veinticinco, "
      "y de nueve con veintiséis el año anterior."]),
    (r"donde|campus|lugo|escuela|centro|facultad",
     ["Se estudia en el campus de Lugo, en la Escuela Politécnica Superior de Ingeniería "
      "de la Universidad de Santiago de Compostela. Es presencial."]),
    (r"creditos|cuantos anos|cuanto dura|duracion|cuantos cursos",
     ["Son cuatro años, ocho cuatrimestres, y doscientos cuarenta créditos.",
      "Sesenta de formación básica, ciento veintiséis obligatorios, treinta optativos, "
      "doce de prácticas en empresa y doce del trabajo fin de grado."]),
    (r"coordina|director|decano|responsable",
     ["El coordinador del grado es Roberto Iglesias Rodríguez.",
      "Y el director de la escuela es Carlos Amiama Ares."]),
    (r"mencion|agro",
     ["Hay una mención opcional en Agro-Robótica.",
      "Para tenerla cursas treinta créditos de optativas de la mención y haces las prácticas y el "
      "trabajo fin de grado sobre robótica agrícola o forestal. La idea es modernizar el sector "
      "primario gallego."]),
    (r"idioma|gallego|castellano|espanol|ingles",
     ["Las clases son en castellano y en gallego."]),
    (r"acceso|como (entro|se entra|accedo|se accede)|requisitos|bachillerato|ciclo|selectividad|pau|abau",
     ["Lo recomendado es venir del bachillerato de Ciencias y Tecnología o de un ciclo superior de "
      "electrónica o automatización.",
      "Se puede entrar por la prueba de acceso a la universidad, por formación profesional superior "
      "o por las pruebas para mayores de veinticinco, cuarenta y cuarenta y cinco años."]),
    (r"erasmus|sicue|movilidad|intercambio|extranjero",
     ["Tiene intercambios SICUE, Erasmus y programas con universidades de América Latina y de "
      "habla inglesa."]),
    (r"tiempo parcial|matricula",
     ["En primero hay que matricularse a tiempo completo, sesenta créditos.",
      "Hasta un quince por ciento del alumnado puede estudiar a tiempo parcial, con treinta créditos."]),
]

RESUMEN_GRADO = [
    ("El grado en Robótica de la Universidad de Santiago se estudia en el campus de Lugo, "
     "en la Escuela Politécnica Superior de Ingeniería.", "Smile"),
    ("Son cuatro años y doscientos cuarenta créditos, con cincuenta plazas, en castellano y gallego.", "Nod"),
    ("Forma profesionales de la robótica, la automática, las comunicaciones, la inteligencia "
     "computacional y los sistemas sensoriales, con una base teórica sólida y mucha tecnología nueva.",
     "BrowRaise"),
    ("Tiene prácticas en empresa, un trabajo fin de grado y una mención opcional en Agro-Robótica. "
     "El coordinador es Roberto Iglesias.", "Nod"),
    ("¿Quieres saber las asignaturas de algún curso, o quién da alguna asignatura?", "Smile"),
]

# Lo mismo, resumido, para que Llama no se invente datos si le preguntas otra cosa del grado
RESUMEN_GRADO_LLM = (
    "Datos reales del Grado en Robótica de la Universidad de Santiago de Compostela (no inventes "
    "otros; si no sabes algo, dilo y recomienda mirar la web de la USC): se estudia en el campus "
    "de Lugo, en la Escuela Politécnica Superior de Ingeniería; 4 años, 240 créditos, 50 plazas, "
    "en castellano y gallego; coordinador Roberto Iglesias Rodríguez; forma en robótica, "
    "automática, comunicaciones, inteligencia computacional y sistemas sensoriales; prácticas en "
    "empresa (12 créditos), trabajo fin de grado (12 créditos) y mención opcional en Agro-Robótica.")

CONTEXTO_GRADO = re.compile(r"\b(grado|carrera|robotica|asignaturas?|materias?|profesor(a|es|as)?|"
                            r"profes?|usc|universidad|facultad)\b")
PIDE_RESUMEN_GRADO = re.compile(r"de que (va|trata)|que es|que se (estudia|aprende|hace|da)|hablame|"
                                r"cuentame|informacion|en que consiste|resumen|explicame|como es")
PIDE_PROFE = re.compile(r"\b(quien|quienes|profe|profes|profesor|profesora|profesores|docente|"
                        r"imparte|imparten|ensena|da|dan|correo|email|mail|contactar|departamento|"
                        r"curso|cuatrimestre|semestre|cuando|asignatura|materia|que es|de que va)\b")
PIDE_ASIGNATURAS_DE = re.compile(r"\b(da|dan|imparte|imparten|ensena|asignaturas?|clases?|quien es|"
                                 r"materias?|profesor|profesora)\b")
PIDE_CORREO = re.compile(r"\b(correo|email|mail|e mail|contactar|escribir|direccion)\b")
PIDE_LISTA_CURSO = re.compile(r"\b(asignaturas?|materias?|que hay|que se (da|dan|estudia|ve|ven)|"
                              r"que tiene|que toca|que tengo|cuales)\b")
PIDE_PROFESORADO = re.compile(r"\b(que|cuales|quienes) (son )?(los )?(profesores|profes)\b|profesorado")
ORDINAL_CURSO = re.compile(r"\b(primer|primero|1|segundo|2|tercer|tercero|3|cuarto|4|ultimo)\b"
                           r"(?! (cuatrimestre|semestre))")
NUMERO_CURSO = {"primer": 1, "primero": 1, "1": 1, "segundo": 2, "2": 2, "tercer": 3, "tercero": 3,
                "3": 3, "cuarto": 4, "4": 4, "ultimo": 4}


def _norm_grado(texto):
    """normalizar() + unifica "matemáticas 1 / uno / I" -> "matematicas i", etc."""
    t = normalizar(texto)
    t = re.sub(r"\bmatematica\b", "matematicas", t)
    t = re.sub(r"\bproyectos? integrados?\b", "proyectos integrados", t)
    for romano, formas in (("iii", "3|tres|iii|tercera|tercero"), ("ii", "2|dos|ii|segunda|segundo"),
                           ("i", "1|uno|una|i|primera|primero")):
        t = re.sub(rf"\b(matematicas|fisica|proyectos integrados) ({formas})\b", rf"\1 {romano}", t)
    return t


def _y(cosas):
    """['a', 'b', 'c'] -> 'a, b y c'"""
    cosas = list(cosas)
    return ", ".join(cosas[:-1]) + f" y {cosas[-1]}" if len(cosas) > 1 else "".join(cosas)


def correo_hablado(correo):
    """'efren.arias@usc.es' -> 'efren punto arias arroba u ese ce punto es' (para decirlo en voz alta)."""
    usuario, dominio = correo.split("@")
    dominio = dominio.replace("usc.", "u ese ce.")
    return f"{usuario.replace('.', ' punto ')} arroba {dominio.replace('.', ' punto ')}"


def para_voz(frase):
    """Números romanos y dos puntos de los títulos, como se dicen en voz alta."""
    frase = re.sub(r"\bIII\b", "tres", frase)
    frase = re.sub(r"\bII\b", "dos", frase)
    frase = re.sub(r"\bI\b", "uno", frase)
    return frase.replace(": ", ", ")


class GuiaGrado:
    """Contesta preguntas sobre el Grado en Robótica con los datos de arriba.
    responder(texto) devuelve una lista de (frase, gesto) o None si no va de esto."""

    def __init__(self):
        self.en_tema = False            # se acaba de hablar del grado: valen preguntas cortas
        self.ultimos_profes = []        # para "¿y su correo?"
        self.ofrece_correo = False      # el robot ha preguntado "¿quieres su correo?"

    def olvidar_tema(self):
        self.en_tema, self.ofrece_correo = False, False

    def habla_del_grado(self, texto):
        return self.en_tema or bool(CONTEXTO_GRADO.search(normalizar(texto)))

    # ---------- búsquedas ----------
    @staticmethod
    def buscar_asignatura(t):
        """La asignatura (o grupo) cuyo nombre aparece en el texto; gana el nombre más largo."""
        mejor, largo = None, 0
        for a in ASIGNATURAS:
            for alias in a["alias"]:
                if len(alias) > largo and f" {alias} " in f" {t} ":
                    mejor, largo = a, len(alias)
        for clave, (titulo, miembros) in GRUPOS_ASIGNATURAS.items():
            if len(clave) > largo and f" {clave} " in f" {t} ":
                mejor, largo = {"grupo": titulo, "miembros": miembros}, len(clave)
        return mejor

    @staticmethod
    def buscar_profesor(t):
        palabras = t.split()
        for nombre, datos in PROFESORES.items():
            for alias in datos["alias"]:
                partes = alias.split()
                if len(partes) == 1:
                    if alias in palabras:
                        return nombre
                elif all(any(_parecidas(p, q) for q in palabras) for p in partes):
                    return nombre
        return None

    # ---------- respuestas ----------
    def _correos(self, profes):
        frases = []
        for p in profes:
            correo = PROFESORES[p]["correo"]
            if correo:
                print(f"  [Correo de {p}: {correo}]")
                frases.append((f"El correo de {p} es {correo_hablado(correo)}.", "Nod"))
            else:
                frases.append((f"No tengo el correo de {p}; lo encontrarás en el directorio de la USC.",
                               "Thoughtful"))
        return frases

    def _asignatura(self, a, pide_correo):
        frases = []
        if a["optativa"]:
            cuando = f"una optativa del {CUATRI[a['cuatri']]}" if a["cuatri"] else "una optativa"
            frases.append((f"{a['nombre']} es {cuando}.", "Nod"))
        else:
            frases.append((f"{a['nombre']} es de {ORDINAL[a['curso']]} curso, en el "
                           f"{CUATRI[a['cuatri']]}.", "Nod"))
        profes = a["profes"]
        if profes:
            verbo = "La imparte" if len(profes) == 1 else "La imparten"
            depto = f", del Departamento de {a['depto']}" if a["depto"] else ""
            frases.append((f"{verbo} {_y(profes)}{depto}.", "Smile"))
        elif a["depto"]:
            area = f", en el área de {a['area']}" if a["area"] else ""
            frases.append((f"Depende del Departamento de {a['depto']}{area}.", "Thoughtful"))
        if a["nota"]:
            frases.append((a["nota"], "Thoughtful"))
        elif not profes and not a["optativa"]:
            frases.append((NOTA_SIN_PROFESOR, "Thoughtful"))
        elif not profes:
            frases.append(("No tengo el nombre de quién la imparte.", "Thoughtful"))

        self.ultimos_profes = list(profes or a["antes"])
        self.ofrece_correo = False
        if pide_correo and self.ultimos_profes:
            frases += self._correos(self.ultimos_profes)
        elif any(PROFESORES[p]["correo"] for p in profes):
            frases.append(("¿Quieres su correo?" if len(profes) == 1 else "¿Quieres sus correos?", "BrowRaise"))
            self.ofrece_correo = True
        return frases

    def _grupo(self, grupo):
        miembros = [ASIGNATURA_POR_NOMBRE[n] for n in grupo["miembros"]]
        donde = _y(f"{m['nombre']} en {ORDINAL_SOLO[m['curso']]}" for m in miembros)
        frases = [(f"Hay {len(miembros)} asignaturas de {grupo['grupo']}: {donde}.", "Nod")]
        for m in miembros:
            if m["profes"]:
                frases.append((f"{m['nombre']} la da {_y(m['profes'])}.", "Smile"))
        frases.append(("¿De cuál quieres saber más?", "BrowRaise"))
        self.ultimos_profes = [p for m in miembros for p in m["profes"]]
        return frases

    def _profesor(self, p, pide_correo):
        datos = PROFESORES[p]
        suyas = [a["nombre"] for a in ASIGNATURAS if p in a["profes"]]
        antes = [a["nombre"] for a in ASIGNATURAS if p in a["antes"]]
        frases = []
        if suyas:
            depto = f", del Departamento de {datos['depto']}," if datos["depto"] else ""
            frases.append((f"{p}{depto} da {_y(suyas)}.", "Smile"))
        if antes:
            frases.append((f"{p} coordinaba {_y(antes)} en cursos anteriores.", "Nod"))
        if p == "Roberto Iglesias Rodríguez":
            frases.append(("Además es el coordinador del grado.", "BrowRaise"))
        self.ultimos_profes, self.ofrece_correo = [p], False
        if pide_correo:
            frases += self._correos([p])
        elif datos["correo"]:
            frases.append(("¿Quieres su correo?", "BrowRaise"))
            self.ofrece_correo = True
        return frases

    @staticmethod
    def _curso(n):
        asigs = [a for a in ASIGNATURAS if a["curso"] == n]
        frases = [(f"En {ORDINAL_SOLO[n]} hay {len(asigs)} asignaturas.", "Nod")]
        for c in (1, 2):
            nombres = [a["nombre"] for a in asigs if a["cuatri"] == c]
            if nombres:
                frases.append((f"En el {CUATRI[c]}: {_y(nombres)}.", "Nod"))
        frases.append(("Pregúntame por cualquiera y te digo quién la da.", "Smile"))
        return frases

    @staticmethod
    def _optativas():
        frases = [("Hay que cursar treinta créditos de optativas.", "Nod")]
        for c, cuando in ((1, "En el primer cuatrimestre"), (2, "En el segundo")):
            nombres = [a["nombre"] for a in ASIGNATURAS if a["optativa"] and a["cuatri"] == c]
            frases.append((f"{cuando}: {_y(nombres)}.", "Nod"))
        frases.append(("Y también Dispositivos y ecosistemas robotizados. Mi favorita es Interacción "
                       "persona-robot, claro.", "Wink"))
        return frases

    @staticmethod
    def _profesorado():
        nombres = list(PROFESORES)
        return [(f"Tengo apuntados a estos profesores: {_y(nombres)}.", "Nod"),
                ("Pregúntame por cualquiera y te digo qué asignaturas da.", "Smile")]

    # ---------- decisión ----------
    def responder(self, texto):
        t = _norm_grado(texto)
        palabras = t.split()
        corta = len(palabras) <= 6
        contexto = self.en_tema or bool(CONTEXTO_GRADO.search(t))
        pide_correo = bool(PIDE_CORREO.search(t))
        frases = None

        if self.ofrece_correo and len(palabras) <= 5 and RESPUESTA_SI.search(t):
            frases = self._correos(self.ultimos_profes)
            self.ofrece_correo = False
        elif re.search(r"\boptativas?\b", t):
            frases = self._optativas()
        elif contexto and PIDE_PROFESORADO.search(t):
            frases = self._profesorado()
        else:
            asignatura = self.buscar_asignatura(t)
            profesor = None if asignatura else self.buscar_profesor(t)
            curso = ORDINAL_CURSO.search(t)
            if asignatura and (PIDE_PROFE.search(t) or self.en_tema or corta):
                frases = (self._grupo(asignatura) if "grupo" in asignatura
                          else self._asignatura(asignatura, pide_correo))
            elif profesor and (PIDE_ASIGNATURAS_DE.search(t) or pide_correo or self.en_tema or corta):
                frases = self._profesor(profesor, pide_correo)
            elif curso and (PIDE_LISTA_CURSO.search(t) or (self.en_tema and corta)):
                frases = self._curso(NUMERO_CURSO[curso.group(1)])
            elif pide_correo and self.en_tema and self.ultimos_profes:
                frases = self._correos(self.ultimos_profes)
            elif re.search(r"\b(grado|carrera)\b", t) and PIDE_RESUMEN_GRADO.search(t) or \
                    re.search(r"\b(de que va|que es|que se estudia en|hablame de|cuentame algo de) robotica\b", t):
                frases = list(RESUMEN_GRADO)
            elif contexto:
                for patron, lista in DATOS_GRADO:
                    if re.search(patron, t):
                        frases = [(f, "Nod") for f in lista]
                        break
                if frases is None and re.search(r"\b(asignaturas?|materias?)\b", t) and \
                        re.search(r"\b(grado|carrera|robotica|tiene|hay)\b", t):
                    frases = [("Son cuatro cursos. Primero y segundo tienen diez asignaturas cada uno; "
                               "tercero, siete; y cuarto, robótica aérea, móvil y de servicios, "
                               "proyectos, prácticas y el trabajo fin de grado. Además hay optativas.", "Nod"),
                              ("¿De qué curso quieres la lista?", "BrowRaise")]

        if not frases:
            return None
        self.en_tema = True
        return [(para_voz(f), g) for f, g in frases]


class Turno:
    """Todo lo que se prepara en cuanto haces una pausa, en segundo plano:
         transcribir -> Llama escribe frases -> se genera el audio de cada frase
    Si sigues hablando se cancela. Si no, cuando se acaba la pausa la respuesta ya está empezada."""

    def __init__(self, audio, oido, cliente, historial, hablante, repertorio, contexto="",
                 vision=None):
        self.contexto = contexto    # lo que la cámara ve en tu cara (de la matriz de emociones)
        self.vision = vision        # para contestar "¿quién soy?" con el reconocimiento de caras
        self.audio, self.oido, self.cliente = audio, oido, cliente
        self.historial, self.hablante, self.repertorio = historial, hablante, repertorio
        self.especial = None        # "chiste", "cancion" o "rajoy" si no es una respuesta de Llama
        self.texto, self.segundos_whisper, self.fin_voz = "", 0.0, time.time()
        self.cancelado = threading.Event()
        self.texto_listo = threading.Event()
        self.cola_audio = queue.Queue()
        threading.Thread(target=self._trabajar, daemon=True).start()

    def cancelar(self):
        self.cancelado.set()

    def _trabajar(self):
        self._transcribir()
        if self._debe_abortar():
            self.cola_audio.put(None)
            return

        if PIDE_QUIEN_SOY.search(normalizar(self.texto)):
            self.especial = "quien"
            try:
                self._quien_soy()
            except Exception as e:
                self.cola_audio.put(e)
            self.cola_audio.put(None)
            return

        if self._responder_grado():
            return

        tipo = self.repertorio.que_pide(self.texto)
        if tipo:
            self.especial = tipo
            self._responder_especial(tipo)
            return

        self._responder_con_llama()

    def _responder_grado(self):
        """Asignaturas, profesores y datos del Grado en Robótica (sin Llama). True si contesta."""
        try:
            frases = self.repertorio.guia.responder(self.texto)
        except Exception as e:
            print(f"Error en la guía del grado: {e}")
            return False
        if not frases:
            return False
        self.especial = "grado"
        try:
            for frase, gesto in frases:
                self._paso(frase, gesto=gesto)
        except Exception as e:
            self.cola_audio.put(e)
        self.cola_audio.put(None)
        return True

    def _transcribir(self):
        t = time.time()
        try:
            self.texto = self.oido.transcribir(self.audio)
        except Exception as e:
            print(f"Error de Whisper: {e}")
        self.segundos_whisper = time.time() - t
        self.texto_listo.set()

    def _debe_abortar(self):
        return not self.texto or self.cancelado.is_set() or es_despedida(self.texto)

    def _responder_especial(self, tipo):
        accion = {"chiste": self._chiste, "rajoy": self._rajoy, "cancion": self._cancion}[tipo]
        try:
            accion()
        except Exception as e:
            self.cola_audio.put(e)
        self.cola_audio.put(None)

    def _responder_con_llama(self):
        sistema = PROMPT_SISTEMA + (f" {self.contexto}" if self.contexto else "")
        if self.repertorio.guia.habla_del_grado(self.texto):
            sistema += " " + RESUMEN_GRADO_LLM
        mensajes = ([{"role": "system", "content": sistema}] + self.historial[-12:]
                    + [{"role": "user", "content": self.texto}])
        cola_frases = queue.Queue()
        threading.Thread(target=generar_frases, daemon=True,
                         args=(self.cliente, mensajes, cola_frases, self.cancelado)).start()
        while True:
            item = cola_frases.get()
            if item is None:
                self.cola_audio.put(None)
                return
            if self.cancelado.is_set():
                continue
            if isinstance(item, Exception):
                self.cola_audio.put(item)
                continue
            try:
                self.cola_audio.put((item, self.hablante.preparar(item), {}))
            except Exception as e:
                self.cola_audio.put(e)

    def _paso(self, texto, **opciones):
        """Prepara el audio de una frase y la deja en la cola, con gesto, pausa, etc."""
        if not self.cancelado.is_set():
            audio = self.hablante.preparar(texto, pausa=opciones.get("pausa", 0))
            self.cola_audio.put((texto, audio, opciones))

    def _quien_soy(self):
        """Contesta "¿quién soy?" con lo que ve la cámara (sin pasar por Llama, que se lo inventaría)."""
        v = self.vision
        if v is None:
            self._paso("No tengo la cámara encendida, así que no puedo verte.", gesto="Thoughtful")
            return
        persona = v.persona_actual()
        if persona:
            self._paso(random.choice([f"¡Eres {persona}! Te reconozco por la cara.",
                                      f"Claro que sí, eres {persona}.",
                                      f"Mmm... déjame mirarte bien. ¡Eres {persona}!"]), gesto="BigSmile")
        elif v.emocion == "ausente":
            self._paso("Ahora mismo no te veo. Ponte delante de mí y mírame.", gesto="Thoughtful")
        elif not v.reconocedor:
            self._paso("Te veo, pero todavía no tengo fotos de nadie, así que no sé quién eres.",
                       gesto="Thoughtful")
        else:
            self._paso("Te veo, pero no te reconozco. Creo que no nos conocemos. ¿Cómo te llamas?",
                       gesto="Thoughtful")

    def _chiste(self):
        pregunta, respuesta = self.repertorio.elegir_chiste()
        self._paso(random.choice(["¡Claro! Ahí va uno.", "Vale, a ver qué te parece este.",
                                  "Este me encanta.", "¡Venga!"]), gesto="Smile")
        self._paso(pregunta, gesto="BrowRaise")
        self._paso(respuesta, pausa=1.0, gesto="BigSmile")   # pausa antes del remate
        self._paso("¡Ja, ja, ja!", gesto="BigSmile", pausa=0.3)

    def _rajoy(self):
        self._paso(random.choice(["Como dijo una vez Mariano Rajoy:", "Una frase célebre de Mariano Rajoy:",
                                  "Mariano Rajoy, en estado puro:", "Atención, que esta es de Rajoy:"]),
                   gesto="BrowRaise")
        self._paso(self.repertorio.elegir_frase_rajoy(), pausa=0.5, gesto="Thoughtful")
        self._paso(random.choice(["Fin de la cita.", "Ahí lo dejo.", "Toma ya.", "¿Quieres otra?"]),
                   pausa=0.4, gesto="BigSmile")

    def _cancion(self):
        villancico = self.repertorio.elegir_villancico(self.texto)
        if villancico is None or not (villancico[2] or self.repertorio.grabacion(villancico)):
            titulos = [v[1] for v in self.repertorio.disponibles()]
            lista = ", ".join(titulos[:-1]) + f" y {titulos[-1]}" if len(titulos) > 1 else "".join(titulos)
            inicio = (f"«{villancico[1]}» todavía no me la he aprendido." if villancico
                      else "Ese no me lo sé, lo siento.")
            self._paso(f"{inicio} Me sé {lista}. ¿Cuál te canto?", gesto="Thoughtful")
            return
        claves, titulo, estrofas = villancico
        self._paso(random.choice([f"¡Con mucho gusto! Te canto «{titulo}».",
                                  f"¡Me encanta cantar! Ahí va «{titulo}».",
                                  f"Vale, aclaro la voz... «{titulo}»."]), gesto="BigSmile")
        if self.cancelado.is_set():
            return
        versos = [v for e in estrofas for v in e]
        grabacion = self.repertorio.grabacion(villancico)
        audio = (self.hablante.preparar_grabacion(grabacion) if grabacion
                 else self.hablante.preparar_cancion(estrofas))
        self.cola_audio.put(("\n        ".join(versos), audio, {
            "cancion": True, "versos": versos, "gesto": "Smile",
            "historial": f"(He cantado el villancico «{titulo}».)"}))
        self._paso(random.choice(["¿Te ha gustado? ¿Quieres otro?", "¡Feliz Navidad! ¿Te canto otro?",
                                  "¡Y esto ha sido todo! ¿Otro villancico?"]), gesto="Wink", pausa=0.3)


MODELO_LLM = None  # se elige al arrancar en preparar_llm()


def preparar_llm(cliente):
    """Elige el primer modelo de MODELOS_LLM que esté descargado y lo carga en memoria."""
    global MODELO_LLM
    respuesta = cliente.list()
    lista = respuesta.get("models", []) if isinstance(respuesta, dict) else getattr(respuesta, "models", [])
    instalados = set()
    for m in lista:
        nombre = m.get("model") or m.get("name") if isinstance(m, dict) else getattr(m, "model", None)
        if nombre:
            instalados.add(nombre)
            if nombre.endswith(":latest"):
                instalados.add(nombre[:-len(":latest")])

    for modelo in MODELOS_LLM:
        if modelo in instalados:
            MODELO_LLM = modelo
            break
    else:
        sys.exit(f"No tengo ninguno de estos modelos descargados: {', '.join(MODELOS_LLM)}.\n"
                 f"Con internet, ejecuta por ejemplo:  ollama pull {MODELOS_LLM[0]}")

    print(f"Cargando {MODELO_LLM} en memoria...")
    t = time.time()
    # Calentamiento con las mismas opciones que en la conversación (si no, Ollama recarga
    # el modelo en la primera respuesta) y frases de distinta longitud: la tarjeta gráfica
    # prepara sus cálculos la primera vez que ve cada tamaño y eso puede tardar segundos.
    for frase in ("Hola.", "¿Qué tal estás hoy? Cuéntame algo de ti.",
                  "Me gustaría saber qué opinas de los robots sociales y cómo pueden ayudar "
                  "a las personas en casa o en el trabajo."):
        cliente.chat(model=MODELO_LLM, keep_alive="30m", options=OPCIONES_LLM | {"num_predict": 8},
                     messages=[{"role": "system", "content": PROMPT_SISTEMA},
                               {"role": "user", "content": frase}])
    print(f"Llama ({MODELO_LLM}) listo en {time.time() - t:.1f} s.", end="")

    # ¿Está usando la tarjeta gráfica?
    try:
        r = cliente.ps()
        lista = r.get("models", []) if isinstance(r, dict) else getattr(r, "models", [])
        for m in lista:
            vram = m.get("size_vram", 0) if isinstance(m, dict) else getattr(m, "size_vram", 0)
            print("  Usa la tarjeta gráfica." if vram else "  Usa solo el procesador (no hay GPU).", end="")
            break
    except Exception:
        pass
    print()


# =====================================================================
# Rendimiento del portátil
# =====================================================================
def poner_modo_rendimiento():
    """Pone Ubuntu en modo Rendimiento y lo devuelve como estaba al salir."""
    if not MODO_RENDIMIENTO or not shutil.which("powerprofilesctl"):
        return
    try:
        anterior = subprocess.run(["powerprofilesctl", "get"], capture_output=True,
                                  text=True, timeout=3).stdout.strip()
        if anterior and anterior != "performance":
            r = subprocess.run(["powerprofilesctl", "set", "performance"],
                               capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                print("Modo de energía: Rendimiento (se restaurará al salir).")
                atexit.register(lambda: subprocess.run(
                    ["powerprofilesctl", "set", anterior], capture_output=True, timeout=3))
            else:
                print("No he podido poner el modo Rendimiento; ponlo a mano en Configuración, Energía.")
    except Exception:
        pass


def avisar_si_bateria():
    try:
        for fuente in Path("/sys/class/power_supply").iterdir():
            tipo = (fuente / "type").read_text().strip()
            if tipo == "Mains" and (fuente / "online").read_text().strip() == "0":
                print("AVISO: el portátil va con batería. Enchúfalo para que responda más rápido.")
                return
    except Exception:
        pass


def cargar_librerias_cuda():
    """Las librerías de CUDA (cuBLAS, cuDNN) que instala pip están dentro del entorno de
    Python, pero el sistema no las busca ahí. Las cargamos a mano para que Whisper use la GPU."""
    import ctypes
    import site
    rutas = site.getsitepackages() + [site.getusersitepackages()]
    orden = ("libcublasLt.so", "libcublas.so", "libcudnn")
    for _ in range(2):  # dos pasadas: alguna depende de otra que va después en el orden
        for prefijo in orden:
            for base in rutas:
                for lib in sorted(Path(base).glob(f"nvidia/*/lib/{prefijo}*")):
                    try:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def cargar_whisper(solo_cpu=False):
    """Carga Whisper en la GPU NVIDIA si la hay y funciona; si no, en el procesador.
    Devuelve (modelo, usa_gpu)."""
    from faster_whisper import WhisperModel

    if not solo_cpu:
        cargar_librerias_cuda()

    intentos = []
    try:
        import ctranslate2
        if not solo_cpu and ctranslate2.get_cuda_device_count() > 0:
            intentos += [(m, "cuda", "float16") for m in MODELOS_WHISPER_GPU]
    except Exception:
        pass
    intentos += [(m, "cpu", "int8") for m in MODELOS_WHISPER_CPU]

    for modelo, disp, tipo in intentos:
        try:
            w = WhisperModel(
                modelo, device=disp, compute_type=tipo,
                cpu_threads=os.cpu_count() or 4,
                download_root=str(CARPETA_MODELOS / "whisper"), local_files_only=True,
            )
        except Exception:
            continue
        # Prueba real (y calentamiento): la GPU puede detectarse pero faltar librerías
        # de CUDA (por ejemplo libcublas.so.12). Solo falla al transcribir de verdad.
        try:
            segs, _ = w.transcribe(np.zeros(FRECUENCIA, dtype=np.float32), language="es")
            list(segs)
        except Exception as e:
            print(f"Whisper '{modelo}' no funciona en {disp} ({e}).")
            del w
            continue
        donde = "tarjeta gráfica" if disp == "cuda" else "procesador"
        print(f"Whisper '{modelo}' cargado ({donde}).")
        return w, disp == "cuda"
    todos = dict.fromkeys(MODELOS_WHISPER_GPU + MODELOS_WHISPER_CPU)
    sys.exit(f"No encuentro ningún modelo de Whisper ({', '.join(todos)}). "
             "Ejecuta antes descargar_modelos.py con internet.")


# =====================================================================
# Voz
# =====================================================================
def sintetizar_piper(voz, texto, ruta):
    with wave.open(str(ruta), "wb") as wf:
        if hasattr(voz, "synthesize_wav"):   # piper-tts 1.3 o superior
            voz.synthesize_wav(texto, wf)
        else:                                # versiones anteriores
            voz.synthesize(texto, wf)


# ---------------------------------------------------------------------
# "Cantar" con Piper: voz más lenta y expresiva, con vibrato y cada verso
# a un tono algo distinto, más campanillas navideñas entre estrofas.
# ---------------------------------------------------------------------
TONOS_VERSOS = [1.0, 1.06, 1.03, 1.10]   # subida de tono de cada verso (1.06 = un semitono)


def campana(frecuencia, duracion, sr):
    """Una campanilla: varios armónicos que se apagan poco a poco."""
    t = np.arange(int(duracion * sr)) / sr
    sonido = np.zeros_like(t)
    for armonico, volumen, caida in ((1.0, 1.0, 3.0), (2.0, 0.5, 5.0), (2.76, 0.35, 6.0), (5.4, 0.2, 9.0)):
        sonido += volumen * np.sin(2 * np.pi * frecuencia * armonico * t) * np.exp(-caida * t)
    return (sonido * np.minimum(1.0, t * 400)).astype(np.float32) * 0.18


def cascabeles(duracion, sr, golpes_por_segundo=4):
    """Ruido de cascabel a ritmo (ruido agudo en golpes cortos)."""
    n = int(duracion * sr)
    ruido = np.diff(np.random.randn(n + 1)).astype(np.float32)   # quita graves: suena metálico
    t = np.arange(n) / sr
    envolvente = np.exp(-25 * (t % (1 / golpes_por_segundo)))
    return ruido * envolvente.astype(np.float32) * 0.03


def tintineo(sr, notas=(1318.5, 1568.0, 1760.0, 1568.0, 2093.0), paso=0.22, cola=1.0):
    """Unas cuantas campanillas seguidas, con cascabeles debajo."""
    total = np.zeros(int((len(notas) * paso + cola) * sr), dtype=np.float32)
    for i, f in enumerate(notas):
        c = campana(f, cola, sr)
        ini = int(i * paso * sr)
        total[ini:ini + len(c)] += c
    total[:int(len(notas) * paso * sr)] += cascabeles(len(notas) * paso, sr)
    return total


def cambiar_tono(audio, factor, sr, vibrato=0.025, velocidad_vibrato=5.5):
    """Sube el tono 'factor' veces y le añade vibrato (como al cantar)."""
    n_salida = int(len(audio) / factor)
    i = np.arange(n_salida)
    posiciones = i * factor + (vibrato * sr / (2 * np.pi * velocidad_vibrato)) * np.sin(
        2 * np.pi * velocidad_vibrato * i / sr)
    posiciones = np.clip(posiciones, 0, len(audio) - 1)
    return np.interp(posiciones, np.arange(len(audio)), audio).astype(np.float32)


def recortar_silencio(audio, umbral=0.01):
    voz = np.where(np.abs(audio) > umbral)[0]
    return audio[max(voz[0] - 200, 0):voz[-1] + 1500] if len(voz) else audio


def cantar_con_piper(voz, estrofas):
    """Devuelve (audio, frecuencia) con el villancico 'cantado'."""
    from piper import SynthesisConfig
    sr = voz.config.sample_rate
    cfg = SynthesisConfig(length_scale=1.45, noise_scale=0.9, noise_w_scale=1.0)
    silencio = lambda s: np.zeros(int(s * sr), dtype=np.float32)

    partes = [tintineo(sr), silencio(0.2)]
    n = 0
    for e, estrofa in enumerate(estrofas):
        for verso in estrofa:
            audio = np.concatenate([c.audio_float_array for c in voz.synthesize(verso, syn_config=cfg)])
            audio = cambiar_tono(recortar_silencio(audio), TONOS_VERSOS[n % len(TONOS_VERSOS)], sr)
            partes += [audio, silencio(0.18)]
            n += 1
        if e < len(estrofas) - 1:
            partes += [silencio(0.15), tintineo(sr, notas=(1568.0, 2093.0), cola=0.6)]
    partes += [silencio(0.2), tintineo(sr, notas=(2093.0, 1760.0, 1568.0, 1318.5, 1046.5), cola=1.4)]
    audio = np.concatenate(partes)
    return audio / max(1.0, float(np.max(np.abs(audio))) / 0.95), sr


PROVEEDORES_NUBE = ("polly", "amazon", "azure", "microsoft", "google", "elevenlabs")
VOCES_NUBE_CONOCIDAS = {"lucia", "conchita", "enrique", "sergio", "mia", "lupe",
                        "penelope", "miguel", "pedro", "andres"}


def _datos_voz(v):
    try:
        return v.to_dict()
    except Exception:
        return {k: getattr(v, k, None) for k in ("name", "language", "gender", "provider")}


def es_voz_offline(v):
    d = _datos_voz(v)
    nombre = (d.get("name") or "").lower()
    proveedor = str(d.get("provider") or "").lower()
    if "acapela" in proveedor:
        return True
    if any(p in proveedor for p in PROVEEDORES_NUBE):
        return False
    return nombre not in VOCES_NUBE_CONOCIDAS and "neural" not in nombre and bool(proveedor)


def elegir_voz_robot(robot):
    """Devuelve el nombre de una voz offline en español del robot, o None si no hay."""
    try:
        voces = robot.get_voices() or []
    except Exception:
        return None
    espanol = [v for v in voces if (_datos_voz(v).get("language") or "").lower().startswith("es")]
    offline = [v for v in espanol if es_voz_offline(v)]
    print("Voces en español del robot: " + (", ".join(
        f"{_datos_voz(v).get('name')} ({'offline' if es_voz_offline(v) else 'nube'})"
        for v in espanol) or "ninguna"))
    preferidas = [v for v in offline if (_datos_voz(v).get("language") or "").lower() == "es-es"]
    elegida = (preferidas or offline or [None])[0]
    return _datos_voz(elegida).get("name") if elegida else None


class Hablante:
    """Habla en dos pasos: preparar() genera el audio y decir_preparado() lo reproduce.
    Así se puede preparar la siguiente frase mientras el robot dice la anterior."""

    def __init__(self, robot, voz_piper, ip_pc, usar_voz_robot):
        self.robot = robot
        self.voz_piper = voz_piper
        self.ip_pc = ip_pc
        self.usar_voz_robot = usar_voz_robot
        self.contador = itertools.count(1)

    def _nombre(self, prefijo="respuesta"):
        # Nombre único: el robot guarda los audios en caché por su dirección
        return f"{prefijo}_{int(time.time() * 1000)}_{next(self.contador):04d}.wav"

    def _guardar(self, audio, sr, prefijo="respuesta", nombre=None):
        nombre = nombre or self._nombre(prefijo)
        with wave.open(str(CARPETA_AUDIO / nombre), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        return nombre

    def preparar(self, texto, pausa=0.0):
        if self.usar_voz_robot:
            return None  # el robot genera la voz él mismo, no hay nada que preparar

        nombre = self._nombre()
        if pausa <= 0:
            sintetizar_piper(self.voz_piper, texto, CARPETA_AUDIO / nombre)
            return nombre

        # Con pausa delante (para el remate de un chiste): se mete silencio en el propio
        # audio, así el robot no tiene que esperar entre dos peticiones
        muestras = np.concatenate([c.audio_float_array for c in self.voz_piper.synthesize(texto)])
        sr = self.voz_piper.config.sample_rate
        silencio = np.zeros(int(pausa * sr), dtype=np.float32)
        return self._guardar(np.concatenate([silencio, muestras]), sr, nombre=nombre)

    def preparar_cancion(self, estrofas):
        if self.usar_voz_robot:
            return None  # con la voz del robot se dicen los versos uno a uno
        audio, sr = cantar_con_piper(self.voz_piper, estrofas)
        return self._guardar(audio, sr, prefijo="cancion")

    def preparar_grabacion(self, ruta):
        nombre = self._nombre("cancion")
        shutil.copyfile(ruta, CARPETA_AUDIO / nombre)
        return nombre

    def luz(self, rojo, verde, azul):
        if self.robot:
            try:
                self.robot.set_led(red=rojo, green=verde, blue=azul)
            except Exception:
                pass

    def decir_preparado(self, texto, nombre, opciones=None):
        opciones = opciones or {}
        if opciones.get("gesto"):
            self.gesto(opciones["gesto"])
        if opciones.get("cancion"):
            print(f"Furhat (cantando): ♪ {texto} ♪")
            self.luz(200, 20, 20)          # luz roja navideña mientras canta
            try:
                if nombre is None and self.usar_voz_robot:
                    for i, verso in enumerate(opciones["versos"]):
                        self.gesto(("Nod", "Smile", "BrowRaise", "Smile")[i % 4])
                        self.robot.say(text=verso, blocking=True)
                    return
                self._reproducir(nombre)
            finally:
                self.luz(0, 0, 0)
            return
        print(f"Furhat: {texto}")
        if self.usar_voz_robot:
            if opciones.get("pausa"):
                time.sleep(opciones["pausa"])
            self.robot.say(text=texto, blocking=True)
            return
        self._reproducir(nombre)

    def _reproducir(self, nombre):
        if self.robot:
            url = f"http://{self.ip_pc}:{PUERTO_HTTP}/{nombre}"
            self.robot.say(url=url, lipsync=LIPSYNC, blocking=True)
        else:
            reproducir_en_pc(CARPETA_AUDIO / nombre)
        for prefijo, quedan in (("respuesta", 10), ("cancion", 2)):
            for viejo in sorted(CARPETA_AUDIO.glob(f"{prefijo}_*.wav"))[:-quedan]:
                viejo.unlink(missing_ok=True)

    def decir(self, texto):
        if texto:
            self.decir_preparado(texto, self.preparar(texto))

    def gesto(self, nombre):
        if self.robot:
            try:
                self.robot.gesture(name=nombre, blocking=False)
            except Exception:
                pass


# =====================================================================
# MATRIZ DE EMOCIONES (interacción persona-robot)
# =====================================================================
# Cada fila relaciona:
#   emoción detectada en la persona (clave)  ->  estado interno simulado del robot
#   ("estado_robot", "valencia" -1..+1 desagradable/agradable, "activacion" 0..1 calma/excitación)
#   ->  respuesta conductual: "cara" (parámetros faciales de Furhat que se quedan puestos),
#       "luz" (LED RGB), "gesto" (gesto de Furhat al hablar), "estrategia" (cómo debe hablar
#       Llama), "frases" (lo que dice el robot al notarlo) y "ofrece" (qué hace si dices "sí").
# El robot NO copia las emociones negativas: ante enfado se calma, ante tristeza se muestra empático.
MATRIZ_EMOCIONES = {
    "alegria": {
        "nombre": "alegría",
        "se_detecta": "sonrisa (cascada de Haar) y comisuras hacia arriba",
        "estado_robot": "contento", "valencia": 0.8, "activacion": 0.6,
        "cara": {"SMILE_OPEN": 0.5, "SMILE_CLOSED": 0.6, "BROW_UP_LEFT": 0.3, "BROW_UP_RIGHT": 0.3},
        "luz": (170, 130, 0), "gesto": "BigSmile", "personaje": None,
        "estrategia": "La persona sonríe y parece contenta: muéstrate alegre y con entusiasmo, "
                      "comparte su buen humor.",
        "frases": ["¡Qué sonrisa! Se te ve de muy buen humor.",
                   "Me encanta verte sonreír. ¿Ha pasado algo bueno?",
                   "Esa sonrisa me ha alegrado el día."],
        "ofrece": None,
    },
    "tristeza": {
        "nombre": "tristeza",
        "se_detecta": "comisuras hacia abajo, sin sonrisa",
        "estado_robot": "empático y preocupado", "valencia": -0.3, "activacion": 0.2,
        "cara": {"EXPR_SAD": 0.5, "BROW_IN_LEFT": 0.6, "BROW_IN_RIGHT": 0.6, "SMILE_CLOSED": 0.1},
        "luz": (0, 50, 160), "gesto": "ExpressSad", "personaje": None,
        "estrategia": "La persona parece triste: habla con cariño y calma, muestra empatía, "
                      "pregúntale cómo está y anímala con suavidad.",
        "frases": ["Te noto un poco de bajón. ¿Quieres que te cuente un chiste para animarte?",
                   "Pareces algo triste. Si quieres hablar, aquí estoy. ¿O te cuento un chiste?"],
        "ofrece": "chiste",
    },
    "sorpresa": {
        "nombre": "sorpresa",
        "se_detecta": "boca abierta y cejas levantadas",
        "estado_robot": "curioso", "valencia": 0.3, "activacion": 0.8,
        "cara": {"SURPRISE": 0.7, "BROW_UP_LEFT": 0.8, "BROW_UP_RIGHT": 0.8},
        "luz": (200, 90, 0), "gesto": "Surprise", "personaje": None,
        "estrategia": "La persona parece sorprendida: muestra curiosidad y pregúntale qué le ha sorprendido.",
        "frases": ["¡Vaya cara de sorpresa! ¿Qué te ha llamado la atención?",
                   "¡Uy! ¿Te he sorprendido? Cuéntame."],
        "ofrece": None,
    },
    "enfado": {
        "nombre": "enfado",
        "se_detecta": "ceño fruncido (arrugas verticales entre las cejas) y cejas bajadas",
        "estado_robot": "calmado y conciliador", "valencia": -0.1, "activacion": 0.3,
        "cara": {"BROW_IN_LEFT": 0.5, "BROW_IN_RIGHT": 0.5, "EXPR_SAD": 0.2},
        "luz": (0, 140, 70), "gesto": "Nod", "personaje": None,
        "estrategia": "La persona parece enfadada: mantén la calma, habla despacio y con respeto, "
                      "pide perdón si algo le ha molestado y ofrece ayuda.",
        "frases": ["Te noto algo de enfado. Si te he molestado, lo siento. ¿Hablamos con calma?",
                   "Parece que algo no va bien. ¿Puedo ayudarte en algo?"],
        "ofrece": None,
    },
    "neutral": {
        "nombre": "neutral",
        "se_detecta": "ningún rasgo se aleja de tu cara neutra calibrada",
        "estado_robot": "atento", "valencia": 0.1, "activacion": 0.3,
        "cara": {"SMILE_CLOSED": 0.15},
        "luz": (30, 30, 30), "gesto": None, "personaje": None,
        "estrategia": "", "frases": [], "ofrece": None,
    },
    "ausente": {
        "nombre": "nadie delante",
        "se_detecta": "el detector de caras no encuentra ninguna cara",
        "estado_robot": "en espera", "valencia": 0.0, "activacion": 0.1,
        "cara": {},
        "luz": (0, 0, 0), "gesto": None, "personaje": None,
        "estrategia": "", "frases": [], "ofrece": None,
    },
}
# Todos los parámetros de cara que usa la matriz: al cambiar de emoción se ponen a 0 los que sobran
PARAMS_CARA = sorted({p for fila in MATRIZ_EMOCIONES.values() for p in fila["cara"]})
COLORES_VIDEO = {"alegria": (0, 200, 255), "tristeza": (255, 120, 0), "sorpresa": (0, 140, 255),
                 "enfado": (0, 0, 230), "neutral": (200, 200, 200), "ausente": (90, 90, 90),
                 "calibrando": (255, 0, 255)}


def imprimir_matriz():
    print("\nMatriz de emociones (persona -> estado del robot -> respuesta):")
    print(f"  {'Emoción':<14}{'Estado del robot':<24}{'Gesto':<12}Cómo se detecta")
    for fila in MATRIZ_EMOCIONES.values():
        print(f"  {fila['nombre']:<14}{fila['estado_robot']:<24}{fila['gesto'] or '-':<12}{fila['se_detecta']}")
    print()


# =====================================================================
# Vista: reconocimiento de emociones con VISIÓN ARTIFICIAL CLÁSICA
# (cascadas de Haar de Viola-Jones + gradientes, umbrales y perfiles; nada de redes neuronales)
# =====================================================================
TAM_CARA = 200   # la cara se normaliza a 200x200 píxeles para medir siempre a la misma escala
RASGOS = ("sonrisa", "boca", "comisuras", "cejas", "ceño")
# Variación mínima de cada rasgo (para que una cara muy quieta al calibrar no lo haga hipersensible)
DESVIACION_MINIMA = np.array([0.3, 0.05, 0.02, 0.012, 0.05])
ANCHO_DETECCION = 320   # la cara se busca en una copia reducida (mucho más rápido)

# Zonas de la cara normalizada (proporciones sobre TAM_CARA) donde se miden los rasgos
ZONA_OJOS_ARRIBA = 0.15
ZONA_OJOS_ABAJO = 0.55
ZONA_BOCA_ARRIBA = 0.68
ZONA_BOCA_ABAJO = 0.97
ZONA_BOCA_IZQ = 0.30
ZONA_BOCA_DER = 0.70
ZONA_SONRISA_ARRIBA = 0.60
ZONA_SONRISA_ABAJO = 0.97
ZONA_SONRISA_IZQ = 0.18
ZONA_SONRISA_DER = 0.82
ZONA_LABIOS_ARRIBA = 0.65
ZONA_LABIOS_ABAJO = 0.95
ZONA_LABIOS_IZQ = 0.30
ZONA_LABIOS_DER = 0.70
ZONA_CENO_ARRIBA = 0.20      # respecto a la altura de los ojos
ZONA_CENO_ABAJO = 0.05
ZONA_CENO_ANCHO = 0.07       # media anchura de la franja del ceño, sobre el centro
POSICION_INICIAL_OJOS = np.array([[0.30, 0.40], [0.70, 0.40]])   # posición típica en la cara


def carpeta_cascadas():
    """Las cascadas de Haar vienen con OpenCV 4 (OpenCV 5 ya no trae CascadeClassifier)."""
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(f"tu OpenCV {cv2.__version__} no trae cascadas de Haar. "
                           "Instala la 4:  entorno/bin/pip install \"opencv-python<5\"")
    candidatas = [getattr(getattr(cv2, "data", None), "haarcascades", ""),
                  "/usr/share/opencv4/haarcascades/", "/usr/share/opencv/haarcascades/",
                  str(CARPETA_MODELOS / "haar")]
    for c in candidatas:
        if c and os.path.exists(os.path.join(c, "haarcascade_frontalface_default.xml")):
            return c
    raise RuntimeError("No encuentro las cascadas de Haar de OpenCV (instala opencv-python).")


def cargar_cascada(nombre_archivo):
    """Carga una cascada de Haar por su nombre de archivo y avisa si no existe."""
    ruta = os.path.join(carpeta_cascadas(), nombre_archivo)
    cascada = cv2.CascadeClassifier(ruta)
    if cascada.empty():
        raise RuntimeError(f"No puedo cargar la cascada {nombre_archivo} desde {ruta}")
    return cascada


def cargar_cascada_opcional(nombre_archivo):
    """Como cargar_cascada, pero devuelve None si no se puede (p. ej. OpenCV 5 sin cascadas)."""
    try:
        return cargar_cascada(nombre_archivo)
    except Exception as e:
        print(f"  [Visión] Sin cascada {nombre_archivo} ({e}).")
        return None


# Dónde quedan los ojos y la boca dentro de la caja de cara de la cascada de Haar (proporciones).
# Con YuNet se construye una caja con este mismo encuadre a partir de sus puntos, para que
# todas las zonas de medida (ZONA_...) y los márgenes del reconocimiento sigan valiendo.
ALTURA_OJOS_HAAR = 0.40
SEPARACION_OJOS_HAAR = 0.40
OJOS_A_BOCA_HAAR = 0.40
_detector_anunciado = False


class DetectorCaras:
    """El detector de caras de OpenCV.

    Con YuNet (cv2.FaceDetectorYN) cada cara trae 5 puntos (en píxeles de la imagen):
        0 ojo derecho, 1 ojo izquierdo, 2 nariz, 3 comisura derecha, 4 comisura izquierda
    Si no está el modelo (o DETECTOR_CARAS = "haar"), usa la cascada de Haar y no hay puntos.

    detectar() devuelve una lista [(rect, puntos), ...] de la cara más grande a la más pequeña,
    con rect = (x, y, w, h) en el encuadre de Haar y puntos = array 5x2 o None."""

    def __init__(self, ancho_max=ANCHO_DETECCION, min_vecinos=6):
        global _detector_anunciado
        self.ancho_max, self.min_vecinos = ancho_max, min_vecinos
        self.yunet, self.haar, self._tam_entrada = None, None, None
        if DETECTOR_CARAS in ("auto", "yunet"):
            try:
                self.yunet = self._crear_yunet()
            except Exception as e:
                if DETECTOR_CARAS == "yunet":
                    raise
                if not _detector_anunciado:
                    print(f"  [Visión] Sin YuNet ({e}). Uso la cascada de Haar para buscar caras.")
        if self.yunet is None:
            self.haar = cargar_cascada("haarcascade_frontalface_default.xml")
        if not _detector_anunciado:
            print(f"  [Visión] Detector de caras: {self.tipo}.")
            _detector_anunciado = True

    @property
    def tipo(self):
        return "YuNet (cv2.FaceDetectorYN)" if self.yunet is not None else "cascada de Haar"

    @staticmethod
    def buscar_modelo_yunet():
        """El modelo de YuNet: primero en MODELO_YUNET; si no, cualquier archivo
        'face_detection_yunet*.onnx' en la carpeta del programa (y subcarpetas) o en Descargas."""
        if MODELO_YUNET.is_file():
            return MODELO_YUNET
        lugares = [CARPETA, Path.home() / "Descargas", Path.home() / "Downloads"]
        for lugar in lugares:
            if not lugar.is_dir():
                continue
            patron = "**/face_detection_yunet*.onnx" if lugar == CARPETA else "face_detection_yunet*.onnx"
            encontrados = sorted(p for p in lugar.glob(patron) if p.is_file())
            if encontrados:
                return encontrados[-1]
        return None

    @staticmethod
    def _crear_yunet():
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(f"tu OpenCV {cv2.__version__} no trae FaceDetectorYN (hace falta 4.8 o más)")
        modelo = DetectorCaras.buscar_modelo_yunet()
        if modelo is None:
            raise RuntimeError(f"no encuentro el modelo. Ponlo en {MODELO_YUNET}")
        if modelo.stat().st_size < 100_000:
            raise RuntimeError(f"{modelo} ocupa {modelo.stat().st_size} bytes: está mal descargado "
                               "(debería ocupar unos 230 KB). Descárgalo otra vez.")
        try:
            detector = cv2.FaceDetectorYN.create(str(modelo), "", (320, 320),
                                                 CONFIANZA_CARA, 0.3, 50)
        except cv2.error as e:
            raise RuntimeError(f"OpenCV {cv2.__version__} no puede cargar {modelo} ({e}). "
                               "Prueba a actualizar OpenCV:  entorno/bin/pip install -U \"opencv-python<5\"")
        if not _detector_anunciado:
            print(f"  [Visión] Modelo YuNet: {modelo}")
        return detector

    @staticmethod
    def caja_desde_puntos(puntos):
        """Caja cuadrada con el encuadre de Haar a partir de los ojos y la boca de YuNet.
        El lado sale de la distancia entre ojos o de la de ojos a boca, la mayor de las dos
        (así no encoge cuando giras la cabeza hacia un lado o la inclinas)."""
        ojos = puntos[:2].mean(axis=0)
        boca = puntos[3:5].mean(axis=0)
        lado = max(np.linalg.norm(puntos[0] - puntos[1]) / SEPARACION_OJOS_HAAR,
                   np.linalg.norm(boca - ojos) / OJOS_A_BOCA_HAAR)
        return ojos[0] - lado / 2, ojos[1] - ALTURA_OJOS_HAAR * lado, lado, lado

    def detectar(self, imagen, tam_min=6):
        """Caras de una imagen (gris o color). tam_min: la cara tiene que medir al menos
        1/tam_min del lado corto de la imagen."""
        alto_img, ancho_img = imagen.shape[:2]
        escala = min(1.0, self.ancho_max / ancho_img) if self.ancho_max else 1.0
        peque = (cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
                 if escala < 1.0 else imagen)
        minimo = min(peque.shape[:2]) // tam_min

        encontradas = []
        if self.yunet is not None:
            if peque.ndim == 2:
                peque = cv2.cvtColor(peque, cv2.COLOR_GRAY2BGR)
            tam = (peque.shape[1], peque.shape[0])
            if tam != self._tam_entrada:
                self.yunet.setInputSize(tam)
                self._tam_entrada = tam
            _, filas = self.yunet.detect(peque)
            for f in (filas if filas is not None else []):
                if min(f[2], f[3]) < minimo:
                    continue
                puntos = f[4:14].reshape(5, 2).astype(np.float32) / escala
                encontradas.append((self.caja_desde_puntos(puntos), puntos))
        else:
            gris = peque if peque.ndim == 2 else cv2.cvtColor(peque, cv2.COLOR_BGR2GRAY)
            for r in self.haar.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=self.min_vecinos,
                                                minSize=(minimo, minimo)):
                encontradas.append((tuple(v / escala for v in r), None))

        caras = []
        for (x, y, w, h), puntos in encontradas:
            # Recorta la caja a los bordes de la imagen (YuNet puede dar caras medio fuera)
            x0, y0 = max(int(round(x)), 0), max(int(round(y)), 0)
            x1, y1 = min(int(round(x + w)), ancho_img), min(int(round(y + h)), alto_img)
            if x1 - x0 >= 20 and y1 - y0 >= 20:
                caras.append(((x0, y0, x1 - x0, y1 - y0), puntos))
        caras.sort(key=lambda c: c[0][2] * c[0][3], reverse=True)
        return caras

    def mayor(self, imagen, tam_min=6):
        """(rect, puntos) de la cara más grande (la más cercana), o (None, None)."""
        caras = self.detectar(imagen, tam_min)
        return caras[0] if caras else (None, None)


class AnalizadorEmociones:
    """Cara (y ojos) con el detector de caras de OpenCV (YuNet o Haar) y sonrisa con la
    cascada de Haar. Sobre la cara normalizada mide 5 rasgos:
         sonrisa   - nº de detecciones vecinas de la cascada de sonrisa (más = sonrisa más clara)
         boca      - altura de la zona oscura de la boca (boca abierta), umbral + contornos
         comisuras - curva de la línea de los labios (perfil de intensidad por columnas):
                     positivo = comisuras más bajas que el centro (tristeza)
         cejas     - distancia ojo-ceja (la ceja es la fila más oscura encima de cada ojo)
         ceño      - gradiente horizontal (Sobel) entre las cejas: arrugas verticales al fruncir
    Los compara con tu cara neutra (calibrada al principio) y puntúa cada emoción con reglas."""

    def __init__(self):
        self.detector = DetectorCaras(ancho_max=ANCHO_DETECCION, min_vecinos=6)
        # Con YuNet los ojos vienen del detector y la cascada de ojos solo hace falta con Haar
        self.ojos = (None if self.detector.yunet is not None
                     else cargar_cascada_opcional("haarcascade_eye.xml"))
        self.sonrisa = cargar_cascada_opcional("haarcascade_smile.xml")
        if self.sonrisa is None:
            print("  [Visión] AVISO: sin la cascada de sonrisa no se podrá detectar la alegría. "
                  "Instala OpenCV 4:  entorno/bin/pip install \"opencv-python<5\"")
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.recalibrar()

    def recalibrar(self):
        self.muestras, self.media, self.desv, self.suave = [], None, None, None
        self.posicion_ojos = POSICION_INICIAL_OJOS * TAM_CARA

    @property
    def calibrado(self):
        return self.media is not None

    def preprocesar(self, cara):
        """Menos ruido conservando bordes (bilateral) y contraste local (CLAHE)."""
        cara = cv2.bilateralFilter(cara, 5, 50, 50)
        return self.clahe.apply(cara)

    def buscar_cara(self, imagen):
        """Detector de caras de OpenCV sobre una copia reducida; devuelve (rect, puntos)
        de la cara más grande, o (None, None). Con YuNet es mejor pasarle la imagen en color.
        (sin ecualizar: el detector ya normaliza el contraste y ecualizar da falsos positivos)"""
        return self.detector.mayor(imagen)

    def rasgos(self, cara, puntos=None):
        """cara: recorte gris TAM_CARA x TAM_CARA. puntos: los 5 puntos de YuNet en las mismas
        coordenadas (o None). Devuelve (vector de rasgos, cosas que dibujar)."""
        dibujo = {}
        if puntos is not None:
            dibujo["puntos"] = puntos
        self._actualizar_ojos(cara, dibujo, puntos)
        altura_cejas = self._medir_cejas(cara, dibujo)
        ceno = self._medir_ceno(cara, dibujo)
        sonrisa = self._medir_sonrisa(cara, dibujo)
        apertura_boca = self._medir_apertura_boca(cara, dibujo)
        comisuras = self._medir_comisuras(cara, dibujo)

        vector = np.array([sonrisa, apertura_boca, comisuras, altura_cejas, ceno])
        return vector, dibujo

    def _actualizar_ojos(self, cara, dibujo, puntos=None):
        """Posición de los dos ojos, suavizada (para que no bailen entre fotogramas).
        Con YuNet viene del detector; con Haar se buscan con la cascada de ojos."""
        T = TAM_CARA
        if puntos is not None:
            centros = puntos[:2][np.argsort(puntos[:2, 0])]     # de izquierda a derecha
            self.posicion_ojos = 0.5 * self.posicion_ojos + 0.5 * centros
            dibujo["ojos"] = self.posicion_ojos.copy()
            return
        if self.ojos is None:
            dibujo["ojos"] = self.posicion_ojos.copy()
            return
        y_arriba = int(ZONA_OJOS_ARRIBA * T)
        ojos = self.ojos.detectMultiScale(cara[y_arriba:int(ZONA_OJOS_ABAJO * T)], scaleFactor=1.1,
                                          minNeighbors=6, minSize=(22, 22), maxSize=(70, 70))
        if len(ojos) >= 2:
            dos = sorted(ojos, key=lambda r: r[2] * r[3], reverse=True)[:2]
            centros = sorted((x + w / 2, y + h / 2 + y_arriba) for x, y, w, h in dos)
            (x1, y1), (x2, y2) = centros
            if x1 < T / 2 < x2 and abs(y1 - y2) < 0.1 * T:
                self.posicion_ojos = 0.7 * self.posicion_ojos + 0.3 * np.array(centros)
        dibujo["ojos"] = self.posicion_ojos.copy()

    def _medir_cejas(self, cara, dibujo):
        """Altura de las cejas sobre los ojos: la ceja es la fila más oscura de una franja
        encima de cada ojo. Devuelve la media normalizada (0..1)."""
        T = TAM_CARA
        alturas, cejas = [], []
        for ex, ey in self.posicion_ojos:
            x0, x1 = max(int(ex - 0.08 * T), 0), min(int(ex + 0.08 * T), T)
            y0, y1 = max(int(ey - 0.19 * T), 0), max(int(ey - 0.06 * T), 6)
            franja = cara[y0:y1, x0:x1].astype(np.float32)
            if franja.shape[0] < 6 or franja.shape[1] < 2:
                continue
            perfil = np.convolve(franja.mean(axis=1), np.ones(5) / 5, mode="valid")
            fila = y0 + 2 + int(np.argmin(perfil))
            alturas.append((ey - fila) / T)
            cejas.append((x0, x1, fila))
        dibujo["cejas"] = cejas
        return float(np.mean(alturas)) if alturas else 0.15

    def _medir_ceno(self, cara, dibujo):
        """Arrugas verticales entre las cejas: gradiente horizontal fuerte (Sobel)."""
        T = TAM_CARA
        gx = np.abs(cv2.Sobel(cara, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(cara, cv2.CV_32F, 0, 1, ksize=3))
        cx = int(self.posicion_ojos[:, 0].mean())
        ey = int(self.posicion_ojos[:, 1].mean())
        zy0, zy1 = max(ey - int(ZONA_CENO_ARRIBA * T), 0), max(ey - int(ZONA_CENO_ABAJO * T), 1)
        zx0 = max(cx - int(ZONA_CENO_ANCHO * T), 0)
        zx1 = min(cx + int(ZONA_CENO_ANCHO * T), T)
        ceno = float(gx[zy0:zy1, zx0:zx1].mean() / (gx.mean() + gy.mean() + 1e-3))
        dibujo["ceno"] = (zx0, zy0, zx1, zy1)
        return ceno

    def _medir_sonrisa(self, cara, dibujo):
        """Detecciones de la cascada de sonrisa en la parte de abajo de la cara.
        Se usa log1p para que las cuentas (0..cientos) no dominen la puntuación."""
        T = TAM_CARA
        if self.sonrisa is None:
            return 0.0
        sy0, sx0 = int(ZONA_SONRISA_ARRIBA * T), int(ZONA_SONRISA_IZQ * T)
        zona = cara[sy0:int(ZONA_SONRISA_ABAJO * T), sx0:int(ZONA_SONRISA_DER * T)]
        sonrisas, vecinos = self.sonrisa.detectMultiScale2(
            zona, scaleFactor=1.1, minNeighbors=3, minSize=(int(0.30 * T), int(0.10 * T)))
        if len(sonrisas):
            x, y, w, h = sonrisas[int(np.argmax(vecinos))]
            dibujo["sonrisa"] = (sx0 + x, sy0 + y, w, h)
            return float(np.log1p(np.max(vecinos)))
        return 0.0

    def _medir_apertura_boca(self, cara, dibujo):
        """Altura de la zona muy oscura (más que el 8 % más oscuro de la cara) en la boca."""
        T = TAM_CARA
        by0, by1 = int(ZONA_BOCA_ARRIBA * T), int(ZONA_BOCA_ABAJO * T)
        bx0, bx1 = int(ZONA_BOCA_IZQ * T), int(ZONA_BOCA_DER * T)
        boca = cv2.GaussianBlur(cara[by0:by1, bx0:bx1], (5, 5), 0)
        mascara = (boca < np.percentile(cara, 8)).astype(np.uint8) * 255
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos:
            return 0.0
        x, y, w, h = cv2.boundingRect(max(contornos, key=cv2.contourArea))
        dibujo["boca"] = (bx0 + x, by0 + y, w, h)
        return h / (by1 - by0)

    def _medir_comisuras(self, cara, dibujo):
        """Curva de la línea de los labios: positivo = comisuras más bajas que el centro
        (tristeza). Se busca, por columna, la fila más oscura (la unión de los labios)."""
        T = TAM_CARA
        ly0, ly1 = int(ZONA_LABIOS_ARRIBA * T), int(ZONA_LABIOS_ABAJO * T)
        lx0, lx1 = int(ZONA_LABIOS_IZQ * T), int(ZONA_LABIOS_DER * T)
        zona = cv2.GaussianBlur(cara[ly0:ly1, lx0:lx1], (3, 7), 0)

        fila_labio = np.argmin(zona, axis=0).astype(np.float32)
        n = len(fila_labio)
        fila_izquierda = np.median(fila_labio[:n // 6])
        fila_centro = np.median(fila_labio[2 * n // 5:3 * n // 5])
        fila_derecha = np.median(fila_labio[-(n // 6):])

        dibujo["labios"] = [(lx0, ly0 + fila_izquierda),
                            (lx0 + n // 2, ly0 + fila_centro),
                            (lx1, ly0 + fila_derecha)]
        return float(((fila_izquierda + fila_derecha) / 2 - fila_centro) / zona.shape[0])

    @staticmethod
    def puntuar(z, usuario_hablando):
        """Reglas de detección (parte "persona" de la matriz). z = cuántas desviaciones se aleja
        cada rasgo de tu cara neutra."""
        sonrisa, boca, comisuras, cejas, ceno = z
        p = {
            "alegria": 0.7 * sonrisa + 0.5 * max(-comisuras, 0),
            "sorpresa": 0.6 * min(boca, cejas) + 0.4 * max(boca, cejas) - 0.4 * max(sonrisa, 0),
            "enfado": 0.6 * ceno + 0.6 * max(-cejas, 0) - 0.5 * max(sonrisa, 0),
            "tristeza": 0.8 * comisuras + 0.2 * ceno - 0.5 * max(sonrisa, 0) - 0.3 * max(boca, 0),
        }
        if usuario_hablando:
            # Al hablar la boca se abre y se mueve: no se puede saber si es sorpresa o tristeza
            p["sorpresa"] = p["tristeza"] = 0.0
            p["alegria"] = 0.7 * sonrisa
        return p

    def analizar(self, imagen, usuario_hablando=False):
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        rect, puntos = self.buscar_cara(imagen)
        if rect is None:
            return {"cara": None, "emocion": "ausente"}

        x, y, w, h = rect
        cara = cv2.resize(gris[y:y + h, x:x + w], (TAM_CARA, TAM_CARA),
                          interpolation=cv2.INTER_AREA)
        cara = self.preprocesar(cara)
        puntos_img = puntos      # en píxeles de la imagen (los usa el reconocedor de caras)
        if puntos is not None:   # puntos de YuNet a coordenadas de la cara normalizada
            puntos = (puntos - (x, y)) * (TAM_CARA / w, TAM_CARA / h)
        vector, dibujo = self.rasgos(cara, puntos)
        self.suave = vector if self.suave is None else 0.6 * self.suave + 0.4 * vector
        resultado = {"cara": rect, "dibujo": dibujo, "puntos_cara": puntos_img}

        if not self.calibrado:
            self.muestras.append(vector)
            resultado.update(emocion="calibrando",
                             progreso=len(self.muestras) / FOTOGRAMAS_CALIBRACION)
            if len(self.muestras) >= FOTOGRAMAS_CALIBRACION:
                m = np.array(self.muestras)
                self.media = np.median(m, axis=0)
                self.desv = np.maximum(m.std(axis=0), DESVIACION_MINIMA)
                print("  [Visión] Cara neutra calibrada: " +
                      ", ".join(f"{n} {val:.3f}" for n, val in zip(RASGOS, self.media)))
            return resultado

        z = (self.suave - self.media) / self.desv
        puntos = self.puntuar(z, usuario_hablando)
        mejor = max(puntos, key=puntos.get)
        emocion = mejor if puntos[mejor] >= UMBRAL_EMOCION else "neutral"
        if emocion == "neutral" and not usuario_hablando:
            # La referencia se adapta despacio (cambios de luz, de postura...)
            self.media = 0.995 * self.media + 0.005 * self.suave
        resultado.update(emocion=emocion, puntos=puntos)
        return resultado


# ---------------------------------------------------------------------
# Quién eres: LBPH (Local Binary Pattern Histograms, Ahonen et al. 2006) hecho a mano con
# NumPy. Nada de redes neuronales:
#   1. Cascada de Haar -> recorte de la cara (sin pelo ni fondo), 100x100, CLAHE.
#   2. LBP: cada píxel se compara con sus 8 vecinos -> número de 8 bits. Se usan solo los
#      patrones "uniformes" (bordes, esquinas, manchas): 58 + 1 para el resto = 59 valores.
#   3. La cara se parte en 8x8 celdas y se hace el histograma de LBP de cada una.
#   4. Se compara con las fotos de la base de datos con la distancia chi-cuadrado y gana
#      el vecino más cercano. Si está demasiado lejos de todos: "desconocido".
# ---------------------------------------------------------------------
TAM_RECONOCER = 100
CELDAS_LBP = 8
MARGEN_HORIZONTAL_CARA = 0.12     # recorte lateral del rectángulo de Haar
MARGEN_VERTICAL_ARRIBA = 0.12
MARGEN_VERTICAL_ABAJO = 0.95
FOTOS_MAS_PARECIDAS = 3           # media de las N más cercanas por persona
# Lo estricto que es al decir quién eres. El umbral de cada persona se saca de cuánto se
# parecen sus propias fotos entre sí: con 1.0 solo te acepta si te pareces a tus fotos tanto
# como ellas se parecen entre sí. Más bajo (0.9) = más estricto (menos errores con
# desconocidos, pero a veces no te reconocerá); más alto (1.2) = más permisivo.
EXIGENCIA_RECONOCIMIENTO = 1.0
PERCENTIL_CALIBRACION = 85        # qué parte de tus propias fotos tiene que quedar dentro
SEPARACION_MINIMA = 0.85          # con varias personas: el mejor tiene que ganar con margen
FOTOS_VECINAS_EXCLUIDAS = 2       # al calibrar no se compara una foto con las tomadas justo
                                  # antes/después (son casi iguales y engañan)
VOTOS_PARA_RECONOCER = 0.8        # % de fotogramas (en ~2 s) que tienen que decir tu nombre
# Carpetas que empiezan por "_" (por ejemplo caras/_desconocidos/) son caras de OTRA gente:
# nunca se dicen como nombre, solo sirven para que el robot no confunda a los demás contigo.


def _tabla_lbp_uniforme():
    tabla = np.full(256, 58, dtype=np.uint8)
    etiqueta = 0
    for codigo in range(256):
        bits = [(codigo >> i) & 1 for i in range(8)]
        saltos = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if saltos <= 2:
            tabla[codigo] = etiqueta
            etiqueta += 1
    return tabla


TABLA_LBP = _tabla_lbp_uniforme()


def sin_tildes(texto):
    """'Martín' -> 'Martin' (cv2.putText no sabe escribir tildes)."""
    t = unicodedata.normalize("NFD", texto)
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


class ReconocedorCaras:
    """Reconoce a las personas de CARPETA_CARAS con LBPH + vecino más cercano."""

    EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".webp"}

    def __init__(self, carpeta=CARPETA_CARAS, umbral=UMBRAL_RECONOCIMIENTO):
        self.detector = DetectorCaras(ancho_max=ANCHO_DETECCION, min_vecinos=5)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self.nombres, self.modelos = [], None   # un nombre por fila de self.modelos
        self.num_foto = []                      # nº de foto dentro de su carpeta (por fila)
        self.umbral_fijo = umbral               # si lo pones a mano, manda sobre el automático
        self.umbrales = {}                      # umbral automático de cada persona
        self.cargar(carpeta)

    def recortar(self, gris, rect):
        """De la caja de Haar se queda con la parte interior (ojos, nariz, boca)."""
        x, y, w, h = rect
        x0, x1 = x + int(MARGEN_HORIZONTAL_CARA * w), x + int((1 - MARGEN_HORIZONTAL_CARA) * w)
        y0, y1 = y + int(MARGEN_VERTICAL_ARRIBA * h), y + int(MARGEN_VERTICAL_ABAJO * h)
        recorte = gris[max(y0, 0):y1, max(x0, 0):x1]
        if recorte.size == 0:
            return None
        recorte = cv2.resize(recorte, (TAM_RECONOCER, TAM_RECONOCER), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(self.clahe.apply(recorte), (3, 3), 0)

    @staticmethod
    def histograma_lbp(cara):
        img = cara.astype(np.int16)
        centro = img[1:-1, 1:-1]
        alto, ancho = centro.shape
        codigo = np.zeros(centro.shape, dtype=np.uint8)
        vecinos = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
        for bit, (dy, dx) in enumerate(vecinos):
            vecino = img[1 + dy:1 + dy + alto, 1 + dx:1 + dx + ancho]
            codigo |= (vecino >= centro).astype(np.uint8) << bit
        etiquetas = TABLA_LBP[codigo].astype(np.int32)
        fila = (np.arange(alto) * CELDAS_LBP // alto)[:, None]
        col = (np.arange(ancho) * CELDAS_LBP // ancho)[None, :]
        celda = fila * CELDAS_LBP + col
        h = np.bincount((celda * 59 + etiquetas).ravel(),
                        minlength=CELDAS_LBP * CELDAS_LBP * 59)
        h = h.reshape(CELDAS_LBP * CELDAS_LBP, 59).astype(np.float32)
        h /= h.sum(axis=1, keepdims=True) + 1e-9      # cada celda suma 1
        return h.ravel()

    @staticmethod
    def chi2(h, modelos):
        """Distancia chi-cuadrado de h a cada fila de modelos (0 = idénticas)."""
        return 0.5 * (((modelos - h) ** 2) / (modelos + h + 1e-9)).sum(axis=1)

    def buscar_cara(self, imagen):
        """Caja de la cara más grande con el detector de caras de OpenCV, o None."""
        return self.detector.mayor(imagen)[0]

    def cargar(self, carpeta):
        carpeta = Path(carpeta)
        if not carpeta.is_dir():
            print(f"  [Caras] No hay base de datos ({carpeta}). Crea una carpeta por persona "
                  "o usa --registrar NOMBRE.")
            return
        nombres, modelos, num_foto = [], [], []
        for persona in sorted(d for d in carpeta.iterdir() if d.is_dir()):
            n, sin_cara = 0, 0
            for foto in sorted(persona.iterdir()):
                if foto.suffix.lower() not in self.EXTENSIONES:
                    continue
                img = cv2.imread(str(foto), cv2.IMREAD_COLOR)   # en color: YuNet lo necesita
                if img is None:
                    continue
                if max(img.shape[:2]) > 800:   # fotos de móvil: más pequeñas para buscar la cara
                    f = 800 / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                rect = self.buscar_cara(img)
                if rect is None:
                    # Sin cara detectada no se usa: la foto entera no tiene el mismo encuadre
                    # que las caras de la cámara y estropearía la comparación y el umbral
                    sin_cara += 1
                    continue
                cara = self.recortar(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), rect)
                if cara is None:
                    continue
                # La foto y su espejo (la cara es casi simétrica: el doble de ejemplos)
                for c in (cara, cv2.flip(cara, 1)):
                    modelos.append(self.histograma_lbp(c))
                    nombres.append(persona.name)
                    num_foto.append(n)
                n += 1
            tipo = " (otra gente, solo para no confundirla)" if persona.name.startswith("_") else ""
            descartadas = f", {sin_cara} descartadas porque no encuentro la cara" if sin_cara else ""
            print(f"  [Caras] {persona.name}: {n} fotos{tipo}{descartadas}" if n else
                  f"  [Caras] {persona.name}: no hay fotos válidas{descartadas}")
            if sin_cara and sin_cara >= n:
                print(f"  [Caras] CONSEJO: vuelve a hacer las fotos de {persona.name} con el detector "
                      f"nuevo:  ./ejecutar_emociones.sh --registrar {persona.name}")
        if not modelos:
            print(f"  [Caras] La base de datos {carpeta} está vacía.")
            return
        self.nombres, self.modelos = nombres, np.array(modelos)
        self.num_foto = np.array(num_foto)
        self._calibrar()
        conocidas = [p for p in dict.fromkeys(nombres) if not p.startswith("_")]
        if not conocidas:
            print("  [Caras] Solo hay caras de otra gente: no reconoceré a nadie por su nombre.")
        for p in conocidas:
            print(f"  [Caras] Umbral de {p}: {self.umbral_de(p):.1f}")
        if len(set(nombres)) == 1:
            print("  [Caras] CONSEJO: con una sola persona es fácil confundir a otros con ella. "
                  "Añade fotos de otra gente en caras/_desconocidos/ (o registra a más personas).")

    def _distancia_persona(self, d, nombre, excluir=None):
        """Media de las N fotos de 'nombre' más parecidas (d = distancias a todas las filas)."""
        filas = np.array([n == nombre for n in self.nombres])
        if excluir is not None:
            filas &= ~excluir
        if not filas.any():
            return np.inf
        return float(np.sort(d[filas])[:FOTOS_MAS_PARECIDAS].mean())

    def _calibrar(self):
        """Umbral de cada persona, medido con la MISMA cuenta que se usa al reconocer:
        cada foto se compara con el resto de fotos de esa persona (sin las casi iguales,
        tomadas justo antes o después). Si hay fotos de otras personas, el umbral se
        baja para quedar por debajo de lo que se parecen los demás."""
        nombres = np.array(self.nombres)
        propias, ajenas = {}, {}
        for i in range(0, len(self.modelos), 2):      # solo fotos originales, no espejos
            persona = nombres[i]
            d = self.chi2(self.modelos[i], self.modelos)
            vecinas = (nombres == persona) & (np.abs(self.num_foto - self.num_foto[i])
                                               <= FOTOS_VECINAS_EXCLUIDAS)
            propia = self._distancia_persona(d, persona, excluir=vecinas)
            if np.isfinite(propia):
                propias.setdefault(persona, []).append(propia)
            for otra in set(nombres) - {persona}:     # lo que se parece a otra persona
                ajenas.setdefault(otra, []).append(self._distancia_persona(d, otra))

        for persona in set(nombres):
            if persona not in propias:
                self.umbrales[persona] = 0.0          # una sola foto: no se puede calibrar
                continue
            umbral = EXIGENCIA_RECONOCIMIENTO * np.percentile(propias[persona],
                                                              PERCENTIL_CALIBRACION)
            if persona in ajenas:
                # Por debajo de casi todas las caras de otra gente (el 5 % más parecido)
                umbral = min(umbral, np.percentile(ajenas[persona], 5))
            self.umbrales[persona] = float(umbral)

    def umbral_de(self, persona):
        if self.umbral_fijo is not None:
            return float(self.umbral_fijo)
        return self.umbrales.get(persona, 0.0)

    @property
    def listo(self):
        return self.modelos is not None and any(not n.startswith("_") for n in self.nombres)

    tipo = "LBPH (visión clásica)"

    @staticmethod
    def texto(dist, umbral):
        """Lo que se escribe en la ventana de vídeo debajo del nombre."""
        return f"dist {dist:.1f} / {umbral:.1f}"

    def reconocer(self, imagen, rect, puntos=None):
        """Devuelve (nombre o None si no está seguro, distancia, umbral de esa persona)."""
        if not self.listo:
            return None, float("inf"), 0.0
        gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        cara = self.recortar(gris, rect)
        if cara is None:
            return None, float("inf"), 0.0
        d = self.chi2(self.histograma_lbp(cara), self.modelos)
        distancias = sorted((self._distancia_persona(d, p), p) for p in set(self.nombres))
        dist, mejor = distancias[0]
        umbral = self.umbral_de(mejor)
        if mejor.startswith("_"):                  # se parece más a otra gente
            return None, dist, umbral
        if dist > umbral:                          # no se parece lo bastante
            return None, dist, umbral
        if len(distancias) > 1 and dist > SEPARACION_MINIMA * distancias[1][0]:
            return None, dist, umbral              # duda entre dos personas
        return mejor, dist, umbral


# ---------------------------------------------------------------------
# Quién eres, versión buena: SFace (cv2.FaceRecognizerSF), el reconocedor de caras de OpenCV.
#   1. YuNet encuentra la cara y sus 5 puntos (ojos, nariz, comisuras).
#   2. Con esos puntos la cara se endereza y se recorta siempre igual (alignCrop, 112x112).
#   3. SFace la convierte en 128 números ("huella" de la cara) que casi no cambian con la luz,
#      la expresión o las gafas, pero sí de una persona a otra.
#   4. Se compara con las huellas de la base de datos (similitud coseno: 1 = idénticas,
#      0 = nada que ver). Con SIMILITUD_SFACE o más -> es esa persona; si no -> desconocida.
# Para usarlo igual que LBPH se trabaja con "distancia" = 1 - similitud (menos = más parecido).
# ---------------------------------------------------------------------
FOTOS_MAS_PARECIDAS_SFACE = 3
MARGEN_SFACE = 0.08               # con varias personas: el mejor tiene que ganar por este margen


def buscar_modelo_sface():
    """El modelo de SFace: MODELO_SFACE o cualquier 'face_recognition_sface*.onnx' cercano."""
    if MODELO_SFACE.is_file():
        return MODELO_SFACE
    for lugar in (CARPETA, Path.home() / "Descargas", Path.home() / "Downloads"):
        if lugar.is_dir():
            patron = "**/face_recognition_sface*.onnx" if lugar == CARPETA else "face_recognition_sface*.onnx"
            encontrados = sorted(p for p in lugar.glob(patron) if p.is_file())
            if encontrados:
                return encontrados[-1]
    return None


class ReconocedorSFace:
    """Reconoce a las personas de CARPETA_CARAS con YuNet + SFace (mismo uso que ReconocedorCaras)."""

    EXTENSIONES = ReconocedorCaras.EXTENSIONES
    tipo = "SFace (cv2.FaceRecognizerSF)"

    def __init__(self, carpeta=CARPETA_CARAS, similitud=SIMILITUD_SFACE):
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError(f"tu OpenCV {cv2.__version__} no trae FaceRecognizerSF")
        modelo = buscar_modelo_sface()
        if modelo is None:
            raise RuntimeError(f"no encuentro el modelo de SFace. Ponlo en {MODELO_SFACE}")
        if modelo.stat().st_size < 10_000_000:
            raise RuntimeError(f"{modelo} está mal descargado (debería ocupar unos 37 MB)")
        self.detector = DetectorCaras(ancho_max=640)
        if self.detector.yunet is None:
            raise RuntimeError("SFace necesita los puntos de la cara de YuNet (no hay YuNet)")
        self.sface = cv2.FaceRecognizerSF.create(str(modelo), "")
        self.umbral = 1.0 - similitud
        self.nombres, self.modelos = [], None
        self.cargar(carpeta)

    @staticmethod
    def texto(dist, umbral):
        return f"parecido {100 * (1 - dist):.0f}% / min {100 * (1 - umbral):.0f}%"

    def huella(self, imagen, rect, puntos):
        """Vector de 128 números (normalizado) de la cara, o None."""
        if puntos is None or imagen.ndim != 3:
            return None
        fila = np.array([*rect, *np.asarray(puntos, np.float32).ravel(), 1.0], dtype=np.float32)
        try:
            alineada = self.sface.alignCrop(imagen, fila)
            v = self.sface.feature(alineada).ravel().astype(np.float32)
        except cv2.error:
            return None
        n = np.linalg.norm(v)
        return v / n if n > 0 else None

    def cargar(self, carpeta):
        carpeta = Path(carpeta)
        if not carpeta.is_dir():
            print(f"  [Caras] No hay base de datos ({carpeta}). Crea una carpeta por persona "
                  "o usa --registrar NOMBRE.")
            return
        nombres, modelos = [], []
        for persona in sorted(d for d in carpeta.iterdir() if d.is_dir()):
            n, sin_cara = 0, 0
            for foto in sorted(persona.iterdir()):
                if foto.suffix.lower() not in self.EXTENSIONES:
                    continue
                img = cv2.imread(str(foto), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                if max(img.shape[:2]) > 800:
                    f = 800 / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                rect, puntos = self.detector.mayor(img, tam_min=8)
                v = self.huella(img, rect, puntos) if rect is not None else None
                if v is None:
                    sin_cara += 1
                    continue
                modelos.append(v)
                nombres.append(persona.name)
                n += 1
            tipo = " (otra gente, solo para no confundirla)" if persona.name.startswith("_") else ""
            descartadas = f", {sin_cara} descartadas porque no encuentro la cara" if sin_cara else ""
            print(f"  [Caras] {persona.name}: {n} fotos{tipo}{descartadas}" if n else
                  f"  [Caras] {persona.name}: no hay fotos válidas{descartadas}")
        if not modelos:
            print(f"  [Caras] La base de datos {carpeta} está vacía.")
            return
        self.nombres, self.modelos = np.array(nombres), np.array(modelos)
        if not self.listo:
            print("  [Caras] Solo hay caras de otra gente: no reconoceré a nadie por su nombre.")
        print(f"  [Caras] Reconozco a alguien si se parece al menos un "
              f"{100 * (1 - self.umbral):.0f}% a sus fotos (SIMILITUD_SFACE).")

    def umbral_de(self, persona):
        return self.umbral

    @property
    def listo(self):
        return self.modelos is not None and any(not n.startswith("_") for n in self.nombres)

    def reconocer(self, imagen, rect, puntos=None):
        """Devuelve (nombre o None si no está seguro, distancia = 1 - similitud, umbral)."""
        if not self.listo:
            return None, float("inf"), self.umbral
        v = self.huella(imagen, rect, puntos)
        if v is None:
            return None, float("inf"), self.umbral
        similitud = self.modelos @ v
        por_persona = sorted(
            (1.0 - float(np.sort(similitud[self.nombres == p])[-FOTOS_MAS_PARECIDAS_SFACE:].mean()), p)
            for p in set(self.nombres))
        dist, mejor = por_persona[0]
        if mejor.startswith("_") or dist > self.umbral:
            return None, dist, self.umbral
        if len(por_persona) > 1 and por_persona[1][0] - dist < MARGEN_SFACE:
            return None, dist, self.umbral         # duda entre dos personas
        return str(mejor), dist, self.umbral


def crear_reconocedor():
    """El reconocedor que diga RECONOCEDOR_CARAS (SFace si se puede), o None."""
    if RECONOCEDOR_CARAS in ("auto", "sface"):
        try:
            r = ReconocedorSFace()
            print(f"  [Caras] Reconocedor: {r.tipo}.")
            return r if r.listo else None
        except Exception as e:
            if RECONOCEDOR_CARAS == "sface":
                raise
            print(f"  [Caras] Sin SFace ({e}). Uso LBPH, que se equivoca bastante más.")
    r = ReconocedorCaras()
    print(f"  [Caras] Reconocedor: {r.tipo}.")
    return r if r.listo else None


class CamaraPC:
    """Webcam del PC. Lee en segundo plano y entrega siempre la imagen más reciente."""

    def __init__(self, indice):
        self.cap = cv2.VideoCapture(indice)
        if not self.cap.isOpened():
            raise RuntimeError(f"no puedo abrir la webcam {indice}")
        self.ultima, self.nueva = None, threading.Event()
        self.cerrojo, self.activa = threading.Lock(), True
        self.hilo = threading.Thread(target=self._leer_siempre, daemon=True)
        self.hilo.start()

    def _leer_siempre(self):
        while self.activa:
            ok, img = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.cerrojo:
                self.ultima = img
            self.nueva.set()

    def leer(self):
        if not self.nueva.wait(1.0):
            return None
        self.nueva.clear()
        with self.cerrojo:
            return self.ultima

    def cerrar(self):
        self.activa = False
        self.hilo.join(timeout=1)
        self.cap.release()


class CamaraFurhat:
    """Cámara del robot por ZeroMQ. Se queda con la imagen más reciente y salta los
    mensajes de metadatos (JSON)."""

    # Si la red es más lenta que la cámara (p. ej. el punto de acceso de un móvil), las imágenes
    # se acumulan en una cola DENTRO DEL ROBOT y el retraso crece sin parar. Con la marca de
    # tiempo de los metadatos se mide el retraso y, si se pasa, se reconecta: el robot tira la cola.
    RETRASO_MAXIMO = 0.35  # segundos

    def __init__(self, ip, puerto):
        import zmq
        self.zmq = zmq
        self.direccion = f"tcp://{ip}:{puerto}"
        self.contexto = zmq.Context()
        self.socket = None
        self.ultima, self.nueva = None, threading.Event()
        self.cerrojo, self.activa = threading.Lock(), True
        self.desfase_min = None      # menor (reloj PC - reloj robot) visto = retraso ~0
        self.reconexiones = 0
        self.hilo = threading.Thread(target=self._recibir_siempre, daemon=True)
        self.hilo.start()

    def _conectar(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.contexto.socket(self.zmq.SUB)
        self.socket.setsockopt(self.zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(self.zmq.RCVHWM, 4)
        self.socket.connect(self.direccion)

    def _retraso(self, datos):
        """Retraso aproximado de la imagen según la marca de tiempo del robot."""
        try:
            marca = float(json.loads(datos)["timestamp"])
        except Exception:
            return 0.0
        desfase = time.time() - marca
        if self.desfase_min is None or desfase < self.desfase_min:
            self.desfase_min = desfase
        return desfase - self.desfase_min

    def _recibir_siempre(self):
        self._conectar()
        while self.activa:
            try:
                if not self.socket.poll(500):
                    continue
                datos = self.socket.recv()
            except self.zmq.ZMQError:
                if not self.activa:
                    break
                time.sleep(0.2)
                self._conectar()
                continue
            if datos[:1] == b"{":
                if self._retraso(datos) > self.RETRASO_MAXIMO:
                    self.reconexiones += 1
                    if self.reconexiones in (1, 10, 100):
                        print("  [Cámara] La red no da abasto con el vídeo del robot: "
                              "reconecto para no ir con retraso (mejor un router o cable).")
                    self._conectar()
                continue
            with self.cerrojo:
                self.ultima = datos
            self.nueva.set()

    def leer(self):
        if not self.nueva.wait(1.0):
            return None
        self.nueva.clear()
        with self.cerrojo:
            datos = self.ultima
        return cv2.imdecode(np.frombuffer(datos, dtype=np.uint8), cv2.IMREAD_COLOR)

    def cerrar(self):
        self.activa = False
        self.hilo.join(timeout=1)
        if self.socket is not None:
            self.socket.close(linger=0)
        self.contexto.term()


class VotacionTemporal:
    """Cuenta votos en una ventana de tiempo y devuelve el ganador si supera un mínimo.
    Se usa para suavizar la emoción y el reconocimiento de personas (no reaccionar a
    un fotograma suelto)."""

    def __init__(self, ventana_segundos, fraccion_minima, votos_minimos):
        self.ventana = ventana_segundos
        self.fraccion_minima = fraccion_minima
        self.votos_minimos = votos_minimos
        self._votos = deque()

    def añadir(self, voto, ahora=None):
        ahora = ahora or time.time()
        self._votos.append((ahora, voto))
        while self._votos and ahora - self._votos[0][0] > self.ventana:
            self._votos.popleft()

    def ganador(self):
        if len(self._votos) < self.votos_minimos:
            return None
        recuento = {}
        for _, v in self._votos:
            recuento[v] = recuento.get(v, 0) + 1
        mejor = max(recuento, key=recuento.get)
        if recuento[mejor] < self.fraccion_minima * len(self._votos):
            return None
        return mejor

    def fraccion(self, voto):
        """Qué parte de los votos de la ventana son para 'voto'."""
        if not self._votos:
            return 0.0
        return sum(v == voto for _, v in self._votos) / len(self._votos)

    def limpiar(self):
        self._votos.clear()


class Vision(threading.Thread):
    """Analiza la cámara en segundo plano, suaviza la emoción en el tiempo, mantiene el estado
    interno del robot y le cambia la cara (expresión + luz) según la matriz de emociones."""

    # Umbrales de temporización (segundos)
    SEGUNDOS_OLVIDO_CARA = 8.0        # sin ver cara, se recalibra con la siguiente persona
    SEGUNDOS_REPONER_CARA = 5.0       # gestos de habla borran la expresión: se repone
    SEGUNDOS_EMOCION_RECIENTE = 6.0   # margen para "última emoción fuerte" en el prompt

    def __init__(self, fuente, hablante):
        super().__init__(daemon=True)
        self.fuente, self.hablante = fuente, hablante
        self.analizador = AnalizadorEmociones()
        self.cerrojo = threading.Lock()
        self.parado = threading.Event()
        self.usuario_hablando = False
        self.fotograma = None
        self.votacion_emocion = VotacionTemporal(SEGUNDOS_VOTACION, 0.6, 3)
        self.votacion_persona = VotacionTemporal(2.0, VOTOS_PARA_RECONOCER, 10)
        self.emocion, self.desde = "ausente", time.time()
        self.ultima_fuerte, self.t_fuerte = None, 0.0
        self.comentada = False
        self.ultimo_comentario, self.comentadas = 0.0, {}
        self.sin_comentarios_hasta = 0.0
        self.valencia, self.activacion = 0.0, 0.1       # estado interno simulado
        self.ultima_cara = time.time()
        self.ultimo_aplicar = 0.0
        self.pedir_recalibrar = False
        self.aviso_robot = False
        # Quién es la persona (reconocimiento de caras)
        self.reconocedor = None
        if USAR_RECONOCIMIENTO:
            try:
                self.reconocedor = crear_reconocedor()
            except Exception as e:
                print(f"  [Caras] Sin reconocimiento de caras ({e}).")
        self.persona, self.ultima_dist = None, None     # None = desconocida o nadie
        self.desconocido = False                        # True = hay alguien que no conozco
        self.ultimo_umbral = 0.0
        self.saludadas, self.saludo_hecho = {}, True
        self.saludo_desconocido_hecho, self.ultimo_saludo_desconocido = True, -1e9

    # ---------- bucle de la cámara ----------
    def run(self):
        periodo = 1.0 / FPS_VISION
        ultima_imagen, avisado, error_avisado = time.time(), False, False
        while not self.parado.is_set():
            t0 = time.time()
            try:
                img = self.fuente.leer()
            except Exception:
                img = None
            if img is None:
                if not avisado and time.time() - ultima_imagen > 5:
                    print("  [Visión] AVISO: no llegan imágenes de la cámara. Si es la del robot, "
                          "activa 'Camera feed' en su web; o pon FUENTE_CAMARA = \"pc\".")
                    avisado = True
                continue
            ultima_imagen = time.time()
            try:
                self._procesar(img)
            except Exception:
                if not error_avisado:
                    traceback.print_exc()
                    error_avisado = True
            espera = periodo - (time.time() - t0)
            if espera > 0:
                self.parado.wait(espera)

    def _procesar(self, imagen):
        """Un fotograma completo: detectar, reconocer, votar, actualizar estado y dibujar."""
        if self.pedir_recalibrar:
            self._recalibrar_analizador()

        resultado = self.analizador.analizar(imagen, self.usuario_hablando)

        if resultado["cara"] is not None:
            self.ultima_cara = time.time()
            self._reconocer_persona(imagen, resultado["cara"], resultado.get("puntos_cara"))
        elif self._persona_se_ha_ido():
            self._olvidar_persona()

        self._actualizar_emocion(resultado)
        self._actualizar_estado_interno()
        self._reponer_expresion_si_hace_falta()

        with self.cerrojo:
            self.fotograma = self._dibujar(imagen, resultado)

    def _recalibrar_analizador(self):
        self.analizador.recalibrar()
        self.pedir_recalibrar = False
        print("  [Visión] Recalibrando: mira a la cámara con cara normal...")

    def _persona_se_ha_ido(self):
        return self.analizador.calibrado and time.time() - self.ultima_cara > self.SEGUNDOS_OLVIDO_CARA

    def _olvidar_persona(self):
        # Se ha ido: la próxima cara puede ser otra persona y hay que recalibrar
        self.analizador.recalibrar()
        print("  [Visión] No hay nadie: calibraré de nuevo con la próxima cara.")
        self.ultima_cara = time.time()
        self.votacion_persona.limpiar()
        if self.persona:
            print(f"  [Caras] {self.persona} se ha ido.")
        with self.cerrojo:
            self.persona, self.desconocido = None, False

    def _actualizar_emocion(self, resultado):
        """Suaviza la emoción con una ventana corta: una emoción tiene que mantenerse
        para contar. Cambia el estado si la nueva gana claramente."""
        ahora = time.time()
        voto = "neutral" if resultado["emocion"] == "calibrando" else resultado["emocion"]
        self.votacion_emocion.añadir(voto, ahora)
        ganadora = self.votacion_emocion.ganador()
        if ganadora and ganadora != self.emocion:
            self._cambiar_emocion(ganadora, ahora)

    def _actualizar_estado_interno(self):
        """El estado interno (valencia/activación) tiende poco a poco al de la fila actual.
        Se recuerda la última emoción no neutral para el prompt de Llama."""
        fila = MATRIZ_EMOCIONES[self.emocion]
        self.valencia += 0.05 * (fila["valencia"] - self.valencia)
        self.activacion += 0.05 * (fila["activacion"] - self.activacion)
        if self.emocion not in ("neutral", "ausente"):
            self.ultima_fuerte, self.t_fuerte = self.emocion, time.time()

    def _reponer_expresion_si_hace_falta(self):
        # Otros gestos (al hablar, al cantar) pueden borrar la expresión: se repone cada poco
        if time.time() - self.ultimo_aplicar > self.SEGUNDOS_REPONER_CARA:
            self.aplicar_cara(self.emocion)

    def _reconocer_persona(self, imagen, rect, puntos=None):
        """Quién es, votando ~2 s. Para decir un nombre, la gran mayoría de fotogramas
        (VOTOS_PARA_RECONOCER) tiene que estar de acuerdo; para pasar a "desconocido"
        basta con que bastantes fotogramas duden (mejor no reconocer que equivocarse)."""
        if not self.reconocedor:
            return
        nombre, dist, umbral = self.reconocedor.reconocer(imagen, rect, puntos)
        self.ultima_dist, self.ultimo_umbral = dist, umbral
        self.votacion_persona.añadir(nombre or "?")
        ganador = self.votacion_persona.ganador()       # None si no hay mayoría clara
        if ganador and ganador != "?":
            nuevo = ganador
        elif self.votacion_persona.fraccion("?") >= 1 - VOTOS_PARA_RECONOCER + 0.2:
            nuevo = None
        else:
            return
        if nuevo != self.persona or (nuevo is None and not self.desconocido):
            with self.cerrojo:
                self.persona = nuevo
                self.saludo_hecho = nuevo is None
                if nuevo is None:                       # hay alguien, pero no lo conozco
                    self.desconocido, self.saludo_desconocido_hecho = True, False
                else:
                    self.desconocido = False
            if np.isfinite(dist):
                print(f"  [Caras] Veo a: {nuevo or 'alguien que no conozco'}  "
                      f"({self.reconocedor.texto(dist, umbral)})")
            else:
                print(f"  [Caras] Veo a: {nuevo or 'alguien que no conozco'}")

    def saludo_desconocido_pendiente(self):
        """True si acaba de aparecer alguien que no conoce y toca saludarle."""
        if not SALUDAR_DESCONOCIDOS:
            return False
        ahora = time.time()
        with self.cerrojo:
            if (not self.desconocido or self.saludo_desconocido_hecho
                    or ahora < self.sin_comentarios_hasta
                    or ahora - self.ultimo_saludo_desconocido < SEGUNDOS_RESALUDAR):
                return False
            self.saludo_desconocido_hecho = True
            self.ultimo_saludo_desconocido = self.ultimo_comentario = ahora
            return True

    def saludo_pendiente(self):
        """Nombre de una persona recién reconocida a la que saludar, o None."""
        if not SALUDAR_CONOCIDOS:
            return None
        ahora = time.time()
        with self.cerrojo:
            nombre = self.persona
            if (not nombre or self.saludo_hecho or ahora < self.sin_comentarios_hasta
                    or ahora - self.saludadas.get(nombre, -1e9) < SEGUNDOS_RESALUDAR):
                return None
            self.saludo_hecho = True
            self.saludadas[nombre] = self.ultimo_comentario = ahora
            return nombre

    def persona_actual(self):
        with self.cerrojo:
            return self.persona

    def _cambiar_emocion(self, emocion, ahora):
        with self.cerrojo:
            self.emocion, self.desde, self.comentada = emocion, ahora, False
        fila = MATRIZ_EMOCIONES[emocion]
        print(f"  [Visión] Veo: {fila['nombre']}  ->  robot {fila['estado_robot']}")
        self.aplicar_cara(emocion)

    # ---------- respuesta del robot ----------
    def aplicar_cara(self, emocion):
        """Pone la cara de la fila de la matriz (parámetros persistentes) y su luz."""
        self.ultimo_aplicar = time.time()
        fila = MATRIZ_EMOCIONES[emocion]
        robot = self.hablante.robot
        if not robot:
            return
        parametros = {p: 0.0 for p in PARAMS_CARA}
        parametros.update(fila["cara"])
        try:
            robot.gesture(body={
                "name": f"Cara_{emocion}", "class": "furhatos.gestures.Gesture",
                "frames": [{"time": [0.5], "persist": True, "params": parametros}],
            }, blocking=False)
        except Exception as e:
            if not self.aviso_robot:
                print(f"  [Visión] No puedo cambiar la cara del robot ({e}).")
                self.aviso_robot = True
        self.hablante.luz(*fila["luz"])
        if CAMBIAR_PERSONAJE and fila.get("personaje"):
            try:
                robot.set_face(character=fila["personaje"])
            except Exception:
                pass

    def reaccion_pendiente(self):
        """Devuelve una emoción que el robot debería comentar ahora, o None."""
        if not REACCIONAR_A_EMOCIONES:
            return None
        ahora = time.time()
        with self.cerrojo:
            emocion = self.emocion
            if (not MATRIZ_EMOCIONES[emocion]["frases"] or self.comentada
                    or ahora - self.desde < SEGUNDOS_EMOCION_ESTABLE
                    or ahora < self.sin_comentarios_hasta
                    or ahora - self.ultimo_comentario < SEGUNDOS_ENTRE_COMENTARIOS
                    or ahora - self.comentadas.get(emocion, -1e9) < SEGUNDOS_REPETIR_COMENTARIO):
                return None
            self.comentada = True
            self.ultimo_comentario = self.comentadas[emocion] = ahora
            return emocion

    def pausar_comentarios(self, segundos):
        self.sin_comentarios_hasta = time.time() + segundos

    def emocion_reciente(self):
        """La emoción actual o, si ahora es neutral, la última clara de hace menos de unos
        segundos (mientras hablas la boca se mueve y algunas emociones dejan de verse)."""
        with self.cerrojo:
            if self.emocion not in ("neutral", "ausente"):
                return self.emocion
            if self.ultima_fuerte and time.time() - self.t_fuerte < self.SEGUNDOS_EMOCION_RECIENTE:
                return self.ultima_fuerte
            return self.emocion

    def contexto_dialogo(self):
        """Frase para el prompt de Llama según la matriz (estrategia de diálogo)."""
        fila = MATRIZ_EMOCIONES[self.emocion_reciente()]
        persona = self.persona_actual()
        quien = (f"Reconoces por la cara a la persona con la que hablas: se llama {persona}. "
                 "Puedes llamarla por su nombre de vez en cuando. ") if persona else (
                 "No reconoces a la persona con la que hablas: no sabes cómo se llama, "
                 "no te inventes ningún nombre. ")
        if not fila["estrategia"]:
            return quien.strip()
        return (f"{quien}Por la cámara ves que la persona muestra {fila['nombre']}. "
                f"Tu estado interno es: {fila['estado_robot']}. {fila['estrategia']}")

    def avisar_hablando(self, hablando):
        self.usuario_hablando = hablando

    def recalibrar(self):
        self.pedir_recalibrar = True

    def ultimo_fotograma(self):
        with self.cerrojo:
            return self.fotograma

    def parar(self):
        self.parado.set()
        self.join(timeout=2)
        try:
            self.fuente.cerrar()
        except Exception:
            pass
        self.aplicar_cara("ausente")    # deja la cara del robot neutra y la luz apagada

    # ---------- ventana de vídeo ----------
    def _dibujar(self, imagen, resultado):
        imagen = imagen.copy()
        etiqueta = resultado["emocion"]
        color = COLORES_VIDEO.get(etiqueta, (255, 255, 255))
        if resultado["cara"] is not None:
            x, y, w, h = resultado["cara"]
            P = lambda u, v: (int(x + u * w / TAM_CARA), int(y + v * h / TAM_CARA))
            d = resultado["dibujo"]
            cv2.rectangle(imagen, (x, y), (x + w, y + h), color, 2)
            for px, py in (d["puntos"][2:] if "puntos" in d else []):   # nariz y comisuras (YuNet)
                cv2.circle(imagen, P(px, py), 3, (255, 255, 0), -1)
            for ex, ey in d["ojos"]:
                cv2.circle(imagen, P(ex, ey), 4, (0, 255, 0), -1)
            for x0, x1, fila in d["cejas"]:
                cv2.line(imagen, P(x0, fila), P(x1, fila), (255, 0, 0), 2)
            zx0, zy0, zx1, zy1 = d["ceno"]
            cv2.rectangle(imagen, P(zx0, zy0), P(zx1, zy1), (0, 255, 255), 1)
            for clave, col in (("sonrisa", (0, 200, 255)), ("boca", (0, 0, 255))):
                if clave in d:
                    bx, by, bw, bh = d[clave]
                    cv2.rectangle(imagen, P(bx, by), P(bx + bw, by + bh), col, 1)
            puntos_labios = [P(u, v) for u, v in d["labios"]]
            cv2.polylines(imagen, [np.array(puntos_labios, np.int32)], False, (255, 0, 255), 2)
            if etiqueta == "calibrando":
                etiqueta = f"calibrando {int(100 * resultado['progreso'])}% (cara normal)"
            cv2.putText(imagen, etiqueta, (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if self.reconocedor:
                quien = sin_tildes(self.persona) if self.persona else "desconocido"
                if self.ultima_dist is not None and np.isfinite(self.ultima_dist):
                    quien += f"  ({self.reconocedor.texto(self.ultima_dist, self.ultimo_umbral)})"
                col_q = (0, 220, 0) if self.persona else (0, 0, 255)
                cv2.putText(imagen, quien, (x, y + h + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(imagen, quien, (x, y + h + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_q, 2)

        estable = MATRIZ_EMOCIONES[self.emocion]
        lineas = [f"Emocion: {normalizar(estable['nombre'])}",
                  f"Robot: {normalizar(estable['estado_robot'])}  "
                  f"(valencia {self.valencia:+.2f}, activacion {self.activacion:.2f})"]
        if self.usuario_hablando:
            lineas.append("(estas hablando)")
        for i, texto in enumerate(lineas):
            cv2.putText(imagen, texto, (10, 25 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(imagen, texto, (10, 25 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        # Barras con la puntuación de cada emoción (la línea es el umbral)
        alto = imagen.shape[0]
        for i, (emo, valor) in enumerate((resultado.get("puntos") or {}).items()):
            y0 = alto - 20 - 22 * i
            largo = int(np.clip(valor, 0, 2 * UMBRAL_EMOCION) / (2 * UMBRAL_EMOCION) * 150)
            cv2.rectangle(imagen, (90, y0 - 12), (90 + largo, y0), COLORES_VIDEO[emo], -1)
            cv2.line(imagen, (165, y0 - 14), (165, y0 + 2), (255, 255, 255), 1)
            cv2.putText(imagen, emo, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return imagen


def abrir_camara():
    """La cámara del Furhat si se usa el robot (o FUENTE_CAMARA = "furhat"); si no, la del PC."""
    fuente_tipo = FUENTE_CAMARA
    if fuente_tipo == "auto":
        fuente_tipo = "furhat" if USAR_ROBOT else "pc"
    if fuente_tipo == "furhat":
        print(f"Cámara: la del Furhat (tcp://{IP_ROBOT}:{PUERTO_CAMARA_FURHAT})")
        return CamaraFurhat(IP_ROBOT, PUERTO_CAMARA_FURHAT)
    print(f"Cámara: la webcam del PC ({CAMARA_PC})")
    return CamaraPC(CAMARA_PC)


def registrar_persona(nombre):
    """Hace FOTOS_REGISTRO fotos de la cara y las guarda en caras/<nombre>/ (base de datos)."""
    carpeta = CARPETA_CARAS / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    ya = len(list(carpeta.glob("*.jpg")))
    fuente = abrir_camara()
    detector = DetectorCaras(ancho_max=ANCHO_DETECCION, min_vecinos=6)
    ventana = f"Registrando a {sin_tildes(nombre)} (Esc = parar)"
    print(f"\nRegistrando a {nombre}: mira a la cámara y mueve un poco la cabeza "
          "(gira un poco, inclina, sonríe, pon cara seria...).")
    guardadas, ultima, inicio = 0, 0.0, time.time()
    try:
        while guardadas < FOTOS_REGISTRO:
            img = fuente.leer()
            if img is None:
                if time.time() - inicio > 8 and guardadas == 0:
                    sys.exit("No llegan imágenes de la cámara. Si es la del Furhat, activa "
                             "'Camera feed' en su web; o pon FUENTE_CAMARA = \"pc\".")
                continue
            caras = [rect for rect, _ in detector.detectar(img, tam_min=5)]
            vista = img.copy()
            espera = time.time() - inicio < 2     # 2 s para colocarse
            if len(caras) == 1 and not espera and time.time() - ultima > 0.35:
                x, y, w, h = (int(v) for v in caras[0])
                m = int(0.25 * w)                 # con margen, para volver a encontrar la cara al cargar
                recorte = img[max(y - m, 0):y + h + m, max(x - m, 0):x + w + m]
                cv2.imwrite(str(carpeta / f"{ya + guardadas + 1:03d}.jpg"), recorte)
                guardadas, ultima = guardadas + 1, time.time()
            for (x, y, w, h) in caras:
                cv2.rectangle(vista, (x, y), (x + w, y + h),
                              (0, 220, 0) if len(caras) == 1 else (0, 0, 255), 2)
            texto = ("Preparate..." if espera else
                     f"{guardadas}/{FOTOS_REGISTRO} fotos" if len(caras) == 1 else
                     "Necesito ver UNA cara")
            cv2.putText(vista, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vista, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            try:
                cv2.imshow(ventana, vista)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            except cv2.error:
                pass
    finally:
        fuente.cerrar()
        cv2.destroyAllWindows()
    print(f"Guardadas {guardadas} fotos en {carpeta}. Ya tiene {ya + guardadas} en total.")


def crear_vision(hablante):
    """Abre la cámara (del robot o del PC) y arranca la visión. None si no se puede."""
    if not USAR_VISION:
        return None
    try:
        fuente = abrir_camara()
        vision = Vision(fuente, hablante)
    except Exception as e:
        print(f"AVISO: sin reconocimiento de emociones ({e}).")
        return None
    vision.start()
    print(f"Visión: caras con {vision.analizador.detector.tipo} + medidas clásicas. "
          "Mira a la cámara con cara normal unos segundos para calibrar.")
    return vision


def mostrar_video(vision, fin):
    """Ventana de vídeo (tiene que ir en el hilo principal). C = recalibrar, Esc/Q = salir."""
    ventana = "Furhat - emociones (C recalibrar, Esc salir)"
    try:
        cv2.namedWindow(ventana, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        print(f"No puedo abrir la ventana de vídeo ({e}). Sigo sin ella.")
        while not fin.wait(0.5):
            pass
        return
    while not fin.is_set():
        img = vision.ultimo_fotograma()
        if img is not None:
            cv2.imshow(ventana, img)
        tecla = cv2.waitKey(30) & 0xFF
        if tecla in (ord("c"), ord("C")):
            vision.recalibrar()
        elif tecla in (27, ord("q"), ord("Q")):
            print("\nPrograma detenido.")
            break
    cv2.destroyAllWindows()


# =====================================================================
# Programa principal
# =====================================================================
def responder(turno, historial, hablante):
    """Furhat va diciendo la respuesta que el Turno ya ha empezado a preparar.
    El historial solo se modifica cuando el turno se completa, para no tener que
    deshacer una entrada a medias si Llama falla."""
    partes = []
    while True:
        item = turno.cola_audio.get()
        if item is None:
            break
        if isinstance(item, Exception):
            print(f"Error: {item}")
            if not partes:
                hablante.decir("Perdona, me he quedado en blanco. ¿Me lo repites?")
                return
            continue
        frase, audio, opciones = item
        if not partes:
            print(f"  [desde que te callaste hasta que responde: {time.time() - turno.fin_voz:.1f} s]")
        partes.append(opciones.get("historial", frase))
        hablante.decir_preparado(frase, audio, opciones)

    if partes:
        historial.append({"role": "user", "content": turno.texto})
        historial.append({"role": "assistant", "content": " ".join(partes)})

    # Para entender "otro" / "otra" (solo con chistes, canciones y frases de Rajoy)
    turno.repertorio.ultimo = turno.especial if turno.especial in ("chiste", "cancion", "rajoy") else None
    turno.repertorio.ofrecido = None
    if turno.especial != "grado":          # se ha cambiado de tema
        turno.repertorio.guia.olvidar_tema()


PUERTO_REMOTE_API = 54321   # puerto de la skill "Remote API" del Furhat


def robot_responde(ip, puerto=PUERTO_REMOTE_API, segundos=2.0):
    """True si la Remote API del robot acepta conexiones."""
    try:
        with socket.create_connection((ip, puerto), timeout=segundos):
            return True
    except OSError:
        return False


def preparar_robot_y_voz():
    """Conecta con Furhat si procede, elige voz y arranca el servidor de audio si hace falta.
    Devuelve (robot, voz_piper, ip_pc, usar_voz_robot)."""
    global USAR_ROBOT
    robot, ip_pc = None, None
    usar_voz_robot = False
    CARPETA_AUDIO.mkdir(exist_ok=True)

    if USAR_ROBOT and not robot_responde(IP_ROBOT):
        print(f"\nAVISO: el Furhat ({IP_ROBOT}) está encendido pero no acepta órdenes en el "
              f"puerto {PUERTO_REMOTE_API}.\n"
              f"  -> Abre http://{IP_ROBOT} en el navegador, entra y arranca la skill "
              "\"Remote API\".\n"
              "Sigo SIN robot: voz por los altavoces del PC.\n")
        USAR_ROBOT = False

    if USAR_ROBOT:
        from furhat_remote_api import FurhatRemoteAPI
        print(f"Conectando con Furhat en {IP_ROBOT}...")
        robot = FurhatRemoteAPI(IP_ROBOT)

        if VOZ in ("auto", "robot"):
            nombre_voz = VOZ_ROBOT or elegir_voz_robot(robot)
            if nombre_voz:
                robot.set_voice(name=nombre_voz)
                usar_voz_robot = True
                print(f"Voz del robot: {nombre_voz}")
            elif VOZ == "robot":
                sys.exit("El robot no tiene voces offline en español. Pon VOZ = \"piper\".")
            else:
                print("El robot no tiene voz offline en español: uso Piper.")

        if not usar_voz_robot:
            iniciar_servidor_audio()
            ip_pc = ip_del_pc(IP_ROBOT)
            print(f"Sirviendo audio en http://{ip_pc}:{PUERTO_HTTP}/")
        try:
            robot.attend(user="CLOSEST")
        except Exception:
            pass

    voz_piper = None
    if not usar_voz_robot:
        from piper import PiperVoice
        if not VOZ_PIPER.exists():
            sys.exit(f"No encuentro la voz {VOZ_PIPER}. Ejecuta antes descargar_modelos.py.")
        print("Cargando voz Piper...")
        voz_piper = PiperVoice.load(str(VOZ_PIPER))
        # Primera síntesis de prueba: así la primera respuesta real no es más lenta
        sintetizar_piper(voz_piper, "Hola.", CARPETA_AUDIO / "calentamiento.wav")

    return robot, voz_piper, ip_pc, usar_voz_robot


def main():
    import ollama

    poner_modo_rendimiento()
    avisar_si_bateria()
    configurar_microfono()

    print("Cargando reconocimiento de voz (Whisper)...")
    oido = Oido()
    detector = DetectorVoz()

    cliente = ollama.Client(host=OLLAMA_HOST)
    try:
        preparar_llm(cliente)
    except SystemExit:
        raise
    except Exception as e:
        sys.exit(f"No puedo usar Ollama ({e}). Arráncalo con:  sudo systemctl start ollama")

    robot, voz_piper, ip_pc, usar_voz_robot = preparar_robot_y_voz()
    hablante = Hablante(robot, voz_piper, ip_pc, usar_voz_robot)

    imprimir_matriz()
    vision = crear_vision(hablante)
    mic = Microfono()
    umbral = calibrar_ruido(mic)
    historial = []
    repertorio = Repertorio()

    def empezar_turno(audio):
        contexto = vision.contexto_dialogo() if vision else ""
        return Turno(audio, oido, cliente, historial, hablante, repertorio, contexto, vision)

    def en_espera():
        """Si reconoce a alguien, le saluda por su nombre; si ve una emoción clara y
        mantenida, la comenta (matriz)."""
        nombre = vision.saludo_pendiente() if vision else None
        if nombre:
            frase = random.choice([f"¡Ah, eres {nombre}! Hola, {nombre}.",
                                   f"¡Anda, si es {nombre}! ¿Qué tal?",
                                   f"¡Hola, {nombre}! Te he reconocido."])
            print(f"  [Reconozco a {nombre}]")
            hablante.decir_preparado(frase, hablante.preparar(frase), {"gesto": "BigSmile"})
            historial.append({"role": "assistant", "content": frase})
            vision.aplicar_cara(vision.emocion)
            vision.pausar_comentarios(4)
            return True
        if vision and vision.saludo_desconocido_pendiente():
            frase = random.choice(["¡Hola! Creo que no nos conocemos. ¿Cómo te llamas?",
                                   "Hola, no te conozco. ¿Quién eres?",
                                   "¡Anda, una cara nueva! Hola, ¿cómo te llamas?"])
            print("  [No reconozco a esta persona]")
            hablante.decir_preparado(frase, hablante.preparar(frase), {"gesto": "Thoughtful"})
            historial.append({"role": "assistant", "content": frase})
            vision.aplicar_cara(vision.emocion)
            vision.pausar_comentarios(4)
            return True
        emocion = vision.reaccion_pendiente() if vision else None
        if not emocion:
            return False
        fila = MATRIZ_EMOCIONES[emocion]
        frase = random.choice(fila["frases"])
        print(f"  [Veo {fila['nombre']} -> el robot se siente {fila['estado_robot']}]")
        hablante.decir_preparado(frase, hablante.preparar(frase), {"gesto": fila["gesto"]})
        historial.append({"role": "assistant", "content": frase})
        repertorio.ofrecido = fila["ofrece"]
        repertorio.guia.ofrece_correo = False   # un "sí" ahora responde a este comentario
        vision.aplicar_cara(emocion)        # el gesto puede haber borrado la expresión
        vision.pausar_comentarios(3)
        return True

    fin = threading.Event()

    def conversar():
        try:
            hablante.gesto("Smile")
            hablante.decir("Hola, soy Furhat. ¿De qué te apetece hablar?")
            while True:
                print("\nEscuchando...")
                turno = escuchar(mic, detector, umbral, empezar_turno, en_espera,
                                 vision.avisar_hablando if vision else None)
                cara = (f"   [cara: {MATRIZ_EMOCIONES[vision.emocion_reciente()]['nombre']}]"
                        if vision else "")
                print(f"Tú: {turno.texto}   [Whisper: {turno.segundos_whisper:.2f} s]{cara}")

                if es_despedida(turno.texto):
                    hablante.decir("¡Hasta luego! Ha sido un placer hablar contigo.")
                    break

                hablante.gesto("Thoughtful")
                responder(turno, historial, hablante)
                if vision:
                    vision.pausar_comentarios(4)    # que no comente nada nada más contestar
        except SystemExit as e:                     # p. ej. el micrófono deja de enviar audio
            if e.code not in (None, 0):
                print(e.code)
        except Exception:
            traceback.print_exc()
        finally:
            fin.set()

    # La conversación va en un hilo; el hilo principal muestra el vídeo (OpenCV lo necesita así)
    threading.Thread(target=conversar, daemon=True).start()
    try:
        if vision and MOSTRAR_VIDEO:
            mostrar_video(vision, fin)
        else:
            while not fin.wait(0.5):
                pass
    except KeyboardInterrupt:
        print("\nPrograma detenido.")
    finally:
        fin.set()
        if vision:
            vision.parar()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--registrar":
        registrar_persona(" ".join(sys.argv[2:]))
    elif len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help"):
        print("Uso:  ./ejecutar_emociones.sh                    conversar\n"
              "      ./ejecutar_emociones.sh --registrar Eva    hacer fotos de Eva para reconocerla")
    else:
        main()