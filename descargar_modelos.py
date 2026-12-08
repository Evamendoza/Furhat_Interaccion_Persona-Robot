# -*- coding: utf-8 -*-
"""
Descarga todos los modelos que necesita el asistente (una sola vez, con internet).
Lo que ya está descargado se salta, así que se puede repetir sin problema.

    entorno/bin/python descargar_modelos.py

  modelos/piper/   voz en español de Piper (es_ES-davefx-medium)
  modelos/whisper/ Whisper "small" y "base" (faster-whisper)
  modelos/yunet/   detector de caras YuNet de OpenCV
  modelos/sface/   reconocedor de caras SFace de OpenCV
  Ollama           llama3.1:8b, llama3.2 y llama3.2:1b
"""
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
MODELOS = CARPETA / "modelos"

PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES/davefx/medium/"
ARCHIVOS = [
    (PIPER + "es_ES-davefx-medium.onnx", MODELOS / "piper" / "es_ES-davefx-medium.onnx"),
    (PIPER + "es_ES-davefx-medium.onnx.json", MODELOS / "piper" / "es_ES-davefx-medium.onnx.json"),
    ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
     "face_detection_yunet_2023mar.onnx", MODELOS / "yunet" / "face_detection_yunet_2023mar.onnx"),
    ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
     "face_recognition_sface_2021dec.onnx", MODELOS / "sface" / "face_recognition_sface_2021dec.onnx"),
]
WHISPER = ["small", "base"]
LLAMA = ["llama3.1:8b", "llama3.2", "llama3.2:1b"]


def descargar(url, destino):
    if destino.exists() and destino.stat().st_size > 1000:
        print(f"  Ya está: {destino.relative_to(CARPETA)}")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Descargando {destino.name}...")
    temporal = destino.with_suffix(destino.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(temporal, "wb") as f:
        shutil.copyfileobj(r, f)
    temporal.rename(destino)


def main():
    errores = []

    print("Voz Piper y modelos de caras")
    for url, destino in ARCHIVOS:
        try:
            descargar(url, destino)
        except Exception as e:
            errores.append(f"{destino.name}: {e}")

    print("Whisper")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from faster_whisper import WhisperModel
    for nombre in WHISPER:
        try:
            WhisperModel(nombre, device="cpu", compute_type="int8",
                         download_root=str(MODELOS / "whisper"))
            print(f"  Whisper '{nombre}' listo.")
        except Exception as e:
            errores.append(f"Whisper {nombre}: {e}")

    print("Llama (Ollama)")
    if not shutil.which("ollama"):
        errores.append("Ollama no está instalado (ejecuta instalar.sh)")
    else:
        for modelo in LLAMA:
            if subprocess.run(["ollama", "pull", modelo]).returncode != 0:
                errores.append(f"ollama pull {modelo}")

    if errores:
        print("\nNo se ha podido descargar:\n  " + "\n  ".join(errores))
        print("Vuelve a ejecutar este programa: lo que ya está descargado se salta.")
        sys.exit(1)
    print("\nTodos los modelos están descargados.")


if __name__ == "__main__":
    main()
