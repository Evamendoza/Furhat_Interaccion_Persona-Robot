#!/usr/bin/env bash
# Instalador del asistente Furhat offline para Ubuntu.
# Ejecútalo UNA VEZ con internet:   bash instalar.sh
# Se puede repetir sin problema: lo que ya está instalado se salta.
set -e

CARPETA="$(cd "$(dirname "$0")" && pwd)"
ENTORNO="$CARPETA/entorno"
cd "$CARPETA"

echo "=============================================="
echo " Instalando el asistente Furhat offline"
echo "=============================================="

# 1. Librerías del sistema
echo
echo "[1/5] Librerías del sistema (te pedirá la contraseña)"
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip libportaudio2 curl

# 2. Ollama
echo
echo "[2/5] Ollama"
if command -v ollama >/dev/null 2>&1; then
    echo "  Ollama ya está instalado."
else
    curl -fsSL https://ollama.com/install.sh | sh
fi
if ! curl -s http://localhost:11434 >/dev/null 2>&1; then
    echo "  Arrancando Ollama..."
    sudo systemctl start ollama 2>/dev/null || (nohup ollama serve >/dev/null 2>&1 &)
    sleep 3
fi

# 3. Entorno de Python
echo
echo "[3/5] Entorno de Python"
if [ ! -d "$ENTORNO" ]; then
    python3 -m venv "$ENTORNO"
fi
"$ENTORNO/bin/python" -m pip install --upgrade pip

# 4. Librerías de Python
echo
echo "[4/5] Librerías de Python"
"$ENTORNO/bin/python" -m pip install -r requirements.txt

# 5. Modelos (voces, Whisper y Llama)
echo
echo "[5/5] Modelos"
"$ENTORNO/bin/python" descargar_modelos.py

chmod +x "$CARPETA"/ejecutar*.sh

echo
echo "=============================================="
echo " Instalación terminada."
echo " Ya puedes desconectar internet."
echo " Para arrancar:   ./ejecutar_emociones.sh"
echo "=============================================="
