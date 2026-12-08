#!/usr/bin/env bash
# Arranca Furhat con conversación + emociones:   ./ejecutar_emociones.sh
CARPETA="$(cd "$(dirname "$0")" && pwd)"
cd "$CARPETA"

if [ ! -x "$CARPETA/entorno/bin/python" ]; then
    echo "Falta instalar. Ejecuta primero (con internet):  bash instalar.sh"
    exit 1
fi

# Asegura que Ollama está funcionando
if ! curl -s http://localhost:11434 >/dev/null 2>&1; then
    echo "Arrancando Ollama..."
    sudo systemctl start ollama 2>/dev/null || (nohup ollama serve >/dev/null 2>&1 &)
    sleep 3
fi

exec "$CARPETA/entorno/bin/python" furhat_emociones.py "$@"
