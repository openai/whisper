# WHISPRA · 0.1.0

**Local. Private. Unlimited.**
Powered by OpenAI Whisper · Muriciod

Aplicación independiente para transcripción local en Windows. Proyecto de Muriciod basado en el motor oficial de OpenAI Whisper.

## Características

Tema oscuro, selección de archivos y carpetas, arrastrar y soltar, cola, cancelación, progreso de descarga y transcripción, tiempo, idioma, modelo, destino, errores y apertura de resultados. Español y Turbo predeterminados; detección automática y modelos multilingües.

Entradas: MP3, WAV, OGG, OPUS, M4A, FLAC, MP4. Salidas: TXT, SRT, VTT. Los originales se conservan.

## Instalación y uso

Windows, Python 3.11 de 64 bits y FFmpeg disponible en PATH. Se recomienda GPU NVIDIA con controlador actualizado. Para RTX 50 (Blackwell), PyTorch 2.10 con CUDA 12.8 incluye sm_120. CPU compatible, con menor velocidad. Turbo requiere aproximadamente 6 GB de VRAM; otros modelos varían.

Desde PowerShell, en la raíz del repositorio:

```powershell
.\scripts\setup.ps1
.\scripts\launch.ps1
```

El entorno virtual, modelos y registro se almacenan en %LOCALAPPDATA%\WHISPRA. Los modelos se descargan al primer uso y se reutilizan posteriormente. En la ventana añade audios, selecciona idioma, formato y destino, e inicia. Para consultar resultados utiliza Abrir carpeta.

La aplicación ejecuta inferencia local sin servicios de pago ni envío de audio. Después de descargar los modelos puede funcionar sin Internet. Las transcripciones automáticas pueden contener errores.

## Arquitectura

- app/ui/main.pyw: ventana Tkinter y gestión de cola.
- app/engines/whisper_worker.py: proceso aislado de inferencia y exportación, con mensajes JSON por stdout.
- scripts/: instalación y lanzamiento de desarrollo.
- tests/: comprobaciones de WHISPRA.
- upstream/: instantánea histórica de Whisper, conservada con su licencia. La aplicación utiliza el paquete oficial instalado en el entorno, no importa esta instantánea.

## Licencias y atribución

WHISPRA es un proyecto independiente. El motor original es © 2022 OpenAI, MIT; consulte LICENSE y THIRD_PARTY_NOTICES.md. El código propio de WHISPRA está bajo MIT, © 2026 Muriciod. [Whisper oficial](https://github.com/openai/whisper).
