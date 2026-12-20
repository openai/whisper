# WHISPRA · 0.2.0

**Local. Private. Unlimited.**
Powered by OpenAI Whisper · Muriciod

Aplicación independiente para transcripción local en Windows. Proyecto de Muriciod basado en el motor oficial de OpenAI Whisper.

Download: https://github.com/Muriciod/WHISPRA/releases/tag/v0.2.0

## Características

Tema oscuro, selección de archivos y carpetas, arrastrar y soltar, cola, cancelación, progreso de descarga y transcripción, tiempo, idioma, modelo, destino, errores y apertura de resultados. Español y Turbo predeterminados; detección automática y modelos multilingües.

Entradas: MP3, WAV, OGG, OPUS, M4A, FLAC, MP4. Salidas: TXT, SRT, VTT. Los originales se conservan.

## Instalador de Windows

Descarga **WHISPRA-Setup-0.2.0-win64.exe** cuando esté disponible, ábrelo y sigue el asistente. Requiere Windows 10/11 x64 e Internet durante la primera preparación y descarga de modelos. Configura automáticamente Python privado, FFmpeg y PyTorch (CPU o CUDA según el equipo). Si falta el runtime de Microsoft Visual C++, puede solicitar autorización administrativa para instalarlo.

El asistente crea accesos directos y una entrada en Aplicaciones instaladas. Los modelos y el entorno de inferencia se guardan en %LOCALAPPDATA%\WHISPRA y se conservan al desinstalar o actualizar la interfaz. La aplicación se instala por usuario. Un registro de preparación queda en install.log dentro del directorio del entorno.

## Instalación y uso desde el código fuente

Windows, Python 3.11 de 64 bits y FFmpeg disponible en PATH. Se recomienda GPU NVIDIA con controlador actualizado. Para RTX 50 (Blackwell), PyTorch 2.10 con CUDA 12.8 incluye sm_120. CPU compatible, con menor velocidad. Turbo requiere aproximadamente 6 GB de VRAM; otros modelos varían.

Desde PowerShell, en la raíz del repositorio:

```powershell
.\scripts\setup.ps1
.\scripts\launch.ps1
```

El entorno virtual, modelos y registro se almacenan en %LOCALAPPDATA%\WHISPRA. Los modelos se descargan al primer uso y se reutilizan posteriormente. En la ventana añade audios, selecciona idioma, formato y destino, e inicia. Para consultar resultados utiliza Abrir carpeta.

La aplicación ejecuta inferencia local sin servicios de pago ni envío de audio. Después de descargar los modelos puede funcionar sin Internet. Las transcripciones automáticas pueden contener errores.

## Leer una transcripción

Arrastra archivos al panel izquierdo o elige **Añadir archivos** o **Añadir carpeta**. Selecciona **Rápido (turbo)** para priorizar velocidad o **Pro (large-v3)** para priorizar precisión con mayor consumo de memoria. Los demás modelos siguen disponibles para el motor.

Por defecto se genera TXT. Puedes combinarlo con SRT y VTT o elegir solo subtítulos. Comprueba el destino y pulsa **Iniciar transcripción**. El lector recibe segmentos al completar cada bloque de audio y muestra el texto final de Whisper al terminar. En clips cortos puede aparecer todo de una vez. Selecciona una fila para cambiar de resultado, usa Ctrl+C sobre una selección o **Copiar todo**. Un doble clic en una fila muestra rutas o errores.

Las vistas se guardan en memoria durante la sesión. Quitar una fila descarta su vista. Al volver a iniciar se procesa toda la cola. Los archivos exportados permanecen en el destino. **Abrir carpeta** abre el resultado seleccionado o la última carpeta utilizada.

## Ejecutable de Windows

El ejecutable incluye la interfaz, el icono y el código del proceso de transcripción. Requiere el entorno local de WHISPRA del paso de instalación y FFmpeg. Reutiliza los modelos de ese equipo. Para reconstruirlo en un entorno de compilación separado con Python 3.11, desde la raíz del repositorio:

~~~powershell
$tools = Join-Path $env:LOCALAPPDATA 'WHISPRA\build-env'
python -m venv $tools
$python = Join-Path $tools 'Scripts\python.exe'
& $python -m pip install pyinstaller==6.22.3 tkinterdnd2==0.7.0
.\scripts\build.ps1 -Python $python
.\dist\WHISPRA.exe
~~~

Para probar cambios del código fuente directamente, usa el lanzador de desarrollo del apartado de instalación. Consulta [las pruebas](docs/TESTING.md).

### Compilar el instalador

Tras generar dist/WHISPRA.exe, compila scripts/installer.iss con el compilador ISCC de Inno Setup 6.7.4. Se genera dist/WHISPRA-Setup-0.2.0-win64.exe. El instalador descarga Python y FFmpeg desde versiones fijadas y verifica sus SHA-256; las dependencias de inferencia proceden de PyPI y PyTorch.

## Arquitectura

- app/ui/main.pyw: ventana Tkinter y gestión de cola.
- app/engines/whisper_worker.py: proceso aislado de inferencia y exportación, con mensajes JSON por stdout.
- scripts/: instalación y lanzamiento de desarrollo.
- tests/: comprobaciones de WHISPRA.
- upstream/: instantánea histórica de Whisper, conservada con su licencia. La aplicación utiliza el paquete oficial instalado en el entorno, no importa esta instantánea.

## Licencias y atribución

WHISPRA es un proyecto independiente. El motor original es © 2022 OpenAI, MIT; consulte LICENSE y THIRD_PARTY_NOTICES.md. El código propio de WHISPRA está bajo MIT, © 2026 Muriciod. [Whisper oficial](https://github.com/openai/whisper).
