# AGENTS.md

WHISPRA, desarrollado por Muriciod, es una aplicación local para Windows basada en OpenAI Whisper. Local. Private. Unlimited.

- Espacio oficial: carpeta WHISPRA dentro del directorio de proyectos ChatGPT en OneDrive del usuario; consultar la ruta local mediante Git. Evitar rutas personales en archivos publicados.
- Entorno, modelos y logs bajo %LOCALAPPDATA%\WHISPRA; audios y transcripciones permanecen fuera del repositorio.
- Mantener interfaz Tkinter en app/ui y motor en app/engines, conectado mediante mensajes JSON. Añadir otros motores únicamente cuando se solicite.
- Aplicar Ponytail: cambios pequeños, reutilización, código legible, validación y errores claros; Superpowers cuando la complejidad lo justifique.
- Versiones SemVer de WHISPRA independientes de Whisper; actualizar pyproject, título y CHANGELOG al publicar.
- Usar ramas de trabajo, revisar diffs y ejecutar pruebas con el Python del entorno local. Probar GPU/CPU, formatos, cola y exportación cuando se modifiquen.
- No integrar main ni publicar releases sin autorización; no force push.
- Mantener atribución y licencia MIT de OpenAI y avisos de terceros. No introducir APIs de pago sin autorización.
- No publicar archivos personales, credenciales, rutas privadas, modelos, cachés ni transcripciones.
