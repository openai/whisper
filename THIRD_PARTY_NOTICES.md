# Third-party notices

- OpenAI Whisper (20250625), © 2022 OpenAI — MIT; see LICENSE and upstream/LICENSE. https://github.com/openai/whisper
- PyTorch 2.10.0 — BSD-3-Clause; CUDA binaries include NVIDIA redistributable components under applicable NVIDIA terms. https://github.com/pytorch/pytorch
- tkinterdnd2 0.7.0 — MIT, includes tkdnd (BSD-style license). https://github.com/eliav2/tkinterdnd2
- Python and Tk — PSF license and Tcl/Tk BSD-style license. https://www.python.org/psf/license/
- FFmpeg — external system dependency, LGPL/GPL depending on build. https://ffmpeg.org/legal.html
- Transitive dependencies include NumPy (BSD-3-Clause), Numba (BSD-2-Clause), llvmlite (BSD-2-Clause), tiktoken (MIT), tqdm (MPL-2.0/MIT), more-itertools (MIT), requests (Apache-2.0), and other dependencies. Consult installed distributions' license metadata and files in the Python environment.

PyInstaller 6.22.3 (build tool) — GPL-2.0-or-later with the bootloader exception. https://pyinstaller.org/en/stable/license.html

The Windows setup uses Inno Setup 6.7.4 (non-commercial build), https://jrsoftware.org/inno-setup. The installer includes the Python, Tk, tkinterdnd2 and PyInstaller license texts. The preparation downloads Python from the official NuGet package and FFmpeg from Gyan, with their respective bundled licenses.

No third-party binaries or model weights are distributed in the WHISPRA repository. The upstream snapshot retains original attribution.
