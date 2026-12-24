#!/usr/bin/env python3
"""One-time setup: private virtual environment + guitar model. Safe to re-run. Prints the Python to use."""
import hashlib, os, platform, shutil, subprocess, sys, venv
from pathlib import Path

HOME = Path(os.environ.get("GUITAR_TAB_HOME", Path.home() / ".cache" / "video-to-guitar-tab"))
MODEL = HOME / "guitar-gaps.pth"
# Pinned revision + checksum, so everyone runs the exact weights this skill was tested with.
URL = "https://huggingface.co/xavriley/midi-transcription-models/resolve/b7bec65a2b860aca72856b0feef58b5df407b777/guitar-gaps.pth"
SHA = "65483e7c0e340a90415b15b520687587698c8c728f5fa470a205f13ee45c6513"
PY = HOME / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def problems():
    out = []
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        out.append(f"Python 3.10-3.13 is needed, this is {platform.python_version()}. Run setup.py with e.g. python3.12.")
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        out.append("Intel Macs are not supported: current PyTorch has no Intel macOS build.")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            out.append(f"{tool} not found. macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg | Windows: winget install ffmpeg")
    HOME.mkdir(parents=True, exist_ok=True)
    if not PY.exists() and shutil.disk_usage(HOME).free < 3e9:
        out.append("Less than 3 GB of free disk space.")
    return out


def main():
    bad = problems()
    if bad:
        sys.exit("Setup cannot continue:\n- " + "\n- ".join(bad))
    if "--check" in sys.argv:
        ready = PY.exists() and MODEL.exists() and (HOME / "ok").exists()
        print(f"ready\npython: {PY}" if ready else "not installed yet: run setup.py (downloads about 400 MB)")
        sys.exit(0 if ready else 1)
    (HOME / "ok").unlink(missing_ok=True)
    if not PY.exists():
        print("Creating virtual environment...", flush=True)
        venv.create(HOME / "venv", with_pip=True)
    pip = [str(PY), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    if platform.system() == "Linux" and not shutil.which("nvidia-smi"):  # skip the multi-GB CUDA build
        subprocess.check_call(pip + ["torch>=2.6", "--index-url", "https://download.pytorch.org/whl/cpu"])
    print("Installing packages (a few minutes the first time)...", flush=True)
    subprocess.check_call(pip + ["-r", str(Path(__file__).resolve().parent.parent / "requirements.txt")])
    if not MODEL.exists() or sha(MODEL) != SHA:
        print("Downloading guitar model (99 MB)...", flush=True)
        part = MODEL.with_suffix(".part")
        code = "import sys,urllib.request,ssl,certifi;r=urllib.request.urlopen(sys.argv[1],context=ssl.create_default_context(cafile=certifi.where()));f=open(sys.argv[2],'wb');[f.write(b) for b in iter(lambda:r.read(1<<20),b'')];f.close()"
        subprocess.check_call([str(PY), "-c", code, URL, str(part)])
        if sha(part) != SHA:
            part.unlink()
            sys.exit("The model download was incomplete or altered (checksum mismatch). Run setup.py again.")
        part.replace(MODEL)
    subprocess.check_call([str(PY), str(Path(__file__).with_name("transcribe.py")), "--selftest"])
    (HOME / "ok").touch()
    print(f"ready\npython: {PY}")


if __name__ == "__main__":
    main()
