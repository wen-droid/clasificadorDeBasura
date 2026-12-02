"""Servidor local del prototipo. Ejecutar con python avance2/prototipo.py."""
import argparse
import io
import json
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import torch
from PIL import Image

from datos import ROOT
from evidencias import analizar, modelos

FILES = {"cnn", "agrupamiento", "casos", "filtro"}
CHARTS = {"curvas_cnn", "dispersion_cnn", "inercia", "grupos", "muestras"}
published = ROOT / "resultados"
live = ROOT / "resultados_locales"
state = dict(modelo=None, activo=False, eventos=[], error=None)
lock = threading.Lock()
models = None


def run(kind, epochs):
    live.mkdir(exist_ok=True)
    code = 1
    error = None
    try:
        with subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "entrenar.py"), kind, "--epocas", str(epochs),
             "--salida", str(live)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf8", errors="replace",
        ) as child:
            for line in child.stdout:
                with lock:
                    try:
                        state["eventos"].append(json.loads(line))
                    except ValueError:
                        error = line.strip() or error
            code = child.wait()
    except OSError as exc:
        error = str(exc)
    finally:
        with lock:
            state.update(activo=False, error=None if code == 0 else error or "La ejecución falló.")


class Handler(BaseHTTPRequestHandler):
    def send(self, raw, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def json(self, value, code=200):
        self.send(json.dumps(value, ensure_ascii=False).encode("utf8"), "application/json; charset=utf-8", code)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"/", "/interfaz.html"}:
            self.send((ROOT / "interfaz.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/laboratorio":
            self.send((ROOT / "laboratorio.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/estado":
            with lock:
                self.json(state)
            return
        sections = path.strip("/").split("/")
        if len(sections) == 2:
            folder, name = sections
            if folder in {"entrega", "corrida"} and name in FILES:
                source = (published if folder == "entrega" else live) / (name + ".json")
                if source.is_file():
                    self.send(source.read_bytes(), "application/json; charset=utf-8")
                    return
            if folder == "figuras" and name in CHARTS:
                source = published / (name + ".png")
                if source.is_file():
                    self.send(source.read_bytes(), "image/png")
                    return
        self.json(dict(error="Archivo o página no disponible."), 404)

    def do_POST(self):
        global models
        content_type = self.headers.get_content_type()
        if self.headers.get("Origin") not in {None, f"http://{self.headers.get('Host')}"}:
            self.json(dict(error="Usa la interfaz local."), 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.path == "/entrenar" and content_type == "application/json" and 0 < length < 2048:
                request = json.loads(self.rfile.read(length))
                kind, epochs = request["modelo"], int(request.get("epocas", 20))
                if kind not in {"cnn", "agrupamiento"} or not 1 <= epochs <= 100:
                    raise ValueError("Configuración inválida.")
                with lock:
                    if state["activo"]:
                        self.json(dict(error="Hay un entrenamiento en curso."), 409)
                        return
                    state.update(modelo=kind, activo=True, eventos=[], error=None)
                    threading.Thread(target=run, args=(kind, epochs), daemon=True).start()
                self.json(dict(iniciada=True), 202)
                return
            if self.path == "/analizar" and content_type.startswith("image/") and 0 < length <= 12_000_000:
                with Image.open(io.BytesIO(self.rfile.read(length))) as image:
                    if image.width * image.height > 20_000_000:
                        raise ValueError("La imagen supera los 20 megapíxeles.")
                    if models is None:
                        models = modelos()
                    self.json(analizar(image, models))
                return
            raise ValueError("Usa una imagen de hasta 12 MB o una configuración válida.")
        except (ValueError, KeyError, TypeError, OSError, Image.DecompressionBombError) as exc:
            self.json(dict(error=str(exc)), 400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puerto", type=int, default=8765)
    parser.add_argument("--sin-abrir", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.puerto), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if not args.sin_abrir:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
