"""Lanza la web y la abre en el navegador.

    python run.py            → http://127.0.0.1:8000
    python run.py --port 8080 --no-browser
"""
import argparse
import socket
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}"

    def open_when_ready() -> None:
        # Espera a que el servidor acepte conexiones (cargar datos y modelo tarda unos segundos)
        for _ in range(120):
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    print(f"  ✓ Listo: {url}   (API: {url}/docs)   Ctrl+C para parar\n", flush=True)
                    if not args.no_browser:
                        webbrowser.open(url)
                    return
            except OSError:
                time.sleep(0.5)
        print("  ✗ El servidor no arrancó. Revisa el error de arriba.", flush=True)

    print("\n  ⚽ Football Analytics: cargando datos y modelo...", flush=True)
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("webapp.main:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
