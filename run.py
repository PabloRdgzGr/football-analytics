"""Lanza la web y la abre en el navegador.

    python run.py            → http://127.0.0.1:8000
    python run.py --port 8080 --no-browser
"""
import argparse
import threading
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(2.5, lambda: webbrowser.open(url)).start()
    print(f"\n  ⚽ Football Analytics en {url}   (API: {url}/docs)   Ctrl+C para parar\n")
    uvicorn.run("webapp.main:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
