"""Starts the window's server for trying it out in a browser, on a port and with settings of its own."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from easyvem.ui.server import App, serve

if __name__ == "__main__":
    app = App(os.path.join(tempfile.gettempdir(), "easyvem_preview", "settings.json"))
    s = serve(app, int(os.environ.get("PORT", 47830)))
    print(f"http://127.0.0.1:{s.server_port}/", flush=True)
    s.serve_forever()
