#!/usr/bin/env python3
"""Zero-dependency local HTTP server for the Renovator 3D gallery and walkthrough."""

import argparse
import http.server
import os
import socketserver
import webbrowser


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    """Serve static files with no-store headers so rebuilt GLB scenes refresh immediately."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".usdz": "model/vnd.usdz+zip",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description="Launch the Renovator visualizations gallery and 3D walkthrough.")
    parser.add_argument("--port", type=int, default=8312, help="Port to bind on localhost (default: 8312)")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(repo_root)

    socketserver.TCPServer.allow_reuse_address = True
    url = f"http://{args.host}:{args.port}/"

    with socketserver.TCPServer((args.host, args.port), NoCacheHandler) as httpd:
        print(f"Renovator Gallery running at {url}")
        print(f"  - Visualizations : {url}")
        print(f"  - 3D Walkthrough : {url}walkthrough/")
        print("Press Ctrl+C to stop.")
        if not args.no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
