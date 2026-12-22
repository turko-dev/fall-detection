"""
A local fall-detection server for a browser dashboard (e.g. carebot-demo).

The browser owns the camera, so it sends frames here one at a time; each reply says who is in the
frame and their fall score, exactly as src/main.py would judge them (same pose model, tracker
settings and classifier).

    python src/server.py                  # http://127.0.0.1:8765
    python src/server.py --port 9000

Endpoints (CORS open, so a page on another local port can call them):
    GET  /health              {"ok": true, ...}
    POST /reset               forget everyone (new tracker); call when the video source changes
    POST /frame?t=<seconds>   body: one JPEG. t is the frame's time in seconds, increasing; a time
                              earlier than the last one (a looping clip) resets on its own.
                              Reply: {"width", "height", "ms", "people": [{"id", "box": [x1, y1, x2, y2],
                              "score", "state", "new_alert"}]}

Only listens on 127.0.0.1 by default: frames never leave the laptop.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from classifier import MODEL_FILE, LiveFallClassifier
from main import load_pose_model


# The browser closed the connection before the reply was sent: the dashboard cancels the request in
# flight when the detector is stopped, the source changes or the page reloads (and, in development,
# React starts the page twice). Harmless: nothing to answer, so nothing to report.
DROPPED = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)


class Detector:
    def __init__(self, args):
        self.args = args
        self.model = load_pose_model(args.model)
        # Warm-up, so the first real frame isn't slow (weights onto the GPU, kernels compiled).
        self.model.predict(np.zeros((540, 960, 3), np.uint8), imgsz=args.imgsz, device=args.device, verbose=False)
        self.reset()

    def reset(self):
        self.classifier = LiveFallClassifier()
        self.fresh = True          # the next frame starts a new tracker
        self.last_t = None

    def frame(self, jpeg: bytes, t: float) -> dict:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not a JPEG/PNG image")
        if self.last_t is not None and t < self.last_t:
            self.reset()           # the clip looped or the source changed
        self.last_t = t

        t0 = time.perf_counter()
        r = self.model.track(img, persist=not self.fresh, verbose=False, imgsz=self.args.imgsz,
                             conf=self.args.conf, device=self.args.device)[0]
        self.fresh = False
        if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
            kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
            people = self.classifier.update(t, r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                            r.keypoints.xy.cpu().numpy(), kconf)
        else:      # nobody: still tick, someone may have vanished mid-fall
            people = self.classifier.update(t, None, None, None, None)
        ms = (time.perf_counter() - t0) * 1000

        for p in people:
            if p.new_alert:
                print(f"[ALERT] FALL DETECTED  t={t:.2f}s  person_id={p.track_id}  score={p.score:.2f}")
        return {
            "width": img.shape[1], "height": img.shape[0], "ms": round(ms, 1),
            "people": [{"id": int(p.track_id), "box": [round(float(v), 1) for v in p.box],
                        "score": None if p.score is None else round(float(p.score), 3),
                        "state": p.state, "new_alert": bool(p.new_alert)} for p in people],
        }


def make_handler(detector: Detector):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            if urlparse(self.path).path == "/health":
                self._send(200, {"ok": True, "pose_model": detector.args.model, "classifier": MODEL_FILE.name,
                                 "threshold": detector.classifier.threshold, "confirm": detector.classifier.confirm})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            url = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                if url.path == "/reset":
                    detector.reset()
                    self._send(200, {"ok": True})
                elif url.path == "/frame":
                    t = float(parse_qs(url.query).get("t", [time.monotonic()])[0])
                    self._send(200, {"ok": True, **detector.frame(body, t)})
                else:
                    self._send(404, {"ok": False, "error": "not found"})
            except DROPPED:
                pass
            except Exception as e:      # a bad frame must not take the server down
                try:
                    self._send(400, {"ok": False, "error": str(e)})
                except DROPPED:
                    pass

        def log_message(self, *a):      # one line per frame would flood the terminal
            pass

    return Handler


class Server(HTTPServer):
    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], DROPPED):
            return                  # see DROPPED
        super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default) keeps it to this laptop")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="yolo11m-pose.pt", help="pose model in models/ (keep it the one the classifier was trained on)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default=None, help="'cpu', '0' for first GPU, or leave empty for auto")
    args = ap.parse_args()

    if not MODEL_FILE.exists():
        raise SystemExit(f"No trained classifier ({MODEL_FILE}): run tools/train.py first.")
    print("Loading the pose model and the classifier...")
    detector = Detector(args)
    # One request at a time (plain HTTPServer, not threaded): the tracker needs frames in order.
    server = Server((args.host, args.port), make_handler(detector))
    print(f"Fall detector ready on http://{args.host}:{args.port}  (classifier: {MODEL_FILE.name}). Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
