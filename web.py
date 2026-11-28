"""给局域网里的另一台电脑用的网页。摄像头在浏览器那边，识别在这台服务器上。"""

import argparse
import base64
import json
import socket
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from src.config import DATA_DIR, IDENTITY_THRESHOLD, PROMPTS_PATH, SMOOTH_WINDOW
from src.decide import decide
from src.gallery import Gallery, safe_person_name
from src.pipeline import Engine
from src.prompt import parse
from src.smooth import FrameSmoother

MAX_BODY = 8_000_000
MIN_ENROLL = 3


class Service:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.gallery = Gallery.load()
        self.engine = Engine(self.gallery, threshold)
        self.smoother = FrameSmoother(SMOOTH_WINDOW)
        self.pending: dict[str, list[np.ndarray]] = {}
        self.lock = threading.Lock()
        self.prompts = _load_prompts()

    def frame(self, image: np.ndarray, prompt: str) -> dict:
        prepared = _prepare(image)
        with self.lock:
            raw = self.engine.analyze(prepared)
            stable = self.smoother.update(raw.observation)
            for face in raw.faces:
                if face.subject:
                    face.name = stable.name
                    face.score = stable.score
            requirement = parse(prompt)
            decision = decide(stable, requirement, self.threshold, self.gallery.empty())
            payload = _decision_payload(decision, requirement.summary(), self.gallery)
            payload["faces"] = _faces_payload(raw.faces, prepared.shape[1], prepared.shape[0])
            payload["hands"] = _hands_payload(raw.hands)
        return payload

    def capture(self, image: np.ndarray, name: str) -> dict:
        clean = safe_person_name(name)
        prepared = _prepare(image)
        with self.lock:
            faces = self.engine.identity.detect(prepared)
            if not faces:
                raise ValueError("这张画面里没有检测到人脸")
            self.pending.setdefault(clean, []).append(faces[0].embedding)
            count = len(self.pending[clean])
        return {"name": clean, "count": count, "ready": count >= MIN_ENROLL}

    def commit(self, name: str) -> dict:
        clean = safe_person_name(name)
        with self.lock:
            samples = self.pending.get(clean, [])
            if len(samples) < MIN_ENROLL:
                raise ValueError(f"至少需要 {MIN_ENROLL} 张，现在是 {len(samples)} 张")
            self.gallery.replace(clean, samples)
            self.gallery.save()
            self.pending.pop(clean, None)
            enrolled = list(self.gallery.counts())
        return {"name": clean, "enrolled": enrolled}

    def info(self) -> dict:
        with self.lock:
            enrolled = list(self.gallery.counts())
        return {"prompts": self.prompts, "enrolled": enrolled}

    def close(self) -> None:
        self.engine.close()


def main() -> None:
    args = _parse_args()
    print("正在加载模型。")
    service = Service(args.threshold)
    certificate, key = _ensure_certificate()
    Handler.service = service
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    addresses = _reachable_urls(args.host, args.port)
    print("网页已启动。在能访问这台服务器的电脑上打开：")
    for url in addresses:
        print(f"  {url}")
    print("浏览器会提示证书不受信任，选择继续访问，然后允许摄像头。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
        service.close()


class Handler(BaseHTTPRequestHandler):
    service: Service

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = (Path(__file__).resolve().parent / "web" / "index.html").read_text(encoding="utf-8").encode("utf-8")
            self._bytes(200, "text/html; charset=utf-8", body, cache=False)
            return
        if path == "/api/info":
            self._json(200, self.service.info())
            return
        self._json(404, {"error": "没有这个地址"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
            image = _decode_image(payload["image"]) if "image" in payload else None
            if path == "/api/frame":
                if image is None:
                    raise ValueError("缺少画面")
                self._json(200, self.service.frame(image, str(payload.get("prompt", ""))))
                return
            if path == "/api/enroll":
                if image is None:
                    raise ValueError("缺少画面")
                self._json(200, self.service.capture(image, str(payload.get("name", ""))))
                return
            if path == "/api/enroll/commit":
                self._json(200, self.service.commit(str(payload.get("name", ""))))
                return
            self._json(404, {"error": "没有这个地址"})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"处理失败：{exc}"})

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            raise ValueError("请求大小不合法")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求格式不正确")
        return data

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._bytes(status, "application/json; charset=utf-8", body, cache=False)

    def _bytes(self, status: int, content_type: str, body: bytes, cache: bool = True) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        if args and str(args[1]).startswith("4") or (args and str(args[1]).startswith("5")):
            super().log_message(fmt, *args)


def _prepare(image: np.ndarray) -> np.ndarray:
    flipped = cv2.flip(image, 1)
    height, width = flipped.shape[:2]
    if width > 960:
        scale = 960 / width
        flipped = cv2.resize(flipped, (960, max(1, int(height * scale))))
    return flipped


def _decode_image(encoded: str) -> np.ndarray:
    if "," in encoded[:40]:
        encoded = encoded.split(",", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("画面数据无法解析") from exc
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("画面不是有效图片")
    return image


def _faces_payload(faces, width: int, height: int) -> list[dict]:
    payload = []
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        payload.append({
            "box": [x1 / width, y1 / height, x2 / width, y2 / height],
            "name": face.name or "",
            "score": round(float(face.score), 2),
            "subject": face.subject,
        })
    return payload


def _hands_payload(hands) -> list[dict]:
    payload = []
    for hand in hands:
        payload.append({
            "label": hand.label or "",
            "points": [[float(point[0]), float(point[1])] for point in hand.points],
        })
    return payload


def _decision_payload(decision, summary: str, gallery: Gallery) -> dict:
    return {
        "passed": decision.passed,
        "message": decision.message,
        "summary": summary,
        "checks": [{"title": item.title, "ok": item.ok, "detail": item.detail} for item in decision.checks],
        "expression": decision.expression_text,
        "gesture": decision.gesture_text,
        "enrolled": list(gallery.counts()),
    }


def _load_prompts() -> list[str]:
    data = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    prompts = [str(item).strip() for item in data if str(item).strip()]
    if not prompts:
        raise SystemExit("prompts.json 里没有可用的句子")
    return prompts


def _ensure_certificate() -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    certificate = DATA_DIR / "web.crt"
    key = DATA_DIR / "web.key"
    if certificate.exists() and key.exists():
        return certificate, key
    names = ["IP:127.0.0.1", "DNS:localhost"]
    names.extend(f"IP:{ip}" for ip in _local_ips())
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key), "-out", str(certificate),
            "-days", "365", "-nodes", "-subj", "/CN=face-demo",
            "-addext", "subjectAltName=" + ",".join(names),
        ],
        check=True,
        capture_output=True,
    )
    return certificate, key


def _local_ips() -> list[str]:
    ips = []
    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = item[4][0]
            if not address.startswith("127."):
                ips.append(address)
    except socket.gaierror:
        pass
    try:
        listed = subprocess.check_output(["hostname", "-I"], text=True)
        ips.extend(part for part in listed.split() if ":" not in part and not part.startswith("127."))
    except (OSError, subprocess.CalledProcessError):
        pass
    unique = []
    for ip in ips:
        if ip not in unique:
            unique.append(ip)
    return unique


def _reachable_urls(host: str, port: int) -> list[str]:
    if host in {"0.0.0.0", "::"}:
        return [f"https://{ip}:{port}" for ip in _local_ips()] or [f"https://127.0.0.1:{port}"]
    return [f"https://{host}:{port}"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在浏览器里使用文本条件核验")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    parser.add_argument("--threshold", type=float, default=IDENTITY_THRESHOLD, help="身份余弦相似度阈值")
    return parser.parse_args()


if __name__ == "__main__":
    main()
