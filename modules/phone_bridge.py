"""Phone QR Bridge: LAN HTTPS/WSS/MJPEG/REST server & VideoCapturer for phone cameras.

Allows a smartphone on the same LAN to scan a QR code and:
1. Stream its front/back camera to the PC as a virtual VideoCapturer source.
2. View the live swapped output in real time (WS binary JPEG / MJPEG fallback).
3. Upload or snap a source face image and adjust remote processing controls.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import inspect
import io
import ipaddress
import json
import os
import re
import secrets
import socket
import ssl
import struct
import tempfile
import threading
import time
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

try:
    import psutil
except Exception:  # pragma: no cover - optional fallback
    psutil = None

try:
    import qrcode
    from PIL import Image
except Exception:  # pragma: no cover - optional fallback
    qrcode = None
    Image = None

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

PHONE_CAMERA_INDEX: int = -100

DEFAULT_HTTPS_PORT: int = 8765
MAX_FRAME_BYTES: int = 2 * 1024 * 1024      # 2 MB
MAX_SOURCE_BYTES: int = 8 * 1024 * 1024     # 8 MB
MAX_CONTROL_BYTES: int = 16 * 1024          # 16 KB
MAX_WS_TEXT_BYTES: int = 64 * 1024          # 64 KB
WS_GUID: str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ---------------------------------------------------------------------------
# LAN IP Discovery
# ---------------------------------------------------------------------------

def _is_usable_lan_ipv4(ip_str: str) -> bool:
    """Return True if ip_str is a non-loopback, non-link-local IPv4 address."""
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return False
    if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
        return False
    return True


def _ip_rank(ip_str: str, outbound_ip: Optional[str]) -> Tuple[int, int, str]:
    """Rank LAN IPs: outbound first, then 192.168.* (not .56.*) / 10.*, then 172.* / .56.*."""
    is_outbound = 0 if (outbound_ip and ip_str == outbound_ip) else 1
    if ip_str.startswith("192.168.") and not ip_str.startswith("192.168.56."):
        tier = 0
    elif ip_str.startswith("10."):
        tier = 1
    elif ip_str.startswith("172.") or ip_str.startswith("192.168.56."):
        tier = 2
    else:
        tier = 3
    return (is_outbound, tier, ip_str)


def _get_outbound_ipv4() -> Optional[str]:
    """Determine the primary outbound LAN IPv4 address without sending packets."""
    for target in ("8.8.8.8", "1.1.1.1", "192.168.1.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(0.2)
            sock.connect((target, 80))
            ip_str = sock.getsockname()[0]
            if _is_usable_lan_ipv4(ip_str):
                return ip_str
        except OSError:
            continue
        finally:
            sock.close()
    return None


def list_lan_ips() -> List[str]:
    """Return ranked LAN IPv4 addresses (outbound first, physical LAN above virtual).

    Falls back to ``["127.0.0.1"]`` if no non-loopback LAN IPv4 address is found.
    """
    candidates: Set[str] = set()
    outbound_ip = _get_outbound_ipv4()
    if outbound_ip and _is_usable_lan_ipv4(outbound_ip):
        candidates.add(outbound_ip)

    if psutil is not None:
        try:
            for addrs in psutil.net_if_addrs().values():
                for addr in addrs:
                    if addr.family == socket.AF_INET and _is_usable_lan_ipv4(addr.address):
                        candidates.add(addr.address)
        except Exception:
            pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip_str = info[4][0]
            if _is_usable_lan_ipv4(ip_str):
                candidates.add(ip_str)
    except OSError:
        pass

    if not candidates:
        return ["127.0.0.1"]

    return sorted(candidates, key=lambda ip: _ip_rank(ip, outbound_ip))


# ---------------------------------------------------------------------------
# QR Code PNG Generation
# ---------------------------------------------------------------------------

def _encode_gray_png(rows: List[List[int]]) -> bytes:
    """Pure-Python minimal grayscale PNG encoder for fallback QR/placeholder rendering."""
    height = len(rows)
    width = len(rows[0]) if height else 0

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter type 0
        raw.extend(row)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def generate_qr_png_bytes(url: str, box_size: int = 8, border: int = 2) -> bytes:
    """Generate crisp PNG bytes for ``url`` using ``qrcode`` + ``PIL`` (with fallback)."""
    box_size = max(1, int(box_size))
    border = max(0, int(border))

    if qrcode is not None:
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=box_size,
            border=border,
        )
        qr.add_data(url)
        qr.make(fit=True)

        if Image is not None:
            img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        # Pure-Python PNG from qrcode boolean matrix
        matrix = qr.get_matrix()
        rows: List[List[int]] = []
        for mat_row in matrix:
            pixel_row = []
            for cell in mat_row:
                val = 0 if cell else 255
                pixel_row.extend([val] * box_size)
            for _ in range(box_size):
                rows.append(pixel_row)
        return _encode_gray_png(rows)

    # Fallback if qrcode is not installed: deterministic 32x32 visual pattern
    size = 32 * box_size
    digest = hashlib.sha256(url.encode("utf-8")).digest()
    rows = []
    for y in range(size):
        by = y // box_size
        row = []
        for x in range(size):
            bx = x // box_size
            bit = (digest[(by * 32 + bx) % len(digest)] >> ((bx + by) % 8)) & 1
            row.append(0 if bit else 255)
        rows.append(row)
    return _encode_gray_png(rows)


# ---------------------------------------------------------------------------
# Self-Signed X.509 TLS Certificate Generator (cached on disk)
# ---------------------------------------------------------------------------

def _get_tls_cache_dir() -> str:
    return os.path.join(tempfile.gettempdir(), "deep_live_cam_phone_bridge_tls")


def _cert_covers_ips(cert_path: str, expected_ips: List[str]) -> bool:
    """Check whether cached certificate exists, is not expiring soon, and covers all IPs."""
    if not os.path.isfile(cert_path):
        return False
    try:
        with open(cert_path, "rb") as fh:
            cert = x509.load_pem_x509_certificate(fh.read())
        now = datetime.datetime.now(datetime.timezone.utc)
        not_after = getattr(cert, "not_valid_after_utc", None)
        if not_after is None:
            not_after = cert.not_valid_after.replace(tzinfo=datetime.timezone.utc)
        if not_after <= now + datetime.timedelta(days=1):
            return False

        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        dns_names = set(san.get_values_for_type(x509.DNSName))
        if "localhost" not in dns_names:
            return False
        ip_strs = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        for ip_s in expected_ips:
            if ip_s not in ip_strs:
                return False
        return True
    except Exception:
        return False


def ensure_self_signed_cert(lan_ips: Optional[List[str]] = None) -> Tuple[str, str]:
    """Return ``(cert_pem_path, key_pem_path)`` for a cached self-signed TLS cert.

    Includes SANs for ``DNS:localhost``, ``127.0.0.1``, and all current LAN IPv4
    addresses so iOS Safari and Android Chrome grant ``window.isSecureContext === true``.
    """
    ips = list(dict.fromkeys(["127.0.0.1"] + (lan_ips if lan_ips is not None else list_lan_ips())))
    cache_dir = _get_tls_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    cert_path = os.path.join(cache_dir, "bridge_cert.pem")
    key_path = os.path.join(cache_dir, "bridge_key.pem")

    if os.path.isfile(key_path) and _cert_covers_ips(cert_path, ips):
        return cert_path, key_path

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "DeepLive Studio Phone Bridge"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "DeepLive Studio LAN"),
    ])

    san_entries: List[x509.GeneralName] = [x509.DNSName("localhost")]
    for ip_str in ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            continue

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                key_cert_sign=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    with open(key_path, "wb") as kf:
        kf.write(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    with open(cert_path, "wb") as cf:
        cf.write(cert.public_bytes(serialization.Encoding.PEM))

    return cert_path, key_path


def load_cert_der_bytes(cert_pem_path: str) -> bytes:
    """Convert cached PEM certificate to DER bytes for ``.cer`` mobile download."""
    with open(cert_pem_path, "rb") as fh:
        cert = x509.load_pem_x509_certificate(fh.read())
    return cert.public_bytes(serialization.Encoding.DER)


# ---------------------------------------------------------------------------
# RFC 6455 WebSocket Helpers
# ---------------------------------------------------------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock`` or raise ``EOFError``."""
    chunks: List[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("WebSocket connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _ws_read_frame(sock: socket.socket, max_payload: int = MAX_FRAME_BYTES) -> Tuple[int, bool, bytes]:
    """Read a single RFC 6455 frame: returns ``(opcode, fin, payload)``."""
    header = _recv_exact(sock, 2)
    b0, b1 = header[0], header[1]
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F

    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]

    if length > max_payload:
        raise ValueError(f"WebSocket frame too large: {length} > {max_payload}")

    mask_key = _recv_exact(sock, 4) if masked else b""
    payload = _recv_exact(sock, length) if length else b""

    if masked and length:
        arr = np.frombuffer(payload, dtype=np.uint8).copy()
        key = np.frombuffer(mask_key, dtype=np.uint8)
        arr ^= key[np.arange(length) % 4]
        payload = arr.tobytes()

    return opcode, fin, payload


def _ws_build_frame(opcode: int, payload: bytes) -> bytes:
    """Build an unmasked server-to-client RFC 6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


# ---------------------------------------------------------------------------
# Mobile Web App HTML (Responsive Dark-Teal, VI/EN)
# ---------------------------------------------------------------------------

_MOBILE_APP_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>DeepLive Studio Phone Bridge</title>
<style>
  :root {
    --bg: #071317;
    --card: #0e2027;
    --card-border: #193842;
    --teal: #14b8a6;
    --teal-hover: #0d9488;
    --teal-soft: rgba(20, 184, 166, 0.14);
    --text: #e6f4f1;
    --muted: #8fb3ba;
    --danger: #ef4444;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; padding: 14px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.4;
  }
  .wrap { max-width: 680px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 14px; padding: 12px 14px;
  }
  .brand { font-weight: 700; font-size: 16px; color: var(--teal); letter-spacing: 0.2px; }
  .pill {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--teal-soft); color: var(--teal); border: 1px solid rgba(20,184,166,0.35);
    cursor: pointer; user-select: none;
  }
  .card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .card-title { font-size: 14px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, .btn {
    background: var(--teal); color: #04211e; border: none; border-radius: 10px;
    padding: 10px 14px; font-weight: 700; font-size: 14px; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  }
  button.secondary, .btn.secondary {
    background: #132c35; color: var(--text); border: 1px solid var(--card-border);
  }
  button.danger { background: var(--danger); color: #fff; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  select {
    background: #0a181d; color: var(--text); border: 1px solid var(--card-border);
    border-radius: 10px; padding: 9px 10px; font-size: 14px;
  }
  .stage {
    position: relative; width: 100%; aspect-ratio: 4/3; background: #040b0e;
    border-radius: 12px; overflow: hidden; border: 1px solid var(--card-border);
    display: flex; align-items: center; justify-content: center;
  }
  .stage img, .stage video { width: 100%; height: 100%; object-fit: contain; display: block; }
  .pip-video {
    position: absolute; right: 10px; bottom: 10px; width: 28%; max-width: 140px;
    aspect-ratio: 4/3; object-fit: cover !important; border-radius: 8px;
    border: 2px solid var(--teal); background: #000; z-index: 3;
    box-shadow: 0 4px 12px rgba(0,0,0,0.6);
  }
  .status-line { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 0; border-bottom: 1px solid rgba(25,56,66,0.5);
  }
  .toggle-row:last-child { border-bottom: none; }
  input[type="range"] { accent-color: var(--teal); width: 140px; }
  input[type="checkbox"] { accent-color: var(--teal); width: 20px; height: 20px; }
  .warn-box {
    background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245,158,11,0.4);
    color: #fde68a; border-radius: 10px; padding: 10px; font-size: 13px; display: none;
  }
  .stage.fs-fallback {
    position: fixed; inset: 0; z-index: 9999; width: 100vw; height: 100vh;
    aspect-ratio: auto; border-radius: 0; border: none; background: #000;
  }
  .fs-exit {
    display: none; position: absolute; top: 14px; right: 14px; z-index: 10;
    background: rgba(14, 32, 39, 0.85); color: #e6f4f1;
    border: 1px solid var(--card-border); border-radius: 999px;
    padding: 8px 14px; font-size: 13px; font-weight: 700;
  }
  .stage.fs-fallback .fs-exit { display: inline-flex; }
  .stage-wait {
    position: absolute; font-size: 13px; color: var(--muted); pointer-events: none;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">DeepLive Studio Bridge</div>
      <div id="connStatus" style="font-size:12px;color:var(--muted);">Connecting...</div>
    </div>
    <div class="row">
      <span id="langBtn" class="pill">VI / EN</span>
    </div>
  </header>

  <div id="insecureWarn" class="warn-box"></div>

  <section class="card">
    <div class="card-title" data-i18n="camTitle">Phone Camera -&gt; PC</div>
    <div class="row">
      <select id="facingSel">
        <option value="environment" data-i18n="backCam">Back Camera</option>
        <option value="user" data-i18n="frontCam">Front Camera</option>
      </select>
      <select id="resSel">
        <option value="640x480">480p (640x480)</option>
        <option value="1280x720">720p (1280x720)</option>
      </select>
      <button id="startCamBtn" data-i18n="startCam">Start Camera</button>
      <button id="stopCamBtn" class="danger hidden" data-i18n="stopCam">Stop</button>
    </div>
    <div id="snapFallbackRow" class="row hidden">
      <label class="btn secondary" for="snapInput" data-i18n="snapCam">Capture Photo Frame</label>
      <input id="snapInput" type="file" accept="image/*" capture="environment" class="hidden">
    </div>
    <canvas id="captureCanvas" class="hidden"></canvas>
    <div class="status-line">
      <span id="camMetrics">Idle</span>
      <span id="transportLabel">WS</span>
    </div>
  </section>

  <section class="card">
    <div class="card-title" data-i18n="viewerTitle">Live Swapped Output</div>
    <div class="stage" id="outputStage">
      <span id="stageWait" class="stage-wait" data-i18n="waitLive">Waiting for Live Preview...</span>
      <img id="outputImg" alt="" class="hidden">
      <video id="localVideo" autoplay playsinline muted class="pip-video hidden"></video>
      <button id="fsExitBtn" class="fs-exit" type="button" data-i18n="exitFs">Exit</button>
    </div>
    <div class="row">
      <button id="fsBtn" class="secondary" data-i18n="fullscreen">Fullscreen</button>
      <button id="saveBtn" class="secondary" data-i18n="savePhoto">Save Photo</button>
    </div>
  </section>

  <section class="card">
    <div class="card-title" data-i18n="sourceTitle">Source Face</div>
    <div class="row">
      <label class="btn" for="sourceInput" data-i18n="uploadSource">Upload / Snap Face</label>
      <input id="sourceInput" type="file" accept="image/*" class="hidden">
      <span id="sourceStatus" style="font-size:13px;color:var(--muted);"></span>
    </div>
  </section>

  <section class="card">
    <div class="card-title" data-i18n="ctrlTitle">Remote Controls</div>
    <div class="toggle-row">
      <span data-i18n="mirror">Mirror</span>
      <input type="checkbox" id="ctrlMirror">
    </div>
    <div class="toggle-row">
      <span data-i18n="showFps">Show FPS</span>
      <input type="checkbox" id="ctrlFps">
    </div>
    <div class="toggle-row">
      <span data-i18n="colorMatch">Color Match</span>
      <input type="checkbox" id="ctrlColor">
    </div>
    <div class="toggle-row">
      <span data-i18n="opacity">Opacity</span>
      <input type="range" id="ctrlOpacity" min="0" max="100" value="100">
    </div>
  </section>
</div>

<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const TOKEN = params.get("t") || "";
  const I18N = {
    en: {
      camTitle: "Phone Camera -> PC", backCam: "Back Camera", frontCam: "Front Camera",
      startCam: "Start Camera", stopCam: "Stop", snapCam: "Capture Photo Frame",
      viewerTitle: "Live Swapped Output", fullscreen: "Fullscreen", savePhoto: "Save Photo",
      sourceTitle: "Source Face", uploadSource: "Upload / Snap Face",
      ctrlTitle: "Remote Controls", mirror: "Mirror", showFps: "Show FPS",
      colorMatch: "Color Match", opacity: "Opacity",
      insecure: "Camera API requires HTTPS (secure context). Use the HTTPS link or Capture Photo fallback.",
      uploaded: "Source face updated", uploading: "Uploading...", uploadFailed: "Upload failed",
      waitLive: "Waiting for Live Preview...", exitFs: "Exit",
      idle: "Idle", connecting: "Connecting...", reconnecting: "Reconnecting..."
    },
    vi: {
      camTitle: "Camera Điện Thoại → PC", backCam: "Camera Sau", frontCam: "Camera Trước",
      startCam: "Bật Camera", stopCam: "Dừng", snapCam: "Chụp Ảnh Gửi PC",
      viewerTitle: "Kết Quả Swap Trực Tiếp", fullscreen: "Toàn Màn Hình", savePhoto: "Lưu Ảnh",
      sourceTitle: "Khuôn Mặt Nguồn", uploadSource: "Tải / Chụp Mặt Nguồn",
      ctrlTitle: "Điều Khiển Từ Xa", mirror: "Lật Gương", showFps: "Hiện FPS",
      colorMatch: "Cân Bằng Màu", opacity: "Độ Rõ",
      insecure: "Trình duyệt cần HTTPS để mở Camera trực tiếp. Hãy dùng liên kết HTTPS hoặc nút Chụp Ảnh.",
      uploaded: "Đã cập nhật mặt nguồn", uploading: "Đang tải lên...", uploadFailed: "Tải lên thất bại",
      waitLive: "Đang chờ hình ảnh Live...", exitFs: "Thoát",
      idle: "Chờ", connecting: "Đang kết nối...", reconnecting: "Đang kết nối lại..."
    }
  };
  let lang = (navigator.language || "").toLowerCase().startsWith("vi") ? "vi" : "en";
  function applyLang() {
    const dict = I18N[lang];
    document.querySelectorAll("[data-i18n]").forEach(el => {
      const k = el.getAttribute("data-i18n");
      if (dict[k]) el.textContent = dict[k];
    });
  }
  applyLang();
  document.getElementById("langBtn").onclick = () => { lang = lang === "en" ? "vi" : "en"; applyLang(); };

  const connStatus = document.getElementById("connStatus");
  const camMetrics = document.getElementById("camMetrics");
  const transportLabel = document.getElementById("transportLabel");
  const outputImg = document.getElementById("outputImg");
  const stageWait = document.getElementById("stageWait");
  outputImg.onload = () => {
    outputImg.classList.remove("hidden");
    if (stageWait) stageWait.classList.add("hidden");
  };
  const localVideo = document.getElementById("localVideo");
  const canvas = document.getElementById("captureCanvas");
  const ctx = canvas.getContext("2d");
  const startBtn = document.getElementById("startCamBtn");
  const stopBtn = document.getElementById("stopCamBtn");
  const snapRow = document.getElementById("snapFallbackRow");
  const insecureWarn = document.getElementById("insecureWarn");

  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    insecureWarn.style.display = "block";
    insecureWarn.textContent = I18N[lang].insecure;
    snapRow.classList.remove("hidden");
  }

  let ws = null;
  let wsOpenedOnce = false;
  let wsFailures = 0;
  let wsRetryTimer = null;
  let lastBlobUrl = null;
  let mjpegActive = false;
  let mediaStream = null;
  let sendTimer = null;
  let encodingFrame = false;
  let restInFlight = false;
  let streamingActive = false;
  let sentCount = 0;
  let fpsTimer = Date.now();

  function apiUrl(path) {
    const sep = path.includes("?") ? "&" : "?";
    return path + sep + "t=" + encodeURIComponent(TOKEN);
  }

  function disableMjpegFallback() {
    if (!mjpegActive) return;
    mjpegActive = false;
    if (outputImg.src && outputImg.src.includes("/api/stream.mjpg")) {
      outputImg.removeAttribute("src");
    }
  }

  function enableMjpegFallback() {
    if (mjpegActive) return;
    mjpegActive = true;
    outputImg.src = apiUrl("/api/stream.mjpg");
    transportLabel.textContent = "MJPEG/REST";
  }

  function syncControlsFromServer() {
    fetch(apiUrl("/api/status")).then(r => r.ok ? r.json() : null).then(st => {
      if (!st || !st.controls) return;
      const c = st.controls;
      if (typeof c.mirror === "boolean") document.getElementById("ctrlMirror").checked = c.mirror;
      if (typeof c.show_fps === "boolean") document.getElementById("ctrlFps").checked = c.show_fps;
      if (typeof c.color_match === "boolean") document.getElementById("ctrlColor").checked = c.color_match;
      if (typeof c.opacity === "number") document.getElementById("ctrlOpacity").value = Math.round(c.opacity * 100);
    }).catch(() => {});
  }

  function connectWs() {
    if (wsRetryTimer) { clearTimeout(wsRetryTimer); wsRetryTimer = null; }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = proto + "//" + window.location.host + apiUrl("/ws");
    try {
      ws = new WebSocket(wsUrl);
      ws.binaryType = "blob";
      ws.onopen = () => {
        wsOpenedOnce = true;
        wsFailures = 0;
        disableMjpegFallback();
        connStatus.textContent = "Connected (" + (proto === "wss:" ? "WSS" : "WS") + ")";
        transportLabel.textContent = "WS";
        ws.send(JSON.stringify({ type: "hello", label: navigator.userAgent.slice(0, 48) }));
        syncControlsFromServer();
      };
      ws.onmessage = (ev) => {
        if (ev.data instanceof Blob) {
          const nextUrl = URL.createObjectURL(ev.data);
          outputImg.src = nextUrl;
          if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
          lastBlobUrl = nextUrl;
        }
      };
      ws.onclose = () => {
        wsFailures++;
        enableMjpegFallback();
        if (!wsOpenedOnce && wsFailures >= 2) {
          connStatus.textContent = "Connected (MJPEG/REST)";
          wsRetryTimer = setTimeout(connectWs, 10000);
        } else {
          connStatus.textContent = I18N[lang].reconnecting;
          wsRetryTimer = setTimeout(connectWs, 2000);
        }
      };
      ws.onerror = () => {
        enableMjpegFallback();
      };
    } catch (e) {
      enableMjpegFallback();
    }
  }
  connectWs();
  syncControlsFromServer();

  function pushFrameBlob(blob) {
    encodingFrame = false;
    if (!blob || !streamingActive) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      if (ws.bufferedAmount < 131072) {
        ws.send(blob);
      }
    } else if (!restInFlight) {
      restInFlight = true;
      fetch(apiUrl("/api/frame"), { method: "POST", body: blob })
        .catch(() => {})
        .finally(() => { restInFlight = false; });
    }
    sentCount++;
    const now = Date.now();
    if (now - fpsTimer >= 1000) {
      camMetrics.textContent = sentCount + " FPS";
      sentCount = 0;
      fpsTimer = now;
    }
  }

  function scheduleNextFrame(targetW, targetH, quality) {
    if (!streamingActive) return;
    sendTimer = setTimeout(() => {
      if (!streamingActive || !mediaStream) return;
      const wsReady = ws && ws.readyState === WebSocket.OPEN;
      const canSend = wsReady ? (ws.bufferedAmount < 196608) : !restInFlight;
      if (localVideo.readyState >= 2 && !encodingFrame && canSend) {
        const vw = localVideo.videoWidth || targetW;
        const vh = localVideo.videoHeight || targetH;
        if (canvas.width !== vw) canvas.width = vw;
        if (canvas.height !== vh) canvas.height = vh;
        ctx.drawImage(localVideo, 0, 0, vw, vh);
        encodingFrame = true;
        canvas.toBlob(pushFrameBlob, "image/jpeg", quality);
      }
      scheduleNextFrame(targetW, targetH, quality);
    }, 33);
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      snapRow.classList.remove("hidden");
      return;
    }
    stopCamera();
    const [w, h] = document.getElementById("resSel").value.split("x").map(Number);
    const facing = document.getElementById("facingSel").value;
    const quality = w >= 1280 ? 0.72 : 0.78;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing }, width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 30 } },
        audio: false
      });
      localVideo.srcObject = mediaStream;
      localVideo.style.transform = facing === "user" ? "scaleX(-1)" : "none";
      await localVideo.play();
      localVideo.classList.remove("hidden");
      startBtn.classList.add("hidden");
      stopBtn.classList.remove("hidden");
      streamingActive = true;
      encodingFrame = false;
      scheduleNextFrame(w, h, quality);
    } catch (err) {
      insecureWarn.style.display = "block";
      insecureWarn.textContent = err.message || I18N[lang].insecure;
      snapRow.classList.remove("hidden");
    }
  }

  function stopCamera() {
    streamingActive = false;
    encodingFrame = false;
    if (sendTimer) { clearTimeout(sendTimer); sendTimer = null; }
    if (mediaStream) {
      mediaStream.getTracks().forEach(t => t.stop());
      mediaStream = null;
    }
    localVideo.classList.add("hidden");
    localVideo.srcObject = null;
    startBtn.classList.remove("hidden");
    stopBtn.classList.add("hidden");
    camMetrics.textContent = I18N[lang].idle;
  }

  startBtn.onclick = startCamera;
  stopBtn.onclick = stopCamera;
  document.getElementById("facingSel").onchange = () => {
    const facing = document.getElementById("facingSel").value;
    document.getElementById("snapInput").setAttribute("capture", facing);
    if (streamingActive) startCamera();
  };
  document.getElementById("resSel").onchange = () => {
    if (streamingActive) startCamera();
  };

  document.getElementById("snapInput").onchange = (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (file) fetch(apiUrl("/api/frame"), { method: "POST", body: file });
    ev.target.value = "";
  };

  document.getElementById("sourceInput").onchange = async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const st = document.getElementById("sourceStatus");
    st.textContent = I18N[lang].uploading;
    const fd = new FormData();
    fd.append("file", file, file.name || "source.jpg");
    try {
      const res = await fetch(apiUrl("/api/source"), { method: "POST", body: fd });
      st.textContent = res.ok ? I18N[lang].uploaded : ("Error " + res.status);
    } catch (e) {
      st.textContent = I18N[lang].uploadFailed;
    } finally {
      ev.target.value = "";
    }
  };

  function toggleFullscreen() {
    const el = document.getElementById("outputStage");
    if (el.classList.contains("fs-fallback")) {
      el.classList.remove("fs-fallback");
      return;
    }
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      if (document.exitFullscreen) document.exitFullscreen();
      else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
    } else if (el.requestFullscreen) {
      el.requestFullscreen().catch(() => el.classList.toggle("fs-fallback"));
    } else if (el.webkitRequestFullscreen) {
      el.webkitRequestFullscreen();
    } else {
      el.classList.toggle("fs-fallback");
    }
  }
  document.getElementById("fsBtn").onclick = toggleFullscreen;
  document.getElementById("fsExitBtn").onclick = toggleFullscreen;

  document.getElementById("saveBtn").onclick = () => {
    if (!outputImg.src || !outputImg.naturalWidth) return;
    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = outputImg.naturalWidth;
    snapCanvas.height = outputImg.naturalHeight;
    const sctx = snapCanvas.getContext("2d");
    try {
      sctx.drawImage(outputImg, 0, 0);
      snapCanvas.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "deep-live-cam-" + Date.now() + ".jpg";
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      }, "image/jpeg", 0.92);
    } catch (e) {
      const a = document.createElement("a");
      a.href = outputImg.src;
      a.download = "deep-live-cam-" + Date.now() + ".jpg";
      a.click();
    }
  };

  function sendControls() {
    const payload = {
      mirror: document.getElementById("ctrlMirror").checked,
      show_fps: document.getElementById("ctrlFps").checked,
      color_match: document.getElementById("ctrlColor").checked,
      opacity: Number(document.getElementById("ctrlOpacity").value) / 100.0
    };
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "control", controls: payload }));
      return;
    }
    fetch(apiUrl("/api/control"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }).catch(() => {});
  }
  ["ctrlMirror", "ctrlFps", "ctrlColor", "ctrlOpacity"].forEach(id => {
    document.getElementById(id).onchange = sendControls;
  });
  let opacityTimer = null;
  document.getElementById("ctrlOpacity").oninput = () => {
    if (opacityTimer) return;
    opacityTimer = setTimeout(() => {
      opacityTimer = null;
      sendControls();
    }, 80);
  };
})();
</script>
</body>
</html>
"""


_HTTP_HELPER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepLive Studio Bridge Setup</title>
<style>
  body { margin:0; padding:20px; background:#071317; color:#e6f4f1;
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .card { max-width:520px; margin:20px auto; background:#0e2027; border:1px solid #193842;
    border-radius:14px; padding:18px; display:flex; flex-direction:column; gap:12px; }
  a.btn { background:#14b8a6; color:#04211e; text-decoration:none; font-weight:700;
    padding:12px 16px; border-radius:10px; text-align:center; display:block; }
  a.btn.sec { background:#132c35; color:#e6f4f1; border:1px solid #193842; }
  h2 { margin:0; color:#14b8a6; font-size:18px; }
  p { margin:0; color:#8fb3ba; font-size:14px; line-height:1.45; }
</style>
</head>
<body>
<div class="card">
  <h2>DeepLive Studio Phone Bridge</h2>
  <p id="desc">Open the secure HTTPS bridge for live camera streaming, or install the LAN certificate on iOS/Android.</p>
  <a class="btn" id="btnHttps" href="__HTTPS_URL__">Open HTTPS Camera Bridge</a>
  <a class="btn sec" id="btnCert" href="/cert.cer?t=__TOKEN__">Download Certificate (.cer)</a>
  <a class="btn sec" id="btnHttp" href="/app?t=__TOKEN__">HTTP Viewer &amp; Photo Fallback</a>
  <p id="hint" style="font-size:12px;">iOS Safari: Install .cer -&gt; Settings -&gt; Profile Downloaded -&gt; About -&gt; Certificate Trust Settings.</p>
</div>
<script>
if ((navigator.language || "").toLowerCase().startsWith("vi")) {
  document.getElementById("desc").textContent = "Mở cầu nối HTTPS để phát camera trực tiếp, hoặc cài chứng chỉ LAN cho iOS/Android.";
  document.getElementById("btnHttps").textContent = "Mở Camera HTTPS (Khuyên dùng)";
  document.getElementById("btnCert").textContent = "Tải chứng chỉ (.cer)";
  document.getElementById("btnHttp").textContent = "Xem qua HTTP & Chụp ảnh";
  document.getElementById("hint").textContent = "iOS Safari: Tải .cer -> Cài đặt -> Đã tải về hồ sơ -> Giới thiệu -> Cài đặt tin cậy chứng chỉ.";
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# PhoneBridgeServer
# ---------------------------------------------------------------------------

class _BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, SO_REUSEADDR allows binding over an already-listening port
    # instead of raising EADDRINUSE; keep it disabled on Windows so fallback works.
    allow_reuse_address = os.name != "nt"

    def __init__(self, server_address: Tuple[str, int], handler_cls: type, bridge: "PhoneBridgeServer", is_helper: bool = False):
        self.bridge = bridge
        self.is_helper = is_helper
        super().__init__(server_address, handler_cls)


def _parse_multipart_file(content_type: str, body: bytes) -> Tuple[bytes, str]:
    """Extract first file payload and filename from multipart/form-data body."""
    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"')
            break
    if not boundary:
        return body, "upload.jpg"

    delim = ("--" + boundary).encode("latin-1")
    sections = body.split(delim)
    for sec in sections:
        if b"content-disposition:" not in sec.lower():
            continue
        header_end = sec.find(b"\r\n\r\n")
        if header_end == -1:
            continue
        headers_raw = sec[:header_end].decode("utf-8", errors="replace")
        payload = sec[header_end + 4:]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        filename = "upload.jpg"
        for line in headers_raw.splitlines():
            if line.strip().lower().startswith("content-disposition:"):
                match = re.search(
                    r'(?:^|;)\s*filename\s*=\s*(?:"([^"]*)"|([^;\s]*))',
                    line,
                    re.IGNORECASE,
                )
                if match:
                    val = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
                    if val:
                        base = val.replace("\\", "/").split("/")[-1]
                        if base:
                            filename = base
                break
        return payload, filename
    return body, "upload.jpg"


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep console clean

    @property
    def bridge(self) -> "PhoneBridgeServer":
        return self.server.bridge  # type: ignore[attr-defined]

    @property
    def is_helper(self) -> bool:
        return bool(getattr(self.server, "is_helper", False))

    def _is_allowed_client_ip(self) -> bool:
        ip_str = self.client_address[0]
        try:
            addr = ipaddress.ip_address(ip_str)
            return bool(addr.is_loopback or addr.is_private or addr.is_link_local)
        except ValueError:
            return False

    def _extract_token(self, parsed_url: urllib.parse.ParseResult) -> str:
        qs = urllib.parse.parse_qs(parsed_url.query)
        if "t" in qs and qs["t"]:
            return qs["t"][0]
        hdr = self.headers.get("X-Bridge-Token")
        if hdr:
            return hdr.strip()
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return ""

    def _authorize(self, parsed_url: urllib.parse.ParseResult) -> bool:
        if not self._is_allowed_client_ip():
            self._send_json(403, {"error": "Forbidden: non-LAN client"})
            return False
        token = self._extract_token(parsed_url)
        if not self.bridge.verify_token(token):
            self._send_json(403, {"error": "Forbidden: invalid or missing token"})
            return False
        return True

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if status >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)
        self.wfile.flush()

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

    def _read_body_limited(self, max_bytes: int) -> Optional[bytes]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is not None:
            try:
                content_len = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return None
            if content_len < 0:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return None
            if content_len > max_bytes:
                if content_len <= max_bytes + 1024 * 1024:
                    self.rfile.read(content_len)
                self._send_json(413, {"error": "Payload Too Large"})
                return None
            data = self.rfile.read(content_len) if content_len > 0 else b""
            return data

        # Chunked or unknown length: read up to max_bytes + 1
        data = self.rfile.read(max_bytes + 1)
        if len(data) > max_bytes:
            self._send_json(413, {"error": "Payload Too Large"})
            return None
        return data

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if not self._authorize(parsed):
            return

        path = parsed.path
        if path == "/":
            if self.is_helper:
                https_url = self.bridge.get_connect_url(prefer_https=True)
                html = (
                    _HTTP_HELPER_HTML
                    .replace("__HTTPS_URL__", https_url)
                    .replace("__TOKEN__", urllib.parse.quote(self.bridge.token))
                )
                self._send_bytes(200, "text/html; charset=utf-8", html.encode("utf-8"))
            else:
                self._send_bytes(200, "text/html; charset=utf-8", _MOBILE_APP_HTML.encode("utf-8"))
            return

        if path == "/app":
            self._send_bytes(200, "text/html; charset=utf-8", _MOBILE_APP_HTML.encode("utf-8"))
            return

        if path == "/cert.cer":
            der = self.bridge.get_cert_der_bytes()
            if not der:
                self._send_json(404, {"error": "TLS certificate not available"})
                return
            self._send_bytes(
                200,
                "application/x-x509-ca-cert",
                der,
                {"Content-Disposition": 'attachment; filename="DeepLiveCam-LAN.cer"'},
            )
            return

        if path == "/api/status":
            self._send_json(200, self.bridge.get_status())
            return

        if path == "/api/stream.mjpg":
            self._handle_mjpeg()
            return

        if path == "/ws":
            self._handle_websocket()
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if not self._authorize(parsed):
            return

        path = parsed.path
        if path == "/api/frame":
            body = self._read_body_limited(MAX_FRAME_BYTES)
            if body is None:
                return
            ct = self.headers.get("Content-Type", "")
            if ct.startswith("multipart/form-data"):
                body, _ = _parse_multipart_file(ct, body)
            ok, w, h = self.bridge._ingest_jpeg_frame(body, client_label=self._client_label())
            if not ok:
                self._send_json(400, {"error": "Invalid JPEG frame"})
                return
            self._send_json(200, {"ok": True, "width": w, "height": h})
            return

        if path == "/api/source":
            body = self._read_body_limited(MAX_SOURCE_BYTES)
            if body is None:
                return
            ct = self.headers.get("Content-Type", "")
            filename = "source.jpg"
            if ct.startswith("multipart/form-data"):
                body, filename = _parse_multipart_file(ct, body)
            if not body:
                self._send_json(400, {"error": "Empty source image"})
                return
            self.bridge._handle_source_upload(body, filename)
            self._send_json(200, {"ok": True, "filename": filename, "bytes": len(body)})
            return

        if path == "/api/control":
            body = self._read_body_limited(MAX_CONTROL_BYTES)
            if body is None:
                return
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Expected JSON object")
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return
            controls = self.bridge._update_controls(payload)
            self._send_json(200, {"ok": True, "controls": controls})
            return

        self._send_json(404, {"error": "Not found"})

    def _client_label(self) -> str:
        ua = self.headers.get("User-Agent", "").strip()
        if ua:
            return ua[:48]
        return self.client_address[0]

    def _handle_mjpeg(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.bridge._register_mjpeg_client()
        last_seq = -1
        try:
            while self.bridge.is_running:
                jpeg, seq = self.bridge._wait_processed_frame(last_seq, timeout=0.5)
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + jpeg + b"\r\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.bridge._unregister_mjpeg_client()

    def _handle_websocket(self) -> None:
        upgrade = self.headers.get("Upgrade", "").lower()
        key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if upgrade != "websocket" or not key:
            self._send_json(400, {"error": "Invalid WebSocket upgrade request"})
            return

        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")

        sock: socket.socket = self.connection
        sock.sendall(resp)
        sock.settimeout(None)
        self.close_connection = True

        client_id = self.bridge._register_ws_client(sock, self._client_label())
        send_stop = threading.Event()
        send_lock = threading.Lock()

        def _sender_loop() -> None:
            last_seq = -1
            while self.bridge.is_running and not send_stop.is_set():
                jpeg, seq = self.bridge._wait_processed_frame(last_seq, timeout=0.25)
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    frame = _ws_build_frame(0x2, jpeg)
                    try:
                        with send_lock:
                            sock.sendall(frame)
                    except OSError:
                        break

        sender = threading.Thread(target=_sender_loop, daemon=True)
        sender.start()

        frag_opcode: Optional[int] = None
        frag_buf = bytearray()
        try:
            while self.bridge.is_running:
                opcode, fin, payload = _ws_read_frame(sock, max_payload=MAX_FRAME_BYTES)
                if opcode == 0x8:  # Close
                    try:
                        with send_lock:
                            sock.sendall(_ws_build_frame(0x8, b""))
                    except OSError:
                        pass
                    break
                if opcode == 0x9:  # Ping
                    with send_lock:
                        sock.sendall(_ws_build_frame(0xA, payload))
                    continue
                if opcode == 0xA:  # Pong
                    continue

                if opcode == 0x0:  # Continuation
                    if frag_opcode is None:
                        continue
                    frag_buf.extend(payload)
                    if len(frag_buf) > MAX_FRAME_BYTES:
                        break
                    if not fin:
                        continue
                    opcode = frag_opcode
                    payload = bytes(frag_buf)
                    frag_opcode = None
                    frag_buf.clear()
                elif not fin:
                    frag_opcode = opcode
                    frag_buf = bytearray(payload)
                    continue

                if opcode == 0x2:  # Binary JPEG camera frame
                    self.bridge._ingest_jpeg_frame(payload, client_label=self._client_label())
                elif opcode == 0x1:  # Text JSON
                    if len(payload) <= MAX_WS_TEXT_BYTES:
                        try:
                            msg = json.loads(payload.decode("utf-8"))
                            if isinstance(msg, dict):
                                self.bridge._handle_ws_text(msg, client_id)
                        except Exception:
                            pass
        except (EOFError, OSError, ValueError):
            pass
        finally:
            send_stop.set()
            self.bridge._unregister_ws_client(client_id)
            try:
                sock.close()
            except OSError:
                pass
            sender.join(timeout=0.5)


class PhoneBridgeServer:
    """Single-port HTTPS/WSS/MJPEG/REST server + optional companion HTTP helper."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._server: Optional[_BridgeHTTPServer] = None
        self._http_server: Optional[_BridgeHTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._http_thread: Optional[threading.Thread] = None
        self._running = False
        self._use_tls = True
        self._port = 0
        self._http_port = 0
        self._token = secrets.token_urlsafe(16)
        self._cert_path: Optional[str] = None
        self._key_path: Optional[str] = None

        # Incoming phone camera state
        self._cam_cond = threading.Condition()
        self._cam_frame: Optional[np.ndarray] = None
        self._cam_seq: int = 0
        self._cam_read_seq: int = 0
        self._last_cam_time: float = 0.0
        self._cam_timestamps: List[float] = []
        self._phone_fps: float = 0.0
        self._phone_resolution: str = ""
        self._client_label: str = ""

        # Outgoing processed frame state
        self._out_cond = threading.Condition()
        self._out_jpeg: Optional[bytes] = None
        self._out_seq: int = 0

        # Async non-blocking encoder slot (drop-oldest)
        self._encode_cond = threading.Condition()
        self._pending_encode_frame: Optional[np.ndarray] = None
        self._pending_encode_quality: int = 78
        self._encode_thread: Optional[threading.Thread] = None

        # Clients & callbacks
        self._ws_clients: Dict[int, Tuple[socket.socket, str]] = {}
        self._next_client_id: int = 1
        self._mjpeg_clients: int = 0
        self._source_cb: Optional[Callable[..., Any]] = None
        self._control_cb: Optional[Callable[[Dict[str, Any]], Any]] = None
        self._controls: Dict[str, Any] = {
            "mirror": False,
            "show_fps": False,
            "color_match": False,
            "opacity": 1.0,
        }

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def port(self) -> int:
        return self._port

    @property
    def http_port(self) -> int:
        return self._http_port

    @property
    def token(self) -> str:
        return self._token

    def verify_token(self, candidate: str) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate, self._token)

    def regenerate_token(self) -> str:
        with self._lock:
            self._token = secrets.token_urlsafe(16)
            return self._token

    def start(self, host: str = "0.0.0.0", port: int = 0, use_tls: bool = True) -> str:
        with self._lock:
            if self._running:
                return self.get_connect_url(prefer_https=self._use_tls)

            self._use_tls = bool(use_tls)
            lan_ips = list_lan_ips()

            # Bind main server: try 8765 when port == 0, fallback to OS free port
            bind_ports = [DEFAULT_HTTPS_PORT, 0] if port == 0 else [port]
            httpd: Optional[_BridgeHTTPServer] = None
            last_err: Optional[Exception] = None
            for p in bind_ports:
                try:
                    httpd = _BridgeHTTPServer((host, p), _BridgeRequestHandler, self, is_helper=False)
                    break
                except OSError as exc:
                    last_err = exc
            if httpd is None:
                raise RuntimeError(f"Failed to bind PhoneBridgeServer: {last_err}")

            if self._use_tls:
                cert_path, key_path = ensure_self_signed_cert(lan_ips)
                self._cert_path = cert_path
                self._key_path = key_path
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
                httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)

            self._server = httpd
            self._port = httpd.server_address[1]
            self._running = True

            self._server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            self._server_thread.start()

            self._encode_thread = threading.Thread(target=self._encode_worker, daemon=True)
            self._encode_thread.start()

            # Optional companion HTTP helper port when TLS is active
            if self._use_tls:
                try:
                    helper = _BridgeHTTPServer((host, 0), _BridgeRequestHandler, self, is_helper=True)
                    self._http_server = helper
                    self._http_port = helper.server_address[1]
                    self._http_thread = threading.Thread(target=helper.serve_forever, daemon=True)
                    self._http_thread.start()
                except OSError:
                    self._http_server = None
                    self._http_port = 0

            return self.get_connect_url(prefer_https=self._use_tls)

    def stop(self) -> None:
        with self._lock:
            self._running = False
            with self._encode_cond:
                self._pending_encode_frame = None
                self._encode_cond.notify_all()
            with self._out_cond:
                self._out_cond.notify_all()
            with self._cam_cond:
                self._cam_cond.notify_all()

            for cid, (sock, _) in list(self._ws_clients.items()):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            self._ws_clients.clear()

            if self._server is not None:
                try:
                    self._server.shutdown()
                    self._server.server_close()
                except Exception:
                    pass
                self._server = None

            if self._http_server is not None:
                try:
                    self._http_server.shutdown()
                    self._http_server.server_close()
                except Exception:
                    pass
                self._http_server = None

            self._port = 0
            self._http_port = 0

    def get_connect_url(self, ip: Optional[str] = None, prefer_https: bool = True) -> str:
        target_ip = ip or list_lan_ips()[0]
        if prefer_https and self._use_tls:
            return f"https://{target_ip}:{self._port}/?t={self._token}"
        if self._http_port and not prefer_https:
            return f"http://{target_ip}:{self._http_port}/?t={self._token}"
        scheme = "https" if self._use_tls else "http"
        return f"{scheme}://{target_ip}:{self._port}/?t={self._token}"

    def get_cert_der_bytes(self) -> Optional[bytes]:
        if self._cert_path and os.path.isfile(self._cert_path):
            try:
                return load_cert_der_bytes(self._cert_path)
            except Exception:
                return None
        return None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            streaming = (now - self._last_cam_time) < 2.0 if self._last_cam_time > 0 else False
            ip = list_lan_ips()[0]
            url = self.get_connect_url(ip=ip, prefer_https=self._use_tls) if self._running else ""
            http_url = f"http://{ip}:{self._http_port}/?t={self._token}" if (self._running and self._http_port) else ""
            return {
                "running": self._running,
                "clients": len(self._ws_clients) + self._mjpeg_clients,
                "streaming_camera": streaming,
                "phone_fps": round(self._phone_fps, 1) if streaming else 0.0,
                "phone_resolution": self._phone_resolution if streaming else "",
                "client_label": self._client_label,
                "url": url,
                "http_url": http_url,
                "controls": dict(self._controls),
            }

    def push_processed_frame(self, bgr_frame: np.ndarray, quality: int = 78) -> None:
        if bgr_frame is None or not self._running:
            return
        with self._lock:
            has_viewers = bool(self._ws_clients) or self._mjpeg_clients > 0
        if not has_viewers:
            return
        frame_to_encode = bgr_frame
        fh, fw = frame_to_encode.shape[:2]
        max_dim = max(fh, fw)
        if max_dim > 960:
            scale = 960.0 / float(max_dim)
            frame_to_encode = cv2.resize(
                frame_to_encode,
                (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        q = max(10, min(100, int(quality)))
        ok, buf = cv2.imencode(".jpg", frame_to_encode, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return
        jpeg_bytes = buf.tobytes()
        with self._out_cond:
            self._out_jpeg = jpeg_bytes
            self._out_seq += 1
            self._out_cond.notify_all()

    def push_processed_frame_async(self, bgr_frame: np.ndarray, quality: int = 78) -> None:
        """Non-blocking drop-oldest enqueue for live processing threads."""
        if bgr_frame is None or not self._running:
            return
        with self._lock:
            has_viewers = bool(self._ws_clients) or self._mjpeg_clients > 0
        if not has_viewers:
            return
        frame_copy = bgr_frame.copy()
        with self._encode_cond:
            self._pending_encode_frame = frame_copy
            self._pending_encode_quality = quality
            self._encode_cond.notify()

    def _encode_worker(self) -> None:
        while self._running:
            frame = None
            quality = 78
            with self._encode_cond:
                while self._running and self._pending_encode_frame is None:
                    self._encode_cond.wait(timeout=0.25)
                if not self._running:
                    break
                frame = self._pending_encode_frame
                quality = self._pending_encode_quality
                self._pending_encode_frame = None
            if frame is not None:
                self.push_processed_frame(frame, quality=quality)

    def read_camera_frame(self, timeout: float = 0.1) -> Tuple[bool, Optional[np.ndarray]]:
        with self._cam_cond:
            if self._cam_seq == self._cam_read_seq:
                self._cam_cond.wait(timeout=max(0.0, timeout))
            if self._cam_seq != self._cam_read_seq and self._cam_frame is not None:
                self._cam_read_seq = self._cam_seq
                return True, self._cam_frame.copy()
            return False, None

    def set_source_upload_callback(self, cb: Optional[Callable[..., Any]]) -> None:
        with self._lock:
            self._source_cb = cb

    def set_control_callback(self, cb: Optional[Callable[[Dict[str, Any]], Any]]) -> None:
        with self._lock:
            self._control_cb = cb

    def get_controls(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._controls)

    # ---- Internal helpers ----

    def _register_ws_client(self, sock: socket.socket, label: str) -> int:
        with self._lock:
            cid = self._next_client_id
            self._next_client_id += 1
            self._ws_clients[cid] = (sock, label)
            if label:
                self._client_label = label
            return cid

    def _unregister_ws_client(self, cid: int) -> None:
        with self._lock:
            self._ws_clients.pop(cid, None)

    def _register_mjpeg_client(self) -> None:
        with self._lock:
            self._mjpeg_clients += 1

    def _unregister_mjpeg_client(self) -> None:
        with self._lock:
            self._mjpeg_clients = max(0, self._mjpeg_clients - 1)

    def _wait_processed_frame(self, last_seq: int, timeout: float = 0.25) -> Tuple[Optional[bytes], int]:
        with self._out_cond:
            if self._out_seq == last_seq:
                self._out_cond.wait(timeout=timeout)
            return self._out_jpeg, self._out_seq

    def _ingest_jpeg_frame(self, jpeg_bytes: bytes, client_label: str = "") -> Tuple[bool, int, int]:
        if not jpeg_bytes or len(jpeg_bytes) > MAX_FRAME_BYTES:
            return False, 0, 0
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False, 0, 0

        h, w = frame.shape[:2]
        now = time.monotonic()
        with self._cam_cond:
            self._cam_frame = frame
            self._cam_seq += 1
            self._last_cam_time = now
            self._phone_resolution = f"{w}x{h}"
            if client_label:
                self._client_label = client_label
            self._cam_timestamps.append(now)
            cutoff = now - 2.0
            self._cam_timestamps = [t for t in self._cam_timestamps if t >= cutoff]
            if len(self._cam_timestamps) >= 2:
                span = self._cam_timestamps[-1] - self._cam_timestamps[0]
                if span > 0:
                    self._phone_fps = (len(self._cam_timestamps) - 1) / span
            self._cam_cond.notify_all()
        return True, w, h

    def _handle_ws_text(self, msg: Dict[str, Any], client_id: int) -> None:
        mtype = msg.get("type")
        if mtype == "hello" and isinstance(msg.get("label"), str):
            with self._lock:
                self._client_label = msg["label"][:48]
        elif mtype == "control" and isinstance(msg.get("controls"), dict):
            self._update_controls(msg["controls"])

    def _handle_source_upload(self, data: bytes, filename: str) -> None:
        cb = self._source_cb
        if cb is None:
            return
        try:
            sig = inspect.signature(cb)
            if len(sig.parameters) == 1:
                cb(data)
            else:
                cb(data, filename)
        except Exception:
            try:
                cb(data, filename)
            except Exception:
                pass

    def _update_controls(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k in ("mirror", "show_fps", "color_match"):
                if k in patch:
                    self._controls[k] = bool(patch[k])
            if "opacity" in patch:
                try:
                    self._controls["opacity"] = max(0.0, min(1.0, float(patch["opacity"])))
                except (TypeError, ValueError):
                    pass
            snapshot = dict(self._controls)
            cb = self._control_cb
        if cb is not None:
            try:
                cb(snapshot)
            except Exception:
                pass
        return snapshot


_BRIDGE_SINGLETON: Optional[PhoneBridgeServer] = None
_BRIDGE_SINGLETON_LOCK = threading.Lock()


def get_phone_bridge() -> PhoneBridgeServer:
    """Return the process-wide ``PhoneBridgeServer`` singleton."""
    global _BRIDGE_SINGLETON
    with _BRIDGE_SINGLETON_LOCK:
        if _BRIDGE_SINGLETON is None:
            _BRIDGE_SINGLETON = PhoneBridgeServer()
        return _BRIDGE_SINGLETON


# ---------------------------------------------------------------------------
# PhoneVideoCapturer (VideoCapturer-compatible)
# ---------------------------------------------------------------------------

def _render_waiting_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Render a clean dark-teal waiting status frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (23, 19, 7)  # BGR for #071317
    cv2.rectangle(frame, (24, 24), (width - 24, height - 24), (66, 56, 25), 2)
    cv2.putText(
        frame,
        "Phone Camera Ready - Scan QR & Tap Start Camera",
        (46, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (166, 184, 20),  # BGR teal
        2,
        cv2.LINE_AA,
    )
    return frame


class PhoneVideoCapturer:
    """Drop-in ``VideoCapturer``-compatible source backed by ``PhoneBridgeServer``."""

    def __init__(self, device_index: int = PHONE_CAMERA_INDEX) -> None:
        self.device_index = device_index
        self.frame_callback: Optional[Callable[[np.ndarray], None]] = None
        self.is_running: bool = False
        self.actual_width: int = 640
        self.actual_height: int = 480
        self.actual_fps: float = 30.0
        self._waiting_frame: Optional[np.ndarray] = None
        self._last_live_frame: Optional[np.ndarray] = None
        self._last_live_time: float = 0.0
        self._last_idle_emit: float = 0.0

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self.frame_callback = callback

    def start(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        self.actual_width = max(160, int(width))
        self.actual_height = max(120, int(height))
        self.actual_fps = float(max(1, fps))
        self._waiting_frame = _render_waiting_frame(640, 480)
        self._last_live_frame = None
        self._last_live_time = 0.0
        self._last_idle_emit = 0.0
        self.is_running = True
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_running:
            return False, None

        bridge = get_phone_bridge()
        ok, frame = bridge.read_camera_frame(timeout=0.08)
        now = time.monotonic()

        if ok and frame is not None:
            self._last_live_frame = frame
            self._last_live_time = now
            self.actual_height, self.actual_width = frame.shape[:2]
            if self.frame_callback:
                self.frame_callback(frame)
            return True, frame

        # Hold last live frame briefly if stream is active (<1.5s gap), paced at ~10 FPS
        if self._last_live_frame is not None and (now - self._last_live_time) <= 1.5:
            elapsed_hold = now - self._last_idle_emit
            if elapsed_hold < 0.1:
                time.sleep(0.1 - elapsed_hold)
            self._last_idle_emit = time.monotonic()
            return True, self._last_live_frame.copy()

        # Pace idle status frames to ~15 FPS
        elapsed = now - self._last_idle_emit
        if elapsed < (1.0 / 15.0):
            time.sleep((1.0 / 15.0) - elapsed)
        self._last_idle_emit = time.monotonic()

        if self._waiting_frame is None:
            self._waiting_frame = _render_waiting_frame(640, 480)
        out = self._waiting_frame.copy()
        if self.frame_callback:
            self.frame_callback(out)
        return True, out

    def release(self) -> None:
        self.is_running = False
        self._last_live_frame = None
        self._waiting_frame = None
