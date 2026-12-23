import base64
import hashlib
import ipaddress
import json
import os
import socket
import ssl
import struct
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np
from cryptography import x509

import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.phone_bridge import (  # noqa: E402
    MAX_CONTROL_BYTES,
    MAX_FRAME_BYTES,
    PHONE_CAMERA_INDEX,
    PhoneBridgeServer,
    PhoneVideoCapturer,
    WS_GUID,
    _parse_multipart_file,
    ensure_self_signed_cert,
    generate_qr_png_bytes,
    get_phone_bridge,
    list_lan_ips,
)


def _make_jpeg(width: int = 160, height: int = 120, color: tuple = (30, 180, 90)) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


def _ws_send_masked_frame(sock: socket.socket, opcode: int, payload: bytes) -> None:
    mask_key = os.urandom(4)
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)

    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    key = np.frombuffer(mask_key, dtype=np.uint8)
    if length:
        arr ^= key[np.arange(length) % 4]
    sock.sendall(bytes(header) + arr.tobytes())


def _ws_recv_server_frame(sock: socket.socket) -> tuple[int, bytes]:
    def _exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("closed")
            buf.extend(chunk)
        return bytes(buf)

    b0, b1 = _exact(2)
    opcode = b0 & 0x0F
    length = b1 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _exact(8))[0]
    payload = _exact(length) if length else b""
    return opcode, payload


class TestPhoneBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.server = PhoneBridgeServer()
        self.ssl_ctx = ssl._create_unverified_context()

    def tearDown(self) -> None:
        self.server.stop()

    def test_qr_png_bytes(self) -> None:
        png = generate_qr_png_bytes("https://192.168.1.10:8765/?t=abc123")
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        arr = np.frombuffer(png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        self.assertGreater(img.shape[0], 50)
        self.assertEqual(img.shape[0], img.shape[1])

    def test_list_lan_ips(self) -> None:
        ips = list_lan_ips()
        self.assertIsInstance(ips, list)
        self.assertGreaterEqual(len(ips), 1)
        for ip in ips:
            addr = ipaddress.IPv4Address(ip)
            self.assertFalse(addr.is_link_local)
            if len(ips) > 1 or ip != "127.0.0.1":
                self.assertFalse(addr.is_loopback)

    def test_self_signed_cert_san(self) -> None:
        cert_path, key_path = ensure_self_signed_cert(["192.168.1.55"])
        self.assertTrue(os.path.isfile(cert_path))
        self.assertTrue(os.path.isfile(key_path))
        with open(cert_path, "rb") as fh:
            cert = x509.load_pem_x509_certificate(fh.read())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        dns_names = san.get_values_for_type(x509.DNSName)
        ip_strs = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        self.assertIn("localhost", dns_names)
        self.assertIn("127.0.0.1", ip_strs)
        self.assertIn("192.168.1.55", ip_strs)

    def test_token_auth_403_vs_200(self) -> None:
        # Use port=0 -> tries 8765 or falls back to free port
        self.server.start(host="127.0.0.1", port=0, use_tls=True)
        self.assertTrue(self.server.is_running)
        self.assertGreater(self.server.port, 0)
        self.assertGreater(self.server.http_port, 0)

        # Missing token -> 403
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(
                f"https://127.0.0.1:{self.server.port}/api/status",
                context=self.ssl_ctx,
                timeout=3,
            )
        ctx.exception.close()
        self.assertEqual(ctx.exception.code, 403)

        # Wrong token -> 403
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(
                f"https://127.0.0.1:{self.server.port}/api/status?t=wrongtoken",
                context=self.ssl_ctx,
                timeout=3,
            )
        ctx2.exception.close()
        self.assertEqual(ctx2.exception.code, 403)

        # Valid token -> 200
        with urllib.request.urlopen(
            f"https://127.0.0.1:{self.server.port}/api/status?t={self.server.token}",
            context=self.ssl_ctx,
            timeout=3,
        ) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["running"])
            self.assertIn("url", data)
            self.assertIn("http_url", data)

        # Companion HTTP helper .cer download
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.server.http_port}/cert.cer?t={self.server.token}",
            timeout=3,
        ) as resp:
            self.assertEqual(resp.status, 200)
            der = resp.read()
            self.assertGreater(len(der), 200)

        # Regenerate token invalidates old token
        old_tok = self.server.token
        new_tok = self.server.regenerate_token()
        self.assertNotEqual(old_tok, new_tok)
        with self.assertRaises(urllib.error.HTTPError) as ctx3:
            urllib.request.urlopen(
                f"https://127.0.0.1:{self.server.port}/api/status?t={old_tok}",
                context=self.ssl_ctx,
                timeout=3,
            )
        ctx3.exception.close()
        self.assertEqual(ctx3.exception.code, 403)

    def test_tls_websocket_bidirectional_streaming(self) -> None:
        self.server.start(host="127.0.0.1", port=0, use_tls=True)
        with socket.create_connection(("127.0.0.1", self.server.port), timeout=5) as raw_sock:
            with self.ssl_ctx.wrap_socket(raw_sock, server_hostname="127.0.0.1") as tls_sock:
                ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
                req = (
                    f"GET /ws?t={self.server.token} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.server.port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key}\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                tls_sock.sendall(req)

                resp_buf = b""
                while b"\r\n\r\n" not in resp_buf:
                    resp_buf += tls_sock.recv(4096)
                self.assertIn(b"101 Switching Protocols", resp_buf)
                expected_accept = base64.b64encode(
                    hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                self.assertIn(expected_accept.encode("ascii"), resp_buf)

                # Phone -> PC binary JPEG frame
                cam_jpeg = _make_jpeg(160, 120, (10, 200, 50))
                _ws_send_masked_frame(tls_sock, 0x2, cam_jpeg)

                ok, frame = self.server.read_camera_frame(timeout=2.0)
                self.assertTrue(ok)
                self.assertIsNotNone(frame)
                self.assertEqual(frame.shape, (120, 160, 3))

                # PC -> Phone processed binary JPEG frame
                out_frame = np.zeros((96, 128, 3), dtype=np.uint8)
                out_frame[:, :] = (220, 40, 20)
                self.server.push_processed_frame(out_frame, quality=80)

                opcode, payload = _ws_recv_server_frame(tls_sock)
                self.assertEqual(opcode, 0x2)
                decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                self.assertEqual(decoded.shape, (96, 128, 3))

                # Close cleanly
                _ws_send_masked_frame(tls_sock, 0x8, b"")

    def test_rest_frame_source_control_and_limits(self) -> None:
        self.server.start(host="127.0.0.1", port=0, use_tls=False)
        base = f"http://127.0.0.1:{self.server.port}"
        tok = self.server.token

        # /api/frame
        jpeg = _make_jpeg(80, 60)
        req = urllib.request.Request(
            f"{base}/api/frame?t={tok}",
            data=jpeg,
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(body["ok"])
            self.assertEqual(body["width"], 80)
            self.assertEqual(body["height"], 60)

        ok, cam_frame = self.server.read_camera_frame(timeout=1.0)
        self.assertTrue(ok)
        self.assertEqual(cam_frame.shape, (60, 80, 3))

        # /api/frame oversized -> 413
        big_req = urllib.request.Request(
            f"{base}/api/frame?t={tok}",
            data=b"x" * (MAX_FRAME_BYTES + 10),
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_big:
            urllib.request.urlopen(big_req, timeout=3)
        ctx_big.exception.close()
        self.assertEqual(ctx_big.exception.code, 413)

        # /api/source callback
        received = {}

        def on_source(data: bytes, filename: str) -> None:
            received["data"] = data
            received["filename"] = filename

        self.server.set_source_upload_callback(on_source)
        src_req = urllib.request.Request(
            f"{base}/api/source?t={tok}",
            data=jpeg,
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urllib.request.urlopen(src_req, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
        self.assertEqual(received["data"], jpeg)

        # /api/control
        ctrl_req = urllib.request.Request(
            f"{base}/api/control?t={tok}",
            data=json.dumps({"mirror": True, "show_fps": True, "opacity": 0.65}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ctrl_req, timeout=3) as resp:
            self.assertEqual(resp.status, 200)
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["controls"]["mirror"])
            self.assertTrue(res["controls"]["show_fps"])
            self.assertAlmostEqual(res["controls"]["opacity"], 0.65, places=2)

        # /api/control oversized -> 413
        big_ctrl = urllib.request.Request(
            f"{base}/api/control?t={tok}",
            data=b"{" + b" " * (MAX_CONTROL_BYTES + 10) + b"}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_ctrl:
            urllib.request.urlopen(big_ctrl, timeout=3)
        ctx_ctrl.exception.close()
        self.assertEqual(ctx_ctrl.exception.code, 413)

    def test_phone_video_capturer_and_clean_stop(self) -> None:
        bridge = get_phone_bridge()
        try:
            bridge.start(host="127.0.0.1", port=0, use_tls=False)
            cap = PhoneVideoCapturer(PHONE_CAMERA_INDEX)
            self.assertTrue(cap.start(640, 480, 30))
            self.assertTrue(cap.is_running)

            # Before phone streams: returns 640x480 status frame
            ok, wait_frame = cap.read()
            self.assertTrue(ok)
            self.assertEqual(wait_frame.shape, (480, 640, 3))

            # Push a phone frame via REST
            jpeg = _make_jpeg(320, 240, (0, 255, 255))
            req = urllib.request.Request(
                f"http://127.0.0.1:{bridge.port}/api/frame?t={bridge.token}",
                data=jpeg,
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3).close()

            ok2, live_frame = cap.read()
            self.assertTrue(ok2)
            self.assertEqual(live_frame.shape, (240, 320, 3))

            cap.release()
            self.assertFalse(cap.is_running)
            ok3, after_release = cap.read()
            self.assertFalse(ok3)
            self.assertIsNone(after_release)
        finally:
            bridge.stop()
            self.assertFalse(bridge.is_running)
            self.assertEqual(bridge.port, 0)

    def test_push_processed_frame_skips_when_no_clients_and_caps_resolution(self) -> None:
        self.server.start(host="127.0.0.1", port=0, use_tls=False)
        hd_frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)

        # No viewers -> push_processed_frame must skip encoding completely
        self.server.push_processed_frame(hd_frame)
        self.assertEqual(self.server._out_seq, 0)
        self.assertIsNone(self.server._out_jpeg)

        # With an MJPEG viewer -> encodes and caps longest edge to 960px
        self.server._register_mjpeg_client()
        try:
            self.server.push_processed_frame(hd_frame)
            self.assertEqual(self.server._out_seq, 1)
            self.assertIsNotNone(self.server._out_jpeg)
            decoded = cv2.imdecode(np.frombuffer(self.server._out_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, (540, 960, 3))
        finally:
            self.server._unregister_mjpeg_client()

    def test_get_status_includes_controls(self) -> None:
        self.server.start(host="127.0.0.1", port=0, use_tls=False)
        self.server._update_controls({"mirror": True, "color_match": True, "opacity": 0.75})
        status = self.server.get_status()
        self.assertIn("controls", status)
        self.assertTrue(status["controls"]["mirror"])
        self.assertTrue(status["controls"]["color_match"])
        self.assertAlmostEqual(status["controls"]["opacity"], 0.75, places=2)

    def test_push_processed_frame_async_encodes_on_worker(self) -> None:
        self.server.start(host="127.0.0.1", port=0, use_tls=False)
        self.server._register_mjpeg_client()
        try:
            frame = np.full((120, 160, 3), 90, dtype=np.uint8)
            self.server.push_processed_frame_async(frame, quality=75)
            jpeg, seq = self.server._wait_processed_frame(0, timeout=2.0)
            self.assertEqual(seq, 1)
            self.assertIsNotNone(jpeg)
            decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, (120, 160, 3))
        finally:
            self.server._unregister_mjpeg_client()

    def test_parse_multipart_file_with_content_type_header(self) -> None:
        boundary = "----TestBoundary123"
        ct = f'multipart/form-data; boundary="{boundary}"'
        payload_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="my_face.png"\r\n'
            f"Content-Type: image/png\r\n"
            f"\r\n"
        ).encode("utf-8") + payload_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        parsed_payload, parsed_name = _parse_multipart_file(ct, body)
        self.assertEqual(parsed_payload, payload_bytes)
        self.assertEqual(parsed_name, "my_face.png")

        # Unquoted filename with extra header line
        body_unquoted = (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=avatar.webp\r\n"
            f"Content-Type: image/webp; charset=binary\r\n"
            f"\r\n"
        ).encode("utf-8") + b"WEBP" + f"\r\n--{boundary}--\r\n".encode("utf-8")
        parsed_payload2, parsed_name2 = _parse_multipart_file(ct, body_unquoted)
        self.assertEqual(parsed_payload2, b"WEBP")
        self.assertEqual(parsed_name2, "avatar.webp")

        # Empty filename falls back to upload.jpg
        body_empty = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename=""\r\n'
            f"Content-Type: application/octet-stream\r\n"
            f"\r\n"
        ).encode("utf-8") + b"DATA" + f"\r\n--{boundary}--\r\n".encode("utf-8")
        parsed_payload3, parsed_name3 = _parse_multipart_file(ct, body_empty)
        self.assertEqual(parsed_payload3, b"DATA")
        self.assertEqual(parsed_name3, "upload.jpg")

        # Lowercase headers, quoted semicolon in filename, and Windows fakepath
        body_edge = (
            f"--{boundary}\r\n"
            f'content-disposition: form-data; name="file"; filename="C:\\fakepath\\a;b.jpg"\r\n'
            f"content-type: image/jpeg\r\n"
            f"\r\n"
        ).encode("utf-8") + b"JPG" + f"\r\n--{boundary}--\r\n".encode("utf-8")
        parsed_payload4, parsed_name4 = _parse_multipart_file(f'multipart/form-data; BOUNDARY="{boundary}"', body_edge)
        self.assertEqual(parsed_payload4, b"JPG")
        self.assertEqual(parsed_name4, "a;b.jpg")


if __name__ == "__main__":
    unittest.main()
