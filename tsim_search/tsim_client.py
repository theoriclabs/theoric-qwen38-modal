"""Zero-dependency (Python stdlib-only) TSim API v2 client (`https://api.sim.theoric.com` or `tsim-cli`).

Implements the public `sim-protocol` v1.2.0 wire contract:
  1. Cloud / HTTP mode (`https://api.sim.theoric.com` with `TSIM_API_KEY` from `https://sim.theoric.com`):
     - `GET  /healthz`              (service liveness)
     - `GET  /v2/auth/whoami`       (verify API key identity)
     - `GET  /v2/hardware`          (list registered calibrated GPU targets)
     - `GET  /v2/hardware/{target}` (hardware spec for `nvidia/h200_sxm`, `nvidia/b200_sxm`, etc.)
     - `HEAD/POST/GET /v2/blobs`    (content-addressed SHA-256 tensor & cubin deduplication)
     - `POST /v2/compile`           (remote CPU-only `nvcc`/`ptxas`/`nvdisasm` for `sm_90a`, `sm_100a`, `sm_103a`)
     - `POST /v2/evaluate`          (`verify_and_time` / `timing_only`, `exact_bytes`/`allclose`/`nrmse`, SASS diagnostics)
  2. Local CLI mode (`TSIM_CLI=/path/to/tsim-cli`, `--transport local`):
     - `tsim-cli eval --local --blobs <dir> --request -` for air-gapped / local simulator runs.

Never embeds credentials; reads `TSIM_API_KEY` and `TSIM_API_URL` from the environment by default.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request


SUPPORTED_TARGETS: dict[str, tuple[str, str]] = {
    "H100": ("nvidia/h100_sxm", "sm_90a"),
    "H200": ("nvidia/h200_sxm", "sm_90a"),
    "B200": ("nvidia/b200_sxm", "sm_100a"),
    "B300": ("nvidia/b300_sxm", "sm_103a"),
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_blob_ref(data: bytes) -> str:
    return "sha256:" + sha256_hex(data)


def _enrich_http_error(exc: urllib.error.HTTPError) -> urllib.error.HTTPError:
    """Decode RFC 9457 Problem JSON or response body onto `HTTPError.msg`."""
    try:
        raw = exc.read()
    except Exception:
        raw = b""
    body_text = raw.decode("utf-8", errors="replace").strip() if raw else ""
    detail = body_text[:800]
    if body_text:
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict):
                setattr(exc, "problem", parsed)
                parts = []
                if parsed.get("detail"):
                    parts.append(str(parsed["detail"]))
                elif parsed.get("title"):
                    parts.append(str(parsed["title"]))
                if isinstance(parsed.get("errors"), list) and parsed["errors"]:
                    errs = "; ".join(
                        f"{e.get('loc', '?')}: {e.get('msg', e)}" if isinstance(e, dict) else str(e)
                        for e in parsed["errors"][:6]
                    )
                    parts.append(errs)
                if parts:
                    detail = " | ".join(parts)
        except Exception:
            pass
    if exc.code == 401:
        hint = "Set TSIM_API_KEY (obtain a key at https://sim.theoric.com)."
        detail = f"{detail} — {hint}" if detail else hint
    if detail:
        exc.msg = f"{exc.msg} ({detail})"
    return exc


class TSimClient:
    """Stdlib-only client for TSim Cloud (`https://api.sim.theoric.com`) or local `tsim-cli`."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        transport: str = "auto",
        tsim_cli: str | None = None,
        blobs_dir: str | Path | None = None,
        timeout: float = 180.0,
    ) -> None:
        resolved_url = (
            url
            or os.environ.get("TSIM_API_URL")
            or os.environ.get("TSIM_URL")
            or "https://api.sim.theoric.com"
        )
        self.url = resolved_url.rstrip("/")
        self.timeout = timeout
        key = api_key if api_key is not None else os.environ.get("TSIM_API_KEY")
        self.api_key = key.strip() if key and key.strip() else None
        self.tsim_cli = tsim_cli or os.environ.get("TSIM_CLI", "tsim-cli")
        self.blobs_dir = Path(blobs_dir) if blobs_dir is not None else None
        if self.blobs_dir is not None:
            self.blobs_dir.mkdir(parents=True, exist_ok=True)

        if transport == "auto":
            if self.api_key:
                self.transport = "http"
            elif self._has_cli() and self.blobs_dir is not None:
                self.transport = "local"
            else:
                self.transport = "http"
        elif transport in ("http", "local"):
            self.transport = transport
        else:
            raise ValueError(f"Unsupported transport {transport!r}; expected 'auto', 'http', or 'local'")

    def _has_cli(self) -> bool:
        return (os.path.isfile(self.tsim_cli) and os.access(self.tsim_cli, os.X_OK)) or (
            shutil.which(self.tsim_cli) is not None
        )

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = dict(extra or {})
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _urlopen_bytes(
        self, req: urllib.request.Request, timeout: float | None = None, retries: int = 3
    ) -> tuple[int, bytes]:
        eff_timeout = self.timeout if timeout is None else timeout
        last_err: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 502, 503) and attempt + 1 < retries:
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(2.0 * (attempt + 1), 8.0)
                    time.sleep(max(0.5, min(delay, 30.0)))
                    last_err = exc
                    continue
                raise _enrich_http_error(exc) from None
            except Exception as exc:
                if "timed out" in str(exc).lower() or attempt + 1 >= retries:
                    raise
                time.sleep(1.0)
                last_err = exc
        assert last_err is not None
        raise last_err

    def healthz(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}/healthz", method="GET")
        _, raw = self._urlopen_bytes(req, timeout=15.0, retries=1)
        return json.loads(raw.decode("utf-8"))

    def whoami(self) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}/v2/auth/whoami",
            headers=self._auth_headers(),
            method="GET",
        )
        _, raw = self._urlopen_bytes(req, timeout=15.0, retries=1)
        return json.loads(raw.decode("utf-8"))

    def list_hardware(self) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}/v2/hardware",
            headers=self._auth_headers(),
            method="GET",
        )
        _, raw = self._urlopen_bytes(req, timeout=20.0, retries=2)
        return json.loads(raw.decode("utf-8"))

    def get_hardware(self, target: str) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}/v2/hardware/{target}",
            headers=self._auth_headers(),
            method="GET",
        )
        _, raw = self._urlopen_bytes(req, timeout=20.0, retries=2)
        return json.loads(raw.decode("utf-8"))

    def has_blob(self, blob_ref: str) -> bool:
        digest = blob_ref.split(":", 1)[1] if ":" in blob_ref else blob_ref
        if self.transport == "local" and self.blobs_dir is not None:
            return (self.blobs_dir / digest).is_file()
        head_req = urllib.request.Request(
            f"{self.url}/v2/blobs/{blob_ref}",
            headers=self._auth_headers(),
            method="HEAD",
        )
        try:
            status, _ = self._urlopen_bytes(head_req)
            return status == 200
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def ensure_blob_bytes(self, data: bytes) -> dict[str, Any]:
        """Stage content-addressed bytes via SHA-256 (`HEAD` dedupe on HTTP or local blob store)."""
        ref = sha256_blob_ref(data)
        digest = ref.split(":", 1)[1]
        if self.blobs_dir is not None:
            p = self.blobs_dir / digest
            created = not p.exists()
            if created:
                p.write_bytes(data)
            if self.transport == "local":
                return {"ref": ref, "size_bytes": len(data), "created": created}

        if self.has_blob(ref):
            return {"ref": ref, "size_bytes": len(data), "created": False}

        post_req = urllib.request.Request(
            f"{self.url}/v2/blobs",
            data=data,
            headers=self._auth_headers({"Content-Type": "application/octet-stream"}),
            method="POST",
        )
        _, raw = self._urlopen_bytes(post_req)
        return json.loads(raw.decode("utf-8"))

    def get_blob(self, blob_ref: str) -> bytes:
        digest = blob_ref.split(":", 1)[1] if ":" in blob_ref else blob_ref
        if self.transport == "local" and self.blobs_dir is not None:
            return (self.blobs_dir / digest).read_bytes()
        req = urllib.request.Request(
            f"{self.url}/v2/blobs/{blob_ref}",
            headers=self._auth_headers(),
        )
        _, raw = self._urlopen_bytes(req)
        return raw

    def compile_cuda(
        self,
        *,
        source: str,
        target: str,
        entry: str,
        flags: list[str] | None = None,
        timeout_s: int = 60,
    ) -> dict[str, Any]:
        """Compile CUDA C++ source offline on CPU via `POST /v2/compile` (zero local GPU or nvcc).

        Note: `sim-protocol` v1 caps `timeout_s` at 60s and `flags` at 32 items.
        In-band compile failures return HTTP 200 with `{"status": "compile_error", "error": ..., "ptxas_log": ...}`.
        """
        clamped_timeout = max(1, min(int(timeout_s), 60))
        req_obj: dict[str, Any] = {
            "language": "cuda",
            "source": source,
            "target": target,
            "entry": entry,
            "timeout_s": clamped_timeout,
        }
        if flags:
            req_obj["flags"] = list(flags)[:32]
        payload = json.dumps(req_obj).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/v2/compile",
            data=payload,
            headers=self._auth_headers({"Content-Type": "application/json"}),
            method="POST",
        )
        _, raw = self._urlopen_bytes(req, timeout=max(45.0, float(clamped_timeout + 20)), retries=4)
        return json.loads(raw.decode("utf-8"))

    def evaluate(self, request_obj: dict[str, Any], retries: int = 3) -> dict[str, Any]:
        """Run `verify_and_time` or `timing_only` evaluation on calibrated virtual silicon.

        In-band failures (`numerical_mismatch`, `runtime_error`, `refused`, `timeout`, `compile_error`)
        are returned directly in the parsed `EvalResponse` JSON so callers can inspect diagnostics
        and record rejected candidates cleanly.
        """
        payload = json.dumps(request_obj)
        if self.transport == "local":
            if self.blobs_dir is None:
                raise RuntimeError("Local transport requires blobs_dir")
            proc = subprocess.run(
                [self.tsim_cli, "eval", "--local", "--blobs", str(self.blobs_dir), "--request", "-"],
                input=payload,
                text=True,
                capture_output=True,
                timeout=self.timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"tsim-cli eval failed (exit {proc.returncode}): {proc.stderr or proc.stdout}")
            return json.loads(proc.stdout)

        req = urllib.request.Request(
            f"{self.url}/v2/evaluate",
            data=payload.encode("utf-8"),
            headers=self._auth_headers({"Content-Type": "application/json"}),
            method="POST",
        )
        _, raw = self._urlopen_bytes(req, retries=retries)
        return json.loads(raw.decode("utf-8"))
