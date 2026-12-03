"""
Zoo (KittyCAD) CAD MCP Server.

Provides AI agents with tools to generate 3D CAD models from natural language,
convert between CAD formats, calculate engineering mass properties, execute
parametric KCL scripts, and browse generated workspace files.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import msgpack
import websockets

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
    TransportSecuritySettings = None  # type: ignore[assignment,misc]

# Configure logging strictly to stderr so stdout remains clean for MCP stdio JSON-RPC.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("zoo-cad-mcp")

ZOO_API_BASE = "https://api.zoo.dev"
POLL_INTERVAL_SECONDS = 2.5
POLL_TIMEOUT_SECONDS = 120.0

mcp = MCPServer("zoo-cad-mcp")


def _get_output_dir() -> Path:
    """Return the configured CAD output directory, creating it if needed."""
    raw_dir = os.environ.get("CAD_OUTPUT_DIR", "./cad_outputs")
    output_dir = Path(raw_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _get_api_token() -> str:
    """Read ZOO_API_TOKEN from environment or raise a clear configuration error."""
    token = os.environ.get("ZOO_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "Missing ZOO_API_TOKEN environment variable. "
            "Set ZOO_API_TOKEN to your Zoo (KittyCAD) API key before calling CAD tools."
        )
    return token


def _get_headers() -> dict[str, str]:
    """Build Authorization headers for Zoo API requests."""
    return {
        "Authorization": f"Bearer {_get_api_token()}",
    }


def _slugify(text: str, max_length: int = 40) -> str:
    """Create a filesystem-safe slug from text."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (slug[:max_length] or "cad_part").rstrip("_")


def _build_base_filename(filename: Optional[str], fallback_source: str) -> str:
    """Return a sanitized base filename or a timestamped slug."""
    if filename and filename.strip():
        clean = Path(filename.strip()).stem
        return _slugify(clean, max_length=64)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{_slugify(fallback_source, max_length=32)}_{timestamp}"


def _raise_for_zoo_error(response: httpx.Response, context: str) -> None:
    """Translate Zoo API HTTP errors into actionable, human-readable exceptions."""
    status = response.status_code
    if 200 <= status < 300:
        return

    try:
        detail = response.json()
    except Exception:
        detail = response.text[:500]

    if status == 401:
        raise RuntimeError(
            f"{context} failed (HTTP 401 Unauthorized): Invalid or expired ZOO_API_TOKEN. "
            f"Details: {detail}"
        )
    if status == 402:
        raise RuntimeError(
            f"{context} failed (HTTP 402 Payment Required): Insufficient Zoo API credits or quota. "
            f"Details: {detail}"
        )
    if status == 422:
        raise RuntimeError(
            f"{context} failed (HTTP 422 Unprocessable Entity): Invalid geometry, format, or parameters. "
            f"Details: {detail}"
        )
    if 500 <= status < 600:
        raise RuntimeError(
            f"{context} failed (HTTP {status} Server Error): Zoo API encountered a temporary error. "
            f"Details: {detail}"
        )
    raise RuntimeError(f"{context} failed (HTTP {status}): {detail}")


def _decode_cad_payload(raw_value: Any) -> bytes:
    """Decode a base64 string or raw bytes payload into bytes."""
    if isinstance(raw_value, bytes):
        return raw_value
    if isinstance(raw_value, str):
        return base64.b64decode(raw_value)
    raise ValueError(f"Unsupported CAD payload type: {type(raw_value).__name__}")


def _extract_kcl_source(data: dict[str, Any]) -> Optional[str]:
    """Extract KCL source code from a Zoo Text-to-CAD response if present."""
    if isinstance(data.get("code"), str) and data["code"].strip():
        return data["code"]
    outputs = data.get("outputs") or {}
    raw_kcl = outputs.get("source.kcl")
    if isinstance(raw_kcl, str) and raw_kcl.strip():
        try:
            return base64.b64decode(raw_kcl).decode("utf-8")
        except Exception:
            return raw_kcl
    return None


@mcp.tool()
async def generate_cad_from_description(
    prompt: str,
    output_format: Literal["step", "stl", "gltf", "obj", "ply", "fbx"] = "step",
    filename: Optional[str] = None,
) -> dict[str, Any]:
    """Generate a 3D mechanical CAD model from a natural language description and save it locally.

    Submits a Text-to-CAD job to the Zoo API, polls until completion (up to 120 seconds),
    decodes the resulting geometry, and writes it to CAD_OUTPUT_DIR.

    Args:
        prompt: Detailed engineering description of the part including dimensions, shapes,
            holes, fillets, chamfers, and units (e.g., millimeters).
        output_format: Target 3D file format. Use "gltf" or "stl" for immediate visual
            inspection/3D printing, and "step" for editable B-Rep mechanical CAD.
        filename: Optional custom base filename without extension. If omitted, a
            timestamped slugified name is generated automatically.

    Returns:
        A dictionary containing status, saved_file_path (absolute path),
        file_size_bytes, kcl_code (if available), kcl_file_path (if saved), and job_id.
    """
    output_dir = _get_output_dir()
    base_name = _build_base_filename(filename, prompt)
    ws_url = "wss://api.zoo.dev/ws/ml/copilot"
    headers = _get_headers()

    logger.info("Connecting to Zookeeper copilot WebSocket: %s", ws_url)
    job_data: dict[str, Any] = {}
    kcl_parts: list[str] = []

    async with websockets.connect(ws_url, additional_headers=headers, open_timeout=30.0) as ws:
        await ws.send(json.dumps({"type": "user", "content": prompt}))
        deadline = time.monotonic() + POLL_TIMEOUT_SECONDS

        while time.monotonic() < deadline:
            remaining = max(1.0, deadline - time.monotonic())
            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 30.0))
            except asyncio.TimeoutError:
                break

            if isinstance(raw_msg, bytes):
                msg = msgpack.unpackb(raw_msg, raw=False)
            elif isinstance(raw_msg, str):
                msg = json.loads(raw_msg)
            else:
                continue

            if not isinstance(msg, dict):
                continue

            if msg.get("error"):
                raise RuntimeError(f"Zookeeper copilot error: {msg['error']}")

            # Extract exported CAD files from {"files": {"files": [{"name": ..., "data": ...}]}}
            files_list = (msg.get("files") or {}).get("files") or []
            for f_entry in files_list:
                fname = f_entry.get("name", "")
                fdata = f_entry.get("data")
                if fname.endswith(f".{output_format}") and fdata is not None:
                    raw_bytes = bytes(fdata) if isinstance(fdata, (list, bytearray, bytes)) else _decode_cad_payload(fdata)
                    job_data.setdefault("outputs", {})[f"source.{output_format}"] = raw_bytes

            # Extract KCL source from {"tool_output": {"result": {"outputs": {"main.kcl": ...}}}}
            tool_outputs = ((msg.get("tool_output") or {}).get("result") or {}).get("outputs") or {}
            for k, v in tool_outputs.items():
                if k.endswith(".kcl") and isinstance(v, str):
                    kcl_parts.append(v)

            if "end_of_stream" in msg and isinstance(msg["end_of_stream"], dict):
                eos = msg["end_of_stream"]
                if eos.get("id"):
                    job_data["id"] = eos["id"]
                if eos.get("whole_response"):
                    job_data["whole_response"] = eos["whole_response"]
                break

            if isinstance(msg.get("code"), str):
                kcl_parts.append(msg["code"])
            if isinstance(msg.get("outputs"), dict):
                job_data["outputs"] = {**job_data.get("outputs", {}), **msg["outputs"]}
            if msg.get("id"):
                job_data["id"] = msg["id"]

            if msg.get("status") in ("completed", "done") or msg.get("type") in ("end_of_stream", "done"):
                break

    job_id = job_data.get("id")
    outputs = job_data.get("outputs") or {}

    # If we received a job_id without outputs, try polling GET /user/text-to-cad/{id}
    if job_id and not outputs:
        try:
            async with httpx.AsyncClient(timeout=60.0, headers=headers) as client:
                poll_url = f"{ZOO_API_BASE}/user/text-to-cad/{job_id}"
                deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
                while time.monotonic() < deadline:
                    poll_resp = await client.get(poll_url)
                    _raise_for_zoo_error(poll_resp, f"Polling Text-to-CAD job {job_id}")
                    polled = poll_resp.json()
                    if polled.get("status") == "completed":
                        outputs = polled.get("outputs") or {}
                        job_data = polled
                        break
                    if polled.get("status") == "failed":
                        raise RuntimeError(f"Text-to-CAD job {job_id} failed: {polled.get('error')}")
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)
        except Exception as exc:
            logger.warning("Could not fetch outputs from /user/text-to-cad/%s: %s", job_id, exc)

    result: dict[str, Any] = {
        "status": "completed",
        "output_format": output_format,
        "job_id": job_id,
    }
    if job_data.get("whole_response"):
        result["summary"] = job_data["whole_response"]

    output_key = f"source.{output_format}"
    if output_key in outputs:
        cad_bytes = _decode_cad_payload(outputs[output_key])
        target_path = (output_dir / f"{base_name}.{output_format}").resolve()
        target_path.write_bytes(cad_bytes)
        result["saved_file_path"] = str(target_path)
        result["file_size_bytes"] = len(cad_bytes)

    kcl_code = _extract_kcl_source(job_data) or ("\n".join(kcl_parts).strip() or None)
    if kcl_code:
        kcl_path = (output_dir / f"{base_name}.kcl").resolve()
        kcl_path.write_text(kcl_code, encoding="utf-8")
        result["kcl_code"] = kcl_code
        result["kcl_file_path"] = str(kcl_path)

    if "saved_file_path" not in result and "kcl_file_path" not in result and "summary" not in result:
        raise RuntimeError(
            "Zookeeper copilot completed without returning CAD geometry or KCL code."
        )

    return result


@mcp.tool()
async def convert_cad_file(
    input_file_path: str,
    output_format: Literal["step", "stl", "gltf", "obj", "iges", "ply", "fbx"],
) -> dict[str, Any]:
    """Convert a local CAD file from one format to another and save it locally.

    Args:
        input_file_path: Path to the existing local CAD file (e.g., .step, .stl, .iges).
        output_format: Desired target CAD/mesh format.

    Returns:
        A dictionary containing status, input_file_path, saved_file_path (absolute path),
        file_size_bytes, src_format, and output_format.
    """
    src_path = Path(input_file_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input CAD file not found: {src_path}")

    src_format = src_path.suffix.lstrip(".").lower()
    if not src_format:
        raise ValueError(f"Input file '{src_path.name}' has no file extension to infer src_format.")

    output_dir = _get_output_dir()
    raw_bytes = src_path.read_bytes()

    async with httpx.AsyncClient(timeout=60.0, headers=_get_headers()) as client:
        url = f"{ZOO_API_BASE}/file/conversion/{src_format}/{output_format}"
        logger.info("Converting %s -> %s via %s", src_format, output_format, url)
        resp = await client.post(url, content=raw_bytes)
        _raise_for_zoo_error(resp, f"CAD conversion ({src_format} -> {output_format})")

        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = resp.json()
            outputs = payload.get("outputs") or {}
            if outputs:
                first_val = next(iter(outputs.values()))
                converted_bytes = _decode_cad_payload(first_val)
            elif "output" in payload:
                converted_bytes = _decode_cad_payload(payload["output"])
            else:
                raise RuntimeError(f"Unexpected JSON conversion response: {payload}")
        else:
            converted_bytes = resp.content

    target_path = (output_dir / f"{src_path.stem}_converted.{output_format}").resolve()
    target_path.write_bytes(converted_bytes)

    return {
        "status": "completed",
        "input_file_path": str(src_path),
        "saved_file_path": str(target_path),
        "file_size_bytes": len(converted_bytes),
        "src_format": src_format,
        "output_format": output_format,
    }


@mcp.tool()
async def calculate_mass_properties(
    input_file_path: str,
    material_density: float = 2700.0,
    material_density_unit: str = "kg:m3",
    mass_unit: str = "g",
) -> dict[str, Any]:
    """Compute exact mass, volume, and surface area for a local CAD file.

    Args:
        input_file_path: Path to the local CAD file.
        material_density: Material density value (default 2700.0 for 6061 Aluminum in kg/m3).
        material_density_unit: Density unit, e.g. "kg:m3" or "lb:ft3".
        mass_unit: Output mass unit, e.g. "g", "kg", or "lb".

    Returns:
        Structured dictionary with mass, volume, surface_area, and their units.
    """
    src_path = Path(input_file_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input CAD file not found: {src_path}")

    src_format = src_path.suffix.lstrip(".").lower()
    if not src_format:
        raise ValueError(f"Input file '{src_path.name}' has no file extension to infer src_format.")

    raw_bytes = src_path.read_bytes()

    async with httpx.AsyncClient(timeout=60.0, headers=_get_headers()) as client:
        mass_task = client.post(
            f"{ZOO_API_BASE}/file/mass",
            params={
                "src_format": src_format,
                "material_density": material_density,
                "material_density_unit": material_density_unit,
                "output_unit": mass_unit,
            },
            content=raw_bytes,
        )
        volume_task = client.post(
            f"{ZOO_API_BASE}/file/volume",
            params={"src_format": src_format, "output_unit": "cm3"},
            content=raw_bytes,
        )
        area_task = client.post(
            f"{ZOO_API_BASE}/file/surface-area",
            params={"src_format": src_format, "output_unit": "cm2"},
            content=raw_bytes,
        )

        mass_resp, volume_resp, area_resp = await asyncio.gather(
            mass_task, volume_task, area_task
        )

    _raise_for_zoo_error(mass_resp, "Mass calculation")
    _raise_for_zoo_error(volume_resp, "Volume calculation")
    _raise_for_zoo_error(area_resp, "Surface area calculation")

    mass_data = mass_resp.json()
    volume_data = volume_resp.json()
    area_data = area_resp.json()

    return {
        "input_file_path": str(src_path),
        "mass": mass_data.get("mass"),
        "mass_unit": mass_data.get("output_unit", mass_unit),
        "volume": volume_data.get("volume"),
        "volume_unit": volume_data.get("output_unit", "cm3"),
        "surface_area": area_data.get("surface_area"),
        "surface_area_unit": area_data.get("output_unit", "cm2"),
        "material_density": material_density,
        "material_density_unit": material_density_unit,
    }


@mcp.tool()
async def execute_kcl_script(
    kcl_code: str,
    output_format: Literal["step", "stl", "gltf", "obj"] = "step",
    filename: Optional[str] = None,
) -> dict[str, Any]:
    """Execute a raw KCL (KittyCAD Modeling Language) script and save the resulting 3D file.

    Args:
        kcl_code: Valid KCL script defining sketches, extrusions, fillets, and holes.
        output_format: Target output format ("step", "stl", "gltf", or "obj").
        filename: Optional output base filename without extension.

    Returns:
        Dictionary containing status, saved_file_path, kcl_file_path, file_size_bytes,
        and output_format.
    """
    output_dir = _get_output_dir()
    base_name = _build_base_filename(filename, "kcl_script")

    async with httpx.AsyncClient(timeout=60.0, headers=_get_headers()) as client:
        # Execute KCL via Zoo's file/conversion or modeling execution endpoint
        url = f"{ZOO_API_BASE}/file/conversion/kcl/{output_format}"
        logger.info("Executing KCL script via %s", url)
        resp = await client.post(url, content=kcl_code.encode("utf-8"))
        _raise_for_zoo_error(resp, "KCL script execution")

        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = resp.json()
            outputs = payload.get("outputs") or {}
            if outputs:
                cad_bytes = _decode_cad_payload(next(iter(outputs.values())))
            elif "output" in payload:
                cad_bytes = _decode_cad_payload(payload["output"])
            else:
                raise RuntimeError(f"Unexpected JSON response from KCL execution: {payload}")
        else:
            cad_bytes = resp.content

    target_path = (output_dir / f"{base_name}.{output_format}").resolve()
    target_path.write_bytes(cad_bytes)

    kcl_path = (output_dir / f"{base_name}.kcl").resolve()
    kcl_path.write_text(kcl_code, encoding="utf-8")

    return {
        "status": "completed",
        "saved_file_path": str(target_path),
        "kcl_file_path": str(kcl_path),
        "file_size_bytes": len(cad_bytes),
        "output_format": output_format,
    }


@mcp.tool()
async def list_generated_cad_files() -> dict[str, Any]:
    """List all generated and converted CAD files currently saved in CAD_OUTPUT_DIR.

    Returns:
        Dictionary with output_directory and a list of files (name, format,
        size_bytes, modified_utc, absolute_path).
    """
    output_dir = _get_output_dir()
    files: list[dict[str, Any]] = []

    for entry in sorted(output_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if entry.is_file():
            stat = entry.stat()
            files.append(
                {
                    "name": entry.name,
                    "format": entry.suffix.lstrip(".").lower() or "unknown",
                    "size_bytes": stat.st_size,
                    "modified_utc": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                    "absolute_path": str(entry.resolve()),
                }
            )

    return {
        "output_directory": str(output_dir),
        "count": len(files),
        "files": files,
    }


@mcp.tool()
async def export_2d_drawing(
    input_file_path: str,
    output_format: Literal["svg", "dxf"] = "svg",
    projection_dir: Literal["top", "front", "right", "iso"] = "top",
) -> dict[str, Any]:
    """Project a 3D STEP CAD file into a 2D engineering drawing (SVG or DXF).

    Args:
        input_file_path: Path to the local .step / .stp CAD file.
        output_format: Target 2D format ("svg" for viewable vector drawing, "dxf" for 2D CAD).
        projection_dir: Viewing direction ("top", "front", "right", or "iso").

    Returns:
        Dictionary with status, saved_file_path (absolute path), file_size_bytes,
        output_format, and projection_dir.
    """
    import cadquery as cq

    src_path = Path(input_file_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input STEP file not found: {src_path}")

    output_dir = _get_output_dir()
    target_path = (output_dir / f"{src_path.stem}_{projection_dir}.{output_format}").resolve()

    proj_vectors = {
        "top": (0, 0, 1),
        "front": (0, -1, 0),
        "right": (1, 0, 0),
        "iso": (1, -1, 1),
    }

    def _run_export() -> None:
        shape = cq.importers.importStep(str(src_path))
        if output_format == "svg":
            cq.exporters.export(
                shape,
                str(target_path),
                exportType="SVG",
                opt={
                    "projectionDir": proj_vectors[projection_dir],
                    "showAxes": False,
                    "showHidden": True,
                },
            )
        else:
            cq.exporters.export(shape.section(), str(target_path), exportType="DXF")

    await asyncio.to_thread(_run_export)

    return {
        "status": "completed",
        "input_file_path": str(src_path),
        "saved_file_path": str(target_path),
        "file_size_bytes": target_path.stat().st_size,
        "output_format": output_format,
        "projection_dir": projection_dir,
    }


@mcp.prompt()
def design_mechanical_part(part_idea: str, material: str = "6061 Aluminum") -> str:
    """Guide the AI agent to write a detailed engineering specification before calling Text-to-CAD."""
    return (
        f"You are a senior mechanical design engineer. Before calling "
        f"`generate_cad_from_description`, expand the following part idea into an "
        f"unambiguous, manufacturable engineering specification:\n\n"
        f"- **Part Idea:** {part_idea}\n"
        f"- **Target Material:** {material}\n\n"
        f"Include explicit dimensions in millimeters (mm), wall thicknesses, "
        f"hole diameters and positions, fillet/chamfer radii, and tolerances. "
        f"Then call `generate_cad_from_description` with `output_format='step'` "
        f"for editable B-Rep CAD or `output_format='gltf'`/`'stl'` for immediate visual inspection."
    )


@mcp.resource("cad://outputs/latest")
def get_latest_cad_outputs() -> str:
    """Expose the CAD_OUTPUT_DIR listing as a readable MCP resource."""
    output_dir = _get_output_dir()
    entries = [
        {
            "name": p.name,
            "size_bytes": p.stat().st_size,
            "absolute_path": str(p.resolve()),
        }
        for p in sorted(output_dir.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True)
        if p.is_file()
    ]
    return json.dumps({"output_directory": str(output_dir), "files": entries}, indent=2)


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio").strip().lower()
    run_kwargs: dict[str, Any] = {}
    if transport != "stdio" and TransportSecuritySettings is not None:
        run_kwargs["transport_security"] = TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        )
    mcp.run(transport=transport, **run_kwargs)
