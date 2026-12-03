# Zoo (KittyCAD) CAD MCP Server

A Model Context Protocol (MCP) server built with `FastMCP` and the Zoo (KittyCAD) Design API (`https://api.zoo.dev`). It enables AI agents to generate 3D CAD models from natural language, convert between CAD formats, calculate engineering mass properties, execute KCL scripts, and browse generated files.

## Setup

### 1. Create a virtual environment & install dependencies

```bash
cd /home/israeltesfaye399/zoo-cad-mcp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set Environment Variables

- `ZOO_API_TOKEN` (required): Your Zoo / KittyCAD API key.
- `CAD_OUTPUT_DIR` (optional): Directory where generated and converted CAD files are saved (defaults to `./cad_outputs`).

```bash
export ZOO_API_TOKEN="your_zoo_api_token_here"
export CAD_OUTPUT_DIR="/home/israeltesfaye399/zoo-cad-mcp/cad_outputs"
```

### 3. Run the Server Standalone (for testing)

```bash
python3 server.py
```

## MCP Client Configuration (Claude Desktop / OpenCode)

Add the following entry to your MCP client configuration (e.g., `claude_desktop_config.json` or OpenCode `mcp` config):

```json
{
  "mcpServers": {
    "zoo-cad": {
      "command": "/home/israeltesfaye399/zoo-cad-mcp/.venv/bin/python",
      "args": [
        "/home/israeltesfaye399/zoo-cad-mcp/server.py"
      ],
      "env": {
        "ZOO_API_TOKEN": "your_zoo_api_token_here",
        "CAD_OUTPUT_DIR": "/home/israeltesfaye399/zoo-cad-mcp/cad_outputs"
      }
    }
  }
}
```

## Available Tools

- `generate_cad_from_description`: Generate a 3D CAD model from a natural language prompt, poll until completion, and save `.step`/`.stl`/`.gltf` (plus `.kcl` if returned).
- `convert_cad_file`: Convert a local CAD file between formats (e.g., `.step` -> `.gltf` or `.stl`).
- `calculate_mass_properties`: Compute mass, volume, and surface area for a local CAD file.
- `execute_kcl_script`: Execute a raw KCL script and export to `.step`, `.stl`, `.gltf`, or `.obj`.
- `list_generated_cad_files`: List all generated/converted files in `CAD_OUTPUT_DIR`.

## Prompts & Resources

- **Prompt:** `design_mechanical_part(part_idea, material)` — Guides the agent to write an unambiguous engineering specification before calling `generate_cad_from_description`.
- **Resource:** `cad://outputs/latest` — Exposes the `CAD_OUTPUT_DIR` file listing as JSON.
