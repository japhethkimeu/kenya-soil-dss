# Kenya Soil DSS – MCP server

An [MCP](https://modelcontextprotocol.io) (Model Context Protocol) server that gives AI
assistants grounded access to soil information for agricultural planning in Kenya.

Any MCP client (a chat app, Claude Desktop, VS Code, or your own agent) can ask the
server about topsoil conditions at a farm or around a town and get back values,
classes, confidence and management advice that come from modelled soil maps and an
indicator table, not from the AI model's own knowledge.

[![Open the Soil Advisor](https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it-Kenya%20Soil%20Advisor-yellow)](https://huggingface.co/spaces/kimeujapheth/kenya-soil-advisor)

**Try it:** the [Kenya Soil Advisor](https://huggingface.co/spaces/kimeujapheth/kenya-soil-advisor)
is a chat app built on this server. Ask, for example, *"Should a farmer near Kakamega
town apply lime?"* or *"Summarize soil conditions within 5 km of Malava."*

> **Prototype.** Current maps cover **Kakamega and Trans Nzoia** counties: soil pH and
> soil organic carbon (SOC), 0–30 cm, at 100 m resolution, modelled from legacy soil
> data. Not a substitute for a soil test or local extension advice; no lime or
> fertilizer rates are given.

## Why an MCP server

Soil advice from a general AI model can sound right and be wrong. This server keeps the
knowledge and the language separate:

- **The server owns the facts.** Every value, class, confidence level and
  recommendation is computed from the prediction rasters and
  `config/indicator_thresholds.csv`.
- **The AI model only phrases the answer.** The server's instructions tell clients to
  report the tool text as given, cite only the class-range sources, and never invent
  lime or fertilizer rates.
- **One server, many clients.** The same tools serve a public chat app, a desktop
  assistant or a planning dashboard, and scaling to new counties or properties means
  updating the data, not the clients.

## Tools

| Tool | Input | Returns |
|---|---|---|
| `list_coverage` | – | Mapped counties, properties, depth, resolution and bounding box |
| `find_place` | `name` | Up to 3 matches in Kenya with coordinates (OpenStreetMap) |
| `get_soil_at_location` | `lat`, `lon` | Conditions at one point, for each property |
| `summarize_area` | `lat`, `lon`, `radius_km` (0.5–50, default 3) | Conditions within a radius, for each property |
| `get_class_definitions` | `property_name`, optional `class_name` | Class ranges, interpretation, explanation and source |

**Resource:** `soil://thresholds` – the indicator thresholds table (CSV).

All tools are read-only. Coordinates well outside Kenya are rejected before any data is read;
locations outside the mapped counties return a clear "outside the mapped area" status.

### What a point result contains

For each property, `get_soil_at_location` returns:

- `summary` – a ready-to-use sentence: predicted value, class, confidence, likely range
  and whether the location is well represented by the sampled sites
- `advice_text` – the recommendation for the class (and for other possible classes
  when the advice differs), taken from the indicator table
- `predicted_value`, `likely_range_50pct`, `range_90pct` – median and quantiles
- `class`, `possible_classes`, `confidence` (high / medium / low)
- `inside_area_of_applicability` – whether the location resembles the sampled sites
- `interpretation`, `explanation` – what the class means and why it matters for crops
- `class_ranges_source`, `interpretation_source`

`summarize_area` returns the same kind of summary and advice for an area, plus the
percentage of the area in each class, the confidence mix and the share of the area
inside the area of applicability. Advice is given for every class covering 25% or more
of the area.

### Example

```text
get_soil_at_location(lat=0.4957, lon=34.8016)        # Kakamega

ph:      5.1 pH units, very strongly acid, possibly strongly acid (medium confidence),
         likely between 4.9 and 5.4 pH units; the location is well represented by the
         sampled sites
         advice: Very strongly acid: Aluminium toxicity likely and P poorly available;
         liming strongly advised. ...
soc_gkg: 17.0 g/kg, moderate, possibly high (medium confidence), likely between 13.0
         and 20.0 g/kg; the location is well represented by the sampled sites
```

## Data behind the server

| Input | Content |
|---|---|
| `outputs/maps/<property>_0_30cm.tif` | Quantile Regression Forest predictions: q05, q25, q50, q75, q95, 90% interval width, dissimilarity index, area of applicability |
| `outputs/indicators/<property>_classes.tif` | Class of the median and of q25/q75, class confidence, area of applicability |
| `config/indicator_thresholds.csv` | Classes per property with ranges, interpretation, explanation and source |

Class ranges follow the USDA Soil Survey Manual (pH) and Hazelton & Murphy (2016)
(SOC). The rasters are produced by the modelling workflow in `scripts/` and
`notebooks/` (covariates from Google Earth Engine, spatial cross-validation, Area of
Applicability) and are not stored in this repository; the server only serves modelled
predictions, never the source soil observations.

## Run the server

Requires Python 3.10+ and the rasters in `outputs/`.

```bash
pip install -r mcp_server/requirements.txt
python mcp_server/server.py                       # stdio (desktop clients)
python mcp_server/server.py --http --port 8000    # Streamable HTTP at http://localhost:8000/mcp
```

Built with the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) v2.
The soil logic lives in `soil_dss/core.py`; `mcp_server/server.py` is a thin layer of
tool definitions over it. Set `SOIL_DSS_ROOT` to read data from another folder.

### Connect a client

**Claude Desktop** (`claude_desktop_config.json`); use the full path to the Python that
has the requirements installed:

```json
{
  "mcpServers": {
    "kenya-soil-dss": {
      "command": "/path/to/kenya-soil-dss/.venv/bin/python",
      "args": ["/path/to/kenya-soil-dss/mcp_server/server.py"]
    }
  }
}
```

**VS Code** (`.vscode/mcp.json`):

```json
{
  "servers": {
    "kenya-soil-dss": {
      "type": "stdio",
      "command": "/path/to/kenya-soil-dss/.venv/bin/python",
      "args": ["/path/to/kenya-soil-dss/mcp_server/server.py"]
    }
  }
}
```

**Python** (MCP SDK v2):

```python
import asyncio, json
from mcp import Client
from mcp_server.server import mcp          # or "http://localhost:8000/mcp"

async def main():
    async with Client(mcp) as client:
        result = await client.call_tool("summarize_area",
                                        {"lat": 1.0157, "lon": 35.0062, "radius_km": 3})
        data = result.structured_content or json.loads(result.content[0].text)
        print(data["properties"]["ph"]["summary"])

asyncio.run(main())
```

### Example client: Kenya Soil Advisor

`chat_app/` is the chat app behind the
[Hugging Face Space](https://huggingface.co/spaces/kimeujapheth/kenya-soil-advisor).
It sends each question to Google Gemini, runs every tool call through this server and
checks the answer before showing it: every number must come from a tool result, sources
stay next to class ranges, and management questions must cover both pH and SOC.
To run it locally, copy `.env.example` to `.env`, add a Gemini API key, then
`pip install -r chat_app/requirements.txt` and `python chat_app/app.py`.
`space/deploy_space.py` deploys it as a Docker Space.

## Roadmap

- Plug in national soil testing results (3,600+ sites across 45 counties)
- More properties (nitrogen, phosphorus, potassium and others) and nutrient indicators
- Crop suitability tools
- A hosted public MCP endpoint for other clients

## Author

**Japheth Kimeu** · [japhethkimeu.github.io](https://japhethkimeu.github.io)

## Licence

Code released under the [MIT Licence](LICENSE).
