"""
Kenya Soil DSS - MCP server (MCP Python SDK v2).

Exposes the soil maps to any MCP client (a chat app, Claude Desktop, VS Code)
as tools. All numbers and advice come from soil_dss/core.py, which reads the
prediction rasters and the indicator thresholds table; the model only phrases
the answer.

Tools
  list_coverage()                              which counties/properties are mapped
  find_place(name)                             place name -> coordinates
  get_soil_at_location(lat, lon)               conditions at one point
  summarize_area(lat, lon, radius_km)          conditions around a point
  get_class_definitions(property, class)       what each class means
Resource
  soil://thresholds                            the indicator thresholds table (CSV)

Run:
  python mcp_server/server.py                       # stdio, for Claude Desktop / VS Code
  python mcp_server/server.py --http --port 8000    # Streamable HTTP at /mcp
"""
import argparse
import sys
from pathlib import Path
from typing import Annotated

from pydantic import Field

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for direct runs
from soil_dss import core  # noqa: E402

INSTRUCTIONS = """\
You answer questions about topsoil (0-30 cm) conditions in Kenya using these tools only.

Rules:
- Call list_coverage first if you are unsure whether a place is mapped. Locations
  outside the mapped counties have no data: say so, do not estimate.
- Use find_place to turn a place name into coordinates, then get_soil_at_location for
  one farm or point, or summarize_area for a town, village or "near <place>"
  (3 km radius unless the user gives one).
- Report each property with its "summary" text and give recommendations only from
  "advice_text". Do not retype or recalculate numbers, and do not add advice,
  lime or fertilizer rates that the tools did not return.
- Always mention confidence and whether the location is well represented by the
  sampled sites (area of applicability).
- This is a prototype modelled from legacy soil data. It does not replace a soil
  test or local extension advice.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

mcp = MCPServer(
    name="kenya-soil-dss",
    title="Kenya Soil Advisor",
    description="Topsoil maps (pH and soil organic carbon, 0-30 cm) with management "
                "interpretation for agricultural planning in Kenya.",
    instructions=INSTRUCTIONS,
    website_url="https://github.com/japhethkimeu/kenya-soil-dss",
    version="0.2.0",
)

Lat = Annotated[float, Field(ge=-5.0, le=5.5, description="Latitude in decimal degrees (WGS84), e.g. 0.28")]
Lon = Annotated[float, Field(ge=33.5, le=42.0, description="Longitude in decimal degrees (WGS84), e.g. 34.75")]


@mcp.tool(annotations=READ_ONLY)
def list_coverage() -> dict:
    """List what the soil maps cover: counties, soil properties, depth, resolution and
    bounding box. Use it to check whether a place can be answered before querying."""
    return core.clean(core.coverage())


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=True))
def find_place(
    name: Annotated[str, Field(description='Place name in Kenya, e.g. "Kitale", "Malava", "Kakamega town"')],
) -> dict:
    """Find the coordinates of a place in Kenya (town, village, ward, market) using
    OpenStreetMap. Returns up to 3 matches as {"query", "matches": [{"name", "lat",
    "lon", "type"}]}; use the first unless the user's wording fits another better.
    Returns {"error"} if nothing is found."""
    return core.clean(core.geocode(name))


@mcp.tool(annotations=READ_ONLY)
def get_soil_at_location(lat: Lat, lon: Lon) -> dict:
    """Get mapped topsoil (0-30 cm) conditions at ONE location (a single farm or point)
    for every mapped property (soil pH "ph", soil organic carbon "soc_gkg").

    For each property: "summary" (value, class, confidence, likely range and whether the
    location is well represented by sampled sites), "advice_text" (recommendation from
    the indicator table), plus the raw values, class, possible classes, confidence and
    sources. A property with a "status" key instead (e.g. "outside the mapped area")
    has no data at this location. Text fields have no final full stop."""
    return core.clean(core.point_query(lat, lon))


@mcp.tool(annotations=READ_ONLY)
def summarize_area(
    lat: Lat,
    lon: Lon,
    radius_km: Annotated[float, Field(ge=0.5, le=50, description="Radius in km. Use 3 for a town or village and its surroundings unless the user gives one")] = 3.0,
) -> dict:
    """Summarize topsoil (0-30 cm) conditions within a radius around a point, for every
    mapped property. Use for an AREA: a town and its surroundings, a ward, or
    "near <place>".

    For each property: "summary" (mean, percentage of area per class, confidence mix,
    share of area well represented by sampled sites), "advice_text" (one recommendation
    per significant class, with its share of the area), plus the class distribution and
    sources. Percentages are already 0-100. Text fields have no final full stop."""
    return core.clean(core.area_summary(lat, lon, radius_km))


@mcp.tool(annotations=READ_ONLY)
def get_class_definitions(
    property_name: Annotated[str, Field(description="'ph', 'soc' (soil organic carbon), or 'all'")],
    class_name: Annotated[str | None, Field(description='Optional class, e.g. "strongly acid" (case-insensitive). Leave out for all classes')] = None,
) -> dict:
    """Get the classes used to interpret a soil property: value range, management
    interpretation, why it matters for crops, and the source of the thresholds. Use for
    questions about what a class or value means."""
    return core.clean(core.class_table(property_name, class_name))


@mcp.resource(
    "soil://thresholds",
    name="indicator_thresholds",
    title="Soil indicator thresholds",
    description="Class ranges, interpretations and sources for each soil property",
    mime_type="text/csv",
)
def thresholds() -> str:
    return core.THRESHOLDS.read_text(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Kenya Soil DSS MCP server")
    ap.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.http:
        import uvicorn
        app = mcp.streamable_http_app(stateless_http=True, host=args.host)
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
