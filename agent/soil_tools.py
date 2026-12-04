"""
Step 5a - Soil tools for the smolagents CodeAgent.

The tools are the agent's only access to the soil data. Each one reads the
outputs of steps 3 and 4 and returns plain Python dicts:

  find_place(name)                          place name -> coordinates (OpenStreetMap)
  get_soil_at_location(lat, lon)            values, classes, confidence, AOA,
                                            interpretation for every property
  summarize_area(lat, lon, radius_km)       class distribution around a point
  get_class_definitions(property_name)      threshold table (classes, ranges,
                                            interpretation, source)

Inputs read (paths relative to the repo root, or set SOIL_DSS_ROOT):
  outputs/maps/<prop>_0_30cm.tif            q05, q25, q50, q75, q95, pi90_width, di, aoa
  outputs/indicators/<prop>_classes.tif     class_q50, class_q25, class_q75, confidence, aoa
  config/indicator_thresholds.csv

The logic lives in soil_dss/core.py, shared with the MCP server (mcp_server/).
The @tool wrappers only add docstrings for the LLM.

Usage:
  from agent.soil_tools import TOOLS, get_soil_at_location
  get_soil_at_location(lat=0.28, lon=34.75)      # call a tool directly
"""
from smolagents import tool

from soil_dss.core import THRESHOLDS  # noqa: F401  (re-exported for agent/soil_agent.py)
from soil_dss.core import _area_summary, _class_table, _clean, _geocode, _point_query

# Text fields the agent is meant to insert into its answer. Every tool result
# registers them here so the final-answer checks can verify each inserted field
# is followed by exactly one full stop.
INSERTABLE_KEYS = ("summary", "advice_text", "interpretation", "explanation",
                   "dominant_class_interpretation", "dominant_class_explanation")
INSERTED_TEXTS = set()


def _register(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in INSERTABLE_KEYS and isinstance(v, str) and len(v) > 15:
                INSERTED_TEXTS.add(v)
            else:
                _register(v)
    elif isinstance(obj, list):
        for v in obj:
            _register(v)
    return obj


# ------------------------------------------------------------------ smolagents tools
@tool
def find_place(name: str) -> dict:
    """Find the coordinates of a place in Kenya (town, village, ward, market) by name.
    Use this before the soil tools when the user gives a place name instead of coordinates.

    Returns a dict (NOT a list):
        {"query": <str>,
         "matches": [{"name": <str>, "lat": <float>, "lon": <float>, "type": <str>}, ...]}
    Up to 3 matches; use result["matches"][0] unless the user's wording fits another
    match better. On failure returns {"error": <str>} instead.

    Args:
        name: Place name, e.g. "Kitale", "Malava", "Kakamega town".
    """
    return _clean(_geocode(name))


@tool
def get_soil_at_location(lat: float, lon: float) -> dict:
    """Get the mapped topsoil (0-30 cm) conditions at ONE location (a single farm or
    point) for all available properties: soil pH ("ph") and soil organic carbon ("soc_gkg").

    Returns a dict:
        {"location": {"lat": <float>, "lon": <float>}, "depth": "0-30 cm",
         "properties": {
            "ph": {"summary": <sentence fragment (no label, no final full stop): value,
                               class, confidence, likely range, AOA>,
                   "advice": [<str>, ...]   (advice for the class, plus for other possible
                               classes when it differs),
                   "advice_text": <the advice joined into one paragraph, no final full stop>,
                   "label": <str>, "unit": <str>,
                   "predicted_value": <float>,
                   "likely_range_50pct": [<float>, <float>],
                   "range_90pct": [<float>, <float>],
                   "class": <str>, "class_range": <str>,
                   "possible_classes": [<str>, ...],
                   "confidence": "high" | "medium" | "low",
                   "inside_area_of_applicability": <bool>,
                   "interpretation": <management meaning of the class>,
                   "explanation": <why the class matters for crops>,
                   "class_ranges_source": <source of the class thresholds only>,
                   "interpretation_source": <source of interpretation/explanation/advice>},
            "soc_gkg": {...same keys...}}}
    Use "summary" to report each property and "advice_text" for recommendations.
    No inserted text field (summary, advice_text, interpretation, explanation) ends
    with a full stop: add exactly one after inserting it. If a property has a "status"
    key instead (e.g. "outside the mapped area"), there is no data there.

    Args:
        lat: Latitude in decimal degrees (WGS84), e.g. 0.28.
        lon: Longitude in decimal degrees (WGS84), e.g. 34.75.
    """
    return _register(_clean(_point_query(lat, lon)))


@tool
def summarize_area(lat: float, lon: float, radius_km: float) -> dict:
    """Summarize topsoil (0-30 cm) conditions within a radius around a point, for all
    available properties. Use this for questions about an AREA: a town and its
    surroundings, a ward, a village, or "near <place>".

    Returns a dict:
        {"center": {"lat": <float>, "lon": <float>}, "radius_km": <float>, "depth": "0-30 cm",
         "properties": {
            "ph": {"summary": <sentence fragment (no label, no final full stop): mean,
                               % of area per class, confidence mix, % of area well
                               represented by the sampled sites>,
                   "advice": [<str>, ...]   (one sentence per significant class, each
                               starting "On <percent>% of the area (<class>): ..."),
                   "advice_text": <the advice joined into one paragraph, no final full stop>,
                   "label": <str>, "unit": <str>,
                   "mapped_area_km2": <float>, "mean_value": <float>,
                   "min_max_value": [<float>, <float>],
                   "dominant_class": <str>,
                   "dominant_class_interpretation": <management meaning>,
                   "dominant_class_explanation": <why it matters for crops>,
                   "other_significant_classes": [{"class": <str>,
                        "percent_of_area": <float 0-100>, "interpretation": <str>,
                        "explanation": <str>}, ...]   (other classes covering 25% or
                        more of the area; empty list if none),
                   "class_distribution": [{"class": <str>, "class_range": <str>,
                                           "percent_of_area": <float 0-100>}, ...],
                   "confidence_percent": {"high": <float 0-100>, "medium": <float 0-100>,
                                          "low": <float 0-100>},
                   "percent_inside_area_of_applicability": <float 0-100>,
                   "class_ranges_source": <source of the class thresholds only>,
                   "interpretation_source": <source of interpretation/explanation/advice>},
            "soc_gkg": {...same keys...}}}
    All percentages are ALREADY 0-100: never multiply them by 100.
    Area results have no "class", "possible_classes" or "confidence" keys.
    Use "summary" to report each property and "advice_text" for recommendations.
    No inserted text field (summary, advice_text, interpretation, explanation) ends
    with a full stop: add exactly one after inserting it.

    Args:
        lat: Latitude of the area centre in decimal degrees (WGS84).
        lon: Longitude of the area centre in decimal degrees (WGS84).
        radius_km: Radius in kilometres (0.5 to 50). Use 3 km for a town or village
            and its surroundings unless the user gives a radius.
    """
    return _register(_clean(_area_summary(lat, lon, radius_km)))


@tool
def get_class_definitions(property_name: str, class_name: str | None = None) -> dict:
    """Get the class thresholds used to interpret a soil property: each class with its
    value range, management interpretation, explanation of why it matters for crops,
    and the source of the thresholds. Use this for questions about what a class or
    value means, or why it matters.

    Returns a dict keyed by property:
        {"ph": {"label": <str>, "class_ranges_source": <source of the class ranges>,
                "interpretation_source": <source of interpretation/explanation>,
                "classes": [{"class": <str>, "range": <str>,
                             "summary": <fragment: "<label> values of <range> count as <class>">,
                             "advice_text": <what to do (same as interpretation)>,
                             "interpretation": <str>, "explanation": <str>}, ...]}}
    Like point and area results, each class has "summary" and "advice_text"; none
    of the text fields ends with a full stop.
    With class_name given, "classes" holds only that class (matching ignores case),
    so use result["ph"]["classes"][0].

    Args:
        property_name: 'ph', 'soc' (soil organic carbon), or 'all' for every property.
        class_name: Optional class to return, e.g. "strongly acid" (case-insensitive).
            Leave out to get all classes.
    """
    return _register(_clean(_class_table(property_name, class_name)))


TOOLS = [find_place, get_soil_at_location, summarize_area, get_class_definitions]
