from google.adk.tools.google_search_tool import google_search
from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.tool_context import ToolContext

from travel_planner.callbacks import (
    before_agent_callback,
    after_agent_callback,
    before_model_callback,
    after_model_callback,
    before_tool_callback,
    after_tool_callback,
)

LLM="gemini-2.0-flash-001"

_search_agent = Agent(
    model=LLM,
    name="google_search_wrapped_agent",
    description="An agent providing Google-search grounding capability",
    instruction= """
        Answer the user's question directly using google_search grounding tool; Provide a brief but concise response. 
        Rather than a detail response, provide the immediate actionable item for a tourist or traveler, in a single sentence.
        Do not ask the user to check or look up information for themselves, that's your role; do your best to be informative.
        IMPORTANT: 
        - Always return your response in bullet points
        - Specify what matters to the user
    """,
    tools=[google_search],
    # Callbacks / guardrails
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

google_search_grounding = AgentTool(agent=_search_agent)


from google.adk.tools import FunctionTool
from geopy.geocoders import Nominatim
import requests

def find_nearby_places_open(query: str, location: str, radius: int = 3000, limit: int = 5) -> dict:
    """
    Finds nearby places for any text query using ONLY free OpenStreetMap APIs (no API key needed).
    
    Args:
        query (str): What you’re looking for (e.g., "restaurant", "hospital", "gym", "bar").
        location (str): The city or area to search in.
        radius (int): Search radius in meters (default: 3000).
        limit (int): Number of results to show (default: 5).
    
    Returns:
        dict: {'result': <text list of matching places and addresses>}.
    """

    try:
        # Step 1: Geocode the location to get coordinates
        geolocator = Nominatim(user_agent="open_place_finder")
        loc = geolocator.geocode(location)
        if not loc:
            return {"result": f"Could not find location '{location}'."}

        lat, lon = loc.latitude, loc.longitude

        # Step 2: Query Overpass API for matching places
        overpass_url = "https://overpass-api.de/api/interpreter"
        overpass_query = f"""
        [out:json][timeout:25];
        (
          node["name"~"{query}", i](around:{radius},{lat},{lon});
          node["amenity"~"{query}", i](around:{radius},{lat},{lon});
          node["shop"~"{query}", i](around:{radius},{lat},{lon});
        );
        out body {limit};
        """

        response = requests.get(overpass_url, params={"data": overpass_query})
        if response.status_code != 200:
            return {"result": f"Overpass API error: {response.status_code}"}

        data = response.json()
        elements = data.get("elements", [])
        if not elements:
            return {"result": f"No results found for '{query}' near {location}."}

        # Step 3: Format results
        output = [f"Top results for '{query}' near {location}:"]
        for el in elements[:limit]:
            name = el.get("tags", {}).get("name", "Unnamed place")
            street = el.get("tags", {}).get("addr:street", "")
            city = el.get("tags", {}).get("addr:city", "")
            full_addr = ", ".join(filter(None, [street, city]))
            output.append(f"- {name} | {full_addr if full_addr else 'Address not available'}")

        return {"result": "\n".join(output)}

    except Exception as e:
        return {"result": f"Error searching for '{query}' near '{location}': {str(e)}"}


location_search_tool = FunctionTool(func=find_nearby_places_open)


# ============================
# STATE TOOLS (Session / User state)
# ============================

def update_user_travel_preference(field: str, value: str, tool_context: ToolContext) -> dict:
    """Update a single user-level travel preference.

    Stores preferences under the user-scoped key `user:travel_prefs`.

    Args:
        field: Preference field name (e.g., "budget", "home_airport", "interests").
        value: Preference value.
        tool_context: Injected by ADK.

    Returns:
        The updated preferences dictionary.
    """
    key = "user:travel_prefs"
    prefs = tool_context.state.get(key, {}) or {}
    if not isinstance(prefs, dict):
        # Defensive: if state got polluted with a non-dict, reset.
        prefs = {}
    prefs[field] = value
    tool_context.state[key] = prefs
    return prefs


def get_user_travel_preferences(tool_context: ToolContext) -> dict:
    """Return the current user-level travel preferences (user:travel_prefs)."""
    prefs = tool_context.state.get("user:travel_prefs", {}) or {}
    return prefs if isinstance(prefs, dict) else {}


def set_current_trip_field(field: str, value: str, tool_context: ToolContext) -> dict:
    """Set a session-scoped field for the *current* trip planning thread.

    Stores values under the session-scoped dict `current_trip`.
    """
    key = "current_trip"
    trip = tool_context.state.get(key, {}) or {}
    if not isinstance(trip, dict):
        trip = {}
    trip[field] = value
    tool_context.state[key] = trip
    return trip


update_user_travel_preferences_tool = FunctionTool(func=update_user_travel_preference)
get_user_travel_preferences_tool = FunctionTool(func=get_user_travel_preferences)
set_current_trip_field_tool = FunctionTool(func=set_current_trip_field)