from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools import load_memory

from travel_planner.callbacks import (
    before_agent_callback,
    after_agent_callback,
    before_model_callback,
    after_model_callback,
    before_tool_callback,
    after_tool_callback,
)

from travel_planner.tools import (
    google_search_grounding,
    location_search_tool,
    update_user_travel_preferences_tool,
    get_user_travel_preferences_tool,
    set_current_trip_field_tool,
)

LLM = "gemini-2.0-flash-001"

# ============================================================
# Leaf agents (used by SequentialAgent / ParallelAgent)
# ============================================================

trip_profiler_agent = Agent(
    model=LLM,
    name="trip_profiler_agent",
    description="Extracts trip requirements/preferences and writes them into session.state.",
    instruction="""
You are a trip profiler.

Input: the user's most recent message.

Goals:
1) Extract stable user preferences and store them in user state via:
   - update_user_travel_preference(field, value)
2) Extract per-trip context for this conversation thread and store it via:
   - set_current_trip_field(field, value)

Fields to look for (store what is present; do not invent):
- dates or season
- origin / home airport / departure city
- destination constraints (continent/country/city)
- budget
- trip length
- travelers (solo/couple/family/kids)
- interests (food, museums, hiking, beaches, nightlife, shopping)
- pace (relaxed/packed)
- accommodation preferences (hotel/hostel/airbnb, star level)
- mobility constraints

If the user references “like last time” or prior preferences, use `load_memory` first.

Return a short bullet summary of what you captured.
""",
    tools=[
        load_memory,
        update_user_travel_preferences_tool,
        get_user_travel_preferences_tool,
        set_current_trip_field_tool,
    ],
    output_key="tp:trip_profile",
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

destination_agent = Agent(
    model=LLM,
    name="destination_agent",
    description="Proposes destination options based on preferences and trip context (search-grounded).",
    instruction="""
Propose 2–4 destination options that match the user.

Context:
- user preferences: {user:travel_prefs}
- current trip context: {current_trip}

If the user references earlier trips/preferences, call `load_memory`.

Use google_search_grounding to ground anything time-sensitive (events, seasons, closures, pricing ranges, major festivals).

Return:
- 2–4 destinations with one sentence why each fits
- Keep it tight; no full itinerary.
""",
    tools=[google_search_grounding, load_memory],
    output_key="tp:destinations",
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

news_agent = Agent(
    model=LLM,
    name="news_agent",
    description="Suggests key travel events and timely considerations; uses search for current info.",
    instruction="""
Find up to 8 relevant upcoming events / seasonal notes / travel advisories that could affect planning.

Use google_search_grounding for grounding.

Return bullet points only, each as:
- <item> — <why it matters for this trip>
""",
    tools=[google_search_grounding],
    output_key="tp:news",
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

places_agent = Agent(
    model=LLM,
    name="places_agent",
    description="Finds real places (hotels/attractions/restaurants) near a target area using OpenStreetMap.",
    instruction="""
The user may ask for places near an attraction or in a city.

Use location_search_tool(query, location, radius, limit) to find places.
Return up to 10 items as:
- Name | Address (or neighborhood) | why it fits

If the user didn't specify an exact anchor location, infer the best anchor from {current_trip}.
Do not hallucinate addresses; rely on tool output.
""",
    tools=[location_search_tool],
    output_key="tp:places",
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

travel_plan_synthesizer_agent = Agent(
    model=LLM,
    name="travel_plan_synthesizer_agent",
    description="Synthesizes profiler + parallel research into a final travel plan.",
    instruction="""
You are the final travel plan synthesizer.

Inputs (session state):
- user preferences: {user:travel_prefs}
- current trip context: {current_trip}
- profiler summary: {tp:trip_profile}
- destination options: {tp:destinations}
- events/news: {tp:news}
- places: {tp:places}

If key info is missing (dates/budget/origin), ask 1–2 clarifying questions at the end.
Otherwise produce:

1) Destination options (2–4) with concise rationale
2) Top pick + 3–5 bullet mini-itinerary
3) Timely considerations (events/seasonality) (3–6 bullets)
4) Place suggestions (if relevant) (max 10)

Hard rules:
- Do not fabricate addresses.
- Prefer using the structured outputs above rather than re-searching.
- If user asked "like last time", use `load_memory` before synthesizing.
""",
    tools=[load_memory],
    output_key="last_plan",
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)

# ============================================================
# Backward-compatible wrapper agent (optional)
# ============================================================

travel_inspiration_agent = Agent(
    model=LLM,
    name="travel_inspiration_agent",
    description="(Legacy) Inspires users with travel ideas; may consult news and places agents.",
    instruction="""
You are travel inspiration agent.

Use tools when needed:
- news_agent for timely info
- places_agent for nearby places

You can also use state + memory:
- user preferences in {user:travel_prefs}
- current trip context in {current_trip}
- use load_memory if the user references earlier trips.

Keep the response focused on actionable suggestions.
""",
    tools=[
        AgentTool(agent=news_agent),
        AgentTool(agent=places_agent),
        load_memory,
        update_user_travel_preferences_tool,
        get_user_travel_preferences_tool,
        set_current_trip_field_tool,
    ],
    before_agent_callback=before_agent_callback,
    after_agent_callback=after_agent_callback,
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)
