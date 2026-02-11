# Google ADK Travel Planner — Stateful Multi‑Agent System

A **stateful multi‑agent travel planner** built with **Google Agent Development Kit (ADK)**. It captures trip constraints, runs **parallel research** (destinations + news + places), and synthesizes a structured plan — while persisting user/session state across turns.

---

## What it is

A reference implementation of a production-style agent workflow:

- **Sequential orchestration** for deterministic stages (profile → research → synthesize)
- **Parallel fan‑out** for independent research tasks
- **Session state + user memory** to avoid “chatbot amnesia”
- **Tool grounding** (Search + OpenStreetMap) to reduce hallucination
- **Callbacks** for guardrails + observability

---
![](/ADK.png)

## Why it matters

Travel planning forces hard problems that generalize to many agent products:

- **Multi‑turn constraint handling** (dates, budget, origin, preferences)
- **Time‑sensitive information** (events, advisories) that should be grounded
- **Tool safety** (sanitize user input before it becomes a query)
- **Modularity** (swap one component without rewriting everything)

This same pattern applies to shopping assistants, research copilots, support triage, and ops automation.

---

## Architecture (aligned to code)

### Root flow

```
run_turn(user_id, session_id, text)
  └─ Sequential root
      1) TripProfilerAgent                 -> tp:trip_profile + updates {user:travel_prefs, current_trip}
      2) ParallelResearchAgent (fan-out)   -> tp:destinations, tp:news, tp:places
      3) TravelPlanSynthesizerAgent        -> last_plan
```

### Parallel fan‑out

```
ParallelResearchAgent
  ├─ DestinationAgent  -> tp:destinations
  ├─ NewsAgent         -> tp:news   (via google_search_grounding tool wrapper)
  └─ PlacesAgent       -> tp:places (via OpenStreetMap Nominatim + Overpass)
```

---

## State contract (keys you can rely on)

| Scope | Key | Written by | Meaning |
|---:|---|---|---|
| user | `user:travel_prefs` | Profiler | Long‑lived preferences (food, pace, interests, budget style) |
| session | `current_trip` | Profiler | Current thread constraints (dates, origin, party size, etc.) |
| stage | `tp:trip_profile` | Profiler | Extracted summary + missing fields |
| stage | `tp:destinations` | DestinationAgent | 2–4 candidate destinations + rationale |
| stage | `tp:news` | NewsAgent | Grounded bullets from search |
| stage | `tp:places` | PlacesAgent | Tool‑returned POIs (no invented addresses) |
| stage | `last_plan` | Synthesizer | Final Markdown plan |

> These keys are the “API” between agents. Changing them breaks composition.

---

## Detailed pseudo‑code (implementation-oriented)

### 1) Turn entrypoint

```text
FUNCTION run_turn(user_id, session_id, text):
  session = SessionService.get_or_create(user_id, session_id)
  memory  = MemoryService.get_or_create(user_id)

  state = session.state  # dict-like

  state = TripProfilerAgent.run(text, state, memory)
  state = ParallelResearchAgent.run(state, memory)   # destinations/news/places in parallel
  state = TravelPlanSynthesizerAgent.run(state, memory)

  session.state = state
  SessionService.save(session)

  RETURN state["last_plan"]
```

### 2) Trip Profiler (constraint capture)

```text
FUNCTION TripProfilerAgent.run(text, state, memory):
  prior_prefs = state.get("user:travel_prefs", {})
  trip        = state.get("current_trip", {})

  extracted = LLM.extract_structured(
      from_text=text,
      context={prior_prefs, trip},
      fields=[
        origin, dates, duration_days, budget, travelers,
        interests, pace, constraints
      ]
  )

  state["user:travel_prefs"] = MERGE(prior_prefs, extracted.prefs)
  state["current_trip"]      = MERGE(trip, extracted.trip_fields)

  state["tp:trip_profile"] = {
      "summary": extracted.summary,
      "missing": extracted.missing_fields
  }

  RETURN state
```

### 3) Parallel Research (fan‑out)

```text
FUNCTION ParallelResearchAgent.run(state, memory):
  profile = state["tp:trip_profile"]
  trip    = state["current_trip"]
  prefs   = state["user:travel_prefs"]

  PARALLEL:
    destinations = DestinationAgent.run(profile, trip, prefs)
    news         = NewsAgent.run(profile, trip, prefs)
    places       = PlacesAgent.run(profile, trip, prefs)

  state["tp:destinations"] = destinations
  state["tp:news"]         = news
  state["tp:places"]       = places
  RETURN state
```

### 4) News grounding wrapper (AgentTool)

In this implementation, Search is exposed through a wrapper tool (`google_search_grounding`) to keep results **tool‑returned**, concise, and easy to attribute.

```text
FUNCTION NewsAgent.run(profile, trip, prefs):
  queries = BUILD_QUERIES(from=profile + trip + prefs)
  results = []
  FOR q IN queries:
    bullets = google_search_grounding(q)
    results.APPEND({query: q, bullets: bullets})
  RETURN results
```

### 5) OpenStreetMap places tool (no API key)

```text
FUNCTION find_nearby_places_open(query, location, radius=3000, limit=5):
  (lat, lon) = Nominatim.geocode(location)
  overpass_q = OVERPASS_AROUND(lat, lon, radius, query)
  resp = HTTP_GET(Overpass, data=overpass_q)

  IF resp not OK: RETURN {ok:false, error: status}

  elements = PARSE(resp.json)
  RETURN {ok:true, query, location, results: TOP(limit, elements)}
```

### 6) Synthesizer (plan generation)

```text
FUNCTION TravelPlanSynthesizerAgent.run(state, memory):
  missing = state["tp:trip_profile"]["missing"]
  IF missing contains critical fields:
      RETURN ask_1_to_2_clarifying_questions()

  plan = LLM.generate_markdown(
      context={
        prefs: state["user:travel_prefs"],
        trip: state["current_trip"],
        destinations: state["tp:destinations"],
        news: state["tp:news"],
        places: state["tp:places"]
      },
      format_rules=[
        "2–4 destination options + rationale",
        "Top pick + mini itinerary (3–5 bullets)",
        "Timely considerations grounded in tp:news",
        "Place suggestions: prefer tool-returned POIs; do not invent addresses"
      ]
  )

  state["last_plan"] = plan
  RETURN state
```

---

## Guardrails + observability (callbacks)

All agents register ADK lifecycle callbacks:

- `before_agent_callback`, `after_agent_callback`
- `before_model_callback`, `after_model_callback`
- `before_tool_callback`, `after_tool_callback`

**What they enforce (in this repo):**
- **Prompt-injection filtering** (block obvious attempts to override system behavior)
- **Tool argument sanitization** (clean user text, clamp radius/limit)
- **Logging & metrics** (counts/timings stored in `tp:*` keys)

> Important: guardrails reduce risk; they don’t make guarantees. A strong system combines guardrails, grounding, and evaluation.

---

## Repo map

- `supporting_agents.py` — agent definitions + state/output contracts
- `tools.py` — `google_search_grounding` wrapper + OpenStreetMap place search
- `callbacks.py` — safety + observability hooks
- `README*.md` — docs and architecture notes

---

## Resources

- **ADK Crash Course (practical walkthroughs + patterns)**
  - `https://brandonhancock.io/adk-crash-course`

- **Google ADK Masterclass (full end-to-end build; good for orchestration + tooling)**
  - `https://www.youtube.com/watch?v=P4VFL9nIaIA&list=PLQdhkr4teZUodsAhEJ2j0tTMsZOefjam4&t=10262s`

- **ADK Concepts / Tutorial Video (quick conceptual reinforcement)**
  - `https://www.youtube.com/watch?v=_cHJFATAVzg`

- **Reference Implementation (Travel Planner with ADK)**
  - `https://github.com/AIwithhassan/travel-planner-with-adk`

---
## Author
**Pankaj Somkuwar** - AI Engineer / AI Product Manager / AI Solutions Architect

- LinkedIn: [Pankaj Somkuwar](https://www.linkedin.com/in/pankaj-somkuwar/)
- GitHub: [@Pankaj-Leo](https://github.com/Pankaj-Leo)
- Website: [Pankaj Somkuwar](https://www.pankajsomkuwarai.com)
- Email: [pankaj.som1610@gmail.com](mailto:pankaj.som1610@gmail.com)
