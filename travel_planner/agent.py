"""Travel Planner root agent + runtime helpers (session + memory).

This version uses ADK **SequentialAgent** and **ParallelAgent** to implement:
- A sequential pipeline (profile -> research -> synthesize)
- A parallel research stage (destinations + events + places concurrently)

Why this matters:
- SequentialAgent: enforces deterministic stage ordering.
- ParallelAgent: reduces latency by running independent research agents concurrently.
- SessionService: preserves per-thread continuity (events + state).
- MemoryService: enables cross-session recall via `load_memory`.

Docs:
- Sessions: https://google.github.io/adk-docs/sessions/session/
- State:    https://google.github.io/adk-docs/sessions/state/
- Memory:   https://google.github.io/adk-docs/sessions/memory/
"""

from __future__ import annotations

import asyncio
from typing import Optional

from google.adk.agents import ParallelAgent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService
from google.genai.types import Content, Part

from travel_planner.supporting_agents import (
    trip_profiler_agent,
    destination_agent,
    news_agent,
    places_agent,
    travel_plan_synthesizer_agent,
)

APP_NAME = "travel_planner"

# ============================================================
# Root Agent: Sequential + Parallel architecture
# ============================================================

research_parallel = ParallelAgent(
    name="travel_research_parallel",
    sub_agents=[destination_agent, news_agent, places_agent],
)

root_agent = SequentialAgent(
    name="travel_planner_pipeline",
    sub_agents=[trip_profiler_agent, research_parallel, travel_plan_synthesizer_agent],
    description="Profiles the user, runs travel research in parallel, then synthesizes a final plan.",
)

# ============================================================
# Session + Memory Services (default: in-memory)
# ============================================================

_default_session_service = InMemorySessionService()
_default_memory_service = InMemoryMemoryService()

def build_runner(
    *,
    session_service=_default_session_service,
    memory_service=_default_memory_service,
    app_name: str = APP_NAME,
) -> Runner:
    """Create a Runner wired with SessionService + MemoryService."""
    return Runner(
        agent=root_agent,
        app_name=app_name,
        session_service=session_service,
        memory_service=memory_service,
    )

async def _ensure_session_exists(
    session_service: InMemorySessionService,
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    initial_state: Optional[dict] = None,
):
    existing = await session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
    if existing is None:
        await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state=initial_state or {},
        )

async def run_turn_async(
    *,
    user_id: str,
    session_id: str,
    text: str,
    runner: Optional[Runner] = None,
    app_name: str = APP_NAME,
    add_to_memory: bool = True,
    initial_state: Optional[dict] = None,
) -> str:
    """Run a single user message through the agent with session + memory enabled."""
    runner = runner or build_runner(app_name=app_name)

    await _ensure_session_exists(
        runner.session_service,
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        initial_state=initial_state,
    )

    user_msg = Content(role="user", parts=[Part(text=text)])
    final_text: Optional[str] = None

    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=user_msg):
        if getattr(event, "content", None) and getattr(event.content, "parts", None):
            for part in event.content.parts:
                if getattr(part, "text", None):
                    final_text = part.text

    if add_to_memory and getattr(runner, "memory_service", None) is not None:
        try:
            session = await runner.session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
            if session is not None:
                await runner.memory_service.add_session_to_memory(session)
        except Exception:
            pass

    return final_text or ""

def run_turn(
    *,
    user_id: str,
    session_id: str,
    text: str,
    runner: Optional[Runner] = None,
    app_name: str = APP_NAME,
    add_to_memory: bool = True,
    initial_state: Optional[dict] = None,
) -> str:
    """Sync wrapper around run_turn_async."""
    return asyncio.run(
        run_turn_async(
            user_id=user_id,
            session_id=session_id,
            text=text,
            runner=runner,
            app_name=app_name,
            add_to_memory=add_to_memory,
            initial_state=initial_state,
        )
    )
