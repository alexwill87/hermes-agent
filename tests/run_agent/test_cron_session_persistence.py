"""Bounded, searchable cron transcript persistence regression tests."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from hermes_state import SessionDB
from run_agent import AIAgent
from tools.session_search_tool import session_search


def _make_cron_agent(db: SessionDB, session_id: str) -> AIAgent:
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            session_db=db,
            session_id=session_id,
            platform="cron",
            skip_context_files=True,
            skip_memory=True,
        )
    # Reproduce the production shape: a large static system preamble exists,
    # but a fresh cron session must not duplicate it into every session row.
    agent._cached_system_prompt = "system-preamble " * 20_000
    agent._ensure_db_session()
    return agent


def test_repeated_cron_runs_keep_instruction_and_report_but_not_preambles(tmp_path: Path):
    """Repeated runs are bounded independently of skill/tool-payload size.

    This is the incident reproduction: each run has a large skill-expanded
    prompt, tool result and reasoning payload. The durable transcript retains
    only the real job instruction and a bounded final report, which are both
    still reachable through session_search/FTS.
    """
    db = SessionDB(tmp_path / "state.db")
    instruction = "summarize the platform incident"
    preamble = "loaded-skill-body " * 20_000
    tool_payload = "tool-output " * 20_000
    report = "incident report " * 2_000
    unbounded_chars_per_run = (
        len("system-preamble " * 20_000)
        + len(preamble + instruction)
        + len(tool_payload)
        + len(tool_payload) * 2  # reasoning + reasoning_content
        + len(report)
    )
    try:
        for index in range(3):
            session_id = f"cron_job_{index}"
            agent = _make_cron_agent(db, session_id)
            messages = [
                {"role": "user", "content": preamble + instruction},
                {
                    "role": "assistant",
                    "content": "calling tool",
                    "tool_calls": [{"id": "call-1", "name": "terminal"}],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": tool_payload},
                {
                    "role": "assistant",
                    "content": report,
                    "reasoning": tool_payload,
                    "reasoning_content": tool_payload,
                },
            ]
            # The scheduler supplies this clean persistence override while the
            # agent still receives the assembled execution prompt above.
            agent._persist_user_message_idx = 0
            agent._persist_user_message_override = instruction
            agent._flush_messages_to_session_db(messages, conversation_history=[])

            session = db.get_session(session_id)
            assert session["system_prompt"] is None
            rows = db.get_messages(session_id)
            assert [row["role"] for row in rows] == ["user", "assistant"]
            assert rows[0]["content"] == instruction
            assert rows[0]["api_content"] is None
            assert rows[1]["content"].startswith("incident report ")
            assert rows[1]["api_content"] is None
            assert rows[1]["reasoning"] is None
            assert rows[1]["reasoning_content"] is None
            assert len(rows[1]["content"]) <= 16_384 + 64

        # The retained user instruction remains in the FTS-backed recall path.
        result = session_search(query="platform incident", db=db)
        assert '"success": true' in result
        assert '"source": "cron"' in result
        assert '"session_id": "cron_job_' in session_search(query="incident report", db=db)

        # Measured before/after: retaining the system prompt, expanded skill,
        # tool output and reasoning would scale linearly with every run. The
        # durable message content and API sidecars are now bounded by reports
        # plus real prompts. The sidecar column must not retain the expanded
        # execution prompt when the clean instruction override is persisted.
        stored_chars = db._conn.execute(
            """
            SELECT COALESCE(SUM(LENGTH(content)), 0)
                 + COALESCE(SUM(LENGTH(api_content)), 0)
            FROM messages
            """
        ).fetchone()[0]
        assert stored_chars < 60_000
        assert stored_chars * 10 < unbounded_chars_per_run * 3
    finally:
        db.close()
