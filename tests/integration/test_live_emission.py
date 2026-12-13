from __future__ import annotations

import json
from pathlib import Path


SESSION_ID = "session-live"


def write_rows(path: Path, rows: list[dict]) -> None:
    # The file name is the session id; rows of another session count as copied history.
    rows = [{**row, "sessionId": path.stem} for row in rows]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def tool_turn_rows(fixture_transcript_path, read_fixture_jsonl) -> list[dict]:
    # user question, tool call, tool result, final answer
    return read_fixture_jsonl(fixture_transcript_path("tool_turn"))


def config(hook_module):
    return hook_module.LangfuseConfig("public", "secret", "https://example.test", "user-1")


def roots(fake_langfuse):
    return [o for o in fake_langfuse.observations if o.name == "Conversational Turn"]


def children(fake_langfuse):
    return [o for o in fake_langfuse.observations if o.name != "Conversational Turn"]


def test_live_firing_ships_finished_tool_calls_without_the_root(
    hook_module, fixture_transcript_path, read_fixture_jsonl, fake_langfuse, tmp_path
):
    rows = tool_turn_rows(fixture_transcript_path, read_fixture_jsonl)
    transcript = tmp_path / f"{SESSION_ID}.jsonl"
    write_rows(transcript, rows[:3])  # the tool call is done, Claude is still working

    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config(hook_module), SESSION_ID, transcript, live=True
    )

    assert roots(fake_langfuse) == []
    assert children(fake_langfuse), "the finished tool call ships right away"


def test_root_exported_later_gets_the_id_live_children_point_to(
    hook_module, fixture_transcript_path, read_fixture_jsonl, fake_langfuse, tmp_path
):
    rows = tool_turn_rows(fixture_transcript_path, read_fixture_jsonl)
    transcript = tmp_path / f"{SESSION_ID}.jsonl"
    write_rows(transcript, rows[:3])
    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config(hook_module), SESSION_ID, transcript, live=True
    )
    live_children = children(fake_langfuse)

    write_rows(transcript, rows)  # the turn ends
    hook_module.emit_new_turns_from_transcript(fake_langfuse, config(hook_module), SESSION_ID, transcript)

    [root] = roots(fake_langfuse)
    for child in live_children:
        carrier = child._otel_span.parent.get_span_context()
        assert f"{carrier.span_id:016x}" == root.id
        assert f"{carrier.trace_id:032x}" == hook_module.Langfuse.create_trace_id(
            seed=f"{SESSION_ID}:{rows[0]['uuid']}"
        )


def test_live_then_stop_sends_each_observation_once(
    hook_module, fixture_transcript_path, read_fixture_jsonl, fake_langfuse, tmp_path
):
    rows = tool_turn_rows(fixture_transcript_path, read_fixture_jsonl)
    transcript = tmp_path / f"{SESSION_ID}.jsonl"
    write_rows(transcript, rows[:3])
    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config(hook_module), SESSION_ID, transcript, live=True
    )
    write_rows(transcript, rows)
    hook_module.emit_new_turns_from_transcript(fake_langfuse, config(hook_module), SESSION_ID, transcript)
    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config(hook_module), SESSION_ID, transcript, flush_deferred_agent_turns=True
    )
    with_live = sorted(o.name for o in fake_langfuse.observations)

    fake_langfuse.observations.clear()
    plain = tmp_path / "session-plain.jsonl"
    write_rows(plain, rows)
    hook_module.emit_new_turns_from_transcript(fake_langfuse, config(hook_module), "session-plain", plain)
    hook_module.emit_new_turns_from_transcript(
        fake_langfuse, config(hook_module), "session-plain", plain, flush_deferred_agent_turns=True
    )

    assert with_live == sorted(o.name for o in fake_langfuse.observations)


def test_live_firing_skips_when_another_firing_holds_the_session(
    hook_module, fixture_transcript_path, read_fixture_jsonl, fake_langfuse, tmp_path
):
    rows = tool_turn_rows(fixture_transcript_path, read_fixture_jsonl)
    transcript = tmp_path / f"{SESSION_ID}.jsonl"
    write_rows(transcript, rows[:3])
    key = hook_module.get_session_state_key(SESSION_ID, str(transcript))

    with hook_module.FileLock(hook_module.get_session_lock_path(key)):
        try:
            hook_module.emit_new_turns_from_transcript(
                fake_langfuse, config(hook_module), SESSION_ID, transcript, live=True
            )
            raise AssertionError("a live firing must not wait for the lock")
        except TimeoutError:
            pass

    assert fake_langfuse.observations == []


def test_forced_span_id_gives_the_next_span_that_id_only(hook_module, fake_langfuse):
    tracer = fake_langfuse._otel_tracer
    with hook_module.forced_span_id(fake_langfuse, "00000000000abcde"):
        first = tracer.start_span(name="root")
        second = tracer.start_span(name="child")

    assert first.span_id == 0xABCDE
    assert second.span_id != 0xABCDE
    assert not isinstance(tracer.id_generator, hook_module._OneSpanIdGenerator)


def test_post_tool_use_payload_is_live(hook_module):
    assert hook_module.is_live_hook_payload({"hook_event_name": "PostToolUse"})
    assert not hook_module.is_live_hook_payload({"hook_event_name": "Stop"})
