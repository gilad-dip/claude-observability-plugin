from __future__ import annotations

import base64
import json

import pytest


# Made-up keys: the right shape, but no real key material.
BODY = [character * 64 for character in "ABCD"] + ["shortlastline123456789=="]
HEADER = "-----BEGIN RSA PRIVATE KEY-----"
FOOTER = "-----END RSA PRIVATE KEY-----"
PEM = "\n".join([HEADER, *BODY, FOOTER])


def assert_no_key_material(text: str) -> None:
    for line in BODY:
        assert line not in text


@pytest.fixture
def key_in_env(hook_module, monkeypatch):
    def set_key(value: str) -> None:
        monkeypatch.setenv("APP_PRIVATE_KEY", value)
        monkeypatch.setattr(hook_module, "ENV_PRIVATE_KEY_LINES", hook_module.get_env_private_key_lines())

    return set_key


@pytest.mark.parametrize(
    "text",
    [
        PEM,
        PEM.replace("\n", "\r\n"),
        PEM.replace("\n", "\\n"),
        PEM.replace("\n", "\\\\n"),
        PEM.replace("RSA PRIVATE", "PRIVATE"),
        "\n".join(f"{number}\t{line}" for number, line in enumerate(PEM.split("\n"), start=1)),
    ],
    ids=["pem", "crlf", "escaped", "twice-escaped", "pkcs8", "read-tool"],
)
def test_masks_a_whole_key_and_keeps_the_text_around_it(hook_module, text):
    masked = hook_module.mask_private_keys(f"before {text} after")

    assert_no_key_material(masked)
    assert masked.startswith("before ")
    assert masked.endswith(" after")


def test_masks_a_key_that_was_cut_before_its_footer(hook_module):
    masked = hook_module.mask_private_keys("\n".join([HEADER, *BODY[:3]]))

    assert masked == hook_module.PRIVATE_KEY_MASK


@pytest.mark.parametrize("value", [PEM, PEM.replace("\n", "\\n")], ids=["pem", "escaped"])
def test_masks_shuffled_lines_of_a_key_in_the_environment(hook_module, key_in_env, value):
    key_in_env(value)
    printed = "\n".join(sorted(["HOME", "PATH", *PEM.split("\n")]))

    masked = hook_module.mask_private_keys(printed)

    assert_no_key_material(masked)
    assert "HOME" in masked
    assert "PATH" in masked


def test_masks_a_base64_encoded_key_in_the_environment(hook_module, key_in_env):
    encoded = base64.b64encode(PEM.encode()).decode()
    key_in_env(encoded)

    assert encoded not in hook_module.mask_private_keys(f"KEY={encoded}")


@pytest.mark.parametrize(
    "text",
    [
        "Set KEY to -----BEGIN RSA PRIVATE KEY----- and the rest of the file.",
        r"/^-----BEGIN (RSA )?PRIVATE KEY-----[\s\S]+-----END (RSA )?PRIVATE KEY-----$/",
        "-----BEGIN RSA PRIVATE KEY-----\nfake\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN PUBLIC KEY-----\n" + "A" * 64 + "\n-----END PUBLIC KEY-----",
        "commit 0123456789abcdef0123456789abcdef01234567",
    ],
)
def test_leaves_text_without_a_private_key_alone(hook_module, text):
    assert hook_module.mask_private_keys(text) == text


def test_transcript_readers_mask_keys(hook_module, tmp_path):
    row = {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tool-1", "is_error": True, "content": f"Exit code 1\n{PEM}"},
    ]}, "toolUseResult": {"stdout": PEM}}
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(json.dumps(row) + "\n", encoding="utf-8")

    main_rows, _ = hook_module.read_new_jsonl(transcript, hook_module.SessionState())
    subagent_rows = hook_module.read_subagent_jsonl(transcript)

    for rows in (main_rows, subagent_rows):
        assert len(rows) == 1
        assert_no_key_material(json.dumps(rows))
        assert hook_module.PRIVATE_KEY_MASK in json.dumps(rows)


def test_workflow_journal_reader_masks_keys(hook_module, tmp_path):
    journal_row = {"type": "result", "agentId": "agent-1", "result": {"text": PEM}}
    (tmp_path / "journal.jsonl").write_text(json.dumps(journal_row) + "\n", encoding="utf-8")

    results = hook_module.get_workflow_journal_results(tmp_path)

    assert results == {"agent-1": {"text": hook_module.PRIVATE_KEY_MASK}}
