"""Tests for the Typer CLI and async MCP 2.x server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from typer.testing import CliRunner

from reel2skill.cli import app
from reel2skill.config import Reel2SkillSettings
from reel2skill.mcp_server import create_mcp_server
from reel2skill.schemas import DiscoveryReport, DiscussResponse, DistillResult, LearnPlaybook

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command_name in (
        "discuss",
        "discover",
        "learn",
        "distill",
        "distill-to-skill",
        "inspect",
        "cache",
        "mcp",
    ):
        assert command_name in result.output


def test_cli_modes_preview_and_cache_list(
    tmp_path: Path,
    synthetic_mp4: Path,
    fake_provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cli_cache"
    skills_dir = tmp_path / "cli_skills"
    monkeypatch.setenv("REEL2SKILL_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("REEL2SKILL_PROVIDER", "auto")
    monkeypatch.setattr(
        "reel2skill.pipeline.create_provider", lambda *_args, **_kwargs: fake_provider
    )

    discuss_res = runner.invoke(
        app,
        ["discuss", str(synthetic_mp4), "--question", "What tools are used?", "--json"],
    )
    assert discuss_res.exit_code == 0, discuss_res.output
    discuss_model = DiscussResponse.model_validate_json(discuss_res.output)
    assert "uv init" in discuss_model.answer

    discover_res = runner.invoke(
        app,
        ["discover", str(synthetic_mp4), "--json"],
    )
    assert discover_res.exit_code == 0, discover_res.output
    discovery_model = DiscoveryReport.model_validate_json(discover_res.output)
    assert any(entity.normalized_name == "astral-sh/ruff" for entity in discovery_model.entities)

    learn_res = runner.invoke(
        app,
        ["learn", str(synthetic_mp4), "--focus", "testing", "--json"],
    )
    assert learn_res.exit_code == 0, learn_res.output
    playbook_model = LearnPlaybook.model_validate_json(learn_res.output)
    assert len(playbook_model.steps) >= 3

    distill_res = runner.invoke(
        app,
        [
            "distill",
            str(synthetic_mp4),
            "--preview-only",
            "--output-dir",
            str(skills_dir),
            "--json",
        ],
    )
    assert distill_res.exit_code == 0, distill_res.output
    distill_model = DistillResult.model_validate_json(distill_res.output)
    assert distill_model.saved_path is None
    assert distill_model.approved_by_human is False
    assert distill_model.security_report.passed is True
    assert not skills_dir.exists()

    cache_list_res = runner.invoke(app, ["cache", "list", "--json"])
    assert cache_list_res.exit_code == 0, cache_list_res.output
    cache_payload = json.loads(cache_list_res.output)
    assert len(cache_payload["entries"]) >= 1


async def test_mcp_server_lists_all_six_tools(sample_settings: Reel2SkillSettings) -> None:
    server = create_mcp_server(sample_settings)
    tools = await server.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "watch_and_discuss",
        "discover_resources",
        "learn_playbook",
        "distill_skill_preview",
        "save_approved_skill",
        "inspect_video_timeline",
    }


async def test_mcp_distill_skill_preview_does_not_write_files(
    tmp_path: Path,
    synthetic_mp4: Path,
    sample_settings: Reel2SkillSettings,
    fake_provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "reel2skill.pipeline.create_provider", lambda *_args, **_kwargs: fake_provider
    )
    server = create_mcp_server(sample_settings)
    output_dir = tmp_path / "mcp_preview_skills"

    result = await server.call_tool(
        "distill_skill_preview",
        {
            "source": str(synthetic_mp4),
            "output_dir": str(output_dir),
        },
    )
    assert result.is_error is False
    payload = json.loads(result.content[0].text)
    assert payload["saved_path"] is None
    assert payload["approved_by_human"] is False
    assert payload["security_report"]["passed"] is True
    assert not output_dir.exists()


async def test_mcp_save_approved_skill_rejects_unconfirmed_and_saves_when_confirmed(
    tmp_path: Path,
    synthetic_mp4: Path,
    sample_settings: Reel2SkillSettings,
    fake_provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "reel2skill.pipeline.create_provider", lambda *_args, **_kwargs: fake_provider
    )
    output_dir = tmp_path / "mcp_saved_skills"

    # 1. Default settings (allow_mcp_install=False) reject even with human_confirmed=True
    default_server = create_mcp_server(sample_settings)
    with pytest.raises((UnexpectedToolError, ToolError, ValueError)):
        await default_server.call_tool(
            "save_approved_skill",
            {
                "source": str(synthetic_mp4),
                "output_dir": str(output_dir),
                "human_confirmed": True,
            },
        )
    assert not output_dir.exists()

    # 2. Explicitly opted-in MCP install still requires allowlisted dir + out-of-band token
    secret_token = "human-oob-approval-token-987654321"
    opted_in_settings = sample_settings.model_copy(
        update={
            "allow_mcp_install": True,
            "mcp_approval_token": secret_token,
            "allowed_skill_dirs": [output_dir],
        }
    )
    server = create_mcp_server(opted_in_settings)

    with pytest.raises((UnexpectedToolError, ToolError, ValueError)):
        await server.call_tool(
            "save_approved_skill",
            {
                "source": str(synthetic_mp4),
                "output_dir": str(output_dir),
                "human_confirmed": False,
                "approval_token": secret_token,
            },
        )
    assert not output_dir.exists()

    # Bare human_confirmed=True without out-of-band token is ALSO rejected
    with pytest.raises((UnexpectedToolError, ToolError, ValueError)):
        await server.call_tool(
            "save_approved_skill",
            {
                "source": str(synthetic_mp4),
                "output_dir": str(output_dir),
                "human_confirmed": True,
            },
        )
    assert not output_dir.exists()

    preview = await server.call_tool(
        "distill_skill_preview",
        {
            "source": str(synthetic_mp4),
            "output_dir": str(output_dir),
        },
    )
    preview_payload = json.loads(preview.content[0].text)

    approved = await server.call_tool(
        "save_approved_skill",
        {
            "source": str(synthetic_mp4),
            "output_dir": str(output_dir),
            "human_confirmed": True,
            "preview_id": preview_payload["preview_id"],
            "expected_digest": preview_payload["content_digest"],
            "approval_token": secret_token,
        },
    )
    assert approved.is_error is False
    saved_payload = json.loads(approved.content[0].text)
    assert saved_payload["approved_by_human"] is True
    assert (output_dir / "ruff-uv-workflow" / "SKILL.md").is_file()
