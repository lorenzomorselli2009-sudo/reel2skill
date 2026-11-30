"""Typer + Rich command-line interface for reel2skill."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from reel2skill.config import Reel2SkillSettings
from reel2skill.exceptions import Reel2SkillError, SecurityBlockedError
from reel2skill.ingestion import MediaCache
from reel2skill.mcp_server import create_mcp_server
from reel2skill.pipeline import Reel2SkillPipeline
from reel2skill.schemas import (
    DiscoveryReport,
    DiscussResponse,
    DistillResult,
    LearnPlaybook,
    RiskSeverity,
    VerificationStatus,
    format_timestamp,
)
from reel2skill.security.paths import is_reparse_or_symlink, is_windows_reserved_name

__all__ = ["app", "cache_app", "main"]

app = typer.Typer(
    name="reel2skill",
    help=(
        "Turn short-form videos into timestamped discussions, verified discoveries, "
        "playbooks, and safe AI agent skills."
    ),
    no_args_is_help=True,
)
cache_app = typer.Typer(
    help="Inspect and clear the local media and perception cache.",
    no_args_is_help=True,
)
app.add_typer(cache_app, name="cache")

console = Console()
err_console = Console(stderr=True)

_SEVERITY_STYLES: dict[RiskSeverity, str] = {
    RiskSeverity.SAFE: "green",
    RiskSeverity.LOW: "cyan",
    RiskSeverity.MEDIUM: "yellow",
    RiskSeverity.HIGH: "bold red",
    RiskSeverity.CRITICAL: "bold white on red",
}

_VERIFICATION_STYLES: dict[VerificationStatus, str] = {
    VerificationStatus.VERIFIED: "green",
    VerificationStatus.PLAUSIBLE: "cyan",
    VerificationStatus.UNVERIFIED: "yellow",
    VerificationStatus.NOT_FOUND: "red",
}


def _print_error(title: str, message: str) -> None:
    err_console.print(Panel(message, title=title, border_style="red"))


def _print_non_llm_synthesis_notice(provider_name: str, mode_label: str) -> None:
    if provider_name not in {"whisper", "heuristic"}:
        return
    console.print(
        Panel(
            f"[bold]{mode_label}[/bold] ran with local [cyan]{provider_name}[/cyan] mode "
            "(no LLM synthesis or keyframe OCR). Output is formatted directly from the "
            "extracted transcript/timeline.\n"
            "• For MCP hosts (Claude Code, Cursor, Antigravity), let your host agent consume "
            "`inspect_video_timeline` / `watch_and_discuss`.\n"
            "• For standalone LLM-synthesized skills & OCR, pass "
            "[bold]--provider gemini[/bold], [bold]--provider openai[/bold], or "
            "[bold]--provider ollama[/bold].",
            title="Local Non-LLM Mode Notice",
            border_style="yellow",
        )
    )


def _build_pipeline(
    provider: str | None,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: Path | None = None,
) -> Reel2SkillPipeline:
    settings = Reel2SkillSettings()
    updates: dict[str, object] = {}
    if cookies_from_browser is not None:
        updates["cookies_from_browser"] = cookies_from_browser
    if cookies_file is not None:
        updates["cookies_file"] = cookies_file
    if updates:
        settings = settings.model_copy(update=updates)
    return Reel2SkillPipeline(settings=settings, provider_name=provider or settings.provider)


def _render_discuss(resp: DiscussResponse) -> None:
    console.print(Panel(resp.video_summary, title="Video Summary", border_style="cyan"))
    answer_title = f"Answer: {resp.question}" if resp.question else "Discussion"
    console.print(Panel(Markdown(resp.answer), title=answer_title, border_style="blue"))

    if resp.key_takeaways:
        takeaways_md = "\n".join(f"- {item}" for item in resp.key_takeaways)
        console.print(Panel(Markdown(takeaways_md), title="Key Takeaways", border_style="green"))

    if resp.citations:
        table = Table(title="Timestamp Citations", show_lines=True)
        table.add_column("Timestamp", style="bold cyan", no_wrap=True)
        table.add_column("Evidence")
        for citation in resp.citations:
            table.add_row(citation.timestamp_label, citation.evidence)
        console.print(table)

    if resp.suggested_followups:
        followups_md = "\n".join(f"- {item}" for item in resp.suggested_followups)
        console.print(
            Panel(Markdown(followups_md), title="Suggested Follow-ups", border_style="magenta")
        )


def _render_discover(report: DiscoveryReport) -> None:
    console.print(
        Panel(report.summary, title=f"Discovery: {report.video_title}", border_style="cyan")
    )
    if not report.entities:
        console.print("[yellow]No technical tools, repositories, or entities found.[/yellow]")
        return

    table = Table(title="Discovered Resources", show_lines=True)
    table.add_column("Name", style="bold")
    table.add_column("Kind", style="magenta")
    table.add_column("Status")
    table.add_column("First Seen", style="cyan", no_wrap=True)
    table.add_column("URL / Install")
    table.add_column("Description")

    for entity in report.entities:
        status_style = _VERIFICATION_STYLES.get(entity.verification_status, "white")
        status_cell = f"[{status_style}]{entity.verification_status.value}[/{status_style}]"
        url_or_usage = entity.canonical_url or entity.install_or_usage or "-"
        if entity.canonical_url and entity.install_or_usage:
            url_or_usage = f"{entity.canonical_url}\n{entity.install_or_usage}"
        table.add_row(
            entity.name,
            entity.kind.value,
            status_cell,
            format_timestamp(entity.first_seen_seconds),
            url_or_usage,
            entity.description or "-",
        )
    console.print(table)


def _render_playbook_markdown(playbook: LearnPlaybook) -> str:
    lines: list[str] = [
        f"# {playbook.title}",
        "",
        "## Objective",
        playbook.objective,
        "",
    ]
    if playbook.prerequisites:
        lines.append("## Prerequisites")
        lines.extend(f"- {prereq}" for prereq in playbook.prerequisites)
        lines.append("")

    lines.append("## Steps")
    if not playbook.steps:
        lines.append("_No steps extracted._")
    for step in playbook.steps:
        lines.append(f"### {step.step_number}. {step.title} [{step.timestamp_label}]")
        lines.append(step.instruction)
        if step.commands:
            lines.append("")
            lines.append("```bash")
            lines.extend(step.commands)
            lines.append("```")
        if step.expected_outcome:
            lines.append(f"\n**Expected Outcome:** {step.expected_outcome}")
        lines.append("")

    if playbook.verification_checklist:
        lines.append("## Verification Checklist")
        lines.extend(f"- [ ] {item}" for item in playbook.verification_checklist)
        lines.append("")

    if playbook.pitfalls:
        lines.append("## Common Pitfalls")
        lines.extend(f"- {pitfall}" for pitfall in playbook.pitfalls)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_distill_preview(result: DistillResult) -> None:
    draft = result.skill_draft
    report = result.security_report
    sev_style = _SEVERITY_STYLES.get(report.max_severity, "white")
    status_text = (
        "[bold red]BLOCKED[/bold red]" if report.blocked else "[bold green]PASSED[/bold green]"
    )

    summary_lines = [
        f"Skill Name: [bold]{draft.name}[/bold]",
        f"Description: {draft.description}",
        f"Supporting Scripts: {len(draft.scripts)}",
        f"Security Status: {status_text}",
        f"Max Severity: [{sev_style}]{report.max_severity.value.upper()}[/{sev_style}]",
    ]
    if report.summary:
        summary_lines.append(f"Summary: {report.summary}")

    console.print(
        Panel(
            "\n".join(summary_lines),
            title="Skill Draft & Security Report",
            border_style="red" if report.blocked else "yellow" if report.findings else "green",
        )
    )

    if report.findings:
        table = Table(title="Security Findings", show_lines=True)
        table.add_column("Rule ID", style="bold")
        table.add_column("Category")
        table.add_column("Severity")
        table.add_column("Location")
        table.add_column("Matched")
        table.add_column("Explanation")
        for finding in report.findings:
            f_style = _SEVERITY_STYLES.get(finding.severity, "white")
            table.add_row(
                finding.rule_id,
                finding.category.value,
                f"[{f_style}]{finding.severity.value.upper()}[/{f_style}]",
                finding.location,
                finding.matched_text,
                finding.explanation,
            )
        console.print(table)

    diff_content = report.preview_diff.strip() or draft.rendered_skill_md.strip()
    if diff_content:
        syntax_lang = "diff" if report.preview_diff.strip() else "markdown"
        console.print(
            Panel(
                Syntax(diff_content, syntax_lang, theme="monokai", word_wrap=True),
                title="Preview Diff",
                border_style="cyan",
            )
        )


@app.command()
def discuss(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    question: Annotated[
        str | None,
        typer.Option("--question", "-q", help="Specific question to answer about the video."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Discuss a video or answer a specific question with timestamped citations."""
    try:
        pipeline = _build_pipeline(
            provider,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        response = pipeline.discuss(source, question=question, force_refresh=no_cache)
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(response.model_dump_json(indent=2))
    else:
        _render_discuss(response)


@app.command()
def discover(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    verify: Annotated[
        bool,
        typer.Option(
            "--verify/--no-verify",
            "--verify-online/--no-verify-online",
            help="Verify discovered entities online against GitHub, PyPI, and npm.",
        ),
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Discover and optionally verify tools, GitHub repos, libraries, and URLs in a video."""
    try:
        pipeline = _build_pipeline(
            provider,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        report = pipeline.discover(source, verify_online=verify, force_refresh=no_cache)
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_discover(report)


@app.command()
def learn(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    focus: Annotated[
        str | None,
        typer.Option("--focus", "-f", help="Optional focus topic for the playbook."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write the Markdown playbook to a file."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Compile a video workflow into a step-by-step reproducible Markdown playbook."""
    try:
        pipeline = _build_pipeline(
            provider,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        playbook = pipeline.learn(source, focus=focus, force_refresh=no_cache)
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    markdown_text = _render_playbook_markdown(playbook)
    if output is not None:
        if any(is_windows_reserved_name(part) for part in output.parts) or is_reparse_or_symlink(
            output
        ):
            _print_error(
                "Security Blocked",
                f"Refusing to write playbook to unsafe or symlinked path '{output}'.",
            )
            raise typer.Exit(code=2)
        probe_anc = output.parent
        while probe_anc != probe_anc.parent:
            if probe_anc.exists() and is_reparse_or_symlink(probe_anc):
                _print_error(
                    "Security Blocked",
                    f"Refusing to write playbook inside symlinked directory '{probe_anc}'.",
                )
                raise typer.Exit(code=2)
            probe_anc = probe_anc.parent
        output.parent.mkdir(parents=True, exist_ok=True)
        if is_reparse_or_symlink(output.parent):
            _print_error(
                "Security Blocked",
                f"Refusing to write playbook inside symlinked directory '{output.parent}'.",
            )
            raise typer.Exit(code=2)
        output.write_text(markdown_text, encoding="utf-8")

    if json_output:
        typer.echo(playbook.model_dump_json(indent=2))
    else:
        _print_non_llm_synthesis_notice(pipeline.provider.name, "learn")
        console.print(
            Panel(Markdown(markdown_text), title=f"Playbook: {playbook.title}", border_style="blue")
        )
        if output is not None:
            console.print(f"[green]Saved playbook to {output}[/green]")


def _run_distill(
    source: str,
    name: str | None,
    output_dir: Path,
    preview_only: bool,
    yes: bool,
    provider: str | None,
    cookies_from_browser: str | None,
    cookies_file: Path | None,
    json_output: bool,
    no_cache: bool,
) -> None:
    try:
        pipeline = _build_pipeline(
            provider,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        result = pipeline.distill_preview(
            source,
            skill_name=name,
            output_dir=output_dir,
            force_refresh=no_cache,
        )
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    if not json_output:
        _print_non_llm_synthesis_notice(pipeline.provider.name, "distill")
        _render_distill_preview(result)

    if preview_only:
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        return

    if result.security_report.blocked:
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        else:
            _print_error(
                "Security Blocked",
                result.security_report.summary
                or "Skill draft failed security scan and cannot be installed.",
            )
        raise typer.Exit(code=2)

    confirmed = True if yes else typer.confirm("Install this skill to disk?", default=False)
    if not confirmed:
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        else:
            console.print("[yellow]Installation cancelled. No files were written.[/yellow]")
        return

    try:
        saved_path = pipeline.install_distilled_skill(
            result,
            output_dir=output_dir,
            human_confirmed=True,
            allow_overwrite=pipeline.settings.allow_skill_overwrite,
        )
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    installed = result.model_copy(update={"saved_path": saved_path, "approved_by_human": True})
    if json_output:
        typer.echo(installed.model_dump_json(indent=2))
    else:
        console.print(
            Panel(
                f"Installed skill [bold]{result.skill_draft.name}[/bold] "
                f"to [cyan]{saved_path}[/cyan]",
                title="Skill Installed",
                border_style="green",
            )
        )


@app.command(name="distill")
def distill(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Target skill slug name."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-d", help="Directory where skills are installed."),
    ] = Path(".agents/skills"),
    preview_only: Annotated[
        bool,
        typer.Option("--preview-only", help="Preview security report and diff without installing."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip interactive prompt and install if security scan passes.",
        ),
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Distill a video into a security-scanned SKILL.md bundle with confirmation."""
    _run_distill(
        source=source,
        name=name,
        output_dir=output_dir,
        preview_only=preview_only,
        yes=yes,
        provider=provider,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
        json_output=json_output,
        no_cache=no_cache,
    )


@app.command(name="distill-to-skill")
def distill_to_skill(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Target skill slug name."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-d", help="Directory where skills are installed."),
    ] = Path(".agents/skills"),
    preview_only: Annotated[
        bool,
        typer.Option("--preview-only", help="Preview security report and diff without installing."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip interactive prompt and install if security scan passes.",
        ),
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Alias for `distill`: compile a video into a security-scanned AI agent skill."""
    _run_distill(
        source=source,
        name=name,
        output_dir=output_dir,
        preview_only=preview_only,
        yes=yes,
        provider=provider,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
        json_output=json_output,
        no_cache=no_cache,
    )


@app.command()
def inspect(
    source: Annotated[str, typer.Argument(help="Video URL or local file path.")],
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            "-p",
            help="Multimodal provider override (defaults to REEL2SKILL_PROVIDER / auto).",
        ),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option(
            "--cookies-from-browser",
            help="Optional browser for yt-dlp cookies (e.g. firefox, chrome, edge).",
        ),
    ] = None,
    cookies_file: Annotated[
        Path | None,
        typer.Option(
            "--cookies-file",
            help="Optional Netscape cookies.txt file path for login-walled videos.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass cached media and perception outputs."),
    ] = False,
) -> None:
    """Inspect the synchronized audio, OCR, and visual timeline extracted from a video."""
    try:
        pipeline = _build_pipeline(
            provider,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        _, timeline = pipeline.analyze_source(source, force_refresh=no_cache)
    except SecurityBlockedError as exc:
        _print_error("Security Blocked", str(exc))
        raise typer.Exit(code=2) from exc
    except Reel2SkillError as exc:
        _print_error(type(exc).__name__, str(exc))
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(timeline.model_dump_json(indent=2))
    else:
        console.print(
            Panel(
                Markdown(timeline.to_context_markdown()),
                title=f"Timeline: {timeline.metadata.title}",
                border_style="cyan",
            )
        )


def _entry_stats(path: Path) -> tuple[int, int, str]:
    files = [item for item in path.rglob("*") if not is_reparse_or_symlink(item) and item.is_file()]
    total_size = sum(item.stat().st_size for item in files)
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    return len(files), total_size, mtime


@cache_app.command(name="list")
def cache_list(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit raw JSON output."),
    ] = False,
) -> None:
    """List cached media and perception entries."""
    settings = Reel2SkillSettings()
    cache = MediaCache(settings.cache_dir)
    cache_dir = cache.cache_dir

    entries: list[dict[str, str | int]] = []
    for bundle in cache.list_entries():
        file_count, total_bytes, modified = _entry_stats(bundle.cache_dir)
        entries.append(
            {
                "name": bundle.cache_key,
                "title": bundle.metadata.title,
                "files": file_count,
                "size_bytes": total_bytes,
                "modified": modified,
            }
        )

    if json_output:
        typer.echo(json.dumps({"cache_dir": str(cache_dir), "entries": entries}, indent=2))
        return

    if not entries:
        console.print(f"[yellow]Cache is empty ({cache_dir}).[/yellow]")
        return

    table = Table(title=f"reel2skill Cache ({cache_dir})")
    table.add_column("Entry", style="bold cyan", no_wrap=True)
    table.add_column("Title")
    table.add_column("Files", justify="right")
    table.add_column("Size (KB)", justify="right")
    table.add_column("Modified", no_wrap=True)
    for entry in entries:
        size_kb = f"{int(entry['size_bytes']) / 1024:.1f}"
        table.add_row(
            str(entry["name"]),
            str(entry["title"]),
            str(entry["files"]),
            size_kb,
            str(entry["modified"]),
        )
    console.print(table)


@cache_app.command(name="clear")
def cache_clear() -> None:
    """Remove all cached media and perception entries."""
    settings = Reel2SkillSettings()
    cache = MediaCache(settings.cache_dir)
    cache_dir = cache.cache_dir

    if not cache_dir.exists():
        console.print(f"[yellow]Cache is already empty ({cache_dir}).[/yellow]")
        return

    if is_reparse_or_symlink(cache_dir):
        _print_error(
            "Security Blocked",
            f"Refusing to clear symlinked cache directory '{cache_dir}'.",
        )
        raise typer.Exit(code=2)

    removed = cache.clear()
    for child in list(cache_dir.iterdir()):
        if is_reparse_or_symlink(child) or child.is_file():
            child.unlink(missing_ok=True)
            removed += 1

    console.print(f"[green]Cleared {removed} cache entry(ies) from {cache_dir}.[/green]")


@app.command()
def mcp(
    transport: Annotated[
        str,
        typer.Option("--transport", "-t", help="MCP transport (stdio, sse, streamable-http)."),
    ] = "stdio",
) -> None:
    """Start the reel2skill MCP server."""
    allowed = ("stdio", "sse", "streamable-http")
    if transport not in allowed:
        _print_error(
            "Invalid Transport",
            f"Unsupported transport {transport!r}. Choose from: {', '.join(allowed)}.",
        )
        raise typer.Exit(code=1)

    server = create_mcp_server()
    server.run(transport=cast(Literal["stdio", "sse", "streamable-http"], transport))


def main() -> None:
    """CLI entry point for reel2skill."""
    app()
