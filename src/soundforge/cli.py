"""Typer + Rich CLI entrypoint for SoundForge Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from soundforge.core.doctor import run_diagnostics
from soundforge.core.env import load_dotenv_file
from soundforge.core.exporter import ExportError
from soundforge.core.generation import PromptGuardrailError
from soundforge.core.models import ProcessOptions
from soundforge.core.project import ProjectNotInitializedError
from soundforge.core.service import SoundForgeService
from soundforge.core.storage import BudgetExceededError, IdempotencyConflictError
from soundforge.providers.base import CommercialPolicyError

app = typer.Typer(
    name="soundforge",
    help="Commercial-safe game sound asset generation, DSP QA, and Unity-safe export toolkit.",
    no_args_is_help=True,
)
load_dotenv_file()
bible_app = typer.Typer(help="Manage project Audio Bible (.sound-agent/audio-bible.yaml).")
app.add_typer(bible_app, name="bible")
prefs_app = typer.Typer(
    help="Inspect, toggle, promote, reset, or Hub-sync learned sound preferences."
)
app.add_typer(prefs_app, name="prefs")
profile_app = typer.Typer(
    help="Auto-analyze or view the game project's inferred genre, setting, and art style profile."
)
app.add_typer(profile_app, name="profile")

console = Console()


def _parse_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _print_qa(qa) -> None:
    color = {"pass": "green", "needs_review": "yellow", "blocked": "red"}[qa.verdict]
    console.print(f"[bold {color}]QA Verdict: {qa.verdict.upper()}[/] (version: {qa.version_id})")
    console.print(
        f"  decode_verified={qa.decode_verified} | peak_dbfs={qa.peak_dbfs} | "
        f"true_peak_dbtp={qa.true_peak_dbtp} | lufs_i={qa.lufs_i} | crest_db={qa.crest_factor_db}"
    )
    console.print(
        f"  leading_silence_ms={qa.leading_silence_ms} | "
        f"loop_seam_diff_db={qa.loop_seam_diff_db} | "
        f"clipping_suspected={qa.clipping_suspected} | "
        f"inherited_clipping_warning={qa.inherited_clipping_warning}"
    )
    if qa.band_energy_db:
        bands = " ".join(f"{k}:{v:.1f}dB" for k, v in qa.band_energy_db.items())
        console.print(f"  spectral_bands=[{bands}]")
    for warning in qa.warnings:
        console.print(f"  [yellow]! {warning}[/]")


@app.command()
def doctor() -> None:
    """Check Python, FFmpeg/ffprobe, dependencies, HF_TOKEN, and GPU availability."""
    checks = run_diagnostics()
    table = Table(title="SoundForge Environment Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Required")
    table.add_column("Details")

    failed_required = False
    for chk in checks:
        status = (
            "[green]OK[/]" if chk.ok else ("[red]FAIL[/]" if chk.required else "[yellow]WARN[/]")
        )
        if chk.required and not chk.ok:
            failed_required = True
        table.add_row(chk.name, status, "Yes" if chk.required else "Optional", chk.detail)

    console.print(table)
    if failed_required:
        raise typer.Exit(code=1)


@app.command()
def init(
    path: Path = typer.Argument(Path("."), help="Game project root directory."),
    project_name: str | None = typer.Option(None, "--name", help="Project name."),
    genre: str = typer.Option("", "--genre", help="Game genre (e.g. Dark Fantasy Action RPG)."),
    output_dir: str = typer.Option("Assets/Audio", "--output-dir", help="Relative export folder."),
    preset: str = typer.Option("unity_3d_sfx", "--preset", help="Default audio preset."),
    commercial_only: bool = typer.Option(
        True, "--commercial-only/--allow-non-commercial", help="Block non-commercial models."
    ),
) -> None:
    """Initialize `.sound-agent/`, SQLite ledger, YAML configs, and `.gitignore`."""
    try:
        result = SoundForgeService.init_project(
            path,
            project_name=project_name,
            genre=genre,
            output_dir=output_dir,
            default_preset=preset,
            commercial_only=commercial_only,
        )
    except KeyError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Initialized SoundForge project at[/] {result['project_root']}")
    console.print(f"  Audio Bible : {result['agent_dir']}/audio-bible.yaml")
    console.print(f"  State Ledger: {result['agent_dir']}/state.sqlite")
    console.print(
        f"  .gitignore  : {'updated' if result['gitignore_updated'] else 'already configured'}"
    )


@bible_app.command("show")
def bible_show(
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Show the current Audio Bible."""
    try:
        svc = SoundForgeService.open(project)
        bible = svc.get_audio_bible()
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(bible.model_dump_json(indent=2))


@bible_app.command("update")
def bible_update(
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
    genre: str | None = typer.Option(None, "--genre", help="Game genre."),
    tone: str | None = typer.Option(None, "--tone", help="Comma-separated tone keywords."),
    materials: str | None = typer.Option(
        None, "--materials", help="Comma-separated materials/instruments."
    ),
    attack_reverb: str | None = typer.Option(
        None, "--attack-reverb", help="Attack and reverb design guidance."
    ),
    forbidden: str | None = typer.Option(
        None, "--forbidden", help="Comma-separated forbidden prompt elements."
    ),
    output_dir: str | None = typer.Option(None, "--output-dir", help="Default export directory."),
    preset: str | None = typer.Option(None, "--preset", help="Default preset ID."),
) -> None:
    """Update Audio Bible fields and bump revision."""
    try:
        svc = SoundForgeService.open(project)
        bible = svc.update_audio_bible(
            genre=genre,
            tone_keywords=_parse_csv(tone),
            materials_and_instruments=_parse_csv(materials),
            attack_and_reverb_notes=attack_reverb,
            forbidden_elements=_parse_csv(forbidden),
            default_output_dir=output_dir,
            default_preset=preset,
        )
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Updated Audio Bible to revision r{bible.revision}[/]")


@app.command()
def ingest(
    file: Path = typer.Argument(..., help="Path to source audio file (copied verbatim as raw)."),
    set_slug: str = typer.Option(..., "--set", help="Sound set slug (e.g. sword_hit)."),
    asset_slug: str = typer.Option(..., "--asset", help="Asset slug (e.g. sword_hit_01)."),
    role: str | None = typer.Option(
        None, "--role", help="Audio role (sfx_3d/sfx_2d/bgm/ambience)."
    ),
    preset: str | None = typer.Option(None, "--preset", help="Target preset ID."),
    default_rel_path: str | None = typer.Option(
        None, "--default-path", help="Default relative export path inside output_dir."
    ),
    prompt: str | None = typer.Option(None, "--prompt", help="Optional prompt metadata."),
    license_id: str = typer.Option("user_provided", "--license", help="License identifier."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Ingest a local WAV/audio file into the workspace as an immutable raw version + QA."""
    try:
        svc = SoundForgeService.open(project)
        ver, qa_rep = svc.ingest_audio(
            file,
            set_slug=set_slug,
            asset_slug=asset_slug,
            role=role,
            preset_id=preset,
            default_rel_path=default_rel_path,
            prompt=prompt,
            license_id=license_id,
        )
    except (
        ProjectNotInitializedError,
        FileNotFoundError,
        KeyError,
        ValueError,
        CommercialPolicyError,
    ) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Ingested[/] {ver.id} ({ver.codec}, {ver.channels}ch, "
        f"{ver.sample_rate}Hz, {ver.duration_ms}ms)"
    )
    _print_qa(qa_rep)


@app.command()
def qa(
    version_id: str = typer.Argument(..., help="Version ID (e.g. sword_hit_02@v1)."),
    preset: str | None = typer.Option(None, "--preset", help="Preset ID to check against."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Inspect an existing version and print its verified QA report."""
    try:
        svc = SoundForgeService.open(project)
        report = svc.inspect_qa(version_id, preset_id=preset)
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    _print_qa(report)


@app.command()
def process(
    version_id: str = typer.Argument(..., help="Parent version ID (e.g. sword_hit_02@v1)."),
    start_ms: float | None = typer.Option(None, "--start-ms", help="Trim start in milliseconds."),
    end_ms: float | None = typer.Option(None, "--end-ms", help="Trim end in milliseconds."),
    fade_in_ms: float | None = typer.Option(None, "--fade-in-ms", help="Fade-in duration (ms)."),
    fade_out_ms: float | None = typer.Option(None, "--fade-out-ms", help="Fade-out duration (ms)."),
    gain_db: float | None = typer.Option(None, "--gain-db", help="Explicit gain adjustment (dB)."),
    attenuate_peak: bool = typer.Option(
        False,
        "--attenuate-peak",
        help="Lower gain only if sample peak exceeds preset ceiling (never boosts quiet sounds).",
    ),
    loop_crossfade_ms: float | None = typer.Option(
        None,
        "--loop-crossfade-ms",
        help="Equal-power tail-to-head crossfade duration (ms) for seamless BGM/ambience looping.",
    ),
    target_lufs: float | None = typer.Option(
        None,
        "--target-lufs",
        help="Target integrated loudness in LUFS (e.g. -14 for BGM, -20 for ambience).",
    ),
    use_loudnorm: bool = typer.Option(
        False,
        "--loudnorm/--linear-lufs",
        help="Use FFmpeg 2-pass linear EBU R128 loudnorm when --target-lufs is set.",
    ),
    true_peak_limit_dbtp: float | None = typer.Option(
        None,
        "--true-peak-limit",
        help="Apply 4x oversampled delay-compensated True-Peak limiter (e.g. -1.0 dBTP).",
    ),
    highpass_hz: float | None = typer.Option(
        None, "--highpass-hz", help="High-pass filter cutoff frequency in Hz (e.g. 60)."
    ),
    lowpass_hz: float | None = typer.Option(
        None, "--lowpass-hz", help="Low-pass filter cutoff frequency in Hz."
    ),
    eq_low_db: float | None = typer.Option(
        None, "--eq-low-db", help="Low-shelf EQ gain in dB at 120 Hz (-12 to +12)."
    ),
    eq_mid_db: float | None = typer.Option(
        None, "--eq-mid-db", help="Mid-peaking EQ gain in dB at 1.2 kHz (-12 to +12)."
    ),
    eq_high_db: float | None = typer.Option(
        None, "--eq-high-db", help="High-shelf EQ gain in dB at 4.8 kHz (-12 to +12)."
    ),
    room_size: float | None = typer.Option(
        None, "--room-size", help="Algorithmic room reverb size (0.05-0.98)."
    ),
    room_mix: float | None = typer.Option(
        None, "--room-mix", help="Algorithmic room reverb wet mix (0.0-0.85)."
    ),
    preset: str | None = typer.Option(None, "--preset", help="Convert to target preset spec."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Create a non-destructive derived child version via local DSP processing."""
    options = ProcessOptions(
        start_ms=start_ms,
        end_ms=end_ms,
        fade_in_ms=fade_in_ms,
        fade_out_ms=fade_out_ms,
        gain_db=gain_db,
        attenuate_peak_to_preset=attenuate_peak,
        loop_crossfade_ms=loop_crossfade_ms,
        target_lufs=target_lufs,
        use_loudnorm=use_loudnorm,
        true_peak_limit_dbtp=true_peak_limit_dbtp,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        eq_low_db=eq_low_db,
        eq_mid_db=eq_mid_db,
        eq_high_db=eq_high_db,
        room_size=room_size,
        room_mix=room_mix,
        preset_id=preset,
    )
    try:
        svc = SoundForgeService.open(project)
        ver, qa_rep = svc.process_audio(version_id, options)
    except (ProjectNotInitializedError, KeyError, ValueError, RuntimeError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Created derived version[/] {ver.id} (parent={ver.parent_version_id}, "
        f"{ver.codec}, {ver.channels}ch, {ver.sample_rate}Hz, {ver.duration_ms}ms, "
        f"review={ver.review_status})"
    )
    _print_qa(qa_rep)


@app.command()
def versions(
    set_slug: str | None = typer.Option(None, "--set", help="Filter by set slug."),
    asset_slug: str | None = typer.Option(None, "--asset", help="Filter by asset slug."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """List sets, assets, parent-child version trees, QA verdicts, and export state."""
    try:
        svc = SoundForgeService.open(project)
        tree = svc.list_versions(set_slug=set_slug, asset_slug=asset_slug)
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print(json.dumps(tree, ensure_ascii=False, indent=2))
        return

    table = Table(title="SoundForge Versions")
    table.add_column("Set")
    table.add_column("Asset")
    table.add_column("Version", style="cyan")
    table.add_column("Parent")
    table.add_column("Spec")
    table.add_column("QA")
    table.add_column("Review")
    table.add_column("Exports")

    for s in tree["sets"]:
        for a in s["assets"]:
            for v in a["versions"]:
                qa_verdict = v["qa"]["verdict"] if v["qa"] else "-"
                exp_paths = ", ".join(e["target_rel_path"] for e in v["exports"]) or "-"
                spec = f"{v['channels']}ch {v['sample_rate']}Hz {v['duration_ms']}ms"
                table.add_row(
                    s["slug"],
                    a["slug"],
                    v["id"],
                    v["parent_version_id"] or "-",
                    spec,
                    qa_verdict,
                    v["review_status"],
                    exp_paths,
                )
    console.print(table)


@app.command()
def review(
    version_id: str = typer.Argument(..., help="Version ID to approve or reject."),
    approve: bool = typer.Option(False, "--approve", help="Approve version for export."),
    reject: bool = typer.Option(False, "--reject", help="Reject version."),
    note: str = typer.Option("", "--note", help="Optional review note."),
    tags: str | None = typer.Option(
        None,
        "--tags",
        help="Comma-separated feedback tags (e.g. too_synthetic,tail_too_long or great_texture).",
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Explicitly approve or reject a specific version (never inherited by child versions)."""
    if approve == reject:
        console.print("[red]Error:[/] Specify exactly one of --approve or --reject.")
        raise typer.Exit(code=1)
    try:
        svc = SoundForgeService.open(project)
        ver, qa_rep, learning = svc.review_version_with_learning(
            version_id, approve=approve, note=note, tags=_parse_csv(tags)
        )
    except (ProjectNotInitializedError, KeyError, ValueError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Recorded review:[/] {ver.id} -> [bold]{ver.review_status}[/]")
    if learning.get("created_pair_ids"):
        console.print(
            f"  [cyan]Captured {len(learning['created_pair_ids'])} preference pair(s)[/] "
            f"(active learned rules: {learning['active_rule_count']})"
        )
    if qa_rep and qa_rep.warnings:
        console.print("[yellow]Active QA warnings recorded at review time:[/]")
        for w in qa_rep.warnings:
            console.print(f"  - {w}")


@app.command("export")
def export_cmd(
    version_id: str = typer.Argument(..., help="Approved version ID to export."),
    to: str | None = typer.Option(None, "--to", help="Relative path inside project output_dir."),
    preset: str | None = typer.Option(None, "--preset", help="Preset ID for verification."),
    force: bool = typer.Option(
        False, "--force", help="Overwrite untracked or externally modified target files."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Atomically export an approved version into the game project while preserving Unity .meta."""
    try:
        svc = SoundForgeService.open(project)
        rec = svc.export_asset(version_id, target_rel_path=to, preset_id=preset, force=force)
    except (ProjectNotInitializedError, KeyError, ExportError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Exported[/] {rec.version_id} -> {rec.target_rel_path} "
        f"(sha256={rec.target_sha256[:12]}, unity_meta_preserved={rec.meta_preserved})"
    )


@app.command("compliance-report")
def compliance_report(
    fmt: Literal["md", "json"] = typer.Option("md", "--format", help="Output format (md or json)."),
    out: Path | None = typer.Option(None, "--out", help="Optional file path to write report."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Generate a commercial licensing & provenance audit report for exported assets."""
    try:
        svc = SoundForgeService.open(project)
        content = svc.export_compliance_report(fmt=fmt, out_path=out)
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    if out is not None:
        console.print(f"[green]Compliance report written to[/] {out}")
    else:
        console.print(content)


@app.command("adoption-log")
def adoption_log(
    version_id: str | None = typer.Option(None, "--version", help="Adopted version ID."),
    asset_slug: str | None = typer.Option(None, "--asset", help="Asset slug."),
    set_slug: str | None = typer.Option(None, "--set", help="Set slug."),
    adopted: bool = typer.Option(True, "--adopted/--not-adopted", help="Adopted in game scene?"),
    retained_7d: bool | None = typer.Option(
        None, "--retained-7d/--dropped-7d", help="Still retained after 7 days / next playtest?"
    ),
    work_seconds: int | None = typer.Option(
        None, "--work-seconds", help="Elapsed work time (sec)."
    ),
    notes: str = typer.Option("", "--notes", help="Observation notes."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Record in-game scene adoption and 7-day retention validation metrics."""
    try:
        svc = SoundForgeService.open(project)
        rec = svc.record_adoption(
            set_slug=set_slug,
            asset_slug=asset_slug,
            version_id=version_id,
            adopted_in_scene=adopted,
            retained_7d=retained_7d,
            work_seconds=work_seconds,
            notes=notes,
        )
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Recorded adoption log[/] {rec.id} "
        f"(adopted={rec.adopted_in_scene}, retained_7d={rec.retained_7d})"
    )


@app.command("generate-sfx")
def generate_sfx_cmd(
    prompt: str = typer.Argument(..., help="Natural language SFX description."),
    set_slug: str | None = typer.Option(
        None, "--set", help="Set slug (auto-generated if omitted)."
    ),
    count: int = typer.Option(3, "--count", min=1, max=10, help="Number of candidates (1-10)."),
    duration: float = typer.Option(1.5, "--duration", help="Duration in seconds."),
    preset: str | None = typer.Option(None, "--preset", help="Delivery preset ID."),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Provider key (stable_audio_open_small).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation prompt."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Estimate cost and generate SFX candidates via the configured worker or API."""
    try:
        svc = SoundForgeService.open(project)
        quote = svc.estimate_sfx(
            prompt=prompt,
            set_slug=set_slug,
            count=count,
            duration_sec=duration,
            preset_id=preset,
            provider_override=provider,
        )
    except (
        ProjectNotInitializedError,
        PromptGuardrailError,
        CommercialPolicyError,
        KeyError,
        ValueError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold cyan]Quote Ready:[/] {quote['quote_id']}")
    console.print(f"  Model / License : {quote['model_id']} ({quote['license_id']})")
    console.print(
        f"  Candidates      : {quote['candidate_count']} (max calls: {quote['max_calls']})"
    )
    console.print(f"  Estimated Max   : ${quote['estimated_max_usd']:.4f} USD")
    console.print(f"  Compiled Prompt : {quote['compiled_prompt']}")
    for warn in quote["warnings"]:
        console.print(f"  [yellow]! {warn}[/]")

    if not yes:
        confirmed = typer.confirm("Proceed with generation?", default=True)
        if not confirmed:
            console.print("[yellow]Generation cancelled.[/]")
            raise typer.Exit(code=0)

    try:
        job = svc.generate_sfx(quote_id=quote["quote_id"])
    except (
        BudgetExceededError,
        IdempotencyConflictError,
        CommercialPolicyError,
        ConnectionError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Generation failed:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Job {job.id} finished:[/] status={job.status} | "
        f"succeeded={job.result.get('succeeded_count', 0)} | "
        f"unknown_billing={job.result.get('unknown_billing_count', 0)}"
    )
    for cand in job.result.get("candidates", []):
        console.print(
            f"  - {cand['asset_slug']}: status={cand['status']} | "
            f"raw={cand.get('raw_version_id')} | derived={cand.get('derived_version_id')} | "
            f"qa={cand.get('qa_verdict')}"
        )


@app.command("job")
def job_cmd(
    job_id: str = typer.Argument(..., help="Job ID or Quote ID."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Inspect a generation job's candidate results and billing state."""
    try:
        job = SoundForgeService.open(project).get_job(job_id)
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(job.model_dump_json(indent=2))


@app.command("ui")
def ui_cmd(
    project: Path = typer.Argument(
        Path("."),
        help="Game project folder (auto-initializes .sound-agent/ if needed).",
    ),
    port: int = typer.Option(8200, "--port", help="Web Studio loopback port."),
    with_worker: bool = typer.Option(
        True,
        "--with-worker/--no-worker",
        help="Also start local HTTP generation worker on 127.0.0.1.",
    ),
    worker_port: int = typer.Option(8100, "--worker-port", help="Local worker loopback port."),
    open_browser: bool = typer.Option(
        True, "--browser/--no-browser", help="Automatically open default web browser."
    ),
) -> None:
    """Launch the Suno/ElevenLabs-style Local Web Studio in your browser."""
    from soundforge.web.launcher import launch_studio

    console.print(f"[bold green]Starting CueCraft Studio[/] on http://127.0.0.1:{port}")
    if with_worker:
        console.print(f"  Embedded local worker: http://127.0.0.1:{worker_port}")
    console.print(f"  Project folder       : {project.resolve()}")
    console.print("  Press Ctrl+C to stop.")
    launch_studio(
        project,
        port=port,
        with_worker=with_worker,
        worker_port=worker_port,
        open_browser=open_browser,
        blocking=True,
    )


@app.command("worker")
def worker_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (0.0.0.0 for LAN sharing)."),
    port: int = typer.Option(8100, "--port", help="HTTP port."),
) -> None:
    """Run the standalone HTTP Generation Worker (local PC or LAN GPU host)."""
    import uvicorn

    from soundforge.worker.server import app as worker_app

    console.print(f"[bold cyan]Starting CueCraft Generation Worker[/] on http://{host}:{port}")
    uvicorn.run(worker_app, host=host, port=port)


@app.command("hub")
def hub_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (0.0.0.0 for LAN/Cloud)."),
    port: int = typer.Option(8300, "--port", help="HTTP port."),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="SQLite ledger path for Hub telemetry (default: ~/.soundforge/hub.sqlite).",
    ),
    min_contributors: int = typer.Option(
        5,
        "--min-contributors",
        min=1,
        help="Minimum distinct anonymous contributors before promoting global rules.",
    ),
) -> None:
    """Run the SoundForge Global Preference Hub server for collective sound intelligence."""
    import uvicorn

    from soundforge.hub.server import create_hub_app

    eff_db = db or (Path.home() / ".soundforge" / "hub.sqlite")
    hub_app = create_hub_app(
        eff_db,
        min_unique_contributors=min_contributors,
        auto_rebuild_on_ingest=True,
    )
    console.print(
        f"[bold cyan]Starting CueCraft Global Preference Hub[/] on http://{host}:{port} "
        f"(db={eff_db}, min_contributors={min_contributors})"
    )
    uvicorn.run(hub_app, host=host, port=port)


@app.command("hub-merge")
def hub_merge_cmd(
    sources: list[Path] = typer.Argument(
        ...,
        help="Files or folders to merge (*.json telemetry bundles, state.sqlite, or hub.sqlite).",
    ),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="Target Hub SQLite path (default: ~/.soundforge/hub.sqlite; ignored with --hub-url).",
    ),
    hub_url: str | None = typer.Option(
        None,
        "--hub-url",
        help="Push merged events directly to a running Hub HTTP URL instead of local SQLite.",
    ),
    min_contributors: int = typer.Option(
        2,
        "--min-contributors",
        min=1,
        help="Minimum distinct anonymous contributors when rebuilding snapshot (default: 2).",
    ),
    export_priors: Path | None = typer.Option(
        None,
        "--export-priors",
        help="Optional output path to save the built Global Priors JSON for offline sharing.",
    ),
    no_rebuild: bool = typer.Option(
        False,
        "--no-rebuild",
        help="Skip rebuilding the Global Priors snapshot after merging into local SQLite.",
    ),
) -> None:
    """Merge teammate telemetry files (.json / state.sqlite / hub.sqlite) or push to a Hub."""
    from soundforge.hub.importer import merge_telemetry_into_hub, push_telemetry_to_hub

    try:
        if hub_url:
            res = push_telemetry_to_hub(sources, hub_url=hub_url)
            console.print(
                f"[green]Pushed telemetry to {res['hub_url']}[/] | "
                f"files={len(res['processed_files'])} | "
                f"contributors={res['contributors_in_sources']} | "
                f"accepted={res['accepted']} | duplicates={res['duplicates']}"
            )
            if res["errors"]:
                for err in res["errors"]:
                    console.print(f"  [yellow]Warning:[/] {err}")
            return

        eff_db = db or (Path.home() / ".soundforge" / "hub.sqlite")
        res = merge_telemetry_into_hub(
            sources,
            target_db=eff_db,
            min_unique_contributors=min_contributors,
            rebuild_snapshot=not no_rebuild,
            export_priors_path=export_priors,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Merged into {res['target_db']}[/] | "
        f"files={len(res['processed_files'])} (skipped={len(res['skipped_files'])}) | "
        f"accepted={res['accepted']} | duplicates={res['duplicates']} | "
        f"total_contributors={res['db_total_contributors']} | total_events={res['db_total_events']}"
    )
    snap = res.get("snapshot")
    if snap:
        console.print(
            f"  [cyan]Snapshot {snap['snapshot_version']}[/] | "
            f"rules={snap['rules_count']} | style_buckets={snap['style_buckets_count']}"
        )
        if snap.get("exported_priors_path"):
            console.print(f"  [cyan]Saved offline priors JSON:[/] {snap['exported_priors_path']}")


@app.command("mcp")
def mcp_cmd(
    project: Path | None = typer.Option(None, "--project", help="Default game project root."),
) -> None:
    """Run the SoundForge MCP server over stdio for Antigravity / Claude Code / Cursor."""
    from soundforge.mcp_server.server import create_mcp_server

    server = create_mcp_server(default_project=project)
    server.run(transport="stdio")


@app.command("generate-bgm")
def generate_bgm_cmd(
    prompt: str = typer.Argument(..., help="Natural language BGM/ambience description."),
    set_slug: str | None = typer.Option(None, "--set", help="Set slug."),
    count: int = typer.Option(1, "--count", min=1, max=5, help="Number of candidates (1-5)."),
    duration: float = typer.Option(16.0, "--duration", help="Duration in seconds."),
    bpm: int | None = typer.Option(None, "--bpm", help="Optional target BPM (40-240)."),
    loop_crossfade_ms: float | None = typer.Option(
        1000.0, "--loop-crossfade-ms", help="Seamless loop crossfade in ms (0 to disable)."
    ),
    preset: str = typer.Option("bgm_loop", "--preset", help="Preset ID (bgm_loop/ambience_loop)."),
    provider: str | None = typer.Option(
        None, "--provider", help="Provider key (ace_step_1_5)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Estimate and generate loopable BGM via ACE-Step 1.5 AI worker."""
    try:
        svc = SoundForgeService.open(project)
        quote = svc.estimate_bgm(
            prompt=prompt,
            set_slug=set_slug,
            count=count,
            duration_sec=duration,
            bpm=bpm,
            loop_crossfade_ms=loop_crossfade_ms,
            preset_id=preset,
            provider_override=provider,
        )
    except (
        ProjectNotInitializedError,
        PromptGuardrailError,
        CommercialPolicyError,
        KeyError,
        ValueError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold cyan]BGM Quote Ready:[/] {quote['quote_id']}")
    console.print(f"  Model / License : {quote['model_id']} ({quote['license_id']})")
    console.print(
        f"  Duration / BPM  : {quote['duration_sec']}s / {quote['bpm'] or 'auto'} | "
        f"loop_crossfade={quote['loop_crossfade_ms']}ms"
    )
    console.print(f"  Estimated Max   : ${quote['estimated_max_usd']:.4f} USD")

    if not yes and not typer.confirm("Proceed with BGM generation?", default=True):
        console.print("[yellow]Generation cancelled.[/]")
        raise typer.Exit(code=0)

    try:
        job = svc.generate_bgm(quote_id=quote["quote_id"])
    except (
        BudgetExceededError,
        IdempotencyConflictError,
        CommercialPolicyError,
        ConnectionError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Generation failed:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]BGM Job {job.id} finished:[/] status={job.status} | "
        f"succeeded={job.result.get('succeeded_count', 0)}"
    )
    for cand in job.result.get("candidates", []):
        console.print(
            f"  - {cand['asset_slug']}: status={cand['status']} | "
            f"raw={cand.get('raw_version_id')} | derived={cand.get('derived_version_id')} | "
            f"qa={cand.get('qa_verdict')}"
        )


@app.command("worker-config")
def worker_config_cmd(
    mode: Literal["local", "remote", "api"] | None = typer.Option(
        None, "--mode", help="Worker mode (local | remote | api)."
    ),
    worker_url: str | None = typer.Option(
        None, "--url", help="Worker HTTP URL (e.g. https://...modal.run)."
    ),
    sfx_provider: str | None = typer.Option(None, "--sfx-provider", help="Default SFX provider."),
    bgm_provider: str | None = typer.Option(None, "--bgm-provider", help="Default BGM provider."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """View or update project worker routing (switch between local PC, LAN GPU, and Modal)."""
    try:
        svc = SoundForgeService.open(project)
        if any(x is not None for x in (mode, worker_url, sfx_provider, bgm_provider)):
            cfg = svc.update_worker_config(
                mode=mode,
                worker_url=worker_url,
                sfx_provider=sfx_provider,
                bgm_provider=bgm_provider,
            )
            console.print("[green]Updated worker configuration.[/]")
        else:
            cfg = svc.get_config()
    except (ProjectNotInitializedError, ValueError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print_json(cfg.worker.model_dump_json(indent=2))


@app.command("spectrogram")
def spectrogram_cmd(
    version_id: str = typer.Argument(..., help="Version ID (e.g. boss_theme_01@v2)."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Render a log-scale spectrogram PNG and print 6-band spectral QA metrics."""
    try:
        res = SoundForgeService.open(project).render_spectrogram(version_id)
    except (ProjectNotInitializedError, KeyError, RuntimeError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Spectrogram saved:[/] {res['spectrogram_path']}")
    console.print(
        f"  peak={res['peak_dbfs']} dBFS | true_peak={res['true_peak_dbtp']} dBTP | "
        f"lufs={res['lufs_i']} | crest={res['crest_factor_db']} dB"
    )
    if res["band_energy_db"]:
        bands = " | ".join(f"{k}={v:.1f}dB" for k, v in res["band_energy_db"].items())
        console.print(f"  bands: {bands}")


@prefs_app.command("show")
def prefs_show(
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Show the current project preference profile (.sound-agent/preferences.yaml)."""
    try:
        svc = SoundForgeService.open(project)
        payload = {
            "preferences": svc.get_preferences().model_dump(mode="json"),
            "hub": svc.get_config().hub.model_dump(mode="json"),
            "pending_sync_count": svc.store.count_pending_sync_events(),
        }
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps(payload, ensure_ascii=False, indent=2))


@prefs_app.command("toggle")
def prefs_toggle(
    rule_id: str = typer.Argument(..., help="Learned rule ID to toggle."),
    enable: bool = typer.Option(True, "--enable/--disable", help="Enable or disable rule."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Enable or disable a learned preference rule."""
    try:
        svc = SoundForgeService.open(project)
        prof = svc.toggle_preference_rule(rule_id, enabled=enable)
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Rule {rule_id}[/] -> {'enabled' if enable else 'disabled'} "
        f"(active={sum(1 for r in prof.learned_rules if r.enabled)})"
    )


@prefs_app.command("promote")
def prefs_promote(
    rule_id: str = typer.Argument(..., help="Learned rule ID to promote into Audio Bible."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Promote a learned preference rule into `.sound-agent/audio-bible.yaml`."""
    try:
        res = SoundForgeService.open(project).promote_preference_rule_to_bible(rule_id)
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Promoted[/] {rule_id} -> Audio Bible r{res['audio_bible']['revision']}")


@prefs_app.command("reset")
def prefs_reset(
    clear_history: bool = typer.Option(
        False, "--clear-history", help="Also invalidate stored preference pairs and edit habits."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Reset active learned preference rules."""
    try:
        SoundForgeService.open(project).reset_preferences(clear_history=clear_history)
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print("[green]Preference profile reset.[/]")


@prefs_app.command("sync")
def prefs_sync(
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Push anonymized outbox events to Global Preference Hub and pull latest global priors."""
    try:
        res = SoundForgeService.open(project).sync_hub()
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps(res, ensure_ascii=False, indent=2))


@prefs_app.command("anchor")
def prefs_anchor(
    version_id: str = typer.Argument(..., help="Version ID to pin or unpin as texture anchor."),
    remove: bool = typer.Option(False, "--remove", help="Remove anchor instead of pinning."),
    note: str = typer.Option("", "--note", help="Optional anchor note."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Pin or unpin a golden reference audio anchor for Step 3 texture similarity ranking."""
    try:
        svc = SoundForgeService.open(project)
        if remove:
            removed = svc.remove_reference_anchor(version_id)
            console.print(f"[green]Anchor removed={removed}[/] ({version_id})")
        else:
            anc = svc.add_reference_anchor(version_id, note=note)
            console.print(
                f"[green]Pinned reference anchor[/] {anc.version_id} "
                f"({anc.modality}/{anc.sound_category})"
            )
    except (ProjectNotInitializedError, KeyError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc


@prefs_app.command("export-telemetry")
def prefs_export_telemetry(
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Output JSON file path (default: ./soundforge_telemetry_<hash>.json).",
    ),
    pending_only: bool = typer.Option(
        False,
        "--pending-only",
        help="Export only unsynced events instead of all accumulated anonymized events.",
    ),
    stdout: bool = typer.Option(
        False, "--stdout", help="Print JSON bundle to stdout instead of writing a file."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Export anonymized feedback/preference telemetry to a portable JSON file for Hub merging."""
    try:
        svc = SoundForgeService.open(project)
        if stdout:
            bundle = svc.export_telemetry_bundle(include_synced=not pending_only)
            console.print_json(json.dumps(bundle, ensure_ascii=False, indent=2))
            return

        if out is None:
            preview = svc.export_telemetry_bundle(include_synced=not pending_only)
            out = Path(f"soundforge_telemetry_{preview['install_hash'][:8]}.json")
        bundle = svc.export_telemetry_bundle(include_synced=not pending_only, out_path=out)
    except (ProjectNotInitializedError, OSError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Exported {bundle['event_count']} anonymized event(s)[/] "
        f"(contributor={bundle['install_hash'][:8]}) -> {out.resolve()}"
    )


@prefs_app.command("import-priors")
def prefs_import_priors(
    priors_file: Path = typer.Argument(
        ..., help="Path to an offline-exported Global Priors JSON snapshot (priors_latest.json)."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Install a merged Global Priors JSON snapshot offline and apply it to this project."""
    try:
        res = SoundForgeService.open(project).import_global_priors(priors_file)
    except (ProjectNotInitializedError, ValueError, OSError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Installed Global Priors {res['snapshot_version']}[/] "
        f"(contributors={res['total_contributors']}, rules={res['rule_count']}) "
        f"-> {res['saved_path']}"
    )


@prefs_app.command("export-dpo")
def prefs_export_dpo(
    out: Path | None = typer.Option(None, "--out", help="Output JSONL file path."),
    modality: Literal["sfx", "bgm", "ambience"] | None = typer.Option(
        None, "--modality", help="Optional modality filter."
    ),
    explicit_only: bool = typer.Option(
        False, "--explicit-only", help="Exclude implicit_sibling pairs."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Export active preference pairs as Step 4 DPO/LoRA training JSONL."""
    try:
        res = SoundForgeService.open(project).export_preference_dataset(
            out_path=out,
            modality=modality,
            include_implicit=not explicit_only,
        )
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    if out is not None:
        console.print(
            f"[green]Exported {res['exported_pairs']} DPO pair(s)[/] -> {res['out_path']}"
        )
    else:
        console.print(res["content"] or "")


@profile_app.command("analyze")
def profile_analyze(
    desc: str = typer.Option("", "--desc", help="Optional short game description."),
    apply_bible: bool = typer.Option(
        False, "--apply-bible", help="Apply inferred suggestions directly to Audio Bible."
    ),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Scan the game project folder, docs, and audio to infer genre, setting, and art style."""
    try:
        prof = SoundForgeService.open(project).analyze_game_profile(
            user_description=desc, apply_to_bible=apply_bible
        )
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(prof.model_dump_json(indent=2))


@profile_app.command("show")
def profile_show(
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Show the saved GameProfile (.sound-agent/game-profile.yaml)."""
    try:
        prof = SoundForgeService.open(project).get_game_profile()
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    if prof is None:
        console.print("[yellow]No GameProfile saved yet. Run 'soundforge profile analyze'.[/]")
        return
    console.print_json(prof.model_dump_json(indent=2))


@app.command("recommend")
def recommend_cmd(
    prompt: str = typer.Argument(..., help="Scene or sound description to plan for."),
    modality: Literal["sfx", "bgm", "ambience"] = typer.Option(
        "bgm", "--modality", help="Audio modality (sfx | bgm | ambience)."
    ),
    cc0_only: bool = typer.Option(False, "--cc0-only", help="Restrict sample packs to CC0 only."),
    project: Path | None = typer.Option(None, "--project", help="Project root path."),
) -> None:
    """Recommend tailored instruments, CC0/CC BY sample packs, engine, and mixing profile."""
    try:
        rec = SoundForgeService.open(project).recommend_sound_plan(
            scene_or_prompt=prompt,
            modality=modality,
            allow_cc_by=not cc0_only,
        )
    except ProjectNotInitializedError as exc:
        console.print(f"[red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc
    console.print_json(rec.model_dump_json(indent=2))
