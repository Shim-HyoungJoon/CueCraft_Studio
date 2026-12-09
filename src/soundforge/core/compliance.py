"""Commercial-release compliance and AI disclosure report generator."""

from __future__ import annotations

import json
from typing import Any, Literal

from soundforge.core.models import AudioBible, ProjectConfig, utc_now_iso
from soundforge.core.storage import StateStore


def build_compliance_data(
    store: StateStore,
    bible: AudioBible,
    config: ProjectConfig,
) -> dict[str, Any]:
    """Assemble structured provenance & licensing records for all currently exported assets."""
    exports = store.list_latest_exports()
    entries: list[dict[str, Any]] = []
    commercial_cleared_count = 0
    non_cleared_count = 0
    licenses_used: set[str] = set()
    models_used: set[str] = set()
    credits_by_key: dict[str, dict[str, Any]] = {}

    for exp in exports:
        version = store.get_version(exp.version_id)
        asset = store.get_asset(exp.asset_id)
        qa = store.get_latest_qa_report(version.id)
        if version.commercial_cleared:
            commercial_cleared_count += 1
        else:
            non_cleared_count += 1
        licenses_used.add(version.license_id)
        if version.model_id:
            models_used.add(version.model_id)

        # Collect instrument sample credits from version or its root ancestor (e.g. CC0 / CC BY 3.0)
        raw_credits = list(version.edit_params.get("instrument_credits") or [])
        if not raw_credits and version.parent_version_id:
            for anc in store.get_version_ancestors(version.id):
                anc_credits = anc.edit_params.get("instrument_credits")
                if anc_credits:
                    raw_credits = list(anc_credits)
                    break

        for cred in raw_credits:
            if not isinstance(cred, dict):
                continue
            dedup_key = (
                f"{cred.get('pack_id') or cred.get('source_type')}:{cred.get('attribution_text')}"
            )
            if dedup_key not in credits_by_key:
                credits_by_key[dedup_key] = {
                    **cred,
                    "used_in_assets": [exp.target_rel_path],
                }
            elif exp.target_rel_path not in credits_by_key[dedup_key]["used_in_assets"]:
                credits_by_key[dedup_key]["used_in_assets"].append(exp.target_rel_path)

        entries.append(
            {
                "target_rel_path": exp.target_rel_path,
                "asset_slug": asset.slug,
                "role": asset.role,
                "version_id": version.id,
                "sha256": exp.target_sha256,
                "provider_id": version.provider_id,
                "model_id": version.model_id,
                "license_id": version.license_id,
                "commercial_cleared": version.commercial_cleared,
                "terms_url": version.terms_url,
                "terms_checked_at": version.terms_checked_at,
                "prompt": version.prompt,
                "preset_id": exp.preset_id,
                "meta_preserved": exp.meta_preserved,
                "qa_verdict": qa.verdict if qa else None,
                "instrument_credits": raw_credits,
                "exported_at": exp.exported_at,
            }
        )

    sample_credits = sorted(
        credits_by_key.values(),
        key=lambda c: (
            0 if c.get("requires_attribution") else 1,
            str(c.get("attribution_text", "")),
        ),
    )
    attribution_required = [c for c in sample_credits if c.get("requires_attribution")]

    return {
        "generated_at": utc_now_iso(),
        "project_name": bible.project_name,
        "commercial_only_policy": config.commercial_only,
        "audio_bible_revision": bible.revision,
        "forbidden_prompt_rules": bible.forbidden_elements,
        "summary": {
            "total_exported_assets": len(entries),
            "commercial_cleared_count": commercial_cleared_count,
            "non_cleared_count": non_cleared_count,
            "all_commercial_cleared": non_cleared_count == 0,
            "licenses_used": sorted(licenses_used),
            "models_used": sorted(models_used),
            "attribution_required_count": len(attribution_required),
        },
        "sample_credits": sample_credits,
        "assets": entries,
    }


def render_compliance_report(
    store: StateStore,
    bible: AudioBible,
    config: ProjectConfig,
    *,
    fmt: Literal["md", "json"] = "md",
) -> str:
    """Render compliance provenance report as Markdown or JSON for Steam/publisher audits."""
    data = build_compliance_data(store, bible, config)
    if fmt == "json":
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"

    summary = data["summary"]
    lines: list[str] = [
        f"# SoundForge Commercial Compliance Report — {data['project_name']}",
        "",
        f"- **Generated At (UTC)**: `{data['generated_at']}`",
        f"- **Commercial-Only Policy**: `{data['commercial_only_policy']}`",
        f"- **Audio Bible Revision**: `r{data['audio_bible_revision']}`",
        f"- **Total Exported Assets**: `{summary['total_exported_assets']}`",
        f"- **Commercial Cleared**: `{summary['commercial_cleared_count']}` "
        f"(Non-cleared: `{summary['non_cleared_count']}`)",
        f"- **Licenses Used**: `{', '.join(summary['licenses_used']) or 'none'}`",
        f"- **Models Used**: `{', '.join(summary['models_used']) or 'none'}`",
        "",
        "## Exported Asset Provenance",
        "",
    ]

    if not data["assets"]:
        lines.append("_No exported assets recorded yet._")
    else:
        lines.extend(
            [
                (
                    "| Target Path | Version ID | Provider / Model | "
                    "License | Commercial | Exported At |"
                ),
                "| :--- | :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for item in data["assets"]:
            provider_model = item["provider_id"]
            if item["model_id"]:
                provider_model += f" / {item['model_id']}"
            cleared_badge = "YES" if item["commercial_cleared"] else "NO (REVIEW)"
            lines.append(
                f"| `{item['target_rel_path']}` | `{item['version_id']}` | "
                f"`{provider_model}` | `{item['license_id']}` | {cleared_badge} | "
                f"`{item['exported_at']}` |"
            )

    if data["sample_credits"]:
        lines.extend(
            [
                "",
                "## Sample Library & Synth Credits (CC0 / CC BY Attribution)",
                "",
                "| Source / Pack | License | Attribution Required | Credit Text | Used In |",
                "| :--- | :--- | :---: | :--- | :--- |",
            ]
        )
        for cred in data["sample_credits"]:
            src_label = cred.get("pack_id") or cred.get("source_type") or "builtin"
            req_badge = (
                "**YES (Include in Game Credits)**" if cred.get("requires_attribution") else "No"
            )
            used_str = ", ".join(f"`{p}`" for p in cred.get("used_in_assets", []))
            lines.append(
                f"| `{src_label}` | `{cred.get('license_id', 'MIT')}` | {req_badge} | "
                f"{cred.get('attribution_text', '')} | {used_str} |"
            )

    lines.extend(
        [
            "",
            "## Forbidden Prompt Guardrails (Audio Bible)",
            "",
            *[f"- {rule}" for rule in data["forbidden_prompt_rules"]],
            "",
        ]
    )
    return "\n".join(lines)
