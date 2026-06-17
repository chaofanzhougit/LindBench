"""Dry-run certificates — the §5.2.5 pre-flight gate, enforced by code.

A GPU session may not start unless the exact manifest completed a CPU
dry-run in the same commit. `run_manifest.py --dry-run` writes a certificate
bound to (manifest hash, git commit, clean tree); `session.py` refuses to
provision unless a passing certificate matches the manifest and HEAD.

Certificates are gate artifacts, not measurements: re-running a dry-run at
the same (manifest, commit) refreshes its certificate in place.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from harness.manifest import Manifest


class DryRunError(Exception):
    """The dry-run gate refused: missing, stale, or failed certificate."""


class DryRunCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest_name: str
    manifest_hash: str
    commit: str
    dirty: bool
    completed_utc: str
    cells_total: int
    cells_measured: int
    cells_skipped: int  # already-present results (identity skip)
    cells_ns: int  # GPU-only entries with no CPU equivalent (e.g. cudaq)
    cells_failed: int


def git_commit(repo_root: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def git_dirty(repo_root: Path) -> bool:
    """True if anything outside results/ is uncommitted.

    results/ is excluded on both sides of the gate: the certificate binds
    *code* to a commit, while results are append-only artifacts — a dry-run
    necessarily creates its own result cells before its certificate is
    written, and those must not invalidate it."""
    out = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--", ".", ":!results"],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(out.stdout.strip())


def certificate_path(results_dir: Path, manifest_hash: str, commit: str) -> Path:
    return results_dir / "dryrun" / f"{manifest_hash}-{commit[:12]}.json"


def write_certificate(results_dir: Path, cert: DryRunCertificate) -> Path:
    path = certificate_path(results_dir, cert.manifest_hash, cert.commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cert.model_dump_json(indent=2))
    return path


def _code_changed_since(repo_root: Path, commit: str) -> list[str]:
    """Paths outside results/ that differ between `commit` and HEAD."""
    out = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", f"{commit}..HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [p for p in out.stdout.splitlines() if p and not p.startswith("results/")]


def check_certificate(results_dir: Path, manifest: Manifest, repo_root: Path) -> DryRunCertificate:
    """Raise DryRunError unless a passing certificate binds this manifest to
    the code in HEAD.

    "Same commit" (§5.2.5) with one carve-out: committing the dry-run's own
    artifacts moves HEAD, so a certificate from an earlier commit is accepted
    iff the intervening diff touches nothing outside results/.
    """
    if git_dirty(repo_root):
        raise DryRunError(
            "working tree is dirty: commit first — the certificate must bind the "
            "session to an exact commit (§5.2.5)"
        )
    candidates = sorted(
        (results_dir / "dryrun").glob(f"{manifest.hash()}-*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise DryRunError(
            f"no dry-run certificate for manifest {manifest.manifest.name!r} "
            f"(hash {manifest.hash()}): run "
            "`uv run python scripts/run_manifest.py <manifest> --dry-run` first"
        )
    cert = DryRunCertificate.model_validate_json(candidates[0].read_text())
    if cert.dirty:
        raise DryRunError("certificate was produced on a dirty tree; re-run the dry-run")
    if cert.cells_failed:
        raise DryRunError(
            f"dry-run had {cert.cells_failed} failed cells; fix and re-run before renting"
        )
    changed = _code_changed_since(repo_root, cert.commit)
    if changed:
        raise DryRunError(
            "code changed since the dry-run certificate "
            f"(commit {cert.commit[:12]}): {', '.join(changed[:5])}"
            f"{' ...' if len(changed) > 5 else ''} — re-run the dry-run (§5.2.5)"
        )
    return cert
