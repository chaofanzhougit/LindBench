"""One-command rented-GPU measurement session (PROJECT_ANCHOR §5.2.3).

provision -> sync repo -> bootstrap pinned envs -> run manifest -> stream
results back -> terminate -> append cost ledger. A human babysitting a GPU
shell is a process failure; this script is the babysitter.

Guards (enforced here, not by discipline):
- prints the cost estimate and refuses to provision without --confirm (§9);
- refuses if estimate + ledger total crosses the $500 hard stop (§5.2.6);
- refuses without a passing CPU dry-run certificate for this exact manifest
  at this exact commit, clean tree (§5.2.5);
- results stream back via rsync; cells are identity-addressed, so a killed
  session loses at most one cell (§5.2.4) — re-run to resume.

Providers:
- ssh     bring-your-own host (any marketplace: Vast.ai, RunPod, Lambda);
          no provisioning or termination, prints a teardown reminder.
- vast    Vast.ai via the `vastai` CLI (VAST_API_KEY env): --offer-id.
- lambda  Lambda Cloud API (LAMBDA_API_KEY env): --instance-type --region
          --ssh-key-name.

Examples:
  # estimate only (no cloud touched):
  uv run python scripts/session.py manifests/smoke.toml --provider ssh \
      --host root@1.2.3.4 --port 22 --price-per-hour 0.20 --gpu RTX4090
  # actually run (after the dry-run certificate exists):
  ... --confirm
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.cost_ledger import (
    HARD_STOP_USD,
    PILOT_BUDGET_USD,
    LedgerEntry,
    append_entry,
    total_spend,
)
from harness.dryrun import DryRunError, check_certificate
from harness.manifest import Manifest, load_manifest

RSYNC_EXCLUDES = [
    "--exclude=.git",
    "--exclude=.venv",
    "--exclude=envs/*/.venv",
    "--exclude=__pycache__",
    "--exclude=.pytest_cache",
    "--exclude=.ruff_cache",
    "--exclude=.hypothesis",
    "--exclude=results",
]
REMOTE_DIR = "~/LindBench"
REMOTE_RUN_LOG = f"{REMOTE_DIR}/session-run.log"
REMOTE_RUN_EXIT = f"{REMOTE_DIR}/session-run.exit"
POLL_INTERVAL_S = 20.0
RECONNECT_WAIT_S = 60.0

# Bare CUDA images (e.g. vast's nvidia/cuda template) often lack rsync/curl;
# install them before the first rsync. Containers on marketplaces run as root.
REMOTE_PREP_CMD = (
    "command -v rsync >/dev/null && command -v curl >/dev/null || "
    "(export DEBIAN_FRONTEND=noninteractive; apt-get update -qq "
    "&& apt-get install -y -qq rsync curl ca-certificates)"
)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"$ {shlex.join(cmd)}")
    return subprocess.run(cmd, check=True, **kwargs)


class SshTarget:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

    def ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-p",
            str(self.port),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=10",
            self.host,
        ]

    def wait_ready(self, timeout_s: float = 600.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            probe = subprocess.run([*self.ssh_base(), "true"], capture_output=True, timeout=30)
            if probe.returncode == 0:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"ssh to {self.host}:{self.port} not ready in {timeout_s}s")
            print("waiting for ssh ...")
            time.sleep(15)

    def exec_stream(self, remote_cmd: str) -> int:
        print(f"$ ssh {self.host} -- {remote_cmd}")
        return subprocess.run([*self.ssh_base(), remote_cmd]).returncode

    def exec_capture(self, remote_cmd: str, timeout_s: float = 60.0) -> tuple[int, str]:
        proc = subprocess.run(
            [*self.ssh_base(), remote_cmd], capture_output=True, text=True, timeout=timeout_s
        )
        return proc.returncode, proc.stdout

    def rsync_up(self, src: Path, dest: str, extra: list[str] | None = None) -> None:
        run(
            [
                "rsync",
                "-az",
                "--delete",
                *(extra or []),
                "-e",
                f"ssh -p {self.port} -o StrictHostKeyChecking=accept-new",
                f"{src}/",
                f"{self.host}:{dest}/",
            ]
        )

    def rsync_down(self, src: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        run(
            [
                "rsync",
                "-az",
                "-e",
                f"ssh -p {self.port} -o StrictHostKeyChecking=accept-new",
                f"{self.host}:{src}/",
                f"{dest}/",
            ]
        )


# -- providers ----------------------------------------------------------------


class SshProvider:
    """Pre-provisioned host: works with any marketplace's SSH access."""

    name = "ssh"

    def __init__(self, args: argparse.Namespace):
        if not args.host:
            raise SystemExit("--provider ssh requires --host user@ip")
        self.target = SshTarget(args.host, args.port)

    def provision(self) -> SshTarget:
        return self.target

    def terminate(self) -> None:
        print(
            "NOTE: --provider ssh does not terminate the instance. "
            "Destroy it in the provider console NOW — the meter is running."
        )


class VastProvider:
    """Vast.ai marketplace via the vastai CLI (pip install vastai; VAST_API_KEY)."""

    name = "vast"
    # CUDA devel image with ssh; jax/julia envs are synced by the bootstrap.
    DEFAULT_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"

    def __init__(self, args: argparse.Namespace):
        if not args.offer_id:
            raise SystemExit(
                "--provider vast requires --offer-id (find one: "
                "`vastai search offers 'gpu_name=RTX_4090 verified=true rentable=true' -o dph`)"
            )
        self.offer_id = args.offer_id
        self.image = args.image or self.DEFAULT_IMAGE
        self.disk_gb = args.disk_gb
        self.instance_id: str | None = None

    def provision(self) -> SshTarget:
        out = run(
            [
                "vastai",
                "create",
                "instance",
                str(self.offer_id),
                "--image",
                self.image,
                "--disk",
                str(self.disk_gb),
                "--ssh",
                "--raw",
            ],
            capture_output=True,
            text=True,
        )
        created = json.loads(out.stdout)
        self.instance_id = str(created["new_contract"])
        print(f"vast instance {self.instance_id} created; waiting for ssh info ...")
        deadline = time.monotonic() + 900
        while True:
            show = run(
                ["vastai", "show", "instance", self.instance_id, "--raw"],
                capture_output=True,
                text=True,
            )
            info = json.loads(show.stdout)
            host, port = info.get("ssh_host"), info.get("ssh_port")
            if info.get("actual_status") == "running" and host and port:
                return SshTarget(f"root@{host}", int(port))
            if time.monotonic() > deadline:
                raise TimeoutError("vast instance did not become reachable in 15 min")
            time.sleep(20)

    def terminate(self) -> None:
        if self.instance_id:
            run(["vastai", "destroy", "instance", self.instance_id])
            print(f"vast instance {self.instance_id} destroyed")


class LambdaProvider:
    """Lambda Cloud (H100 tier T-D) via its REST API (LAMBDA_API_KEY env)."""

    name = "lambda"
    API = "https://cloud.lambdalabs.com/api/v1"

    def __init__(self, args: argparse.Namespace):
        import os

        self.api_key = os.environ.get("LAMBDA_API_KEY", "")
        if not self.api_key:
            raise SystemExit("--provider lambda requires LAMBDA_API_KEY in the environment")
        if not (args.instance_type and args.region and args.ssh_key_name):
            raise SystemExit("--provider lambda requires --instance-type --region --ssh-key-name")
        self.instance_type = args.instance_type
        self.region = args.region
        self.ssh_key_name = args.ssh_key_name
        self.instance_id: str | None = None

    def _api(self, method: str, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.API}{path}",
            method=method,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps(body).encode() if body is not None else None,
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    def provision(self) -> SshTarget:
        launched = self._api(
            "POST",
            "/instance-operations/launch",
            {
                "region_name": self.region,
                "instance_type_name": self.instance_type,
                "ssh_key_names": [self.ssh_key_name],
                "quantity": 1,
            },
        )
        self.instance_id = launched["data"]["instance_ids"][0]
        print(f"lambda instance {self.instance_id} launching ...")
        deadline = time.monotonic() + 900
        while True:
            info = self._api("GET", f"/instances/{self.instance_id}")["data"]
            if info.get("status") == "active" and info.get("ip"):
                return SshTarget(f"ubuntu@{info['ip']}", 22)
            if time.monotonic() > deadline:
                raise TimeoutError("lambda instance did not become active in 15 min")
            time.sleep(20)

    def terminate(self) -> None:
        if self.instance_id:
            self._api(
                "POST", "/instance-operations/terminate", {"instance_ids": [self.instance_id]}
            )
            print(f"lambda instance {self.instance_id} terminated")


PROVIDERS = {"ssh": SshProvider, "vast": VastProvider, "lambda": LambdaProvider}


def run_detached(host: SshTarget, run_body: str) -> int:
    """Launch the manifest detached on the remote host and poll to completion.

    The remote process is parented to init via nohup, so a local network
    drop or laptop sleep cannot kill the measurement (lesson from the first
    T-C session, 2026-06-12); the poll loop reconnects indefinitely and
    streams the remote log incrementally. Interrupting locally leaves the
    remote run going — re-run the session to re-attach (cells are
    identity-skipped)."""
    host.exec_stream(f"rm -f {REMOTE_RUN_EXIT} {REMOTE_RUN_LOG}")
    detached = (
        f"nohup bash -c '{run_body}; echo $? > {REMOTE_RUN_EXIT}' "
        f"> {REMOTE_RUN_LOG} 2>&1 < /dev/null & echo detached-pid $!"
    )
    if host.exec_stream(detached) != 0:
        raise RuntimeError("failed to launch detached remote run")
    offset = 0
    while True:
        try:
            rc, chunk = host.exec_capture(f"tail -c +{offset + 1} {REMOTE_RUN_LOG}")
            if rc == 0 and chunk:
                offset += len(chunk.encode())
                print(chunk, end="", flush=True)
            rc, exit_text = host.exec_capture(f"cat {REMOTE_RUN_EXIT} 2>/dev/null")
            if rc == 0 and exit_text.strip():
                return int(exit_text.strip())
        except (subprocess.TimeoutExpired, OSError):
            print("[session] connection lost; remote run unaffected — reconnecting ...")
            time.sleep(RECONNECT_WAIT_S)
            continue
        time.sleep(POLL_INTERVAL_S)


# -- session ------------------------------------------------------------------


def cost_gate(manifest: Manifest, args: argparse.Namespace, results_dir: Path) -> float:
    estimate = args.price_per_hour * manifest.manifest.est_hours
    spent = total_spend(results_dir)
    print(
        f"manifest {manifest.manifest.name!r}: est {manifest.manifest.est_hours:.1f} h "
        f"x ${args.price_per_hour:.2f}/h = ${estimate:.2f}"
        f" | ledger so far ${spent:.2f} (pilot target ${PILOT_BUDGET_USD:.0f},"
        f" hard stop ${HARD_STOP_USD:.0f})"
    )
    if spent + estimate > HARD_STOP_USD:
        raise SystemExit(
            f"REFUSED: ${spent + estimate:.2f} would cross the ${HARD_STOP_USD:.0f} "
            "hard stop (§5.2.6). Re-plan before renting more."
        )
    if spent + estimate > PILOT_BUDGET_USD:
        print(f"WARNING: this session takes the ledger past the ${PILOT_BUDGET_USD:.0f} target")
    return estimate


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument("--price-per-hour", type=float, required=True)
    parser.add_argument("--gpu", required=True, help="ledger label, e.g. RTX4090 / H100-80GB")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--quick", action="store_true", help="pass --quick to run_manifest")
    parser.add_argument("--keep-alive", action="store_true", help="skip termination (debugging)")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--notes", default="")
    # ssh provider
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=22)
    # vast provider
    parser.add_argument("--offer-id")
    parser.add_argument("--image")
    parser.add_argument("--disk-gb", type=int, default=80)
    # lambda provider
    parser.add_argument("--instance-type")
    parser.add_argument("--region")
    parser.add_argument("--ssh-key-name")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    cost_gate(manifest, args, args.results_dir)

    # §5.2.5: no GPU session without a passing dry-run cert at this commit.
    try:
        cert = check_certificate(args.results_dir, manifest, REPO_ROOT)
    except DryRunError as exc:
        print(f"PRE-FLIGHT FAILED: {exc}")
        return 2
    print(
        f"pre-flight ok: dry-run certificate at commit {cert.commit[:12]} "
        f"({cert.cells_measured} measured, {cert.cells_ns} n/s)"
    )

    if not args.confirm:
        print("estimate only — re-run with --confirm to provision (§9 cost guard)")
        return 0

    entries = sorted({c.entry for c in manifest.cells})
    provider = PROVIDERS[args.provider](args)
    started = datetime.now(UTC)
    target: SshTarget | None = None
    exit_code = 1
    try:
        # Local alias: `target` is referenced in the finally block, which
        # suppresses narrowing on it inside the try body.
        host = provider.provision()
        target = host
        host.wait_ready()
        print("== remote prep ==")
        if host.exec_stream(REMOTE_PREP_CMD) != 0:
            raise RuntimeError("remote prep failed (rsync/curl install)")
        print("== sync repo ==")
        host.exec_stream(f"mkdir -p {REMOTE_DIR}/results")
        host.rsync_up(REPO_ROOT, REMOTE_DIR, extra=RSYNC_EXCLUDES)
        # Ship existing season artifacts so the remote run skips completed
        # cells (resumability §5.2.4) and sees the dry-run certificate.
        host.rsync_up(args.results_dir, f"{REMOTE_DIR}/results", extra=["--exclude=*.tmp"])
        print("== bootstrap ==")
        bootstrap = f"bash {REMOTE_DIR}/scripts/remote_bootstrap.sh {' '.join(entries)}"
        if host.exec_stream(bootstrap) != 0:
            raise RuntimeError("remote bootstrap failed")
        print("== run manifest (detached) ==")
        manifest_rel = args.manifest.resolve().relative_to(REPO_ROOT)
        quick = " --quick" if args.quick else ""
        run_body = (
            # Non-interactive ssh shells don't source the profile, so the
            # juliaup/uv install locations must be put on PATH explicitly.
            # No single quotes here: the body is wrapped in bash -c '...'.
            'export PATH="$HOME/.juliaup/bin:$HOME/.local/bin:$PATH"; '
            f"cd {REMOTE_DIR} && uv run python scripts/run_manifest.py "
            f"{manifest_rel}{quick}"
        )
        exit_code = run_detached(host, run_body)
    finally:
        if target is not None:
            print("== fetch results ==")
            try:
                target.rsync_down(f"{REMOTE_DIR}/results", args.results_dir)
            except subprocess.CalledProcessError as exc:
                print(f"WARNING: result fetch failed ({exc}); instance kept for manual rescue")
                args.keep_alive = True
        ended = datetime.now(UTC)
        hours = (ended - started).total_seconds() / 3600
        if args.keep_alive:
            print("--keep-alive: NOT terminating; the meter is still running")
        else:
            provider.terminate()
        ledger = append_entry(
            args.results_dir,
            LedgerEntry(
                started_utc=started.isoformat(timespec="seconds"),
                ended_utc=ended.isoformat(timespec="seconds"),
                provider=args.provider,
                gpu=args.gpu,
                instance=getattr(provider, "instance_id", None) or args.host or "",
                price_usd_per_hour=args.price_per_hour,
                hours=round(hours, 3),
                cost_usd=round(hours * args.price_per_hour, 2),
                manifest=manifest.manifest.name,
                manifest_hash=manifest.hash(),
                season=manifest.manifest.season,
                notes=args.notes,
            ),
        )
        print(f"ledger: appended to {ledger} (session {hours:.2f} h)")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
