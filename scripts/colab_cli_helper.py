"""Colab URL & `google-colab-cli` launcher helper for WildfireFrontDynamics (Choice 3A).

Generates direct GitHub-to-Colab launch URLs for `colab/00..06` and wraps
`google-colab-cli` (`colab new/exec/download/stop`) cleanly for Linux/macOS/WSL hosts.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
from collections.abc import Sequence

GITHUB_OWNER = "AlonsoAlviraa"
GITHUB_REPO = "WildfireFrontDynamics"
DEFAULT_BRANCH = "feat/colab-physics-ml-breakthrough-202612"
NOTEBOOKS: tuple[str, ...] = (
    "00_preflight_subscription_and_env.ipynb",
    "01_hourly_joint_train_val.ipynb",
    "02_wsts_fold0_and_12fold_audited.ipynb",
    "03_datasets_drive_20tb_staging.ipynb",
    "04_track1_rh_nbnet_hourly.ipynb",
    "05_track2_wsts_utae_ar_12fold.ipynb",
    "06_track3_fcer_dudes_calibration.ipynb",
    "07_track2_12fold_e1_campaign_24h.ipynb",
    "08_track1_v6_enriched_25ch_hourly_24h.ipynb",
    "09_track2_v2_hf_backbones_and_track3_dudes_24h.ipynb",
)


def colab_github_url(notebook: str, *, branch: str = DEFAULT_BRANCH) -> str:
    return (
        f"https://colab.research.google.com/github/{GITHUB_OWNER}/{GITHUB_REPO}"
        f"/blob/{branch}/colab/{notebook}"
    )


def has_colab_cli() -> bool:
    return shutil.which("colab") is not None


def launch_via_colab_cli(session_name: str, gpu: str, script_path: str) -> int:
    if platform.system() == "Windows":
        raise OSError(
            "google-colab-cli is not natively supported on Windows; open the generated "
            "Colab URL in Chrome or run inside Linux/macOS/WSL."
        )
    if not has_colab_cli():
        raise FileNotFoundError("`colab` binary not found; install via `uv tool install google-colab-cli`")
    subprocess.check_call(["colab", "new", "-s", session_name, "--gpu", gpu])
    subprocess.check_call(["colab", "exec", "-s", session_name, "-f", script_path])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab URL & CLI launch helper")
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    args = parser.parse_args(list(argv) if argv is not None else None)

    print(f"Platform: {platform.system()} | colab CLI installed: {has_colab_cli()}")
    print("\nDirect Google Colab GitHub Notebook URLs:")
    for nb in NOTEBOOKS:
        print(f"  {nb}: {colab_github_url(nb, branch=args.branch)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
