"""Automated pre-flight hygiene, claim-freshness, and link-integrity gate for grant submissions."""

from __future__ import annotations

import argparse
import csv
import urllib.error
import urllib.request
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMISSIONS_ROOT = REPO_ROOT / "docs" / "funding" / "submissions_2026_12_15"
TRACKER_CSV = (
    REPO_ROOT
    / "docs"
    / "funding"
    / "grant_war_room_2026_12_15"
    / "MASTER_GRANTS_COMPUTE_TRACKER_2026-12-15.csv"
)
PUBLIC_PDF = REPO_ROOT / "docs" / "paper" / "wfd_breakthrough_2026_dec15_public.pdf"
PUBLIC_TEX = REPO_ROOT / "docs" / "paper" / "wfd_breakthrough_2026_dec15_public.tex"
README_MD = REPO_ROOT / "README.md"

FORBIDDEN_TERMS = (
    "airbus",
    "mihura",
    "minibeca",
    "c:\\users\\mariano",
    "c:/users/mariano",
)

STALE_DEC08_PATTERNS = (
    "folds 1-11 remain in execution",
    "folds 1--11 remain in execution",
    "1/12 folds done",
    "0.868084",
    "0.8681",
)

ANTI_AI_DIRS = (
    SUBMISSIONS_ROOT / "sprint_a_wave0" / "02_nlnet_restack_wfd",
    SUBMISSIONS_ROOT / "sprint_a_wave0" / "03_nlnet_codesupply_whybroke",
    SUBMISSIONS_ROOT / "sprint_b_gpu_ai" / "17_emergent_ventures_and_bonus",
)

CORE_PUBLIC_URLS = (
    "https://github.com/AlonsoAlviraa/WildfireFrontDynamics",
    "https://github.com/AlonsoAlviraa/DetectorDeIncendios",
    "https://github.com/AlonsoAlviraa/structured-extract-mcp",
    "https://github.com/AlonsoAlviraa/whybroke",
    "https://github.com/AlonsoAlviraa/veriagent-why",
    "https://github.com/AlonsoAlviraa/WildfireFrontDynamics/releases/download/v2026.12.15-research-brief/wfd_breakthrough_2026_dec15_public.pdf",
    "https://youtu.be/zRKt_OgSGak",
)


def _scan_text(label: str, text: str, forbidden_hits: list[str], stale_hits: list[str]) -> None:
    low = text.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            forbidden_hits.append(f"{label} :: {term}")
    for pat in STALE_DEC08_PATTERNS:
        if pat in low:
            stale_hits.append(f"{label} :: {pat}")


def _check_url(url: str) -> tuple[str, int, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; WFD-Grant-Audit/1.0)"},
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            return (url, resp.status, resp.geturl())
    except urllib.error.HTTPError as exc:
        if exc.code in (405, 403):
            req_get = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; WFD-Grant-Audit/1.0)"},
                method="GET",
            )
            try:
                with urllib.request.urlopen(req_get, timeout=12) as resp:
                    return (url, resp.status, resp.geturl())
            except urllib.error.HTTPError as exc2:
                return (url, exc2.code, str(exc2))
            except Exception as exc2:
                return (url, 0, str(exc2))
        return (url, exc.code, str(exc))
    except Exception as exc:
        return (url, 0, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit external grant proof & dossiers")
    parser.add_argument("--skip-urls", action="store_true", help="Skip live HTTP check")
    args = parser.parse_args()

    forbidden_hits: list[str] = []
    stale_hits: list[str] = []

    for p in (PUBLIC_TEX, README_MD):
        if p.exists():
            _scan_text(str(p.relative_to(REPO_ROOT)), p.read_text(encoding="utf-8"), forbidden_hits, stale_hits)

    if PUBLIC_PDF.exists():
        reader = PdfReader(str(PUBLIC_PDF))
        pdf_txt = "\n".join((page.extract_text() or "") for page in reader.pages)
        _scan_text(str(PUBLIC_PDF.relative_to(REPO_ROOT)), pdf_txt, forbidden_hits, stale_hits)
    else:
        stale_hits.append(f"MISSING_PDF :: {PUBLIC_PDF}")

    dossier_count = 0
    if SUBMISSIONS_ROOT.exists():
        for f in sorted(SUBMISSIONS_ROOT.rglob("*")):
            if f.is_file() and f.suffix.lower() in (".md", ".txt", ".csv", ".json", ".eml"):
                _scan_text(
                    str(f.relative_to(REPO_ROOT)),
                    f.read_text(encoding="utf-8", errors="replace"),
                    forbidden_hits,
                    stale_hits,
                )
            if f.name in ("application_answers.md", "HUMAN_REWRITE_OUTLINE.md"):
                dossier_count += 1

    # Verify Anti-AI outline-only policy
    anti_ai_errors: list[str] = []
    for d in ANTI_AI_DIRS:
        if not d.exists():
            continue
        outline = d / "HUMAN_REWRITE_OUTLINE.md"
        if not outline.exists():
            anti_ai_errors.append(f"Missing HUMAN_REWRITE_OUTLINE.md in {d.name}")
        else:
            txt = outline.read_text(encoding="utf-8")
            if "human_written_verified" not in txt and "WRITE BY HAND" not in txt:
                anti_ai_errors.append(f"Missing human-rewrite guard in {outline}")

    # Verify submission ledger reconciliation
    ledger_errors: list[str] = []
    ledger_path = SUBMISSIONS_ROOT / "SUBMISSION_LEDGER_2026-12-15.csv"
    if ledger_path.exists() and TRACKER_CSV.exists():
        tracker_ids = {
            r["id"]
            for r in csv.DictReader(TRACKER_CSV.open(encoding="utf-8", newline=""))
        }
        ledger_rows = list(csv.DictReader(ledger_path.open(encoding="utf-8", newline="")))
        for r in ledger_rows:
            for tid in (x.strip() for x in r["tracker_id"].split("+") if x.strip()):
                if tid not in tracker_ids:
                    ledger_errors.append(f"Unknown tracker_id {tid} in {r['program_name']}")
    else:
        ledger_rows = []
        if SUBMISSIONS_ROOT.exists():
            ledger_errors.append("Missing SUBMISSION_LEDGER_2026-12-15.csv")

    broken_urls: list[str] = []
    checked_urls: list[dict[str, object]] = []
    if not args.skip_urls:
        for url in CORE_PUBLIC_URLS:
            u, code, final_u = _check_url(url)
            checked_urls.append({"url": u, "status": code, "final": final_u})
            if code not in (200, 301, 302, 307, 308):
                broken_urls.append(f"{u} -> HTTP {code} ({final_u})")

    print(f"DOSSIERS_FOUND={dossier_count}")
    print(f"LEDGER_ROWS={len(ledger_rows)}")
    print(f"FORBIDDEN_STRING_HITS={len(forbidden_hits)}")
    for h in forbidden_hits:
        print(f"  FORBIDDEN: {h}")
    print(f"STALE_DEC08_METRIC_HITS={len(stale_hits)}")
    for h in stale_hits:
        print(f"  STALE: {h}")
    print(f"ANTI_AI_OUTLINE_ONLY_OK={len(anti_ai_errors) == 0}")
    for e in anti_ai_errors:
        print(f"  ANTI_AI_ERR: {e}")
    print(f"LEDGER_RECONCILED_OK={len(ledger_errors) == 0}")
    for e in ledger_errors:
        print(f"  LEDGER_ERR: {e}")
    print(f"BROKEN_PUBLIC_URLS={len(broken_urls)}")
    for b in broken_urls:
        print(f"  BROKEN_URL: {b}")

    if forbidden_hits or stale_hits or anti_ai_errors or ledger_errors or broken_urls:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
