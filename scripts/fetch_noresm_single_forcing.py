"""Fetch NorESM2-LM single-forcing runs (hist-GHG, ssp245-GHG, ssp370-lowNTCF) from the CMIP6 archive (ESGF) and
store them in the CMIP6 directory layout that climatem's CMIP6 loader expects
(…/CMIP6/<activity>/NCC/NorESM2-LM/<experiment>/<member>/<table>/<variable>/<grid>/<version>/<file>.nc).

Why ESGF files and not the cloud mirrors: the Google/AWS zarr mirrors hold only a few Amon fields of these runs
(no co2mass, ch4global, mmrbc or so2; checked 2026-12-04). The original NetCDF files are served over plain HTTPS by
the ALCF (Globus) and ORNL data nodes, both reachable from Mila.

What it does
- asks the ESGF index for the file list of every (experiment, member, variable),
- keeps only the newest published version of each dataset,
- downloads each file (ALCF first, ORNL as fallback), checks size and SHA256 against the index,
- skips files that are already complete, so the script can be re-run after an interruption,
- writes NOTE_provenance.txt per experiment.

No personal details are sent: the client identifies itself with a generic name only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

INDEX = "https://esgf-node.ornl.gov/esgf-1-5-bridge"
CLIENT = {"User-Agent": "esgf-search-client"}
MODEL = "NorESM2-LM"
TABLE_OF = {"ts": "Amon", "co2mass": "Amon", "ch4global": "Amon", "mmrbc": "AERmon", "so2": "AERmon"}
NODE_ORDER = ("globus.org", "esgf-node.ornl.gov")  # fastest first (27 MB/s vs 3 MB/s from Mila, 2026-12-04)


def git_state() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "scripts"], text=True).strip()
        return sha + ("+uncommitted" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def first(value):
    return value[0] if isinstance(value, list) else value


def query_files(experiment: str, member: str, variable: str) -> list[dict]:
    """Return one record per file of the newest version: name, version, activity, grid, size, sha256, urls."""
    params = {
        "type": "File",
        "project": "CMIP6",
        "source_id": MODEL,
        "experiment_id": experiment,
        "variant_label": member,
        "variable_id": variable,
        "table_id": TABLE_OF[variable],
        "limit": 1000,
        "format": "application/solr+json",
    }
    r = requests.get(INDEX, params=params, headers=CLIENT, timeout=300)
    r.raise_for_status()
    docs = r.json()["response"]["docs"]
    docs = [d for d in docs if not d.get("retracted", False)]
    if not docs:
        return []
    newest = max(int(d["version"]) for d in docs)
    by_name: dict[str, dict] = {}
    for d in docs:
        if int(d["version"]) != newest:
            continue
        rec = by_name.setdefault(
            d["title"],
            {
                "name": d["title"],
                "version": f"v{newest}",
                "activity": first(d["activity_drs"]),
                "grid": first(d["grid_label"]),
                "size": int(d["size"]),
                "sha256": first(d["checksum"]) if first(d.get("checksum_type")) == "SHA256" else None,
                "urls": [],
            },
        )
        for u in d.get("url", []):
            link, _, kind = u.split("|")
            if kind == "HTTPServer" and link not in rec["urls"]:
                rec["urls"].append(link)
    for rec in by_name.values():
        rec["urls"].sort(key=lambda u: next((i for i, n in enumerate(NODE_ORDER) if n in u), len(NODE_ORDER)))
    return sorted(by_name.values(), key=lambda x: x["name"])


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(rec: dict, target: Path) -> str:
    if target.exists() and target.stat().st_size == rec["size"]:
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    errors = []
    for url in rec["urls"]:
        try:
            h = hashlib.sha256()
            with requests.get(url, headers=CLIENT, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 22):
                        f.write(block)
                        h.update(block)
            if tmp.stat().st_size != rec["size"]:
                raise OSError(f"size {tmp.stat().st_size} != {rec['size']}")
            if rec["sha256"] and h.hexdigest() != rec["sha256"]:
                raise OSError("sha256 mismatch")
            tmp.rename(target)
            return "downloaded"
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url.split('/')[2]}: {e}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{rec['name']}: all sources failed: {errors}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, required=True, help="…/CMIP6 root to write into")
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="experiment:member pairs in download order, e.g. hist-GHG:r1i1p1f1 ssp245-GHG:r1i1p1f1",
    )
    ap.add_argument("--variables", nargs="+", default=["ts", "co2mass", "ch4global", "mmrbc", "so2"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list-only", action="store_true", help="print what would be fetched and stop")
    args = ap.parse_args()

    notes: dict[str, list[str]] = {}
    for run in args.runs:
        experiment, member = run.split(":")
        for variable in args.variables:
            recs = query_files(experiment, member, variable)
            if not recs:
                print(f"{experiment} {member} {variable}: NOT IN THE ARCHIVE", flush=True)
                notes.setdefault(experiment, []).append(f"{member} {variable}: not in the archive")
                continue
            total = sum(r["size"] for r in recs) / 1e6
            span = f"{recs[0]['name'].split('_')[-1][:6]}-{recs[-1]['name'].split('_')[-1][7:13]}"
            head = (
                f"{experiment} {member} {variable}: {len(recs)} files, {total:.0f} MB, {span}, {recs[0]['version']}, "
                f"sources {sorted({u.split('/')[2] for r in recs for u in r['urls']})}"
            )
            print(head, flush=True)
            if args.list_only:
                continue
            rel = (
                Path(recs[0]["activity"]) / "NCC" / MODEL / experiment / member / TABLE_OF[variable] / variable
            ) / recs[0]["grid"]
            jobs = [(r, args.out_root / rel / r["version"] / r["name"]) for r in recs]
            with ThreadPoolExecutor(args.workers) as pool:
                states = list(pool.map(lambda j: download(*j), jobs))
            print(f"   downloaded {states.count('downloaded')}, already there {states.count('kept')}", flush=True)
            notes.setdefault(experiment, []).append(head)
            note_dir = args.out_root / recs[0]["activity"] / "NCC" / MODEL / experiment
            note_dir.mkdir(parents=True, exist_ok=True)
            (note_dir / "NOTE_provenance.txt").write_text(
                f"written {dt.datetime.now():%Y-%m-%d %H:%M} by scripts/fetch_noresm_single_forcing.py @ {git_state()}\n"
                "source: ESGF files (index esgf-node.ornl.gov), size and SHA256 checked against the index\n"
                "Mila: lives in $SCRATCH (purged after 90 days unused); re-run the script to restore.\n"
                + "\n".join(notes[experiment])
                + "\n"
            )


if __name__ == "__main__":
    main()
