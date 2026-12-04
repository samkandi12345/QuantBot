"""Reproducible run identifiers, manifests, and run-local output paths."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import uuid

import config.settings as settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "outputs" / "research_runs"


def _git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def _package_versions():
    versions = {"python": platform.python_version()}
    for package in ("pandas", "numpy", "yfinance", "scikit-learn", "xgboost"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _hash_inputs(data_dir, symbols, market_config, data_period):
    snapshots = {}
    data_dir = Path(data_dir)
    for symbol in sorted(set(symbols)):
        path = data_dir / f"{market_config.cache_key(symbol)}_{data_period}.csv"
        if not path.exists():
            snapshots[symbol] = {"path": str(path), "sha256": None, "exists": False}
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        metadata_path = Path(f"{path}.meta.json")
        try:
            with metadata_path.open(encoding="utf-8") as source:
                provenance = json.load(source)
        except (OSError, ValueError):
            provenance = None
        snapshots[symbol] = {
            "path": str(path),
            "sha256": digest.hexdigest(),
            "exists": True,
            "provenance": provenance,
        }
    return snapshots


class ResearchRun:
    def __init__(self, market_config, universe, run_id=None):
        requested = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", requested).strip("._-")
        if not safe_id:
            raise ValueError("Run ID must contain at least one letter or number")
        self.run_id = safe_id
        self.output_dir = RUNS_ROOT / safe_id
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.manifest_path = self.output_dir / "manifest.json"
        self.manifest = {
            "run_id": safe_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "market": market_config.code,
            "market_name": market_config.name,
            "universe": universe,
            "project_root": str(PROJECT_ROOT),
            "git_revision": _git_revision(),
            "software_versions": _package_versions(),
            "data_period": settings.DATA_PERIOD,
            "data_cache_enabled": settings.DATA_CACHE_ENABLED,
            "data_cache_max_age_hours": settings.DATA_CACHE_MAX_AGE_HOURS,
            "price_adjustment": {
                "policy": "Yahoo daily OHLCV fetched with auto_adjust=True; cached series require a matching SHA-256 provenance sidecar.",
                "slippage_bps": getattr(settings, "SLIPPAGE_BPS", 0),
            },
            "benchmark_policy": "NIFTY 50 Total Return Index (dividends reinvested) for performance comparisons; NIFTY 50 price index for regime and signal features.",
            "cost_assumptions": {
                key: getattr(settings, key)
                for key in (
                    "BROKERAGE_RATE", "STT_RATE", "STAMP_DUTY_RATE",
                    "EXCHANGE_CHARGE_RATE", "SEBI_TURNOVER_RATE", "GST_RATE",
                    "DP_CHARGE_FLAT",
                )
            },
            "cost_sensitivity_scenarios": {
                "other_charge_multipliers": list(settings.COST_SENSITIVITY_MULTIPLIERS),
                "slippage_bps_per_side": list(settings.SLIPPAGE_SENSITIVITY_BPS_PER_SIDE),
            },
            "portfolio_assumptions": {
                "STARTING_CAPITAL": getattr(settings, "STARTING_CAPITAL", 100000),
                **{
                    key: getattr(settings, key)
                    for key in (
                        "POSITION_SIZE", "MAX_OPEN_POSITIONS", "MAX_DAILY_TRADES",
                        "REGIME_FILTER_ENABLED",
                    ) if hasattr(settings, key)
                },
            },
            "strategy_parameters": {},
            "optimization_parameter_ranges": {},
            "fold_dates": [],
            "data_files": {},
        }
        self.write_manifest()

    def add_market_data(self, market_config, symbols):
        self.manifest["data_files"] = _hash_inputs(
            PROJECT_ROOT / settings.DATA_CACHE_DIR,
            list(symbols) + [market_config.index_symbol],
            market_config,
            settings.DATA_PERIOD,
        )
        tri_path = PROJECT_ROOT / settings.DATA_CACHE_DIR / f"NIFTY50_TRI_{settings.DATA_PERIOD}.csv"
        if tri_path.exists():
            digest = hashlib.sha256(tri_path.read_bytes()).hexdigest()
            try:
                with tri_path.with_name(tri_path.name + ".meta.json").open(encoding="utf-8") as source:
                    provenance = json.load(source)
            except (OSError, ValueError):
                provenance = None
            self.manifest["data_files"]["NIFTY 50 TRI"] = {
                "path": str(tri_path), "sha256": digest,
                "exists": True, "provenance": provenance,
            }
        self.write_manifest()

    def update(self, **values):
        self.manifest.update(values)
        self.write_manifest()

    def write_manifest(self):
        temporary = self.manifest_path.with_suffix(".json.tmp")
        with temporary.open("w") as target:
            json.dump(self.manifest, target, indent=2, default=str, sort_keys=True)
            target.write("\n")
        os.replace(temporary, self.manifest_path)

    def finish(self, status="complete"):
        self.manifest["status"] = status
        self.manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.write_manifest()
