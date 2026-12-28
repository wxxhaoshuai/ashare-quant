"""Offline first, issuer announcements are isolated from all simulated accounts."""

from ingest import DATA, ROOT

HOME = ROOT / "disclosures"
CACHE = DATA / "disclosures"
OUT = ROOT / "artifacts" / "disclosures"
REPORTS = ROOT / "reports"
