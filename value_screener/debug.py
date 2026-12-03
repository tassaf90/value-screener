"""Dump raw CVM lines for a few companies, to check account mapping against real filings."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from .sources import cvm


def dump(year: int, cd_cvms: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = cvm.CvmClient().dfp_zip(year)
    with zipfile.ZipFile(path) as zf:
        (out / "zip_members.txt").write_text("\n".join(zf.namelist()))
        shares = cvm._read_member(zf, r"composicao_capital_\d{4}\.csv$")
    if shares is not None:
        shares.head(30).to_csv(out / "composicao_capital_head.csv", index=False)
    lines, _ = cvm.read_dfp_zip(path)
    keep = lines[lines["CD_CVM"].str.lstrip("0").isin(cd_cvms)]
    keep = keep[keep["STMT"].str.startswith("DFC") | keep["CD_CONTA"].str.match(r"^[12]\.0[12]\.0[1-4]")]
    keep[["CD_CVM", "DENOM_CIA", "STMT", "SCOPE", "CD_CONTA", "DS_CONTA", "VL_CONTA", "ESCALA_MOEDA"]].to_csv(
        out / f"lines_{year}.csv", index=False)
