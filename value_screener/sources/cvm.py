"""CVM open data: DFP annual statements -> yearly fundamentals for Brazilian companies.

Files (all public, no key):
  * DFP, one ZIP per year:  dados/CIA_ABERTA/DOC/DFP/DADOS/dfp_cia_aberta_<YEAR>.zip
  * Company register:       dados/CIA_ABERTA/CAD/DADOS/cad_cia_aberta.csv
  * FCA (tickers, B3 listing segment): dados/CIA_ABERTA/DOC/FCA/DADOS/fca_cia_aberta_<YEAR>.zip
CSV files are ';'-separated and latin-1 encoded. Values are in thousands when ESCALA_MOEDA is 'MIL'.
"""
from __future__ import annotations

import io
import logging
import re
import unicodedata
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from .. import config, db

log = logging.getLogger(__name__)

BASE = "https://dados.cvm.gov.br/dados/CIA_ABERTA"
DFP_URL = BASE + "/DOC/DFP/DADOS/dfp_cia_aberta_{year}.zip"
ITR_URL = BASE + "/DOC/ITR/DADOS/itr_cia_aberta_{year}.zip"
FCA_URL = BASE + "/DOC/FCA/DADOS/fca_cia_aberta_{year}.zip"
CAD_URL = BASE + "/CAD/DADOS/cad_cia_aberta.csv"

FIRST_YEAR = 2010
STATEMENTS = ["BPA", "BPP", "DRE", "DFC_MI", "DFC_MD"]

# Standard account codes for non-financial companies.
CODE_MAP = {
    "revenue": "3.01",
    "cogs": "3.02",
    "gross_profit": "3.03",
    "ebit": "3.05",
    "interest_expense": "3.06.02",
    "pretax_income": "3.07",
    "income_tax": "3.08",
    "net_income": "3.11",
    "total_assets": "1",
    "current_assets": "1.01",
    "current_liabilities": "2.01",
    "equity": "2.03",
    "ocf": "6.01",
}
SUM_MAP = {
    "cash": ["1.01.01", "1.01.02"],               # cash + short-term investments
    "total_debt": ["2.01.04", "2.02.01"],         # loans and financing, current + non-current
    "total_liabilities": ["2.01", "2.02"],
    "retained_earnings": ["2.03.04", "2.03.05"],  # profit reserves + retained earnings
}
NEGATE = {"cogs", "interest_expense", "income_tax"}  # stored as negatives in the DRE

FINANCIAL_SECTOR = re.compile(r"banc|segur|financ|previd|capitaliza|securitiza|arrendamento|resseguro")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return text.lower().strip()


def _col(df: pd.DataFrame, *candidates: str) -> str | None:
    """Find a column by name, ignoring case, accents and underscores."""
    norm = {re.sub(r"[^a-z0-9]", "", _norm(c)): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", _norm(cand))
        if key in norm:
            return norm[key]
    return None


def _cnpj(value) -> str:
    return re.sub(r"\D", "", str(value)).zfill(14)


class CvmClient:
    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = Path(cache_dir or config.DATA_DIR / "cvm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()

    def _download(self, url: str, refresh: bool) -> Path | None:
        path = self.cache_dir / url.rsplit("/", 1)[1]
        if path.exists() and not refresh:
            return path
        resp = self.session.get(url, timeout=600)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return path

    def dfp_zip(self, year: int, refresh: bool = False) -> Path | None:
        # Recent years change as late filings arrive, so always refresh the last two.
        return self._download(DFP_URL.format(year=year), refresh or year >= date.today().year - 1)

    def itr_zip(self, year: int) -> Path | None:
        """Quarterly statements (Q1-Q3). Always refreshed: new quarters arrive through the year."""
        return self._download(ITR_URL.format(year=year), True)

    def fca_zip(self, year: int, refresh: bool = False) -> Path | None:
        return self._download(FCA_URL.format(year=year), refresh)

    def register(self, refresh: bool = True) -> pd.DataFrame:
        path = self._download(CAD_URL, refresh)
        return pd.read_csv(path, sep=";", encoding="latin-1", dtype=str)


# ---------------------------------------------------------------- parsing

def _read_member(zf: zipfile.ZipFile, pattern: str) -> pd.DataFrame | None:
    names = [n for n in zf.namelist() if re.search(pattern, n, re.I)]
    if not names:
        return None
    with zf.open(names[0]) as fh:
        return pd.read_csv(io.TextIOWrapper(fh, encoding="latin-1"), sep=";", dtype=str)


def read_dfp_zip(path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return (statement lines, share counts) of one DFP year.

    Lines are consolidated when the company files consolidated statements,
    otherwise individual. Only the current year (ORDEM_EXERC = 'ULTIMO') and the
    latest version of each filing are kept.
    """
    frames = []
    with zipfile.ZipFile(path) as zf:
        for stmt in STATEMENTS:
            for scope in ("con", "ind"):
                df = _read_member(zf, rf"_{stmt}_{scope}_\d{{4}}\.csv$")
                if df is not None and not df.empty:
                    df["SCOPE"] = scope
                    df["STMT"] = stmt
                    frames.append(df)
        shares = _read_member(zf, r"composicao_capital_\d{4}\.csv$")
    if not frames:
        return pd.DataFrame(), shares
    lines = pd.concat(frames, ignore_index=True)

    lines = lines[lines["ORDEM_EXERC"].map(_norm) == "ultimo"].copy()
    lines["VERSAO"] = pd.to_numeric(lines["VERSAO"], errors="coerce")
    latest = lines.groupby("CD_CVM")["VERSAO"].transform("max")
    lines = lines[lines["VERSAO"] == latest]
    # Prefer consolidated per company.
    has_con = lines[lines["SCOPE"] == "con"].groupby("CD_CVM").size()
    lines = lines[(lines["SCOPE"] == "con") | ~lines["CD_CVM"].isin(has_con.index)]

    scale = lines["ESCALA_MOEDA"].map(_norm).map({"mil": 1000.0}).fillna(1.0)
    lines["VALUE"] = pd.to_numeric(lines["VL_CONTA"], errors="coerce") * scale
    lines["DESC"] = lines["DS_CONTA"].map(_norm)
    return lines, shares


def _sum_matching(sub: pd.DataFrame, prefix: str, words_any: list[str], words_also: list[str] | None = None,
                  negative_only: bool = False) -> float | None:
    mask = sub["CD_CONTA"].str.startswith(prefix + ".") & sub["DESC"].map(lambda d: any(w in d for w in words_any))
    if words_also:
        mask &= sub["DESC"].map(lambda d: any(w in d for w in words_also))
    vals = sub.loc[mask, "VALUE"].dropna()
    if negative_only:
        vals = vals[vals < 0]
    # Avoid double counting a parent line and its children: keep the shallowest codes.
    if vals.empty:
        return None
    depth = sub.loc[vals.index, "CD_CONTA"].str.count(r"\.")
    return float(vals[depth == depth.min()].abs().sum())


CAPEX_EXCLUDE = re.compile(r"venda|baixa|alienac|recebimento|resgate")


def _capex(sub: pd.DataFrame) -> float | None:
    """Purchases of fixed and intangible assets. Labels vary a lot between companies:
    'Imobilizado', 'Adicoes ao Imobilizado', '(Acrescimo) reducao do imobilizado', ..."""
    lines = sub[sub["CD_CONTA"].str.startswith("6.02.")]
    mask = lines["DESC"].str.contains("imobilizado|intangivel") & ~lines["DESC"].str.contains(CAPEX_EXCLUDE)
    vals = lines.loc[mask, "VALUE"].dropna()
    if vals.empty:
        return None
    depth = lines.loc[vals.index, "CD_CONTA"].str.count(r"\.")
    vals = vals[depth == depth.min()]
    return float(-vals[vals < 0].sum())


SHAREHOLDER_PAYMENT = re.compile(r"dividend|juros sobre (?:o )?capital|jcp|recompra|tesouraria|aquisicao de acoes|reducao de capital")
DEBT_LINE = re.compile(r"emprestimo|financiamento|debenture|divida|notas|bonds|captac")
REPAY_WORD = re.compile(r"amortiza|pagamento|liquida|resgate|quitac")
RAISE_WORD = re.compile(r"captac|obtid|tomad|emissao|ingresso|contratac|novos")


def _financing_outflows(sub: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    """(debt repaid, debt raised, all financing outflows except payments to shareholders) from DFC section 6.03.
    Interest paid that a company shows here (IFRS allows it) is included; interest shown inside
    operating cash flow is already in OCF."""
    lines = sub[sub["CD_CONTA"].str.startswith("6.03.")]
    if lines.empty:
        return None, None, None
    depth = lines["CD_CONTA"].str.count(r"\.")
    lines = lines[depth == depth.min()]
    out = lines[(lines["VALUE"] < 0) & ~lines["DESC"].str.contains(SHAREHOLDER_PAYMENT)]
    repaid = out[out["DESC"].str.contains(DEBT_LINE) & out["DESC"].str.contains(REPAY_WORD)]
    inflow = lines[(lines["VALUE"] > 0) & lines["DESC"].str.contains(DEBT_LINE)]
    raised = inflow[inflow["DESC"].str.contains(RAISE_WORD) | ~inflow["DESC"].str.contains(REPAY_WORD)]
    return float(-repaid["VALUE"].sum()), float(raised["VALUE"].sum()), float(-out["VALUE"].sum())


def company_year(sub: pd.DataFrame) -> dict:
    """Map one company's lines of one year into the common yearly fields."""
    by_code = sub.drop_duplicates("CD_CONTA", keep="last").set_index("CD_CONTA")["VALUE"]
    row: dict = {}
    for field, code in CODE_MAP.items():
        val = by_code.get(code)
        row[field] = None if val is None or pd.isna(val) else float(val)
    for field, codes in SUM_MAP.items():
        vals = [by_code.get(c) for c in codes]
        vals = [v for v in vals if v is not None and not pd.isna(v)]
        row[field] = float(sum(vals)) if vals else None
    for field in NEGATE:
        if row.get(field) is not None:
            row[field] = -row[field] if field == "income_tax" else abs(row[field])

    row["capex"] = _capex(sub)
    row["debt_repaid"], row["debt_raised"], row["fin_outflows"] = _financing_outflows(sub)
    row["depreciation"] = _sum_matching(sub, "6.01", ["deprecia", "amortiza", "exaust"])
    row["dividends_paid"] = _sum_matching(sub, "6.03", ["dividend", "juros sobre"], negative_only=True)
    return row


def shares_by_company(shares: pd.DataFrame | None) -> dict[str, float]:
    if shares is None or shares.empty:
        return {}
    """Shares outstanding (total minus treasury) keyed by CNPJ digits. The file has no CD_CVM."""
    cnpj = _col(shares, "CNPJ_CIA")
    total = _col(shares, "QT_ACAO_TOTAL_CAP_INTEGR")
    treasury = _col(shares, "QT_ACAO_TOTAL_TESOURO")
    if not total or not cnpj:
        return {}
    df = shares.copy()
    df["_n"] = pd.to_numeric(df[total], errors="coerce") - (
        pd.to_numeric(df[treasury], errors="coerce").fillna(0) if treasury else 0
    )
    df["_k"] = df[cnpj].map(_cnpj)
    if "VERSAO" in df:
        df = df.sort_values("VERSAO", key=lambda v: pd.to_numeric(v, errors="coerce"))
    out = df.groupby("_k")["_n"].last().dropna()
    return out[out > 0].to_dict()


def parse_dfp_year(path: Path) -> pd.DataFrame:
    lines, shares = read_dfp_zip(path)
    if lines.empty:
        return pd.DataFrame()
    share_map = shares_by_company(shares)
    rows = []
    for cd_cvm, sub in lines.groupby("CD_CVM"):
        row = company_year(sub)
        end = sub["DT_FIM_EXERC"].dropna().max() if "DT_FIM_EXERC" in sub else sub["DT_REFER"].iloc[0]
        cnpj = _cnpj(sub["CNPJ_CIA"].iloc[0])
        row.update(
            cd_cvm=str(cd_cvm).lstrip("0") or "0",
            cnpj=cnpj,
            name=sub["DENOM_CIA"].iloc[0],
            period_end=end,
            fiscal_year=int(str(end)[:4]),
            currency="BRL",
            shares_diluted=share_map.get(cnpj),
        )
        if row["shares_diluted"] and row["net_income"] is not None:
            row["eps_diluted"] = row["net_income"] / row["shares_diluted"]
        rows.append(row)
    return pd.DataFrame(rows)


def parse_register(cad: pd.DataFrame) -> pd.DataFrame:
    """Company register -> cnpj, sector, active flag, state control, financial flag."""
    out = pd.DataFrame({
        "cnpj": cad[_col(cad, "CNPJ_CIA")].map(_cnpj),
        "cd_cvm": cad[_col(cad, "CD_CVM")].astype(str).str.lstrip("0"),
        "sector": cad[_col(cad, "SETOR_ATIV")].fillna(""),
        "status": cad[_col(cad, "SIT")].fillna(""),
        "control": cad[_col(cad, "CONTROLE_ACIONARIO")].fillna("") if _col(cad, "CONTROLE_ACIONARIO") else "",
    })
    out["active"] = out["status"].map(_norm).str.startswith("ativo")
    out["state_controlled"] = out["control"].map(_norm).str.contains("estatal")
    out["is_financial"] = out["sector"].map(_norm).str.contains(FINANCIAL_SECTOR)
    return out.drop_duplicates("cd_cvm", keep="last")


def parse_tickers(fca_zip: Path) -> pd.DataFrame:
    """FCA securities file -> cnpj, ticker (ON share preferred), B3 listing segment."""
    with zipfile.ZipFile(fca_zip) as zf:
        vm = _read_member(zf, r"valor_mobiliario_\d{4}\.csv$")
    if vm is None:
        return pd.DataFrame(columns=["cnpj", "ticker", "segment"])
    cnpj, code = _col(vm, "CNPJ_Companhia", "CNPJ_CIA"), _col(vm, "Codigo_Negociacao")
    seg, end = _col(vm, "Segmento"), _col(vm, "Data_Fim_Negociacao")
    df = pd.DataFrame({"cnpj": vm[cnpj].map(_cnpj), "ticker": vm[code].fillna("").astype(str).str.strip().str.upper(),
                       "segment": vm[seg].fillna("") if seg else ""})
    # The end-of-trading date is unreliable in the FCA (C&A and Raizen show dates from years ago although they
    # still trade), so it only breaks ties: delisted companies drop out through the register and missing prices.
    df["ended"] = vm[end].notna() & (vm[end].fillna("").astype(str) != "") if end else False
    # B3 codes: 4 characters starting with a letter (B3SA3 has a digit), then the class number.
    # Some filers put their CVM code or zeros here (CSN, BTG); those rows are dropped and the overrides apply.
    df = df[df["ticker"].str.match(r"^[A-Z][A-Z0-9]{3}\d{1,2}$")]
    # Prefer ON (…3), then PN (…4), then units (…11).
    rank = {"3": 0, "4": 1, "11": 2}
    df["rank"] = df["ticker"].str.extract(r"(\d+)$")[0].map(rank).fillna(9)
    return df.sort_values(["ended", "rank"]).drop_duplicates("cnpj")[["cnpj", "ticker", "segment"]]


# ---------------------------------------------------------------- last twelve months (ITR)

DURATION_FIELDS = ["revenue", "cogs", "gross_profit", "ebit", "interest_expense", "pretax_income", "income_tax",
                   "net_income", "ocf", "capex", "debt_repaid", "debt_raised", "fin_outflows", "depreciation",
                   "dividends_paid"]
INSTANT_FIELDS = ["total_assets", "current_assets", "current_liabilities", "equity", "cash", "total_debt",
                  "total_liabilities", "retained_earnings"]


def read_itr_zip(path: Path) -> dict[str, tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Latest quarterly filing per company: cd_cvm -> (quarter end, year-to-date lines, same lines a year earlier).

    Income statement and cash flow lines are kept for the year-to-date period only (the ITR also has the
    three-month quarter); balance sheet lines are the quarter end (ULTIMO) and the prior year end (PENULTIMO)."""
    frames = []
    with zipfile.ZipFile(path) as zf:
        for stmt in STATEMENTS:
            for scope in ("con", "ind"):
                df = _read_member(zf, rf"_{stmt}_{scope}_\d{{4}}\.csv$")
                if df is not None and not df.empty:
                    df["SCOPE"] = scope
                    df["STMT"] = stmt
                    frames.append(df)
    if not frames:
        return {}
    lines = pd.concat(frames, ignore_index=True)
    lines["ORD"] = lines["ORDEM_EXERC"].map(_norm)
    lines["VERSAO"] = pd.to_numeric(lines["VERSAO"], errors="coerce")
    latest_ref = lines.groupby("CD_CVM")["DT_REFER"].transform("max")
    lines = lines[lines["DT_REFER"] == latest_ref]
    lines = lines[lines["VERSAO"] == lines.groupby("CD_CVM")["VERSAO"].transform("max")]
    has_con = lines[lines["SCOPE"] == "con"].groupby("CD_CVM").size()
    lines = lines[(lines["SCOPE"] == "con") | ~lines["CD_CVM"].isin(has_con.index)].copy()
    scale = lines["ESCALA_MOEDA"].map(_norm).map({"mil": 1000.0}).fillna(1.0)
    lines["VALUE"] = pd.to_numeric(lines["VL_CONTA"], errors="coerce") * scale
    lines["DESC"] = lines["DS_CONTA"].map(_norm)
    if "DT_INI_EXERC" not in lines:
        lines["DT_INI_EXERC"] = None
    out = {}
    for cd, sub in lines.groupby("CD_CVM"):
        q_end = str(sub["DT_REFER"].iloc[0])
        parts = []
        for order in ("ultimo", "penultimo"):
            o = sub[sub["ORD"] == order]
            flow = o[o["DT_INI_EXERC"].notna() & (o["DT_INI_EXERC"].astype(str) != "")]
            if not flow.empty:  # year to date = the longest period, i.e. the earliest start
                flow = flow[flow["DT_INI_EXERC"] == flow.groupby("STMT")["DT_INI_EXERC"].transform("min")]
            stock = o[o["DT_INI_EXERC"].isna() | (o["DT_INI_EXERC"].astype(str) == "")]
            parts.append(pd.concat([flow, stock]))
        out[str(cd).lstrip("0") or "0"] = (q_end, parts[0], parts[1])
    return out


def ltm_row(annual: dict, q_end: str, cur: pd.DataFrame, prior: pd.DataFrame) -> dict | None:
    """Annual + year to date - prior year to date for flows; quarter-end balance sheet."""
    a_end = str(annual.get("period_end", ""))
    if a_end >= q_end or a_end[:4] != str(int(q_end[:4]) - 1):  # needs the annual report of the year before
        return None
    c, p = company_year(cur), company_year(prior[prior["STMT"].isin(["DRE", "DFC_MI", "DFC_MD"])])
    row = {"period_end": q_end, "annual_end": str(annual.get("period_end")), "currency": "BRL"}
    for f in DURATION_FIELDS:
        a = annual.get(f)
        ok = all(v is not None and not pd.isna(v) for v in (a, c.get(f), p.get(f)))
        row[f] = float(a + c[f] - p[f]) if ok else None
    for f in INSTANT_FIELDS:
        row[f] = c.get(f)
    return row


# ---------------------------------------------------------------- ingestion

def ingest(conn, client: CvmClient, first_year: int = FIRST_YEAR, last_year: int | None = None) -> int:
    last_year = last_year or date.today().year
    years = []
    for year in range(first_year, last_year + 1):
        path = client.dfp_zip(year)
        if path is None:
            continue
        log.info("CVM: parsing DFP %d", year)
        years.append(parse_dfp_year(path))
    if not years:
        return 0
    allyears = pd.concat(years, ignore_index=True)

    register = parse_register(client.register())
    # Latest FCA first; older years fill in companies whose latest filing has no usable ticker.
    found = []
    for year in range(last_year, last_year - 4, -1):
        fca = client.fca_zip(year)
        if fca is not None:
            found.append(parse_tickers(fca))
    tickers = (pd.concat(found, ignore_index=True).drop_duplicates("cnpj") if found
               else pd.DataFrame(columns=["cnpj", "ticker", "segment"]))

    quarters: dict = {}
    for year in (last_year - 1, last_year):  # the newer year wins
        try:
            itr = client.itr_zip(year)
            if itr is not None:
                quarters.update(read_itr_zip(itr))
        except Exception as exc:
            log.warning("CVM ITR %d: %s", year, exc)

    reg = register.set_index("cd_cvm")
    tick = tickers.set_index("cnpj")
    stored = 0
    for cd_cvm, df in allyears.groupby("cd_cvm"):
        info = reg.loc[cd_cvm] if cd_cvm in reg.index else None
        if info is not None and not info["active"]:
            continue
        cnpj = df["cnpj"].iloc[-1]
        ticker = config.BR_TICKER_OVERRIDES.get(cd_cvm) or (tick.loc[cnpj, "ticker"] if cnpj in tick.index else None)
        if not ticker:
            continue  # not listed on B3 (debt-only issuers, delisted)
        cid = f"BR:{cd_cvm}"
        db.upsert_company(
            conn, company_id=cid, market="BR", name=df["name"].iloc[-1], ticker=ticker,
            sector=None if info is None else info["sector"],
            is_financial=int(bool(info is not None and info["is_financial"])),
            state_controlled=int(bool(info is not None and info["state_controlled"])),
            listing_segment=(tick.loc[cnpj, "segment"] or None) if cnpj in tick.index else None,
        )
        yearly = df.sort_values("period_end").drop_duplicates("fiscal_year", keep="last")
        db.replace_fundamentals(conn, cid, yearly)
        ltm = None
        if cd_cvm in quarters:
            try:
                ltm = ltm_row(yearly.iloc[-1].to_dict(), *quarters[cd_cvm])
            except Exception as exc:
                log.warning("CVM LTM %s: %s", ticker, exc)
        db.replace_ltm(conn, cid, ltm)
        stored += 1
    conn.commit()
    return stored
