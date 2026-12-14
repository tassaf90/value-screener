"""One-off diagnostic: why are some listed Brazilian companies missing from the screen?"""
import sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from value_screener.sources import cvm

TARGETS = {"CSN": "33042730000104", "CSN Mineracao": "08902291000115", "B3": "09346601000125", "BTG": "30306294000145",
           "Odontoprev": "58119199000151", "C&A": "45242914000105", "Carrefour": "75315333000109", "Raizen": "33453598000123",
           "Vale (control)": "33592510000154"}
c = cvm.CvmClient()
cad = c.register()
print("register columns:", list(cad.columns))
cn = cad[cvm._col(cad, "CNPJ_CIA")].map(cvm._cnpj)
for name, t in TARGETS.items():
    rows = cad[cn == t]
    print(f"\n== {name} {t}: {len(rows)} register rows")
    print(rows[[x for x in rows.columns if x in ("CD_CVM", "DENOM_SOCIAL", "SIT", "DT_REG", "DT_CANCEL", "CATEG_REG", "SETOR_ATIV", "CONTROLE_ACIONARIO")]].to_string())
reg = cvm.parse_register(cad)
for year in (2026, 2025):
    f = c.fca_zip(year)
    print("\nFCA", year, f)
    if f is None:
        continue
    with zipfile.ZipFile(f) as zf:
        vm = cvm._read_member(zf, r"valor_mobiliario_\d{4}\.csv$")
    vcn = vm[cvm._col(vm, "CNPJ_Companhia", "CNPJ_CIA")].map(cvm._cnpj)
    print("FCA rows", len(vm), "companies", vcn.nunique(), "columns", list(vm.columns))
    for name, t in TARGETS.items():
        r = vm[vcn == t]
        print(f"  {name}: {len(r)} rows")
        if len(r):
            print(r[[x for x in r.columns if x in ("Codigo_Negociacao", "Data_Fim_Negociacao", "Segmento", "Valor_Mobiliario", "Data_Referencia")]].head(8).to_string())
    tick = cvm.parse_tickers(f)
    print("  parsed tickers:", {n: tick.loc[tick.cnpj == t, "ticker"].tolist() for n, t in TARGETS.items()})
for year in (2025, 2024):
    d = cvm.parse_dfp_year(c.dfp_zip(year))
    print(f"\nDFP {year}: {len(d)} companies;", {n: d.loc[d.cnpj == t, ["cd_cvm", "fiscal_year", "revenue"]].values.tolist() for n, t in TARGETS.items()})
print("\nparsed register:", reg[reg.cnpj.isin(TARGETS.values())].to_string())
