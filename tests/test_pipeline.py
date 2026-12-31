import io
import zipfile

import pandas as pd
import pytest

from value_screener import db, metrics, scoring
from value_screener.sources import cvm, sec


def fact(val, end, start=None, form="10-K", filed=None):
    f = {"val": val, "end": end, "form": form, "filed": filed or f"{int(end[:4]) + 1}-02-15"}
    if start:
        f["start"] = start
    return f


def make_companyfacts(years=range(2015, 2025)):
    def dur(tag, fn, unit="USD"):
        return {tag: {"units": {unit: [fact(fn(y), f"{y}-12-31", f"{y}-01-01") for y in years]}}}

    def inst(tag, fn):
        return {tag: {"units": {"USD": [fact(fn(y), f"{y}-12-31") for y in years]}}}

    g = {}
    g.update(dur("Revenues", lambda y: 1000 * 1.08 ** (y - 2015)))
    g.update(dur("CostOfRevenue", lambda y: 400 * 1.08 ** (y - 2015)))
    g.update(dur("OperatingIncomeLoss", lambda y: 300 * 1.08 ** (y - 2015)))
    g.update(dur("InterestExpense", lambda y: 10))
    g.update(dur("NetIncomeLoss", lambda y: 220 * 1.08 ** (y - 2015)))
    g.update(dur("NetCashProvidedByUsedInOperatingActivities", lambda y: 260 * 1.08 ** (y - 2015)))
    g.update(dur("PaymentsToAcquirePropertyPlantAndEquipment", lambda y: 50))
    g.update(dur("DepreciationDepletionAndAmortization", lambda y: 40))
    g.update(dur("IncomeTaxExpenseBenefit", lambda y: 60))
    g.update(dur("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", lambda y: 280))
    g.update(dur("WeightedAverageNumberOfDilutedSharesOutstanding", lambda y: 100 - (y - 2015), "shares"))
    g.update(dur("EarningsPerShareDiluted", lambda y: 2.2 * 1.1 ** (y - 2015), "USD/shares"))
    g.update(inst("Assets", lambda y: 2000))
    g.update(inst("AssetsCurrent", lambda y: 800))
    g.update(inst("LiabilitiesCurrent", lambda y: 300))
    g.update(inst("Liabilities", lambda y: 700))
    g.update(inst("StockholdersEquity", lambda y: 1300))
    g.update(inst("RetainedEarningsAccumulatedDeficit", lambda y: 900))
    g.update(inst("CashAndCashEquivalentsAtCarryingValue", lambda y: 200))
    g.update(inst("LongTermDebt", lambda y: 150))
    # A quarterly fact and a restatement that must be handled.
    g["Revenues"]["units"]["USD"].append(fact(999, "2024-03-31", "2024-01-01", form="10-Q"))
    g["NetIncomeLoss"]["units"]["USD"].append(fact(500, "2023-12-31", "2023-01-01", filed="2025-02-15"))
    return {"cik": 1, "facts": {"us-gaap": g}}


def test_sec_parse_annual_rows():
    df = parse = sec.parse_companyfacts(make_companyfacts())
    assert list(df["fiscal_year"]) == list(range(2015, 2025))
    r2023 = df[df.fiscal_year == 2023].iloc[0]
    assert r2023["net_income"] == 500  # latest filing wins
    assert r2023["gross_profit"] == pytest.approx(r2023["revenue"] - r2023["cogs"])
    assert r2023["total_debt"] == 150
    assert df["revenue"].iloc[-1] != 999  # 10-Q ignored


def test_financial_sic():
    assert sec.is_financial_sic(6022) and sec.is_financial_sic(6798)
    assert not sec.is_financial_sic(3571) and not sec.is_financial_sic(None)


def test_metrics_and_scores_for_a_quality_compounder():
    df = sec.parse_companyfacts(make_companyfacts())
    ctx = metrics.Context(market="US", price=20.0, shares_outstanding=91, high_52w=32.0,
                          yearly_close={y: 25.0 for y in range(2015, 2025)})
    m = metrics.compute(df, ctx)
    assert m["roic_avg"] > 0.15
    assert m["roic_hit_rate"] == 1.0
    assert m["fcf_positive_rate"] == 1.0
    assert m["revenue_cagr"] == pytest.approx(0.08, abs=0.005)
    assert m["share_change"] < 0
    assert m["net_debt_ebitda"] == 0.0  # net cash
    assert m["drawdown_52w"] == pytest.approx(0.375)
    s = scoring.score_company(m, "US")
    assert s["score_quality"] > 70
    assert "score_pabrai" not in s  # the Pabrai stage was removed
    # info-only metrics do not move the score
    worse = {**m, "drawdown_52w": 0.0, "revenue_cagr": -0.2, "peg": 99.0, "altman_z": 0.1}
    assert scoring.score_company(worse, "US")["total"] == pytest.approx(s["total"])
    assert 0 <= s["total"] <= 100
    assert s["coverage"] > 0.8
    assert m["pe"] == pytest.approx(1820 / df["net_income"].iloc[-1])
    assert m["peg"] == pytest.approx(m["pe"] / (m["eps_cagr"] * 100))


def test_score_metric_direction():
    assert scoring.score_metric("roic_avg", 0.20) == 100
    assert scoring.score_metric("roic_avg", 0.05) == 0
    assert scoring.score_metric("net_debt_ebitda", 0.0) == 100  # lower is better
    assert scoring.score_metric("net_debt_ebitda", 2.0) == pytest.approx(50)
    assert scoring.score_metric("roic_avg", None) is None


def _dfp_csv(rows, stmt, year):
    cols = ["CNPJ_CIA", "DT_REFER", "VERSAO", "DENOM_CIA", "CD_CVM", "GRUPO_DFP", "MOEDA", "ESCALA_MOEDA",
            "ORDEM_EXERC", "DT_INI_EXERC", "DT_FIM_EXERC", "CD_CONTA", "DS_CONTA", "VL_CONTA", "ST_CONTA_FIXA"]
    out = [";".join(cols)]
    for code, desc, val in rows:
        out.append(";".join(["12.345.678/0001-90", f"{year}-12-31", "1", "ACME SA", "009999", "x", "REAL", "MIL",
                             "ÚLTIMO", f"{year}-01-01", f"{year}-12-31", code, desc, str(val), "S"]))
        out.append(";".join(["12.345.678/0001-90", f"{year}-12-31", "1", "ACME SA", "009999", "x", "REAL", "MIL",
                             "PENÚLTIMO", f"{year-1}-01-01", f"{year-1}-12-31", code, desc, "1", "S"]))
    return "\n".join(out).encode("latin-1")


def make_dfp_zip(path, year):
    stmts = {
        "BPA": [("1", "Ativo Total", 2000), ("1.01", "Ativo Circulante", 800), ("1.01.01", "Caixa", 150),
                ("1.01.02", "Aplicações Financeiras", 50)],
        "BPP": [("2.01", "Passivo Circulante", 300), ("2.01.04", "Empréstimos e Financiamentos", 40),
                ("2.02", "Passivo Não Circulante", 400), ("2.02.01", "Empréstimos e Financiamentos", 110),
                ("2.03", "Patrimônio Líquido Consolidado", 1300), ("2.03.04", "Reservas de Lucros", 900)],
        "DRE": [("3.01", "Receita de Venda", 1000), ("3.02", "Custo dos Bens", -400), ("3.03", "Resultado Bruto", 600),
                ("3.05", "Resultado Antes do Resultado Financeiro", 300), ("3.06.02", "Despesas Financeiras", -20),
                ("3.07", "Resultado Antes dos Tributos", 280), ("3.08", "Imposto de Renda e CSLL", -80),
                ("3.11", "Lucro/Prejuízo Consolidado do Período", 200)],
        "DFC_MI": [("6.01", "Caixa Líquido Atividades Operacionais", 260),
                   ("6.01.01.02", "Depreciação e amortização", 40),
                   ("6.02.01", "Aquisição de imobilizado", -45), ("6.02.02", "Adições ao intangível", -5),
                   ("6.03.01", "Dividendos pagos", -60)],
    }
    with zipfile.ZipFile(path, "w") as zf:
        for stmt, rows in stmts.items():
            zf.writestr(f"dfp_cia_aberta_{stmt}_con_{year}.csv", _dfp_csv(rows, stmt, year))
        zf.writestr(f"dfp_cia_aberta_composicao_capital_{year}.csv",
                    "CNPJ_CIA;DT_REFER;VERSAO;DENOM_CIA;QT_ACAO_TOTAL_CAP_INTEGR;QT_ACAO_TOTAL_TESOURO\n"
                    "12.345.678/0001-90;2024-12-31;1;ACME SA;1000;20\n".encode("latin-1"))


def test_cvm_parse_year(tmp_path):
    path = tmp_path / "dfp_cia_aberta_2024.zip"
    make_dfp_zip(path, 2024)
    df = cvm.parse_dfp_year(path)
    assert len(df) == 1
    r = df.iloc[0]
    assert r["revenue"] == 1_000_000  # thousands -> units
    assert r["cogs"] == 400_000 and r["interest_expense"] == 20_000 and r["income_tax"] == 80_000
    assert r["cash"] == 200_000 and r["total_debt"] == 150_000 and r["total_liabilities"] == 700_000
    assert r["capex"] == 50_000 and r["depreciation"] == 40_000 and r["dividends_paid"] == 60_000
    assert r["shares_diluted"] == 980
    assert r["fiscal_year"] == 2024 and r["cd_cvm"] == "9999"


def test_register_flags():
    cad = pd.DataFrame({"CNPJ_CIA": ["1", "2"], "CD_CVM": ["1", "2"], "SIT": ["ATIVO", "CANCELADA"],
                        "SETOR_ATIV": ["Bancos", "Energia Elétrica"], "CONTROLE_ACIONARIO": ["PRIVADO", "ESTATAL"]})
    reg = cvm.parse_register(cad)
    assert list(reg["is_financial"]) == [True, False]
    assert list(reg["state_controlled"]) == [False, True]
    assert list(reg["active"]) == [True, False]


def test_end_to_end_ranking(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    df = sec.parse_companyfacts(make_companyfacts())
    db.upsert_company(conn, company_id="US:1", market="US", name="Good Co", ticker="GOOD", is_financial=0)
    db.replace_fundamentals(conn, "US:1", df)
    db.upsert_market(conn, company_id="US:1", as_of="2026-12-01", price=20.0, shares_outstanding=91,
                     high_52w=32.0, avg_daily_value=1e6, dividend_yield=0.01)
    db.upsert_company(conn, company_id="US:2", market="US", name="Thin Co", ticker="THIN", is_financial=0)
    db.replace_fundamentals(conn, "US:2", df.tail(2))
    conn.commit()
    ranking = scoring.build_ranking(conn)
    top = ranking.iloc[0]
    assert top["ticker"] == "GOOD" and top["rank"] == 1 and top["eligible"]
    thin = ranking[ranking.ticker == "THIN"].iloc[0]
    assert not thin["eligible"] and "short history" in thin["flags"]

    from value_screener import report
    csv_path, md_path = report.write(ranking, tmp_path / "out")
    assert "GOOD" in md_path.read_text()


def test_market_snapshot():
    from value_screener.sources import market
    idx = pd.date_range("2016-01-01", periods=2600, freq="D")
    hist = pd.DataFrame({"Close": [10.0] * 2599 + [8.0], "Volume": 1000, "Dividends": 0.0}, index=idx)
    hist.loc[idx[-10], "Dividends"] = 0.4
    snap = market.market_snapshot(hist, 50.0)
    assert snap["price"] == 8.0 and snap["high_52w"] == 10.0
    assert snap["dividend_yield"] == pytest.approx(0.05)
    closes = market.yearly_closes(hist)
    assert closes[2016] == 10.0 and closes[max(closes)] == 8.0
    assert market.yahoo_symbol("BR", "WEGE3") == "WEGE3.SA" and market.yahoo_symbol("US", "BRK.B") == "BRK-B"


def test_sec_user_agent_is_cleaned(tmp_path):
    client = sec.SecClient(user_agent="Jane Doe\njane@example.com \n", cache_dir=tmp_path)
    assert client.session.headers["User-Agent"] == "Jane Doe jane@example.com"


def test_update_rates(tmp_path, monkeypatch):
    from value_screener.sources import market

    def fake(series, start, end):
        if series == market.SELIC_TARGET:
            return [{"data": "10/12/2026", "valor": "15,00"}]
        return [{"data": f"01/{m:02d}/{start.year}", "valor": "0,50"} for m in range(1, 13)]

    monkeypatch.setattr(market, "_sgs", fake)
    conn = db.connect(tmp_path / "r.db")
    out = market.update_rates(conn)
    assert out["selic"] == pytest.approx(0.15)
    assert db.get_macro(conn, "ipca_2017") == pytest.approx(1.005 ** 12 - 1)


@pytest.mark.parametrize("label,val,expected", [
    ("Imobilizado", -2563450, 2563450),                    # WEG
    ("Adições ao Imobilizado", -33390000, 33390000),       # Vale
    ("(Acréscimo) reduçãodo imobilizado", -34480, 34480),  # Cury
])
def test_capex_label_variants(label, val, expected):
    sub = pd.DataFrame({"CD_CONTA": ["6.02.02", "6.02.04", "6.02.09"],
                        "DESC": [cvm._norm(label), cvm._norm("Recebimento na venda de Ativo Imobilizado"),
                                 cvm._norm("Aquisição de empresa")],
                        "VALUE": [val, 49783.0, -200575.0]})
    assert cvm._capex(sub) == expected


def test_dashboard_export(tmp_path):
    import json
    from value_screener import dashboard
    conn = db.connect(tmp_path / "t.db")
    df = sec.parse_companyfacts(make_companyfacts())
    db.upsert_company(conn, company_id="US:1", market="US", name="Good Co", ticker="GOOD", is_financial=0)
    db.replace_fundamentals(conn, "US:1", df)
    db.upsert_market(conn, company_id="US:1", as_of="2026-12-01", price=20.0, shares_outstanding=91,
                     high_52w=32.0, avg_daily_value=1e6, dividend_yield=0.01)
    conn.commit()
    out = dashboard.export(conn, scoring.build_ranking(conn), tmp_path / "d.json")
    data = json.loads(out.read_text())
    c = data["companies"][0]
    assert c["ticker"] == "GOOD" and c["rank"] == 1 and len(c["h"]["year"]) == 10
    assert c["pts"]["roic_avg"] == 100 and "pe" in c["m"]
    assert c["mrank"] == 1 and len(c["h"]["ebit_margin"]) == 10 and len(c["h"]["net_margin"]) == 10
    assert "shares" not in c["h"] and data["previous"]["top"] == {"US": [], "BR": []}


def test_market_ranks():
    from value_screener import dashboard
    cs = [{"market": "US", "rank": 1}, {"market": "BR", "rank": 2}, {"market": "US", "rank": 3}, {"market": "BR", "rank": None}]
    dashboard.add_market_ranks(cs)
    assert [c["mrank"] for c in cs] == [1, 1, 2, None]


def test_fix_share_units():
    f = pd.DataFrame({"fiscal_year": [2024, 2025], "shares_diluted": [4268.72e3, 4268779e3],
                      "net_income": [30e9, 12e9], "eps_diluted": [7000.0, 2.8]})
    out = scoring.fix_share_units(f, 4.27e9)
    assert out["shares_diluted"].tolist() == pytest.approx([4268.72e6, 4268.779e6])
    assert out["eps_diluted"].iloc[0] == pytest.approx(30e9 / 4268.72e6)


def test_cvm_financing_outflows():
    rows = [("6.03.01", "Captação de empréstimos", 500.0), ("6.03.02", "Amortização de empréstimos e financiamentos", -300.0),
            ("6.03.03", "Juros pagos", -80.0), ("6.03.04", "Pagamento de arrendamento", -20.0),
            ("6.03.05", "Dividendos pagos", -100.0), ("6.03.06", "Juros sobre capital próprio pagos", -50.0),
            ("6.03.07", "Recompra de ações", -40.0), ("6.03.02.01", "detalhe", -300.0)]
    sub = pd.DataFrame({"CD_CONTA": [r[0] for r in rows], "DESC": [cvm._norm(r[1]) for r in rows],
                        "VALUE": [r[2] for r in rows]})
    repaid, raised, out = cvm._financing_outflows(sub)
    assert repaid == 300 and raised == 500 and out == 400  # shareholders excluded


def test_fcfe_and_fcf_to_ev():
    df = sec.parse_companyfacts(make_companyfacts())
    df["fin_outflows"] = 100.0
    df["debt_repaid"] = 60.0
    df["debt_raised"] = 20.0
    m = metrics.compute(df, metrics.Context(market="US", price=20.0, shares_outstanding=91, high_52w=32.0))
    fcf3 = (df["ocf"] - df["capex"]).tail(3).mean()
    ev = 1820 + (150 - 200)
    assert m["fcf_yield"] == pytest.approx(fcf3 / ev)
    # other outflows 40, net borrowing -40
    assert m["fcfe_yield"] == pytest.approx((fcf3 - 40 - 40) / 1820)
    assert metrics.fcfe_year({"ocf": 100, "capex": 10, "debt_repaid": 50, "debt_raised": 80, "fin_outflows": 55}) == 115


def test_monthly_closes():
    import pandas as pd
    from value_screener.sources.market import monthly_closes
    idx = pd.to_datetime(["2025-01-02", "2025-01-31", "2025-02-03", "2025-02-27"]).tz_localize("America/New_York")
    hist = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    assert monthly_closes(hist) == {"2025-01": 2.0, "2025-02": 4.0}


def test_merge_qualitative(tmp_path):
    import json
    import pandas as pd
    from value_screener import dashboard
    recent = pd.Timestamp.today().strftime("%Y-%m")
    qual = tmp_path / "q.json"
    qual.write_text(json.dumps({"companies": {"US-1": {"overview": "x", "bad_press": [
        {"date": recent, "headline": "new"}, {"date": "2019-01", "headline": "old"}]}}}))
    data = tmp_path / "d.json"
    data.write_text(json.dumps({"companies": [{"id": "US-1"}, {"id": "BR-2"}]}))
    assert dashboard.merge_qualitative(data, qual) == 1
    out = json.loads(data.read_text())["companies"]
    assert [b["headline"] for b in out[0]["q"]["bad_press"]] == ["new"] and out[1]["q"] is None


def test_fill_gaps_from_yahoo(tmp_path):
    import pandas as pd
    from value_screener import db
    from value_screener.sources.market import fill_gaps_from_yahoo
    conn = db.connect(tmp_path / "t.db")
    conn.execute("INSERT INTO fundamentals (company_id, fiscal_year, period_end, revenue, gross_profit) "
                 "VALUES ('US:1', 2025, '2025-12-31', 100, NULL)")

    class Tk:
        income_stmt = pd.DataFrame({pd.Timestamp("2025-12-31"): [25.0, 75.0]}, index=["Gross Profit", "Cost Of Revenue"])
        balance_sheet = pd.DataFrame({pd.Timestamp("2025-12-31"): [900.0]}, index=["Total Debt"])

    assert fill_gaps_from_yahoo(conn, "US:1", Tk()) == 3
    assert conn.execute("SELECT gross_profit, cogs, total_debt FROM fundamentals").fetchone() == (25.0, 75.0, 900.0)


def test_flagged_companies_go_to_review_list():
    from value_screener import config
    assert abs(sum(config.STAGE_WEIGHTS.values()) - 1) < 1e-9
    assert config.STAGE_WEIGHTS["price"] == 0.44 and config.STAGE_WEIGHTS["quality"] == 0.28 and "pabrai" not in config.STAGE_WEIGHTS


def test_merge_history_appends_and_detects_splits():
    import pandas as pd
    from value_screener.sources.market import merge_history
    idx = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"])
    old = pd.DataFrame({"Close": [1.0, 2.0, 3.0], "Stock Splits": [0.0, 0.0, 0.0]}, index=idx)
    new = pd.DataFrame({"Close": [3.1, 4.0], "Stock Splits": [0.0, 0.0]}, index=pd.to_datetime(["2026-01-06", "2026-01-07"]))
    merged, refresh = merge_history(old, new)
    assert not refresh and list(merged["Close"]) == [1.0, 2.0, 3.1, 4.0]
    split = pd.DataFrame({"Close": [2.0], "Stock Splits": [2.0]}, index=pd.to_datetime(["2026-01-08"]))
    assert merge_history(old, split)[1] is True
    assert merge_history(None, new)[0].equals(new)


def test_split_download_shapes():
    import pandas as pd
    from value_screener.sources.market import _split_download
    idx = pd.to_datetime(["2026-01-02"])
    cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["Close", "Volume"]])
    data = pd.DataFrame([[1.0, 10, 2.0, 20]], index=idx, columns=cols)
    out = _split_download(data, ["AAA", "BBB"])
    assert out["BBB"]["Close"].iloc[0] == 2.0 and set(out) == {"AAA", "BBB"}


def test_info_only_metric_not_scored():
    from value_screener import config, scoring
    base = {k: None for k in config.THRESHOLDS}
    base.update({"roic_avg": 0.2, "net_debt_ebitda": 0.5, "pe": 8.0})
    a = scoring.score_company({**base, "altman_z": 0.5}, "US")
    b = scoring.score_company({**base, "altman_z": 9.0}, "US")
    assert a["total"] == b["total"] and a["score_safety"] == b["score_safety"]


def test_price_to_book_info_only():
    from value_screener import scoring
    m = {"earnings_yield": 0.08, "fcf_yield": 0.05}
    for mk in ("US", "BR"):
        base = scoring.score_company(m, mk)
        assert scoring.score_company({**m, "pb": 0.5}, mk) == scoring.score_company({**m, "pb": 9.0}, mk)
        assert scoring.score_company({**m, "pb": 0.5}, mk)["total"] == base["total"]


def test_dividend_yield_scored_in_brazil_only():
    from value_screener import scoring
    m = {"earnings_yield": 0.08, "fcf_yield": 0.05}
    us = scoring.score_company({**m, "dividend_yield": 0.10}, "US")["score_price"]
    assert us == scoring.score_company(m, "US")["score_price"]
    assert scoring.score_company({**m, "dividend_yield": 0.10}, "BR")["score_price"] > us


def test_parse_tickers_handles_cvm_quirks(tmp_path):
    import zipfile
    from value_screener.sources import cvm
    rows = [
        ("09346601000125", "B3SA3", "", "Novo Mercado"),         # digit inside the code
        ("45242914000105", "CEAB3", "2019-10-28", "Novo Mercado"),  # stale end date, still trades
        ("33042730000104", "4030", "", "Basico"),                # CVM code instead of a ticker
        ("30306294000145", "000000", "", "Nivel 2"),             # zeros
        ("11111111000111", "ABCD4", "", ""),
        ("11111111000111", "ABCD3", "2020-01-01", ""),           # ended class loses to an active one
    ]
    csv = "CNPJ_Companhia;Codigo_Negociacao;Data_Fim_Negociacao;Segmento\n" + "\n".join(";".join(r) for r in rows)
    z = tmp_path / "fca.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("fca_cia_aberta_valor_mobiliario_2026.csv", csv.encode("latin-1"))
    t = dict(zip(cvm.parse_tickers(z)["cnpj"], cvm.parse_tickers(z)["ticker"]))
    assert t["09346601000125"] == "B3SA3" and t["45242914000105"] == "CEAB3" and t["11111111000111"] == "ABCD4"
    assert "33042730000104" not in t and "30306294000145" not in t
    from value_screener import config
    assert config.BR_TICKER_OVERRIDES["4030"] == "CSNA3"


def _fact(start, end, val, form="10-Q", filed="2026-11-01"):
    f = {"end": end, "val": val, "form": form, "filed": filed}
    if start:
        f["start"] = start
    return f


def test_sec_ltm_from_year_to_date():
    import pandas as pd
    from value_screener.sources import sec
    facts = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            _fact("2025-01-01", "2025-12-31", 1000, "10-K", "2026-02-20"),
            _fact("2026-01-01", "2026-09-30", 900),          # 9 months this year
            _fact("2025-01-01", "2025-09-30", 700),          # same 9 months last year
            _fact("2026-07-01", "2026-09-30", 320)]}},       # the quarter alone is ignored
        "NetIncomeLoss": {"units": {"USD": [
            _fact("2025-01-01", "2025-12-31", 100, "10-K", "2026-02-20"),
            _fact("2026-01-01", "2026-09-30", 50), _fact("2025-01-01", "2025-09-30", 80)]}},
        "StockholdersEquity": {"units": {"USD": [
            _fact(None, "2025-12-31", 500, "10-K"), _fact(None, "2026-09-30", 650)]}},
    }}}
    annual = pd.DataFrame([{"period_end": "2024-12-31"}, {"period_end": "2025-12-31"}])
    row = sec.parse_ltm(facts, annual)
    assert row["period_end"] == "2026-09-30" and row["annual_end"] == "2025-12-31"
    assert row["revenue"] == 1200 and row["net_income"] == 70 and row["equity"] == 650
    # no quarter after the annual report -> nothing
    annual2 = pd.DataFrame([{"period_end": "2026-12-31"}])
    assert sec.parse_ltm(facts, annual2) is None


def test_ltm_used_only_for_current_metrics():
    import pandas as pd
    from value_screener import metrics
    years = pd.DataFrame([{"fiscal_year": y, "period_end": f"{y}-12-31", "net_income": 100.0, "ebit": 150.0,
                           "equity": 1000.0, "total_assets": 2000.0, "revenue": 1000.0, "ocf": 120.0, "capex": 20.0,
                           "total_debt": 0.0, "cash": 50.0, "shares_diluted": 100.0, "eps_diluted": 1.0}
                          for y in range(2018, 2026)])
    ctx = metrics.Context(market="US", price=20.0, shares_outstanding=100.0)
    base = metrics.compute(years, ctx)
    ltm = {"period_end": "2026-09-30", "net_income": 50.0, "ebit": 80.0, "equity": 1000.0}
    new = metrics.compute(years, ctx, ltm)
    assert base["pe"] == 20.0 and new["pe"] == 40.0 and new["ltm_end"] == "2026-09-30"
    assert new["roe_avg"] == base["roe_avg"]            # averages stay on full years
    old_ltm = {**ltm, "period_end": "2025-06-30"}       # older than the annual report: ignored
    assert metrics.compute(years, ctx, old_ltm)["pe"] == 20.0


def test_cvm_ltm_row():
    import pandas as pd
    from value_screener.sources import cvm
    def lines(vals, stmt_of):
        return pd.DataFrame([{"CD_CONTA": k, "VALUE": v, "DESC": "x", "STMT": stmt_of(k)} for k, v in vals.items()])
    stmt = lambda k: "DRE" if k.startswith("3") else ("DFC_MI" if k.startswith("6") else ("BPA" if k.startswith("1") else "BPP"))
    cur = lines({"3.01": 900.0, "3.11": 50.0, "6.01": 60.0, "2.03": 650.0, "1": 2000.0}, stmt)
    prior = lines({"3.01": 700.0, "3.11": 80.0, "6.01": 40.0, "2.03": 500.0}, stmt)
    annual = {"period_end": "2025-12-31", "revenue": 1000.0, "net_income": 100.0, "ocf": 90.0}
    row = cvm.ltm_row(annual, "2026-09-30", cur, prior)
    assert row["revenue"] == 1200 and row["net_income"] == 70 and row["ocf"] == 110 and row["equity"] == 650
    assert cvm.ltm_row({**annual, "period_end": "2024-12-31"}, "2026-09-30", cur, prior) is None
