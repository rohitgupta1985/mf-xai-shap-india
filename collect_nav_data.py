import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------- settings ----------------
START, END = "2023-06-15", "2026-06-12"   # study window (same as v1)
PLAN = "Direct"                            # "Direct" or "Regular"
TARGET = {"Equity": 17, "Debt": 17, "Hybrid": 16}
MAX_PER_SUBCAT = 3                         # spread across sub-categories
MAX_PER_FUND_HOUSE = 4                     # avoid one AMC dominating
MAX_MISSING_PCT = 10.0                     # vs. Mon-Fri days; ~6% are NSE holidays
MAX_GAP_DAYS = 7                           # longest allowed gap between NAVs
# near-constant NAV funds (accrue a fixed daily yield) - keep only a few
SUBCAT_CAPS = {"Overnight Fund": 1, "Liquid Fund": 1, "Money Market Fund": 1}
SEED = 42
SLEEP = 0.4                                # be polite to the free API
# ------------------------------------------

BASE = "https://api.mfapi.in/mf"
OUT = Path("data")
CACHE = OUT / "raw_cache"
CACHE.mkdir(parents=True, exist_ok=True)

EXCLUDE = re.compile(
    r"idcw|dividend|bonus|payout|reinvest|segregated|fixed term|fmp|interval|"
    r"series|etf|fund of fund|fof|index|close|matured|unclaimed",
    re.I,
)


def get(url, retries=3):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


def scheme(code):
    f = CACHE / f"{code}.json"
    if f.exists():
        return json.loads(f.read_text())
    js = get(f"{BASE}/{code}")
    f.write_text(json.dumps(js))
    time.sleep(SLEEP)
    return js


def master_list():
    """Cache the AMFI master list too, so the selection is fully reproducible."""
    f = CACHE / "_master_list.json"
    if f.exists():
        return json.loads(f.read_text())
    js = get(BASE)
    f.write_text(json.dumps(js))
    return js


def main():
    allschemes = master_list()
    cands = [
        s for s in allschemes
        if "growth" in s["schemeName"].lower()
        and PLAN.lower() in s["schemeName"].lower()
        and not EXCLUDE.search(s["schemeName"])
    ]
    random.Random(SEED).shuffle(cands)
    print(f"{len(cands)} candidate schemes after name filter")

    bdays = pd.bdate_range(START, END)
    picked = {k: [] for k in TARGET}
    subcat_n, amc_n, log, rows = {}, {}, [], []

    for s in cands:
        if all(len(picked[k]) >= TARGET[k] for k in TARGET):
            break
        code = s["schemeCode"]
        try:
            js = scheme(code)
        except Exception as e:  # noqa: BLE001
            log.append((code, s["schemeName"], "", "", "api_error " + str(e)[:60]))
            continue
        m = js.get("meta", {})
        cat_full = m.get("scheme_category") or ""
        stype = m.get("scheme_type") or ""
        amc = m.get("fund_house") or ""
        main_cat = cat_full.split(" Scheme")[0].strip()
        sub = cat_full.split("-", 1)[-1].strip() if "-" in cat_full else cat_full

        def reject(reason):
            log.append((code, s["schemeName"], cat_full, amc, reason))

        if "open ended" not in stype.lower():
            reject("not open-ended"); continue
        if main_cat not in TARGET:
            reject("category not Equity/Debt/Hybrid"); continue
        if len(picked[main_cat]) >= TARGET[main_cat]:
            reject("category quota full"); continue
        if subcat_n.get(sub, 0) >= SUBCAT_CAPS.get(sub, MAX_PER_SUBCAT):
            reject("sub-category quota full"); continue
        if amc_n.get(amc, 0) >= MAX_PER_FUND_HOUSE:
            reject("fund-house quota full"); continue

        d = pd.DataFrame(js.get("data", []))
        if d.empty:
            reject("no data"); continue
        d["nav_date"] = pd.to_datetime(d["date"], format="%d-%m-%Y")
        d["nav_value"] = pd.to_numeric(d["nav"], errors="coerce")
        d = d[(d.nav_date >= START) & (d.nav_date <= END)].dropna(subset=["nav_value"])
        d = d[d.nav_value > 0].drop_duplicates("nav_date")
        if d.empty or d.nav_date.min() > pd.Timestamp(START) + pd.Timedelta(days=7):
            reject("does not cover start of window"); continue
        if d.nav_date.max() < pd.Timestamp(END) - pd.Timedelta(days=7):
            reject("does not cover end of window"); continue
        miss = 100 * (1 - d.nav_date.isin(bdays).sum() / len(bdays))
        if miss > MAX_MISSING_PCT:
            reject(f"missing {miss:.1f}% business days"); continue
        gap = d.nav_date.sort_values().diff().dt.days.max()
        if gap > MAX_GAP_DAYS:
            reject(f"gap of {gap:.0f} days in NAV history"); continue

        picked[main_cat].append(code)
        subcat_n[sub] = subcat_n.get(sub, 0) + 1
        amc_n[amc] = amc_n.get(amc, 0) + 1
        log.append((code, m.get("scheme_name", s["schemeName"]), cat_full, amc,
                    f"KEPT (missing {miss:.1f}%)"))
        d = d.assign(scheme_code=code, scheme_name=m.get("scheme_name", s["schemeName"]),
                     fund_house=amc, category=main_cat, sub_category=sub)
        rows.append(d[["scheme_code", "scheme_name", "fund_house", "category",
                       "sub_category", "nav_date", "nav_value"]])
        print(f"kept {code:>7} {main_cat:<6} {sub[:30]:<30} "
              f"({sum(map(len, picked.values()))}/{sum(TARGET.values())})")

    out = pd.concat(rows).sort_values(["scheme_code", "nav_date"])
    out.to_csv(OUT / "mutual_fund_nav_data_v2.csv", index=False)
    pd.DataFrame(log, columns=["scheme_code", "scheme_name", "scheme_category",
                               "fund_house", "decision"]).to_csv(
        OUT / "scheme_selection_log.csv", index=False)

    lg = pd.read_csv(OUT / "scheme_selection_log.csv")
    print("\nRejection reasons:")
    print(lg.decision.str.replace(r"\d+(\.\d+)?", "#", regex=True).value_counts().to_string())
    print("\nRows:", len(out), "| Schemes:", out.scheme_code.nunique())
    print(out.groupby("category").scheme_code.nunique())
    short = {k: TARGET[k] - len(v) for k, v in picked.items() if len(v) < TARGET[k]}
    if short:
        print("WARNING: quota not met for", short,
              "- relax MAX_PER_SUBCAT / MAX_PER_FUND_HOUSE and re-run (cache makes it fast).")


if __name__ == "__main__":
    main()
