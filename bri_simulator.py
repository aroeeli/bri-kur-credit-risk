"""
Simulated micro and small business lending book for a portfolio case study (BRI KUR, 2022-2025).

All data is synthetic. It is not BRI's data. Public figures were used only to keep the scale and the
product rules plausible: KUR Super Mikro up to Rp10 m at 3% a year, KUR Mikro Rp10-100 m and KUR Kecil
Rp100-500 m at 6-9% depending on how many times the borrower has used KUR, no collateral up to Rp100 m,
and loan quality graded by days past due into the five OJK collectibility grades.

Files written (seeded: the same data on every run)
  applications.csv   one row per loan application, with the decision taken under the old policy
  loans.csv          one row per disbursed loan
  repayments.csv     one row per loan per month on the books: days past due, balance, savings, app activity
  macro.csv          monthly drivers used in the stress test (BI-Rate, food inflation, drought index)

usage:  python bri_simulator.py [folder]
"""
import os
import sys
import numpy as np
import pandas as pd

START = pd.Period('2022-01', 'M')
LAST_APP = pd.Period('2025-12', 'M')     # last application month
SNAPSHOT = pd.Period('2025-12', 'M')     # last month on the books

SECTORS = {'Agriculture': .36, 'Trade': .33, 'Services': .13, 'Food & lodging': .07,
           'Manufacturing': .06, 'Fisheries': .03, 'Transport': .02}
SECTOR_RISK = {'Agriculture': .20, 'Trade': .0, 'Services': -.05, 'Food & lodging': .15,
               'Manufacturing': .05, 'Fisheries': .30, 'Transport': .10}
REGIONS = {'Java': .55, 'Sumatra': .21, 'Sulawesi': .09, 'Kalimantan': .06, 'Bali & Nusa Tenggara': .06,
           'Maluku & Papua': .03}
REGION_RISK = {'Java': 0, 'Sumatra': .10, 'Sulawesi': .15, 'Kalimantan': .05, 'Bali & Nusa Tenggara': .10,
               'Maluku & Papua': .35}
CHANNELS = {'Branch unit': .62, 'BRILink agent referral': .23, 'Digital application': .15}
CHANNEL_RISK = {'Branch unit': 0, 'BRILink agent referral': .05, 'Digital application': .20}
SLIK = {'New to credit': .33, 'Clean': .52, 'Past Kol 2': .12, 'Past Kol 3+': .03}
SLIK_RISK = {'New to credit': .35, 'Clean': 0, 'Past Kol 2': .65, 'Past Kol 3+': 1.35}


def _lookup(table, keys):
    return pd.Series(keys).map(table).to_numpy(float)


def _lebaran_months():
    # Eid al-Fitr months 2022-2025: spending rises, instalments slip in the month and the one after
    return {pd.Period(m, 'M') for m in ('2022-05', '2023-04', '2024-04', '2025-03')}


def _annuity(p, r_year, n):
    r = r_year / 12
    return np.where(r > 0, p * r / (1 - (1 + r) ** -n), p / n)


def macro_table():
    months = pd.period_range(START, SNAPSHOT, freq='M')
    t = np.arange(len(months))
    bi = np.interp(t, [0, 6, 16, 21, 33, 35, 41, 47], [3.50, 3.50, 6.00, 6.00, 6.25, 6.00, 5.25, 4.75])
    # dry-season drought index (El Nino 2023 peaks in Sep-Nov 2023), 0 = normal
    drought = np.exp(-((t - 22) / 3.2) ** 2) * 1.0 + 0.15 * np.maximum(0, np.sin((t % 12 - 5) / 12 * 2 * np.pi))
    food = 3.5 + 2.0 * np.exp(-((t - 24) / 4) ** 2) + 1.2 * np.exp(-((t - 9) / 3) ** 2)
    return pd.DataFrame({'month': months.astype(str), 'bi_rate_pct': bi.round(2),
                         'food_inflation_pct': food.round(2), 'drought_index': drought.round(3)})


def simulate(out='data', n_apps=340_000, seed=20251231):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    months = pd.period_range(START, LAST_APP, freq='M')
    leb = _lebaran_months()

    # ---------------- applications ----------------
    w = np.array([1.012 ** i * (0.75 if m in leb else 1.0) * (1.12 if (m - 1) in leb else 1.0)
                  for i, m in enumerate(months)])
    app_m = rng.choice(len(months), size=n_apps, p=w / w.sum())
    app_m.sort()
    year = months[app_m].year.to_numpy()
    day = rng.integers(1, 29, n_apps)
    app_date = pd.to_datetime([f'{months[m]}-{d:02d}' for m, d in zip(app_m, day)])

    prod = rng.choice(['KUR Super Mikro', 'KUR Mikro', 'KUR Kecil'], n_apps, p=[.24, .63, .13])
    plafon = np.where(prod == 'KUR Super Mikro', np.clip(rng.lognormal(np.log(7.5e6), .30, n_apps), 2e6, 10e6),
             np.where(prod == 'KUR Mikro', np.clip(rng.lognormal(np.log(38e6), .55, n_apps), 10.5e6, 100e6),
                      np.clip(rng.lognormal(np.log(190e6), .45, n_apps), 105e6, 500e6)))
    plafon = (plafon / 5e5).round() * 5e5
    tenor = np.where(prod == 'KUR Super Mikro', rng.choice([12, 18, 24, 36], n_apps, p=[.35, .2, .3, .15]),
            np.where(prod == 'KUR Mikro', rng.choice([12, 24, 36, 48, 60], n_apps, p=[.12, .28, .32, .12, .16]),
                     rng.choice([24, 36, 48, 60], n_apps, p=[.15, .35, .2, .3])))
    access = np.minimum(1 + rng.poisson(.75, n_apps), 4)            # how many times the borrower has used KUR
    access = np.where(prod == 'KUR Super Mikro', 1, access)
    rate = np.where(prod == 'KUR Super Mikro', .03, .06 + .01 * (access - 1))
    inst = _annuity(plafon, rate, tenor)

    sector = rng.choice(list(SECTORS), n_apps, p=list(SECTORS.values()))
    region = rng.choice(list(REGIONS), n_apps, p=list(REGIONS.values()))
    channel = rng.choice(list(CHANNELS), n_apps, p=list(CHANNELS.values()))
    channel = np.where((year >= 2024) & (rng.random(n_apps) < .10), 'Digital application', channel)
    # KUR policy pushes banks to lend to more first-time borrowers each year, so the mix drifts
    slik = rng.choice(list(SLIK), n_apps, p=list(SLIK.values()))
    push = rng.random(n_apps) < np.select([year == 2024, year >= 2025], [.10, .28], 0)
    slik = np.where(push & (slik == 'Clean'), 'New to credit', slik)
    slik = np.where(access > 1, np.where(rng.random(n_apps) < .85, 'Clean', 'Past Kol 2'), slik)
    owner_age = np.clip(rng.normal(42, 10, n_apps), 19, 72).round()
    female = rng.random(n_apps) < .46
    biz_age = np.minimum(np.clip(rng.gamma(2.2, 2.6, n_apps), .5, 40), owner_age - 17).round(1)
    dsr = np.clip(rng.beta(3.2, 6.5, n_apps) * (1.05 + .04 * (year == 2024) + .10 * (year >= 2025)), .05, .95)   # instalment / monthly net income
    net_income = (inst / dsr / 1e4).round() * 1e4
    margin = np.clip(rng.normal(.24, .07, n_apps), .08, .55)
    revenue = (net_income / margin / 1e4).round() * 1e4
    other_loans = rng.poisson(np.where(slik == 'New to credit', .05, .55), n_apps)
    brimo = rng.random(n_apps) < np.where(owner_age < 45, .62, .38)
    saver = rng.random(n_apps) < .74
    sav_ratio = np.where(saver, rng.lognormal(np.log(1.6), .9, n_apps), 0)   # savings / instalment
    savings = (sav_ratio * inst / 1e4).round() * 1e4
    collateral = np.where(prod == 'KUR Kecil', (plafon * rng.uniform(1.0, 1.6, n_apps) / 1e6).round() * 1e6,
                          np.where((prod == 'KUR Mikro') & (rng.random(n_apps) < .08),
                                   (plafon * rng.uniform(.6, 1.2, n_apps) / 1e6).round() * 1e6, 0))

    # true (hidden) credit quality: what the bank partly sees, plus things it does not
    noise = rng.normal(0, .55, n_apps)
    risk = (2.4 * (dsr - .32) + _lookup(SLIK_RISK, slik) - .28 * np.log1p(biz_age)
            - .55 * np.minimum(sav_ratio, 6) / 6 + _lookup(SECTOR_RISK, sector)
            + _lookup(REGION_RISK, region) + _lookup(CHANNEL_RISK, channel)
            - .30 * brimo - .18 * (access > 1) - .28 * (collateral > 0) + .12 * (owner_age < 25)
            + .10 * (owner_age > 62) - .10 * female + .10 * np.minimum(other_loans, 3)
            + .10 * (prod == 'KUR Kecil') + noise)

    # the old approval policy: hard rules plus an analyst judgement that sees part of the risk
    judged = risk - noise + rng.normal(0, 1.4, n_apps)
    approve = (dsr <= .70) & (slik != 'Past Kol 3+') & (judged < np.quantile(judged, .84))
    n_loan = int(approve.sum())

    apps = pd.DataFrame({
        'app_id': np.arange(1, n_apps + 1) + 5_000_000, 'app_date': app_date.strftime('%Y-%m-%d'),
        'product': prod, 'requested_amount': plafon.astype(np.int64), 'tenor_months': tenor,
        'interest_rate': rate, 'kur_access_count': access, 'sector': sector, 'region': region,
        'channel': channel, 'slik_history': slik, 'owner_age': owner_age.astype(int), 'female_owner': female.astype(int),
        'business_age_years': biz_age, 'monthly_revenue': revenue.astype(np.int64),
        'monthly_net_income': net_income.astype(np.int64), 'other_active_loans': other_loans,
        'brimo_user': brimo.astype(int), 'avg_savings_6m': savings.astype(np.int64),
        'collateral_value': collateral.astype(np.int64),
        'decision': np.where(approve, 'Approved', 'Rejected')})

    # ---------------- loans ----------------
    li = np.flatnonzero(approve)
    disb = app_m[li] + (day[li] > 20)                                  # month index of disbursement
    loans = pd.DataFrame({
        'loan_id': np.arange(1, n_loan + 1) + 90_000_000, 'app_id': apps.app_id.to_numpy()[li],
        'disbursement_month': [str(START + int(m)) for m in disb], 'product': prod[li],
        'amount': plafon[li].astype(np.int64), 'tenor_months': tenor[li], 'interest_rate': rate[li],
        'monthly_instalment': inst[li].round(-2).astype(np.int64), 'guaranteed_share': 0.70})

    # ---------------- monthly performance ----------------
    mac = macro_table()
    drought = mac.drought_index.to_numpy()
    n_m = len(pd.period_range(START, SNAPSHOT, freq='M'))
    r_l = risk[li]
    sec_l = sector[li]
    agri = np.isin(sec_l, ['Agriculture', 'Fisheries'])
    bal = plafon[li].astype(float)
    rm = rate[li] / 12
    ins = inst[li]
    state = np.zeros(n_loan, np.int16)             # missed instalments in arrears
    status = np.zeros(n_loan, np.int8)             # 0 not yet, 1 active, 2 repaid, 3 prepaid, 4 written off
    stress = np.zeros(n_loan)
    paid_n = np.zeros(n_loan, np.int16)
    sav_base = np.maximum(savings[li], 0).astype(float)
    tx_base = np.where(brimo[li], rng.gamma(3, 6, n_loan), 0)
    c0 = -3.95                                    # calibrated: about 5% of loans reach 90+ dpd within 12 months
    rows = []
    for t in range(n_m):
        mon = START + t
        newly = (disb == t) & (status == 0)
        status[newly] = 1
        act = np.flatnonzero(status == 1)
        if act.size == 0:
            continue
        mob = t - disb[act]
        stress[act] = .85 * stress[act] + rng.normal(0, .45, act.size)
        season = (.22 if mon in leb or (mon - 1) in leb else 0) + (-.12 if mon.month in (3, 4, 8, 9) else 0)
        shock = .8 * drought[t] * agri[act] + .25 * (2023 == mon.year)
        mob_curve = np.where(mob < 3, -1.2, np.where(mob < 18, .25, -.15))
        logit = c0 + 1.45 * r_l[act] + 1.0 * stress[act] + season + shock + mob_curve
        p_miss = 1 / (1 + np.exp(-logit))
        u = rng.random(act.size)
        k = state[act]
        cur = k == 0
        new_k = k.copy()
        miss = cur & (u < p_miss) & (mob >= 1)
        new_k[miss] = 1
        # in arrears: cure (pay everything due), pay one instalment and stay, or slip one more month
        arr = ~cur
        kk = np.minimum(k[arr], 6)
        adj = np.exp(-.35 * (r_l[act][arr] - .3) - .4 * stress[act][arr])
        p_cure = np.clip(np.array([0, .38, .22, .10, .05, .03, .02])[kk] * adj, 0, .9)
        p_stay = np.array([0, .30, .26, .16, .09, .06, .04])[kk]
        v = rng.random(arr.sum())
        nk = np.where(v < p_cure, 0, np.where(v < p_cure + p_stay, k[arr], k[arr] + 1))
        new_k[arr] = nk
        paid_now = (new_k == 0) | ((new_k == k) & ~cur)
        # balance: principal falls only when an instalment is paid
        b = bal[act]
        interest = b * rm[act]
        n_paid = np.where(new_k == 0, np.where(cur, 1, k + 1), np.where((new_k == k) & ~cur, 1, 0))
        principal = np.minimum(b, np.maximum(ins[act] - interest, 0) * n_paid)
        b = np.maximum(b - principal, 0)
        bal[act] = b
        state[act] = new_k
        paid_n[act] += n_paid.astype(np.int16)
        dpd = np.where(new_k > 0, new_k * 30 - rng.integers(0, 30, act.size), 0)
        sav = sav_base[act] * np.exp(-.6 * stress[act] - .35 * (new_k > 0) + rng.normal(0, .22, act.size))
        tx = rng.poisson(tx_base[act] * np.exp(-.5 * stress[act] - .3 * (new_k > 0)))
        rows.append(pd.DataFrame({'loan_id': loans.loan_id.to_numpy()[act], 'month': str(mon), 'mob': mob,
                                  'dpd': dpd.astype(np.int16), 'outstanding': b.round(-3).astype(np.int64),
                                  'paid': paid_now.astype(np.int8),
                                  'savings_balance': (sav / 1e3).round().astype(np.int64) * 1000,
                                  'brimo_txn': tx.astype(np.int16)}))
        # exits after this month
        done = (b <= 1) & (new_k == 0)
        status[act[done]] = 2
        pre = (new_k == 0) & ~done & (rng.random(act.size) < .006 + .004 * (mob > 12))
        status[act[pre]] = 3
        wo = new_k >= 12                                            # about 360 days past due: written off
        status[act[wo]] = 4
    rep = pd.concat(rows, ignore_index=True)

    # ---------------- the data problems real extracts carry ----------------
    a = apps.copy()
    dup = a.sample(frac=.0005, random_state=seed)
    a = pd.concat([a, dup]).sort_values('app_id', kind='stable').reset_index(drop=True)
    miss_inc = a.sample(frac=.004, random_state=seed + 1).index
    a.loc[miss_inc, 'monthly_net_income'] = np.nan
    neg = a.sample(frac=.0002, random_state=seed + 2).index
    a.loc[neg, 'monthly_revenue'] = -a.loc[neg, 'monthly_revenue']
    old = a.sample(frac=.0003, random_state=seed + 3).index
    a.loc[old, 'business_age_years'] = a.loc[old, 'owner_age'] + 5
    a['region'] = a['region'].where(rng.random(len(a)) > .002, a['region'].str.upper())
    rdup = rep.sample(frac=.0001, random_state=seed + 4)
    rep = pd.concat([rep, rdup]).sort_values(['loan_id', 'month'], kind='stable').reset_index(drop=True)

    paths = {'applications': f'{out}/applications.csv', 'loans': f'{out}/loans.csv',
             'repayments': f'{out}/repayments.csv', 'macro': f'{out}/macro.csv'}
    a.to_csv(paths['applications'], index=False)
    loans.to_csv(paths['loans'], index=False)
    rep.to_csv(paths['repayments'], index=False)
    mac.to_csv(paths['macro'], index=False)
    return paths


if __name__ == '__main__':
    import time
    t0 = time.time()
    p = simulate(sys.argv[1] if len(sys.argv) > 1 else 'data')
    print({k: v for k, v in p.items()}, f'{time.time() - t0:.1f}s')
