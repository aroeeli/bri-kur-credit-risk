# BRI KUR: Credit Risk for Micro & Small Business Loans, 2022–2025

A credit-risk case study in Python, by **Muhammad Choirul Anam**.

<a href="https://colab.research.google.com/github/aroeeli/bri-kur-credit-risk/blob/main/bri_kur_credit_risk.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

KUR (Kredit Usaha Rakyat) is Indonesia's subsidised loan programme for micro and small businesses. This notebook follows one simulated KUR book of 340,000 applications, about 278,000 loans and 4.6 million loan-months, and answers four questions a micro-lending risk team faces every year: who to approve, how much to reserve, which borrowers to visit before they fall behind, and what a drought year would cost.

## What it found

- **The book:** Rp6.5 tn outstanding in December 2025, NPL 3.37%, after a peak of 4.20% in Apr 2024 that followed the 2023 El Niño dry season. Fisheries and agriculture carry the highest NPL.
- **Approval:** a 7-fact points scorecard (600 points = 50:1 odds, 20 points to double) reaches AUC 0.724 on unseen 2024 loans, against 0.729 for gradient boosting. Instalment-to-income and SLIK history carry most of the signal.
- **Cut-off:** declining scores below 541 (the lowest 7% of approvals) cuts the bad rate from 4.6% to 3.9% and adds Rp6.6 bn to the programme, but costs the bank Rp8.4 bn, because the KUR guarantor pays 70% of each loss.
- **Reserves (PSAK 71):** probability-weighted ECL of Rp136.0 bn after the guarantee (2.09% of the book); Stage 2 is 4.7% of the balance but 22% of the reserve.
- **Early warning:** visiting the riskiest 5% of current borrowers each month reaches 22% of next-quarter 30+ DPD cases, 4.4× random. Savings falling against their level at application is the strongest signal.
- **Stress:** a replay of the 2023 drought raises reserves 12%; with a 15% income fall on top, 21%.

## Methods

Data audit and typed loading · vintage curves · roll-rate and collectibility (Kol 1–5) transition matrix · out-of-time validation · WoE binning and information value · logistic scorecard with points and reason codes · gradient boosting challenger (AUC, Gini, KS, calibration, PSI) · permutation importance and partial dependence · profit-based cut-off with and without the guarantee · PSAK 71 / IFRS 9 staging with Markov-chain PD, LGD, EAD and three weighted scenarios · early-warning model with a visit-capacity gain curve · drought and income stress test.

## Files

| File | What it is |
|---|---|
| `bri_kur_credit_risk.ipynb` | the analysis, with every output saved |
| `bri_simulator.py` | builds the dataset (seeded: same data every run, about 20 seconds) |

## Run it

Open the notebook in Colab with the badge above and choose **Runtime → Run all**. It downloads the simulator, builds the data and runs end to end in about 3–4 minutes with Colab's standard packages (pandas, NumPy, SciPy, scikit-learn, Matplotlib).

Locally: `python bri_simulator.py data` builds the four CSV files.

## About the data

All data is **simulated** for this portfolio by `bri_simulator.py`. It is not BRI's data, and this project is not affiliated with BRI. Public facts were used only to keep the product rules realistic. The economics in section 12 and the LGD and guarantee figures in section 13 are planning assumptions for the exercise.

Portfolio: [muhammad-choirul-anam.vercel.app](https://muhammad-choirul-anam.vercel.app)
