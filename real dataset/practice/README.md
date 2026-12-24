# Practice datasets

Small, randomly generated insurance files for trying the upload flow. Every file is synthetic (no real people or companies), deterministic (fixed seeds) and safe to share.

How to use one: run the dashboard, open **Upload Data**, select a file, review the **Check the data** tab, confirm the suggested mode and press **Analyze data**. Nothing loads automatically.

| File | Shape | Expected mode | What it exercises |
| --- | --- | --- | --- |
| `../Practice_Motor_Portfolio.csv` | Motor claims book | Flexible table | Policy/claim/member IDs, premiums, earned premium, incurred losses, billed vs paid, loss ratio, end-before-start |
| `01_travel_claims.csv` | Travel claims | Flexible table | Premium, claim and paid amounts with many empty claims |
| `02_life_policies.csv` | Life policy master | Flexible table | Sum insured, annual premium, status mix, maturity dates |
| `03_health_outpatient.csv` | OPD claims | Flexible table | Multiple cost components, blank diagnostics |
| `04_property_fire_claims.csv` | Property claims | Flexible table | Sum insured, loss vs assessed vs settled, two invalid policy periods |
| `05_liability_claims.csv` | Liability claims | Flexible table | Reserves, legal cost, litigation statuses |
| `06_agent_commissions.csv` | Commission register | Flexible table | Agent IDs, month strings, commissions |
| `07_renewals_register.csv` | Renewals | Flexible table | Old vs new premium, lapsed vs renewed |
| `08_settlement_register.csv` | Settlement log | Flexible table | Claimed vs approved vs paid, settlement days, overpayments |
| `09_numeric_only.csv` | Pure numbers | Flexible table | A table with no categories, dates or text |
| `10_complaint_register_variant.csv` | Complaints | Insurance complaints | Alternate headers (Insurer, Complaint ID, Received Date), duplicates, blank companies |
| `11_medical_partial.csv` | Partial medical | Flexible table | Medical-looking rows missing procedure and doctor fields |
| `12_mixed_currency.csv` | Multi-currency | Flexible table | USD/EUR/INR markers that disable monetary comparisons |
| `13_messy_notes.csv` | Messy export | Flexible table | Blank cells, invalid and empty dates, quotes and commas in text, an empty row, duplicates |
| `14_policy_master.csv` | Policy register | Flexible table | Start/end dates, invalid periods, blank regions |
| `15_claim_events.csv` | Event history | Flexible table | Several rows per claim (registered, documents, decision) |

A CSV
