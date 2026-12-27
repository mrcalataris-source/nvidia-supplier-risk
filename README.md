# NVIDIA supplier risk model

A supplier risk score and a linear programming model of NVIDIA's supply chain, built to explore how the company could rely less on Taiwan as its partners open sites in the United States.

**Read this first:** the supplier names, site locations, timelines and NVIDIA's financial figures come from public sources. The costs, capacities and spending split are my own illustrative assumptions, because NVIDIA does not publish them. The results show how the model behaves under those assumptions. They are not forecasts.

## Why I built this

Globalization made it cheaper to manufacture abroad, and over time that left much of the semiconductor supply chain outside the United States. NVIDIA designs its chips but depends on other companies to make them, and its annual report describes that supply chain as concentrated in Asia. I wanted to explore different futures in which NVIDIA phases toward production inside the US, and to use the linear programming I learned in my operations research coursework to find the least-cost way to do it and see what it does to risk.

## What I found

**In one sentence:** under my assumptions, the limit on NVIDIA's resilience is advanced packaging, not chip fabrication, so the order in which US capacity gets built matters more than the total amount.

![Where the spending goes](spending_by_country.png)

1. **Risk is concentrated in one company and one place.** TSMC holds the top two positions in the risk ranking, and Taiwan carries far more risk than any other country. The top of the ranking stays the same under four different sets of weights.

2. **Reducing risk has a measurable price.** Among current suppliers, going from the cheapest sourcing plan to the safest raises cost by about 3%.

3. **Advanced packaging is the bottleneck.** This was the most interesting result to me. If Taiwan lost half its capacity, NVIDIA could build about 50% of normal output in 2026 and about 70% in 2030. By 2030 the US sites could fabricate and assemble enough, but packaging still falls short, and every chip has to pass through it. New chip factories help much less than expected until packaging capacity catches up.

| Stage | Supply in 2026 | Supply in 2030 |
|---|---|---|
| Chip fabrication | 85% | 105% |
| Advanced packaging | 50% | 70% |
| Memory | 127% | 144% |
| Assembly, testing and packaging | 85% | 120% |

*Supply as a share of demand if Taiwan loses half its capacity. Production is limited by the lowest row.*

4. **Moving to the US lowers country risk much more than company risk.** Using all available US capacity cuts spending in Taiwan from about 77% to 55% by 2030, but spending with TSMC only moves from 55% to 53%, because the Arizona fab is still TSMC. In my view the location risk is the more urgent one, but the model shows the two are separate problems.

5. **The shift is affordable, and speed matters most.** The most aggressive strategy costs about 0.6 points of gross margin by 2030. Doubling the pace of the US build-out raises production in a Taiwan crisis from 70% to 90% by 2030.

![Resilience](resilience.png)

![Three strategies](us_path.png)
## The other charts

**Risk ranking of the suppliers named in NVIDIA's 10-K**

![Risk ranking](risk_ranking.png)

**Where that risk is concentrated**

![Risk by country](risk_by_country.png)

**What each step of risk reduction costs**

![Cost versus risk](cost_vs_risk.png)
## How it works

**Part 1: risk scoring.** Each supplier named in NVIDIA's 10-K is rated 1 to 5 on dependence, geography, financial health and difficulty to replace. The score is a weighted average, and a sensitivity test checks whether the ranking holds under different weights.

**Part 2: sourcing optimization.** A linear program chooses what share of each category's orders goes to each supplier.
- Objective: minimize total cost
- Constraints: each category is fully supplied, no supplier exceeds its capacity, and average risk stays under a limit
- Solving it at many risk limits gives the trade-off between cost and risk

**Part 3: the path to US production, 2026 to 2030.** The same approach, run once per year across 16 sites and four stages (fabrication, advanced packaging, memory, assembly). In a normal year it minimizes cost for a chosen level of US use. In a disruption it first maximizes production, then minimizes the cost of making that amount.

## Files

| File | What it is |
|---|---|
| `supplier_risk.py` | The full analysis. Produces every chart and table. |
| `app.py` | An interactive version where you choose the year, the disruption and the strategy |
| `suppliers.csv` | Suppliers named in the 10-K with my risk ratings |
| `sites.csv` | The 16 sites, their locations, yearly capacity and the source for each |
| `requirements.txt` | Python packages needed |
| `*.png`, other `*.csv` | Charts and result tables created by the script |

## Run it

```
pip install -r requirements.txt
python supplier_risk.py
streamlit run app.py
```

## Sources

- NVIDIA Form 10-K for fiscal year 2026 (supplier names, revenue, cost of revenue)
- NVIDIA blog posts on US manufacturing (TSMC Arizona, Amkor and SPIL, Wistron Fort Worth, Foxconn Houston)
- Micron filings and announcements (fab locations and timing for Idaho and New York)

## Limitations

- Costs, capacities and the spending split between stages are assumptions.
- Risk ratings are my own judgments from reading the filing.
- The 10-K names suppliers with "such as," so the list is not complete, and it does not give volumes.
- Substrates and other components are scored but not included in the optimization.
- Each year is solved separately. The model has no demand growth, no existing purchase commitments and no time needed to qualify a new site.
- Dollar figures assume all of cost of revenue moves with the model's cost index, so they are upper-end estimates.

## What I would do next

- Replace assumed capacities with real figures where companies disclose them
- Add substrates and other components as stages
- Link the years together so that building capacity in one year affects the next
- Add the suppliers of NVIDIA's suppliers

## About

Built by Marco Alataris, Cornell University, Class of 2030.
