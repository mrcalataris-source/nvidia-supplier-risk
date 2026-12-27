import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import linprog

#accessing the data
df = pd.read_csv("suppliers.csv")
print(df)

#weights for each risk factor: dependence counts double
weights = {"dependence": 2, "geography": 1, "financial": 1, "replace_difficulty": 1}

#weighted average of the four ratings, then rank from riskiest to safest
df["score"] = sum(df[col] * w for col, w in weights.items()) / sum(weights.values())
df = df.sort_values("score", ascending=False)
print(df[["supplier", "score"]])

#graph 1: risk ranking, colored by supplier type
plot_df = df.sort_values("score")

colors = {"Chip fabrication": "tab:purple", "Advanced packaging": "tab:orange",
          "Memory": "tab:blue", "Assembly, testing and packaging": "tab:green",
          "Substrates": "tab:brown", "Other components": "tab:gray"}

plt.figure(figsize=(11, 5))
bars = plt.barh(plot_df["supplier"], plot_df["score"],
                color=plot_df["category"].map(colors))

#mark the bars whose score is an assumption
for bar, name in zip(bars, plot_df["supplier"]):
    if "not named" in name:
        bar.set_hatch("//")
        bar.set_alpha(0.5)

legend_items = [Patch(color=c, label=name) for name, c in colors.items()]
legend_items.append(Patch(facecolor="white", edgecolor="black", hatch="//",
                          label="Score assumed (supplier not disclosed)"))
plt.legend(handles=legend_items, title="Supplier type",
           loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)

plt.xlabel("Risk score (1 = low, 5 = high)")
plt.title("NVIDIA supplier risk ranking")
plt.xlim(0, 5)
plt.tight_layout()
plt.savefig("risk_ranking.png", dpi=200)
plt.show()

#graph 2: risk by country
by_country = df.groupby("country")["score"].sum().sort_values()

plt.figure(figsize=(7, 4))
plt.barh(by_country.index, by_country.values)
plt.xlabel("Total risk score of suppliers based there")
plt.title("Where NVIDIA's supplier risk is concentrated")
plt.tight_layout()
plt.savefig("risk_by_country.png", dpi=200)
plt.show()

#sensitivity test: does the ranking hold under different weights?
schemes = {
    "Baseline": {"dependence": 2, "geography": 1, "financial": 1, "replace_difficulty": 1},
    "Equal": {"dependence": 1, "geography": 1, "financial": 1, "replace_difficulty": 1},
    "Geography x2": {"dependence": 1, "geography": 2, "financial": 1, "replace_difficulty": 1},
    "No financial": {"dependence": 2, "geography": 1, "financial": 0, "replace_difficulty": 1},
}

ranks = pd.DataFrame({"supplier": df["supplier"]})
for name, w in schemes.items():
    score = sum(df[col] * wt for col, wt in w.items()) / sum(w.values())
    ranks[name] = score.rank(ascending=False, method="min").astype(int)

print(ranks.to_string(index=False))

#stage 4: sourcing optimization
choice = df.dropna(subset=["cost_index"]).reset_index(drop=True)

#assumed share of total spending in each category
spend = {"Chip fabrication": 0.5, "Memory": 0.3, "Assembly, testing and packaging": 0.2}
share_of_spend = choice["category"].map(spend)

cost = (share_of_spend * choice["cost_index"]).values     #objective coefficients
risk = (share_of_spend * choice["score"]).values          #risk constraint coefficients
A_eq = np.array([(choice["category"] == cat).astype(float).values for cat in spend])
b_eq = np.ones(len(spend))                                #each category sums to 100%
bounds = [(0, cap) for cap in choice["max_share"]]        #capacity limits

def solve(risk_limit):
    result = linprog(cost, A_ub=[risk], b_ub=[risk_limit],
                     A_eq=A_eq, b_eq=b_eq, bounds=bounds)
    if not result.success:
        return None
    return result.fun, result.x

#trade-off curve: what does each step of risk reduction cost?
min_risk = linprog(risk, A_eq=A_eq, b_eq=b_eq, bounds=bounds).fun
max_risk = risk @ linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds).x

limits = np.linspace(min_risk + 0.001, max_risk, 15)
costs = [solve(limit)[0] for limit in limits]

plt.figure(figsize=(7, 4.5))
plt.plot(limits, costs, marker="o")
plt.xlabel("Risk limit (spend-weighted average risk score)")
plt.ylabel("Minimum total cost (100 = cheapest in every category)")
plt.title("The cost of reducing supplier risk")
plt.gca().invert_xaxis()
plt.tight_layout()
plt.savefig("cost_vs_risk.png", dpi=200)
plt.show()

#table 1: the model itself (objective and constraint coefficients)
model = pd.DataFrame({"supplier": choice["supplier"], "category": choice["category"],
                      "cost coefficient": cost.round(1), "risk coefficient": risk.round(2),
                      "max share": choice["max_share"]})
print(model.to_string(index=False))

#table 2: the plan the model picks at each risk limit
rows = []
for limit in [3.6, 3.5, 3.4, 3.3, 3.2, 3.15]:
    total_cost, shares = solve(limit)
    row = {"risk limit": f"risk ≤ {limit}", "total cost": round(total_cost, 2)}
    for name, share in zip(choice["supplier"], shares):
        row[name] = f"{abs(share):.0%}"
    rows.append(row)

results = pd.DataFrame(rows).set_index("risk limit").T
print(results.to_string())
results.to_csv("optimization_results.csv")

#stage 5: the path to US production, 2026 to 2030
#every site NVIDIA can buy from, with the share of demand it can supply in each year
#names, locations and timing are from public sources; costs and capacities are assumptions
sites = pd.read_csv("sites.csv")
years = ["2026", "2027", "2028", "2029", "2030"]

#assumed share of total spending in each stage (advanced packaging is now its own stage)
stage_spend = {"Chip fabrication": 0.45, "Advanced packaging": 0.10,
               "Memory": 0.27, "Assembly, testing and packaging": 0.18}

#NVIDIA fiscal 2026 income statement, $ billions
revenue = 215.938
cost_of_revenue = 62.475

weight = sites["category"].map(stage_spend).values          #spending weight of each site
site_cost = weight * sites["cost_index"].values             #objective coefficients
A_stage = np.array([(sites["category"] == cat).astype(float).values for cat in stage_spend])
in_us = (sites["country"] == "United States").values
in_taiwan = (sites["country"] == "Taiwan").values
is_tsmc = (sites["company"] == "TSMC").values

def capacity(year, speed=1.0, taiwan_cut=0.0):
    #capacity of each site in a year; speed scales the US build-out, taiwan_cut is a disruption
    caps = sites[year].values.copy()
    caps = np.where(in_us, caps * speed, caps)
    caps = np.where(in_taiwan, caps * (1 - taiwan_cut), caps)
    return [(0, cap) for cap in caps]

def plan(year, us_use, speed=1.0):
    #cheapest plan that uses at least this fraction of the US capacity that exists
    bnds = capacity(year, speed)
    demand = np.ones(len(stage_spend))
    most_us = -linprog(-(weight * in_us), A_eq=A_stage, b_eq=demand, bounds=bnds).fun
    result = linprog(site_cost, A_ub=[-(weight * in_us)], b_ub=[-us_use * most_us],
                     A_eq=A_stage, b_eq=demand, bounds=bnds)
    return result.fun, result.x

def crisis(year, taiwan_cut, speed=1.0):
    #step 1: how much of normal production can still be made?
    bnds = capacity(year, speed, taiwan_cut)
    step1 = linprog(np.append(np.zeros(len(sites)), -1),
                    A_eq=np.column_stack([A_stage, -np.ones(len(stage_spend))]),
                    b_eq=np.zeros(len(stage_spend)), bounds=bnds + [(0, 1)])
    production = step1.x[-1]
    #step 2: cheapest way to make that much
    step2 = linprog(site_cost, A_eq=A_stage, b_eq=np.full(len(stage_spend), production), bounds=bnds)
    return production, step2.fun / production

base_cost = plan("2026", 0)[0]

def gross_margin(unit_cost):
    return 1 - (cost_of_revenue / revenue) * (unit_cost / base_cost)

def gross_profit(unit_cost, production=1.0):
    return revenue * production * gross_margin(unit_cost)

#table 3: three ways to phase in US production, year by year
strategies = {"Cheapest (US sites on standby)": 0.0,
              "Balanced (use half of US capacity)": 0.5,
              "US first (use all US capacity)": 1.0}

rows = []
for name, us_use in strategies.items():
    for year in years:
        unit_cost, shares = plan(year, us_use)
        spending = weight * shares
        rows.append({"strategy": name, "year": year,
                     "Taiwan share": spending[in_taiwan].sum() * 100,
                     "US share": spending[in_us].sum() * 100,
                     "TSMC share": spending[is_tsmc].sum() * 100,
                     "gross margin": gross_margin(unit_cost) * 100,
                     "extra cost ($bn)": cost_of_revenue * (unit_cost / base_cost - 1)})

path = pd.DataFrame(rows)
print(path.round(1).to_string(index=False))
path.round(2).to_csv("us_path.csv", index=False)

#graph 4: what each strategy does to concentration and to margin
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
panels = [("Taiwan share", "Spending in Taiwan (%)", "Country risk: reliance on Taiwan"),
          ("TSMC share", "Spending with TSMC (%)", "Company risk: reliance on TSMC"),
          ("gross margin", "Gross margin (%)", "Profitability")]
for ax, (column, ylabel, title) in zip(axes, panels):
    for name in strategies:
        part = path[path["strategy"] == name]
        ax.plot(part["year"], part[column], marker="o", label=name)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
axes[0].set_ylim(0, 80)
axes[1].set_ylim(0, 80)
axes[1].legend(fontsize=8, loc="lower center")
fig.suptitle("Three ways to phase in US production, 2026 to 2030")
plt.tight_layout()
plt.savefig("us_path.png", dpi=200)
plt.show()

#table 4: production NVIDIA could keep if Taiwan lost half its capacity
speeds = {"Slow build-out (half the plan)": 0.5, "Planned build-out": 1.0,
          "Fast build-out (double the plan)": 2.0}
rows = []
for name, speed in speeds.items():
    for year in years:
        production, unit_cost = crisis(year, 0.5, speed)
        rows.append({"build-out": name, "year": year, "production": production * 100,
                     "gross profit ($bn)": gross_profit(unit_cost, production)})

resilience = pd.DataFrame(rows)
print(resilience.round(1).to_string(index=False))
resilience.round(2).to_csv("resilience.csv", index=False)

#table 5: supply versus demand in each stage, in that crisis
rows = []
for cat in stage_spend:
    row = {"stage": cat, "demand": 100}
    for year in ["2026", "2030"]:
        caps = np.array([cap for low, cap in capacity(year, 1.0, 0.5)])
        row[f"supply {year}"] = caps[(sites["category"] == cat).values].sum() * 100
    rows.append(row)

supply_table = pd.DataFrame(rows)
print(supply_table.round(0).to_string(index=False))
supply_table.round(1).to_csv("supply_vs_demand.csv", index=False)

#graph 5: resilience over time, and which stage holds production back
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
for name in speeds:
    part = resilience[resilience["build-out"] == name]
    ax1.plot(part["year"], part["production"], marker="o", label=name)
ax1.axhline(100, color="black", linestyle="--")
ax1.set_ylim(0, 110)
ax1.set_ylabel("Share of normal production (%)")
ax1.set_title("Production NVIDIA could keep")
ax1.legend(fontsize=8, loc="lower right")

position = np.arange(len(supply_table))
ax2.barh(position + 0.2, supply_table["supply 2026"], 0.4, label="2026", color="tab:gray")
ax2.barh(position - 0.2, supply_table["supply 2030"], 0.4, label="2030", color="tab:blue")
ax2.axvline(100, color="black", linestyle="--")
ax2.set_yticks(position)
ax2.set_yticklabels(["Chip\nfabrication", "Advanced\npackaging", "Memory", "Assembly,\ntesting,\npackaging"])
ax2.invert_yaxis()
ax2.set_xlabel("Supply available, % of demand (dashed line = demand)")
ax2.set_title("Supply by stage (planned build-out)")
ax2.legend(fontsize=8)
fig.suptitle("If Taiwan loses half its capacity")
plt.tight_layout()
plt.savefig("resilience.png", dpi=200)
plt.show()

#table 6: what the US build-out is worth in a crisis year
no_us = crisis("2026", 0.5, 0)
rows = []
for year in years:
    production, unit_cost = crisis(year, 0.5)
    rows.append({"year": year, "production without US sites": f"{no_us[0]:.0%}",
                 "production with US sites": f"{production:.0%}",
                 "gross profit protected": f"${gross_profit(unit_cost, production) - gross_profit(no_us[1], no_us[0]):.1f}bn"})

value_table = pd.DataFrame(rows)
print(value_table.to_string(index=False))
value_table.to_csv("value_of_us_sites.csv", index=False)

#graph 6: where the spending goes, year by year, under the US-first strategy
countries = ["Taiwan", "South Korea", "Japan", "United States"]
country_colors = ["tab:orange", "tab:blue", "tab:purple", "tab:green"]
by_country = {country: [] for country in countries}
for year in years:
    spending = weight * plan(year, 1.0)[1]
    for country in countries:
        by_country[country].append(spending[(sites["country"] == country).values].sum() * 100)

plt.figure(figsize=(8, 4.5))
bottom = np.zeros(len(years))
for country, color in zip(countries, country_colors):
    bars = plt.bar(years, by_country[country], bottom=bottom, label=country, color=color)
    plt.bar_label(bars, labels=[f"{v:.0f}%" if v >= 4 else "" for v in by_country[country]],
                  label_type="center", color="white", fontsize=9)
    bottom += np.array(by_country[country])
plt.ylabel("Share of NVIDIA's supplier spending (%)")
plt.title("Where the spending goes if NVIDIA uses all US capacity")
plt.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout()
plt.savefig("spending_by_country.png", dpi=200)
plt.show()