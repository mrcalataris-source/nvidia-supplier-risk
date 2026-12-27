import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(page_title="NVIDIA supplier risk model", layout="wide")

#every site NVIDIA can buy from, with the share of demand it can supply in each year
sites = pd.read_csv("sites.csv")
years = ["2026", "2027", "2028", "2029", "2030"]

#assumed share of total spending in each stage
stage_spend = {"Chip fabrication": 0.45, "Advanced packaging": 0.10,
               "Memory": 0.27, "Assembly, testing and packaging": 0.18}

#NVIDIA fiscal 2026 income statement, $ billions
revenue = 215.938
cost_of_revenue = 62.475

weight = sites["category"].map(stage_spend).values
site_cost = weight * sites["cost_index"].values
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
    if production < 0.001:
        return 0.0, base_cost
    #step 2: cheapest way to make that much
    step2 = linprog(site_cost, A_eq=A_stage, b_eq=np.full(len(stage_spend), production), bounds=bnds)
    return production, step2.fun / production


base_cost = plan("2026", 0)[0]


def gross_margin(unit_cost):
    return 1 - (cost_of_revenue / revenue) * (unit_cost / base_cost)


def gross_profit(unit_cost, production=1.0):
    return revenue * production * gross_margin(unit_cost)


#sidebar: the user chooses a future and a strategy
st.sidebar.header("1. Choose a future")
year = st.sidebar.select_slider("Year", years, value="2028")
futures = {"Normal year (no disruption)": 0, "Minor Taiwan disruption (10% lost)": 10,
           "Serious Taiwan disruption (25% lost)": 25, "Major Taiwan disruption (50% lost)": 50,
           "Custom": None}
future = st.sidebar.selectbox("What happens in Taiwan?", list(futures), index=3)
if futures[future] is None:
    cut = st.sidebar.slider("Taiwan capacity lost (%)", 0, 100, 40, step=5) / 100
else:
    cut = futures[future] / 100
speed = st.sidebar.slider("Speed of the US build-out (1 = as planned)", 0.0, 3.0, 1.0, step=0.25)

st.sidebar.header("2. Choose a strategy")
us_use = st.sidebar.slider("US capacity NVIDIA uses in a normal year (%)", 0, 100, 50, step=10) / 100
st.sidebar.caption("0% keeps the US sites on standby and buys the cheapest plan. "
                   "100% uses every US site as much as it can.")

#solve the chosen year
unit_cost, shares = plan(year, us_use, speed)
spending = weight * shares
production, crisis_cost = crisis(year, cut, speed)
production_no_us, cost_no_us = crisis(year, cut, 0)

#page
st.title("NVIDIA supplier risk model")
st.write("NVIDIA's supply chain is concentrated in Taiwan, and its partners are building new sites "
         "in the United States. Choose a year, a disruption and a strategy in the sidebar. The model "
         "re-solves a linear program each time and shows what NVIDIA could still produce and what "
         "the strategy costs. Site names, locations and timing come from public sources. Costs and "
         "capacities are illustrative assumptions, which is why you can change them.")

col1, col2, col3, col4 = st.columns(4)
col1.metric(f"Production kept in {year}", f"{production:.0%}",
            f"{(production - production_no_us) * 100:+.0f} points from US sites")
col2.metric("Gross profit in this future", f"${gross_profit(crisis_cost, production):.0f}bn",
            f"{gross_profit(crisis_cost, production) - gross_profit(base_cost):.0f}bn vs a normal year")
col3.metric("Spending in Taiwan (normal year)", f"{spending[in_taiwan].sum():.0%}")
col4.metric("Gross margin (normal year)", f"{gross_margin(unit_cost):.1%}",
            f"{(gross_margin(unit_cost) - gross_margin(base_cost)) * 100:+.2f} points")

#which stage holds production back?
caps_now = np.array([cap for low, cap in capacity(year, speed, cut)])
supply = {cat: caps_now[(sites["category"] == cat).values].sum() * 100 for cat in stage_spend}
tightest = min(supply, key=supply.get)
if supply[tightest] < 100:
    st.warning(f"Bottleneck in this future: {tightest.lower()}, with supply at "
               f"{supply[tightest]:.0f}% of demand. Production cannot go above that.")
else:
    st.success("Every stage has enough supply in this future, so NVIDIA can build everything it wants to sell.")

#charts
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))

path = [crisis(y, cut, speed)[0] * 100 for y in years]
path_no_us = [crisis(y, cut, 0)[0] * 100 for y in years]
ax1.plot(years, path, marker="o", color="tab:blue", label="With US sites")
ax1.plot(years, path_no_us, marker="s", color="tab:gray", linestyle="--", label="Without US sites")
ax1.scatter([year], [production * 100], s=220, facecolors="none", edgecolors="tab:orange", linewidths=3)
ax1.set_ylim(0, 110)
ax1.set_ylabel("Share of normal production (%)")
ax1.set_title("Production kept in this future, by year")
ax1.legend(fontsize=8, loc="lower right")

labels = ["Chip\nfabrication", "Advanced\npackaging", "Memory", "Assembly,\ntesting,\npackaging"]
colors = ["tab:red" if supply[cat] < 100 else "tab:blue" for cat in stage_spend]
bars = ax2.barh(labels, list(supply.values()), color=colors)
ax2.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
ax2.axvline(100, color="black", linestyle="--")
ax2.invert_yaxis()
ax2.set_xlim(0, max(160, max(supply.values()) * 1.15))
ax2.set_xlabel("Supply available, % of demand (dashed line = demand)")
ax2.set_title(f"Supply by stage in {year}")

taiwan_path, tsmc_path = [], []
for y in years:
    spent = weight * plan(y, us_use, speed)[1]
    taiwan_path.append(spent[in_taiwan].sum() * 100)
    tsmc_path.append(spent[is_tsmc].sum() * 100)
ax3.plot(years, taiwan_path, marker="o", color="tab:orange", label="Spending in Taiwan (country risk)")
ax3.plot(years, tsmc_path, marker="s", color="tab:purple", label="Spending with TSMC (company risk)")
ax3.set_ylim(0, 100)
ax3.set_ylabel("Share of spending (%)")
ax3.set_title("Concentration under this strategy")
ax3.legend(fontsize=8, loc="lower left")

plt.tight_layout()
st.pyplot(fig)
st.caption("Left: the orange ring marks the year you chose. Middle: red bars are stages that fall short of "
           "demand. Right: moving production to Arizona lowers reliance on Taiwan much more than reliance on TSMC.")

#tables
st.subheader(f"Who supplies NVIDIA in a normal {year}, under this strategy")
plan_table = pd.DataFrame({"Stage": sites["category"], "Site": sites["site"], "Country": sites["country"],
                           "Share of the stage (%)": (shares * 100).round(0),
                           "Capacity (%)": [cap * 100 for low, cap in capacity(year, speed)]})
st.dataframe(plan_table[plan_table["Capacity (%)"] > 0].set_index("Stage"), width="stretch")

st.subheader("The sites and where each one comes from")
st.dataframe(sites[["site", "company", "category", "country", "cost_index"] + years + ["status"]]
             .set_index("site"), width="stretch")

with st.expander("How the model works and what it assumes"):
    st.write("""
- **Decision variables:** the share of each stage's orders given to each site.
- **Objective:** minimize total cost. In a disruption the model first maximizes production, then minimizes the cost of making that amount.
- **Constraints:** every stage must add up to the amount produced, no site can exceed its capacity for that year, and the strategy sets a minimum use of US capacity.
- **From public sources:** company names, site locations, which sites exist or are planned and when, and NVIDIA's revenue and cost of revenue.
- **Assumed:** relative costs, each site's capacity in each year, and the spending split between stages.
- **Not modelled:** demand growth, substrates and other components, existing purchase commitments, the time needed to qualify a new site, and price changes during a shortage.
""")
