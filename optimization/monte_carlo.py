"""Monte Carlo dispatch optimization: sample delays, score policies."""
import numpy as np
from config import (SLA_PENALTY_PER_HOUR, FUEL_COST_PER_KM, REROUTE_SURCHARGE,
                    EXPEDITE_FACTOR, SPLIT_INVENTORY_COST, RISK_TOLERANCE, N_MONTE_CARLO)

EXPEDITE_TIME_FACTOR = 0.82
POLICIES = ["standard", "expedite", "split_inventory"]


def sample_arrivals(q50, q90, q99, n=N_MONTE_CARLO, rng=None):
    """Sample arrival hours from predicted quantiles via triangular-ish distribution."""
    if rng is None:
        rng = np.random.default_rng(42)
    # Use quantiles to fit a skewed distribution: median q50, 90 q90, 99 q99
    # Approximate: base = q50 + exponential tail scaled to reach q90/q99
    samples = np.zeros((len(q50), n))
    for i in range(len(q50)):
        med = q50[i]; hi = q90[i]; worst = q99[i]
        scale90 = max(hi - med, 0.1)
        # mixture: 70% near median, 30% tail
        a = rng.normal(med, scale90*0.4, size=(int(n*0.7),))
        b = rng.uniform(med, worst, size=(n - int(n*0.7),))
        samples[i] = np.concatenate([a, b])
    samples = np.clip(samples, 0, None)
    return samples


def cost_policy(df, samples, policy, sla_penalty, fuel_cost_km, reroute, expedite, split_cost):
    """Compute expected total cost per shipment for a given policy."""
    sla = df["sla_hours"].values
    dist = df["distance_km"].values
    base_fuel = dist * fuel_cost_km
    breach_hours = np.clip(samples - sla[:,None], 0, None)
    penalty = breach_hours * sla_penalty

    if policy == "standard":
        total = base_fuel[:,None] + penalty
    elif policy == "expedite":
        # faster: reduce arrival by 18%, cost multiplier
        adj = samples * EXPEDITE_TIME_FACTOR
        breach = np.clip(adj - sla[:,None], 0, None)
        pen = breach * sla_penalty
        total = base_fuel[:,None]*expedite + reroute*base_fuel[:,None] + pen
    elif policy == "split_inventory":
        # pre-position: halve breach penalty, fixed cost
        pen = penalty * 0.45
        total = base_fuel[:,None] + pen + split_cost
    else:
        total = base_fuel[:,None] + penalty
    return total.mean(axis=1)  # expected cost per shipment


def optimize(df, sla_penalty=SLA_PENALTY_PER_HOUR, fuel_cost_km=FUEL_COST_PER_KM,
             reroute=REROUTE_SURCHARGE, expedite=EXPEDITE_FACTOR, split_cost=SPLIT_INVENTORY_COST,
             risk_tol=RISK_TOLERANCE, n=N_MONTE_CARLO):
    samples = sample_arrivals(df["q50"].values, df["q90"].values, df["q99"].values, n=n)
    costs = {}
    for p in POLICIES:
        costs[p] = cost_policy(df, samples, p, sla_penalty, fuel_cost_km, reroute, expedite, split_cost)
    # choose min cost, but if breach prob high consider risk: penalize breach probability
    breach_prob = df["breach_prob"].values
    # expected on-time rate under standard
    ontime_std = (samples <= df["sla_hours"].values[:,None]).mean(axis=1)
    # decision: minimize expected cost subject to risk tolerance (breach prob <= tol for standard else expedite)
    chosen = []
    for i in range(len(df)):
        # candidate costs
        cands = {p: costs[p][i] for p in POLICIES}
        # risk constraint: if standard breach prob > tol, disallow standard unless cheapest by margin
        if breach_prob[i] > risk_tol:
            cands.pop("standard", None)
        chosen.append(min(cands, key=lambda k: cands[k]))
    df = df.copy()
    df["cost_standard"] = costs["standard"]
    df["cost_expedite"] = costs["expedite"]
    df["cost_split"] = costs["split_inventory"]
    df["recommended_policy"] = chosen
    df["expected_cost"] = [costs[p][i] for i,p in enumerate(chosen)]
    df["ontime_std"] = ontime_std
    df["ontime_exp"] = (samples * EXPEDITE_TIME_FACTOR <= df["sla_hours"].values[:,None]).mean(axis=1)
    return df


def backtest(df):
    """Compare simulator recommendations vs naive baselines."""
    # naive cheapest: always standard
    # naive fastest: always expedite
    base_cost_std = df["cost_standard"].sum()
    base_cost_exp = df["cost_expedite"].sum()
    sim_cost = df["expected_cost"].sum()
    ontime_rate_std = (df["ontime_std"]).mean()
    ontime_exp = df["ontime_exp"].mean()
    # split_inventory does not speed up the truck, so its arrival odds match standard
    ontime_sim = np.where(df["recommended_policy"]=="expedite", df["ontime_exp"], df["ontime_std"]).mean()
    return {
        "cost_always_cheapest": float(base_cost_std),
        "cost_always_fastest": float(base_cost_exp),
        "cost_simulator": float(sim_cost),
        "ontime_always_cheapest": float(ontime_rate_std),
        "ontime_always_fastest": float(ontime_exp),
        "ontime_simulator": float(ontime_sim),
        "savings_vs_cheapest": float(base_cost_std - sim_cost),
        "savings_vs_fastest": float(base_cost_exp - sim_cost),
    }
