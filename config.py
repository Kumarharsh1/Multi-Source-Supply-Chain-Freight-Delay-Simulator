"""Project configuration: corridors, SLA/cost assumptions, paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_store"
ARTIFACTS_DIR = ROOT / "artifacts"
CACHE_DIR = ROOT / "cache"

for d in (DATA_DIR, ARTIFACTS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Indian freight corridors: (name, origin, destination, terrain, congestion profile)
CORRIDORS = [
    ("Bhiwandi-Delhi", "Bhiwandi", "Delhi", "mixed", "high"),
    ("Chennai-Bengaluru", "Chennai", "Bengaluru", "plain", "high"),
    ("Ranchi-Kolkata", "Ranchi", "Kolkata", "hilly", "medium"),
    ("Mumbai-Ahmedabad", "Mumbai", "Ahmedabad", "plain", "high"),
    ("Hyderabad-Pune", "Hyderabad", "Pune", "plateau", "medium"),
    ("Delhi-Lucknow", "Delhi", "Lucknow", "plain", "medium"),
    ("Kolkata-Patna", "Kolkata", "Patna", "plain", "medium"),
    ("Surat-Mumbai", "Surat", "Mumbai", "coastal", "high"),
]

# Coordinates for origin/destination (lat, lon)
COORDS = {
    "Bhiwandi": (19.30, 73.06),
    "Delhi": (28.61, 77.21),
    "Chennai": (13.08, 80.27),
    "Bengaluru": (12.97, 77.59),
    "Ranchi": (23.34, 85.31),
    "Kolkata": (22.57, 88.36),
    "Mumbai": (19.08, 72.88),
    "Ahmedabad": (23.02, 72.57),
    "Hyderabad": (17.39, 78.49),
    "Pune": (18.52, 73.86),
    "Lucknow": (26.85, 80.95),
    "Patna": (25.61, 85.14),
    "Surat": (21.17, 72.83),
}

# Hub coordinates (transit hubs)
HUBS = {
    "Nagpur": (21.15, 79.09),
    "Vijayawada": (16.51, 80.65),
    "Varanasi": (25.32, 82.97),
    "Indore": (22.72, 75.86),
    "Bhopal": (23.26, 77.41),
}

# SLA penalty / cost assumptions (FMCG-style)
SLA_PENALTY_PER_HOUR = 120.0      # INR per hour of SLA breach
FUEL_COST_PER_KM = 18.0           # INR
REROUTE_SURCHARGE = 0.18          # fraction of base fuel cost
EXPEDITE_FACTOR = 1.35            # cost multiplier for expedite
SPLIT_INVENTORY_COST = 25000.0     # fixed cost to split/pre-position

# Risk tolerance: max acceptable breach probability for "standard" policy
RISK_TOLERANCE = 0.35

N_MONTE_CARLO = 1000

RANDOM_SEED = 42
