# EIA Energy Analytics MCP Server

An MCP (Model Context Protocol) server that gives AI assistants like Claude direct access to U.S. Power Plant energy data from the EIA (Energy Information Administration). Ask natural-language questions about energy capacity, renewable trends, and plant performance — all backed by real EIA-860 and EIA-923 data.

---

## What Was Built

### Core Architecture

- **Framework:** [FastMCP](https://github.com/jlowin/fastmcp) — a Python library for building MCP servers
- **Data:** EIA Form 860 (plant inventory) + EIA Form 923 (generation & fuel consumption), combined across 2013–2024
- **ML Models:** Embedded Random Forest (capacity factor prediction), Gradient Boosted Trees (performance classification), and ARIMA (time-series forecasting) — with pre-trained weights stored in `data/arima_weights.json`
- **Fallback:** If the CSV is not present, the server auto-generates realistic synthetic data using actual EIA state-level statistics

### 10 MCP Tools

| Tool | Description |
|------|-------------|
| `get_state_energy_summary` | Total capacity, generation, fuel mix, and **generation-weighted** renewable share for any state and year |
| `get_renewable_share_ranking` | State rankings by renewable share using corrected methodology (generation-weighted, not capacity-weighted) |
| `get_renewable_trends` | Renewable energy growth trends nationally and by state from 2013–2024 |
| `predict_capacity_factor` | Random Forest model prediction — given a state, fuel type, capacity (MW), and plant age, predicts capacity factor |
| `classify_plant_performance` | Gradient Boosted Trees classifier — labels a plant as High / Medium / Low performer |
| `compare_states` | Side-by-side comparison of two states: capacity, generation, renewable share, primary fuel |
| `forecast_state_capacity` | ARIMA time-series forecast of future capacity for a state (configurable years ahead) |
| `get_historical_trend` | Year-by-year trend data for capacity, generation, or renewable share for a state |
| `search_plants` | Filter plants by state, fuel type, and capacity range |
| `get_data_source_info` | Returns methodology notes and data source validation info |

### Key Design Decisions

- **Corrected renewable share calculation:** Many naive analyses average per-plant renewable percentages. This server correctly computes renewable share as `Renewable MWh / Total MWh` (generation-weighted), which is how EIA reports it.
- **Synthetic data fallback:** Uses realistic EIA-derived state profiles (not random noise) so the server is useful even without the full 33 MB CSV.
- **Claude Desktop integration:** Exposed as an MCP server so Claude can call these tools directly during a conversation.

---

## Prerequisites

- Python 3.10+
- `pip` or `uv`
- (Optional) Claude Desktop for natural-language querying

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/deepanathanrajendiran-hub/eia-energy-mcp.git
cd eia-energy-mcp
```

### 2. Install dependencies

```bash
# Using pip
pip install -r requirements.txt

# Or using uv (recommended)
uv pip install -r requirements.txt
```

Dependencies: `fastmcp>=2.0.0`, `pandas>=2.0.0`

### 3. (Optional) Add your own EIA data

The repository includes `data/eia_combined.csv` — a combined EIA-860 + EIA-923 dataset.

If you want to bring your own data from Databricks:

```python
# In your Databricks notebook
df = spark.table("main.default.eia_combined_860_923")
df.toPandas().to_csv("eia_combined.csv", index=False)
```

Place the exported CSV at `data/eia_combined.csv`.

### 4. Run the server

```bash
# Development mode with MCP Inspector (opens at http://localhost:5173)
fastmcp dev server.py

# Production mode
fastmcp run server.py

# Or directly with Python
python server.py
```

---

## Connect to Claude Desktop

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS):

```json
{
  "mcpServers": {
    "eia-energy": {
      "command": "python",
      "args": ["/absolute/path/to/server.py"]
    }
  }
}
```

Restart Claude Desktop. You can now ask Claude things like:
- *"What is California's renewable energy share in 2024?"*
- *"Compare Texas and Iowa on wind energy"*
- *"Forecast New York's capacity for the next 5 years"*
- *"Find all wind plants in Texas with capacity over 200 MW"*

---

## Example Tool Calls

```python
# State energy summary
get_state_energy_summary("CA", 2024)

# Renewable rankings (top 15 states)
get_renewable_share_ranking(year=2024, top_n=15)

# Capacity factor prediction
predict_capacity_factor("TX", "WND", 200, 5)

# Classify a plant
classify_plant_performance(12345)

# State comparison
compare_states("CA", "TX")

# ARIMA forecast
forecast_state_capacity("CA", years_ahead=5)

# Historical trend
get_historical_trend("IA", metric="renewable")

# Search plants
search_plants(state="TX", fuel_type="WND", min_capacity=100)
```

---

## Project Structure

```
eia-energy-mcp/
├── server.py              # MCP server — all tools and models
├── requirements.txt       # Python dependencies
├── README.md
└── data/
    ├── eia_combined.csv   # EIA-860 + EIA-923 combined dataset (2013–2024)
    └── arima_weights.json # Pre-trained ARIMA model weights by state
```

---

## Data Sources

| Dataset | Description |
|---------|-------------|
| EIA Form 860 | Annual Electric Generator Report — plant inventory, capacity, location |
| EIA Form 923 | Power Plant Operations Report — generation (MWh) and fuel consumption |

Both datasets are publicly available at [eia.gov](https://www.eia.gov/electricity/data/eia860/).

---

## Troubleshooting

**"No data found" for a state:**  
Check that `data/eia_combined.csv` exists. The server falls back to synthetic data if it's missing — verify with `get_data_source_info()`.

**Server won't start:**  
Confirm Python 3.10+ is installed: `python --version`. Then install dependencies: `pip install fastmcp pandas`.

**Tools not appearing in Claude Desktop:**  
Each tool function must have a `@mcp.tool()` decorator and a docstring. Restart Claude Desktop after config changes.
