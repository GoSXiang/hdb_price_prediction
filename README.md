# Singapore HDB Resale Price Prediction & Spatial Link Analysis

This repository contains the code, outputs, documentation, and presentation slides for analyzing Singapore HDB resale housing prices (2017 onwards) using both regularized tabular regression and spatial Graph Neural Networks (GraphSAGE). All scripts and notebooks are designed to run reproducibly on **standard CPU-only environments** without requiring GPU access.

---

## Repository Structure

```text
├── data/
│   └── HDB/
│       ├── resale-flat-prices-based-on-approval-date-1990-1999.csv
│       ├── resale-flat-prices-based-on-approval-date-2000-feb-2012.csv
│       ├── resale-flat-prices-based-on-registration-date-from-mar-2012-to-dec-2014.csv
│       ├── resale-flat-prices-based-on-registration-date-from-jan-2015-to-dec-2016.csv
│       ├── resale-flat-prices-based-on-registration-date-from-jan-2017-onwards.csv
│       ├── graph_df_train.csv          # Pre-generated training dataset for Link Analysis
│       ├── graph_df_test.csv           # Pre-generated test dataset for Link Analysis
│       └── hdb_coordinates_table.csv   # Pre-generated hdb coordinates mapping from OneMap geocoding
│       
├── Model_Prediction.ipynb            # Task Group 1: EDA, OneMap geocoding, Ridge Regression & policy insights
├── Link_Analysis.ipynb               # Task Group 2: 400m spatial graph, graph algorithms & GraphSAGE GNN
├── slides.pdf                        # Summary presentation slides
├── requirements.txt                  # Pinned CPU-compatible Python dependencies
├── .gitignore                        # Excludes local checkpoints and cache files
└── README.md                         # Setup and execution instructions
```

---

## Environment Setup (CPU-Only)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/GoSXiang/hdb_price_prediction.git
   cd hdb_price_prediction
   ```

2. **Create and activate a Python virtual environment:**
   * **Windows (Command Prompt / PowerShell):**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install required CPU dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## How to Run the Notebooks

1. **Launch Jupyter Notebook or JupyterLab:**
   ```bash
   jupyter notebook
   ```

2. **Execute in order:**
   * **Step 1 — `Model_Prediction.ipynb`:** Performs exploratory data analysis, OneMap API coordinate geocoding/clustering, feature engineering, Ridge Regression modeling, and policy analysis. Running this notebook also generates/updates `graph_df_train.csv` and `graph_df_test.csv`.
   * **Step 2 — `Link_Analysis.ipynb`:** Constructs the 400m spatial proximity graph across unique HDB blocks, executes graph algorithms (community detection/centrality), and trains the CPU-reproducible GraphSAGE model. *(Note: Pre-generated `graph_df_train.csv` and `graph_df_test.csv` files are already bundled in `hdb_prices/hdb/` so this notebook can also be executed standalone.)*

3. **Reproducibility Note:** All random seeds (`numpy`, `random`, `torch`) are fixed and all PyTorch operations run strictly on CPU (`device='cpu'`).
