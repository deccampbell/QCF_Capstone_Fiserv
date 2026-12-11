FSBI INFLATION & TRADING PIPELINE - USER GUIDE
================================================

FIRST-TIME SETUP
-----------------
- Install Python 3.10 or newer.
- From the project folder, create and activate a virtual environment:
    python -m venv venv
    venv\Scripts\activate        (Windows)
    source venv/bin/activate     (Mac/Linux)
- Install packages:
    pip install -r requirements.txt
- Get a free FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
- Create a file named ".env" in the project folder with one line:
    FRED_API_KEY=your_key_here
  (never share or commit this file)


RUNNING THE NOTEBOOK
---------------------
- Put the two Fiserv export files in a "Data" folder next to the notebook:
    Data/Non Inflation Adjusted.csv   (required)
    Data/Inflation Adjusted.csv       (optional)
- Launch Jupyter:
    jupyter lab
- Open FSBI_Inflation_Trading_Pipeline.ipynb
- In the first code cell, leave FAST = False for a full run, or set FAST = True
  for a quick end-to-end test pass.
- Run the whole notebook: Run menu > Run All Cells
- When it finishes, check for any red error output - there should be none.
- Outputs are written automatically to:
    processed/dashboard/         (feeds the dashboard)
    processed/prediction_errors/ (forecast and trade error tables, .xlsx + .csv)


UPLOADING NEW DATA (each new FSBI release)
--------------------------------------------
- Download the newest month's Fiserv exports.
- Replace the two files in the Data folder, keeping the exact same file names:
    Data/Non Inflation Adjusted.csv
    Data/Inflation Adjusted.csv
- Re-open the notebook and Run All Cells again - nothing else needs to change.
  The forecast month, release calendar, every chart/table and the dashboard
  all follow the newest month in the file automatically.
- Downloaded reference data (FRED, Kalshi, prices) is cached under Data/cache
  and only refreshed when it's older than CACHE_HOURS; if you're offline, the
  notebook falls back to the cache.
- Once the run finishes without errors, push the updated processed/dashboard
  folder to wherever the hosted dashboard reads from (its repo or cloud
  storage) so the live site picks up the refresh - see your deployment's own
  update step.


ACCESSING THE DASHBOARD
-------------------------
- The dashboard is hosted online - no install or local setup needed to view it.
- Open this address in any browser:
    [DASHBOARD URL - fill in once deployed]
- It updates whenever a refreshed processed/dashboard folder is pushed to the
  host (see "Uploading new data" above); reload the page to see new numbers.
- If the page won't load, confirm with whoever manages the hosting that the
  latest deploy succeeded before assuming the data is wrong.
