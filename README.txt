FSBI INFLATION & TRADING PIPELINE - USER GUIDE
================================================

1. FIRST-TIME SETUP
--------------------
1. Install Python 3.10 or newer.
2. In the project folder, create and activate a virtual environment:
     python -m venv venv
     venv\Scripts\activate        (Windows)
     source venv/bin/activate     (Mac/Linux)
3. Install the packages:
     pip install -r requirements.txt
4. Get a free FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
5. Create a file named ".env" in the project folder containing:
     FRED_API_KEY=your_key_here
   Keep this file private.


2. ADDING NEW DATA (each new FSBI release)
-------------------------------------------
1. Download the latest Fiserv export.
2. Save it in the Data folder as:
     Data/Non Inflation Adjusted.csv
   Replace the old file and keep this exact name.


3. RUNNING THE NOTEBOOK
-------------------------
1. Start Jupyter:
     jupyter lab
2. Open FSBI_Inflation_Trading_Pipeline.ipynb.
3. Choose Run > Run All Cells.
4. Check that no cell shows a red error.
5. Results are saved to Data/processed/.
6. Upload the Data/processed/dashboard folder to the dashboard host.


4. SETTINGS (first code cell)
-------------------------------
1. FAST: False for a full run, True for a quick test run.
2. HOLDOUT_START: the date that splits the two periods.
   - Before it: the design period, used to build the models and strategies.
   - From it on: the live period, kept separate to test them.
3. RUN_HOLDOUT:
   - False (default): keeps the live period separate. Use this for results.
   - True: combines all months into one period. Use only for a final refit.
4. COVID: the months left out of the analysis. Leave as is.


5. VIEWING THE DASHBOARD
--------------------------
1. Open in any browser:
     [DASHBOARD URL - fill in once deployed]
2. Reload the page after new results are uploaded.
