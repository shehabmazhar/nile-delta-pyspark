# ET0 Monthly Forecasting — Nile Delta (PySpark + Databricks + Streamlit Cloud)

Interactive Big Data dashboard showcasing monthly Reference Evapotranspiration (**ET0**) forecasting for Egypt's Nile Delta, powered by **PySpark**, **Spark MLlib (`GBTRegressor`)**, and **Databricks Unity Catalog Delta Lake**.

## Architecture Summary
- **Raw Data Scanned:** `20,829,360` rows across 17 TerraClimate CSV files (`1970–2023`)
- **Nile Delta Clean Rows:** `914,328` rows (`Lon [29.75, 32.50]`, `Lat [30.00, 31.75]`)
- **Engineered Features:** `726,084` gap-safe rows using Spark `Window.rangeBetween` + `F.broadcast(ra_df)`
- **Databricks Serverless Job:** `83130446649973` (`Run ID: 119291611967437`, `SUCCEEDED` in `120.12s`)
- **PySpark MLlib Test Performance (`134,460` rows):** `MAE = 0.1221 mm/day`, `RMSE = 0.1527 mm/day`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this folder (`streamlit_cloud_app` contents) to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** -> select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** to get a public URL shareable with anyone without login credentials.
