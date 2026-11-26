# QuantData Futures Intelligence

A Streamlit research dashboard for options GEX, net premium flow, consolidated order-flow tape, volatility, and news context.

## Run locally

```powershell
python -m pip install -r requirements.txt
$env:QUANTDATA_API_KEY = "qd_your_rotated_key"
python -m streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Open Streamlit Community Cloud and create a new app.
3. Set the main file to `streamlit_app.py`.
4. Share the app URL.

Users may enter their own QuantData API key in the sidebar. Do not commit a real key.

## Important

This application is for research and educational use only. It does not place trades, provide certified investment advice, or guarantee results. QuantData API terms and market-data redistribution restrictions apply.
