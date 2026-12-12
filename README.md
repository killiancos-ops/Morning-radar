# Morning Radar

Spots the S&P 500 stocks that moved abnormally yesterday (vs their sector) and estimates
whether the move will continue or reverse over the next days. Built for a sales desk morning call.

## Files
- `pipeline.py` downloads the data, trains the models, writes `data/`
- `app.py` the Streamlit app (reads `data/`)
- `.github/workflows/update.yml` runs the pipeline every weekday evening and saves `data/`

## Run on your computer
```
pip install -r requirements-pipeline.txt -r requirements.txt
python pipeline.py      # first run about 15-25 min (earnings dates are slow)
streamlit run app.py
```
