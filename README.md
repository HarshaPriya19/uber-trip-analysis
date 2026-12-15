# uber-trip-analysis

One script, `ubertrip-analysis.py`, for the public Uber 2014 trip files (April through September). Those CSVs are not in this repository. The script reads them from the working directory, caps each file at 100,000 rows, and plots trips by hour and day of week.

The fare column is not in the source data. The script builds a synthetic fare from the distance between consecutive latitude and longitude points, then fits a random forest on trip counts and an XGBoost model on that synthetic fare.

## Run

Put these files next to the script:

- `uber-raw-data-apr14.csv`
- `uber-raw-data-may14.csv`
- `uber-raw-data-jun14.csv`
- `uber-raw-data-jul14.csv`
- `uber-raw-data-aug14.csv`
- `uber-raw-data-sep14.csv`

```bash
pip install -r requirements.txt
python ubertrip-analysis.py
```

## License

MIT. See `LICENSE`.

Harsha Priya Putta
