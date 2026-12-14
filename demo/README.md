# Live demo: Flight Delay Risk Explorer

A static web page that runs our final Random Forest in the browser. There is no server and no build step, so it can be hosted on any static host (we use Vercel). Live at <https://flight-delay-risk.vercel.app>.

The look follows our DS4400 demo (dark zinc theme, Geist fonts, preset cards, large result number with a bar), rebuilt in plain HTML and CSS.

It has three tabs:

- **Check a flight**: pick an airport, airline, flight, date and departure time. The page builds the same 169 features as `notebooks/data_preprocessing.ipynb` and scores them with the final model. It also shows how the estimate would change at other departure times.
- **Replay 2026**: every test flight from January to August 2026, with the model's score next to what actually happened (arrival delay and main BTS delay cause). It has a day view, a month view and example days.
- **About the model**: test results, how to read the numbers, and the model's limits.

## Files

```
demo/
├── export_demo.py      # writes site/data/ and parity.json from data/processed/ and data/raw/
├── parity_check.mjs    # checks the browser code against scikit-learn on 3,000 test flights
└── site/               # the page that gets deployed
    ├── index.html, style.css
    ├── app.js          # page logic
    ├── charts.js       # small SVG charts (no libraries)
    ├── model.js        # feature building + Random Forest scoring, shared with parity_check.mjs
    ├── fonts/          # Geist and Geist Mono (SIL Open Font License, see OFL-LICENSE.txt)
    └── data/
        ├── model.bin.gz   # the 50 trees as typed arrays (about 1.3 MB)
        ├── model.json     # feature order, threshold, holiday windows, names, test metrics, calibration
        ├── flights.json   # delay history per flight and per airline route (Jan 2024 - Aug 2026)
        └── replay/        # one file per month and airport, with every 2026 test flight
```

## Rebuild the data

Run these from the repo root. They need `data/raw/` and `data/processed/`, as described in the main README.

```bash
python demo/export_demo.py     # about 30 seconds; refits the final model with the report's settings
node demo/parity_check.mjs     # should print "PASS: browser model matches Python"
```

`export_demo.py` stops with an error if the refit does not match the notebook's test F1-score, or if the rebuilt flights do not line up row by row with `test_data.csv`.

## How the numbers are made

- **Estimated chance**: the Random Forest is trained with balanced class weights, so its scores are not real probabilities. The page converts a score into the share of 2026 test flights with a similar score that actually arrived 15+ minutes late (linear between 0.05-wide score bins).
- **Model's call**: score of at least 0.45, the threshold chosen on the validation set in the notebook.
- **History for "Check a flight"**: totals over all data from January 2024 to August 2026. In Replay, each flight's score is the real test prediction, which uses only earlier flights' history.

## Run it locally

```bash
python3 -m http.server 8765 --directory demo/site
# then open http://127.0.0.1:8765
```

## Deploy

```bash
cd demo/site
npx vercel login               # once
npx vercel deploy --prod
```
