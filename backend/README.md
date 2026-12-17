# Library Outlook publishing

[Open the site](https://hkust-library-forecast.benttide9.chatgpt.site) · [Field evaluation](../docs/FINAL_TEST.md)

The public directory is `website/`. The local administrator runs the Python build from the repository root. There is no public upload endpoint. Keep Gate snapshots, calendar sources and model output CSVs outside the web root.

1. Generate predictions locally with `scripts/forecast_dates.py` using verified Gate vintages. Check the freeze ID, coverage report, clock and floor scopes before approval.
2. Run the command below. Omit the last argument for a reference-only build. Each build replaces the entire published dataset, so supply all approved hours together.
3. Inspect the output locally with `python3 -m http.server 8764 --bind 127.0.0.1 --directory website`. Review changes before publication.
4. Deploy only index.html, app.js, style.css and estimates.js from website/ to the existing static site. GitHub pushes do not deploy automatically.

```sh
python3 backend/build.py /path/to/hourly_historical.csv.gz /path/to/calendar-directory --approved /path/to/approved.csv
```

The calendar directory contains calendar_periods.json and holidays.json. The public export strips all observation columns and source paths. Reference curves average archived A4+D4+F6d estimates by academic phase, weekday/weekend and hour. Groups require two or more dates. This fallback cannot reflect special opening changes. Reference floor values are hidden outside standard hours. The current calendar ends on 7 August 2027.
