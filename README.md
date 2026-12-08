# Weather bot - Strategy 20 (paper only)

Sends Telegram alerts for Strategy 20 and logs paper results. It never places a trade.

* 20 cities (`s20_models.json`, `paused: true` skips a city), checks at 09:00 and 11:00 local time
* wet days only (yesterday's forecast: daytime cloud >= 60% or >= 0.2 mm rain)
* YES on the forecast bucket or warmer, priced 10-30c, model 16-30 points above price + 1c
* buying rule in each alert: +1c now (cancel unfilled), retry every minute for 10 min, then +2c limit for 1 hour, never above the max price

Files: `data/s20/signals.csv` (signals, fills, results), `scans.csv` (every check), `fills.csv`, `state.json`.
Runs: started by the phone (MacroDroid -> workflow_dispatch) plus a light backup schedule.
Manual: Actions -> weather signal bot -> Run workflow -> mode (cron / selftest / summary / test-notify).
The old NO strategy (`signalbot.py`) is kept only as a code library; it no longer runs.
