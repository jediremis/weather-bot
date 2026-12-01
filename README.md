# Weather signal bot (paper only)

Every morning, around 07:00 local time in London, Munich, Seattle, Atlanta and Cape Town, this
runs the forecast-miss model and sends a phone notification for each bet that passes the
city's rule. It logs every signal in `data/signals/signals.csv`, settles it when the Polymarket
market resolves, and notifies the result. **It never places a trade.**

| City | Rule (YES must cost at least 5c in every case) |
|---|---|
| London | model gives under 12% that the high comes in on that side of the forecast |
| Munich | under 5% |
| Seattle | under 20%, and the airport wind at about 06:45 local is 7 kt or more |
| Atlanta | under 15%, and yesterday's high beat its forecast by 3°F or more |
| Cape Town | under 12% |

## Setup
1. Settings → Secrets and variables → Actions → **New repository secret**:
   `NTFY_TOPIC` = your secret ntfy channel name (and/or `TELEGRAM_TOKEN` + `TELEGRAM_CHAT_ID`).
2. Actions tab → enable workflows if asked → **weather signal bot** → **Run workflow** once to test.

It then runs by itself (schedule in `.github/workflows/bot.yml`). Scheduled runs can start a
few minutes late; each city has until 11:00 local to be scanned.

## Files
- `signalbot.py` – the bot (`python signalbot.py --now munich` scans one city now; `--report` shows results)
- `city_models.json` – the trained model for each city
- `common.py`, `balloons.py` – data helpers
