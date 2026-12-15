# Getting and storing API keys

All keys are read from environment variables (never from code or config).
On the VPS they live in one file, `/etc/trader/trader.env`, readable only by
the service user; Docker Compose loads it with `env_file`.
A template with every variable is in `trader/.env.example`.

| Variable | Needed for | Cost | Phase |
|---|---|---|---|
| `FRED_API_KEY` | CPI / jobs / PCE release dates | free | 1 |
| `EIA_API_KEY` | Oil, gasoline, distillate, natgas inventories | free | 1 |
| `NASDAQ_DATA_LINK_API_KEY` | Sharadar price history | paid | 1 |
| `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET`, `SCHWAB_CALLBACK_URL` | Quotes, option chains, orders | free (needs approval) | 1 (data), 3 (orders) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_OWNER_CHAT_ID`, `APPROVAL_HMAC_SECRET` | Ticket approvals on your phone | free | 2 |
| `ANTHROPIC_API_KEY` | Research and red-team agents | usage-based, $50/mo cap | 2 |

---

## 1. FRED (free, about 2 minutes)

1. Go to https://fredaccount.stlouisfed.org and create an account.
2. Open **My Account → API Keys → Request API Key**.
3. For the description, something like "personal research, release calendar" is fine.
4. The 32-character key appears immediately. Set it as `FRED_API_KEY`.

Plain FRED series (VIX, yields and so on) need no key. The key is only used
for the release calendar. FRED only lists past CPI and jobs-report dates plus
the next PCE date, so **future CPI and NFP dates still have to be entered in
`config/calendar.yaml`** from BLS's published schedule.

## 2. EIA (free, about 2 minutes)

1. Go to https://www.eia.gov/opendata/register.php
2. Enter your name and email. The key arrives by email within a few minutes.
3. Set it as `EIA_API_KEY`.

## 3. Sharadar on Nasdaq Data Link (paid)

1. Create an account at https://data.nasdaq.com
2. Find the Sharadar products and subscribe to a plan that includes both of these tables:
   - **SEP** (US equity prices)
   - **SFP** (fund/ETF prices: SPY, VTI, IEF, GLDM and the rest of the LOW sleeves)

   Check on the product page which bundle carries each table. Prices change, and
   SFP has been sold separately from the equity bundle.
3. Pick the **personal / non-professional** license if you're offered a choice.
4. Copy your key from **Account Settings → API Key** and set it as `NASDAQ_DATA_LINK_API_KEY`.

Without SFP, the ETF history (all of LOW, plus SPY, HYG and IEF for the regime
model) won't load and the regime model stays fail-closed.

## 4. Schwab Trader API (free, approval takes several days)

Start this one first, since it's the slowest.

1. Register at https://developer.schwab.com. This is a separate login from your brokerage account.
2. Go to **Dashboard → Apps → Create App**.
   - **API products:** *Accounts and Trading Production* and *Market Data Production*.
   - **Callback URL:** `https://127.0.0.1:8182`. This must match `SCHWAB_CALLBACK_URL` exactly.
3. Wait until the app's status reads **Ready For Use**. Until then, logins fail.
4. Copy the **App Key** and **Secret** into `SCHWAB_APP_KEY` and `SCHWAB_APP_SECRET`.
5. On the first login (covered in the runbook), Schwab asks which brokerage
   accounts to link. **Select all three tier accounts.**
6. The refresh token expires after 7 days. The agent reminds you on Telegram 24 hours
   before, and the runbook covers re-login.

## 5. Telegram bot (free, about 5 minutes)

1. In Telegram, message **@BotFather** and send `/newbot`. Choose a name and a username.
2. BotFather replies with a token. Set it as `TELEGRAM_BOT_TOKEN`.
3. Send your new bot any message. Then open, in a browser:
   `https://api.telegram.org/bot<TOKEN>/getUpdates`
   and copy `message.chat.id` into `TELEGRAM_OWNER_CHAT_ID`.
   The bot ignores every other chat.
4. Generate the approval-signing secret on the VPS:
   `python3 -c "import secrets; print(secrets.token_hex(32))"`
   and set it as `APPROVAL_HMAC_SECRET`.

## 6. Anthropic API (usage-based)

1. Go to https://console.anthropic.com and open **API Keys → Create Key**.
2. Set it as `ANTHROPIC_API_KEY`.
3. In **Billing / Limits**, set a monthly spend limit of $50. This backs up the
   agent's own cap in `limits.yaml`.

---

## Storing them on the VPS

```bash
sudo mkdir -p /etc/trader
sudo cp trader/.env.example /etc/trader/trader.env
sudo nano /etc/trader/trader.env            # paste values
sudo chown trader:trader /etc/trader/trader.env
sudo chmod 600 /etc/trader/trader.env
```

Rules:
- Never paste keys into chat, commits, tickets or logs. Fetch errors redact
  `api_key=` values automatically.
- `.env` files are git-ignored. Keep `/etc/trader/trader.env` out of the repo
  entirely.
- If a key leaks, revoke it at the provider first, then replace it in the file
  and restart the service.

### Why not this cloud session?

FRED, EIA and Nasdaq Data Link take the key as a URL parameter (`api_key=`).
This cloud environment's secure credential form can only add keys as request
headers, so it can't supply these keys. The live check of those sources happens
on the VPS. Everything here is covered by tests that use recorded responses.
