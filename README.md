# signal_audit: YouTube live options-call accuracy analyzer

Private research tool. Do not republish video content. The chart header is OCR'd every second of the whole
video; frames are decoded in memory and never saved. The downloaded media sits on Colab's local disk (not
Drive) and is deleted once the screen stage is done.

Stages (each resumable): `fetch > speech > clock > screen > intent > instrument > score`, then CSVs.

## Colab (Runtime > Change runtime type > GPU)

Upload the `.py` files and `requirements.txt` to `MyDrive/yt_calls/code/` (keep `tests/` as a subfolder).
Add Secrets (key icon), only the ones you need: `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`;
`UPSTOX_ACCESS_TOKEN` **or** `DHAN_ACCESS_TOKEN` + `DHAN_CLIENT_ID`.

Cell 1: setup
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/yt_calls/code
!pip -q install -r requirements.txt
!python -m pytest -q -p no:cacheprovider tests
```

Cell 2: secrets and settings (rerun after every reconnect)
```python
import os, sys, json
from google.colab import userdata
sys.path.insert(0, '.')
for name in ['ANTHROPIC_API_KEY', 'UPSTOX_ACCESS_TOKEN']:   # the ones you use
    os.environ[name] = userdata.get(name)

TEST_VIDEO_URL = "PASTE"
CHANNEL_STREAMS_URL = "PASTE"
json.dump({"data_provider": "upstox", "batch_count": 100}, open('config.json', 'w'))
import run
go = lambda *a: run.main([a[0], '--config', 'config.json', *a[1:]])
```

Cell 3: look at real frames BEFORE trusting crops or resolution
```python
go('probe', '--url', TEST_VIDEO_URL, '--start-min', '10')
from IPython.display import Image, display
import glob
for f in sorted(glob.glob('/content/drive/MyDrive/yt_calls/work/probe/*.png')): print(f); display(Image(f))
```
Pick the lowest height where clock and header read correctly (`"video_height"`). If auto-detected crops are
wrong, pin them per channel in `config.json`: `"crops": {"clock": [x, y, w, h], "header": [x, y, w, h]}`
(fractions of the frame).

For the IndMoney-style layout tested so far (index view and three-chart option view), this works:
`"crops": {"clock": [0, 0.055, 0.213, 0.094], "header": [0, 0.15, 1, 0.21]}` with `"video_height": 720`.

**Colab Pro / Google AI Pro?** Gemini is available inside the notebook with no key. Set
`"llm_provider": "colab", "llm_model": "google/gemini-3.8-flash"` (list names with
`from google.colab import ai; ai.list_models()`). The transcript text is sent to Google.

**No LLM API budget?** Run the model on the Colab GPU instead. No key needed. Run this cell before `process`
(again after every reconnect), and use `"llm_provider": "ollama", "llm_model": "qwen3:14b"` in cell 2:

```python
!apt-get -qq install -y zstd && curl -fsSL https://ollama.com/install.sh | sh
import subprocess, time
subprocess.Popen(['ollama', 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(5)
!ollama pull qwen3:14b
```

**No data API at all?** Set `"data_provider": "screen"`: prices are taken from his own charts, read every
second and scored as 1-second bars. If the chart is off screen for over a minute during a trade, it is
`NO_DATA`. A move shorter than the sampling interval can be missed.

**No market data yet?** Set `"data_provider": "csv"` and skip cell 4. Calls, times and instruments are still
extracted, so the Phase 2 check works; every row in `results.csv` is `NO_DATA`. Once you have data, change the
provider and rerun `process`: transcription and screen OCR are reused.

Cell 4: check the market-data adapter with your account (do this before a full run)
```python
go('check-data', '--underlying', 'NIFTY', '--date', 'YYYY-MM-DD',
   '--strike', '25000', '--option-type', 'CE', '--expiry', 'YYYY-MM-DD')
```
For Dhan add `'--seen-price', '101.5', '--seen-time', '10:05:00'` (expired series need a price to verify).

Cell 5: 20-minute slice
```python
go('process', '--url', TEST_VIDEO_URL, '--start-min', '10', '--duration-min', '20')
import pandas as pd
out = '/content/drive/MyDrive/yt_calls/output/slice_10_20'
display(pd.read_csv(f'{out}/videos.csv').T, pd.read_csv(f'{out}/calls.csv'), pd.read_csv(f'{out}/results.csv'))
display(Image(glob.glob('/content/drive/MyDrive/yt_calls/work/*/slice_10_20/layout.png')[0]))
```

Cell 6: full video, then audit plot
```python
go('process', '--url', TEST_VIDEO_URL)
go('plot', '--call-id', 'PASTE_CALL_ID')
```

Cell 7: Phase 2 gate
```python
go('gate-sample')     # writes output/full/gate_sheet.csv and missed.csv
# Fill gate_sheet.csv: true_clock = on-screen HH:MM:SS as he finishes the phrase, verdict OK|WRONG,
# instrument_ok Y|N. Add calls the tool missed to missed.csv. Then:
go('gate-eval')
```

Other: `--force <stage>` reruns a stage. `go('list-streams', '--channel-url', CHANNEL_STREAMS_URL)` previews
the batch. Change any scoring setting and rerun `process`: only `score` runs again (no re-download).

### If YouTube blocks Colab
Upload the recording to Drive and run:
```python
go('process', '--video-file', '/content/drive/MyDrive/yt_calls/in/v.mp4', '--video-id', 'YTID',
   '--date', 'YYYY-MM-DD', '--url', TEST_VIDEO_URL)
```
Or export browser cookies to a file and set `"cookies_file"`.

## Drawn buy zones (separate from spoken calls)

```python
run.main(['zones', '--config', 'config.json', '--url', URL, '--start-min', '10', '--duration-min', '120'])
```
Needs a finished `process` run for the same slice. Reads the teal boxes, the black line under them (stop) and
the next level label above (target). It buys when price comes into a box that is on screen, and again each
time price leaves upward and returns, until the stop is hit or the box is redrawn or removed.
Writes `zone_results_<video_id>.csv`, plus marked frames in `work/<id>/<slice>/zones_debug/` so you can check what it read.
`--force all` re-reads the video.

## How to read the numbers

* Trade rules (configurable): `one_position` (a new buy closes the open one) and `writes_options: false`
  ("sell" exits what is held, never opens a short). Tell the model how he trades with `channel_notes`.
* Several charts side by side (e.g. Call and Put): every header is read. What he says ("call"/"put") picks one.
  If he does not say, the call is flagged `option_type_ambiguous` and scored `NO_DATA`, not guessed.
* `as_called`: no delay/slippage, his quoted entry/SL/target; without a quoted entry, the open of the
  minute he spoke in. `executable`: first 1-minute open after `call_time + reaction_delay_s`, with slippage.
* MFE/MAE ignore the part of an exit bar that may have happened after the exit. `secs_to_*` are at bar resolution.
* `move_Nm`: premium change (positive = in his favour). `index_move_Nm`: raw index points.
* `hit_rate` = (HIT + EXIT_PROFIT) / decided. NO_DATA, AMBIGUOUS and NOT_TRIGGERED are excluded and counted beside it.
* `offset_error_ms` bounds the clock reading only, not audio/video sync or stream-side delay.
* `price_check=MISMATCH` means the chart price and the data disagree: wrong contract or wrong time. Check it.

## Not yet verified (check before trusting results)

1. **Session hours** (`config.SESSIONS`): 15:30, then 15:40 from 2026-08-03, then 15:45 from 2026-12-07
   (15:30 for a contract expiring that day). From search summaries, not the circulars.
2. **2026 holidays** (`config.HOLIDAYS`): from broker/blog lists. 2025 and 2027 holidays are not listed.
3. **Upstox / Dhan**: endpoints from the official SDKs; limits, history depth and Dhan's master-CSV columns
   and `expiryCode` values are unverified.
4. **Real video, Whisper, LLM**: tested only on a generated video with stand-in words
   (`python tests/synthetic.py /tmp/x`).
