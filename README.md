# yt-trends

A daily job that finds the top trending topics in your YouTube niche and posts them to Slack.
It runs in Docker on GitHub Actions and costs nothing.

```
GitHub Actions (daily cron) ─► Docker container (python -m yt_trends)
  1. Collect   tracked channels' uploads + keyword search (last N hours) + YouTube autocomplete
  2. Snapshot  saves view counts, channel baselines, handles, and recent topics to data/trend_state.json
  3. Score     each video vs its own channel's normal + real 24h growth from yesterday's snapshot
  4. Cluster   LLM groups the best videos into candidate topics (Gemini → Groq → keyword fallback)
  5. Rank      performance × channel coverage × novelty (vs last 7 days) × search demand
  6. Enrich    top comments + LLM: why it's trending, viewer questions, video angles, titles
  7. Post      Slack Block Kit message (or --dry-run prints it)
```

## Free services used

| Service | Used for | Free limit | This project uses |
|---|---|---|---|
| YouTube Data API v3 | videos, stats, search, comments | 10,000 units/day | ~300 + 100 per search keyword |
| Gemini API (AI Studio) | topic clustering + details | free tier, rate-limited | 2 requests/day |
| Groq API | backup LLM | free tier, rate-limited | only if Gemini fails |
| Slack incoming webhook | delivery | free plan (counts as 1 of 10 apps) | 1 message/day |
| GitHub Actions | scheduler + runner | public repo unlimited, private 2,000 min/month | ~3 min/day |

You need only the YouTube key and Slack webhook. No SQLite/Postgres server or database URL is needed.
Without an LLM key, topics come from keyword grouping and AI-written notes are omitted.

---

## Step-by-step setup

### Step 1: Get your keys (about 15 minutes)

**YouTube API key (required)**
1. Go to https://console.cloud.google.com and create a project (no billing needed).
2. **APIs & Services → Library**, search **YouTube Data API v3**, then **Enable**.
3. **APIs & Services → Credentials → Create credentials → API key**.
4. Click the key, then **API restrictions → Restrict key → YouTube Data API v3**, and save.

**Slack webhook (required)**
1. Go to https://api.slack.com/apps, then **Create New App → From scratch**, and pick your workspace.
2. **Incoming Webhooks**: switch it on, then **Add New Webhook to Workspace** and pick the channel.
3. Copy the `https://hooks.slack.com/services/...` URL. Treat it like a password.

**Gemini key (recommended)**: https://aistudio.google.com, then **Get API key**.
Free-tier prompts may be used by Google to improve its products. This project only sends public YouTube data.

**Groq key (optional backup)**: https://console.groq.com, then **API Keys → Create**.

### Step 2: Configure your niche

Edit `config.yaml`:

```yaml
niches:
  - name: personal-finance
    channels: ["@channel1", "@channel2"]       # handle, URL or UC... id
    search_keywords: ["budgeting", "side hustle"]
    region_code: IN
```

Every option is commented in the file. The ones that change results most:

| Option | Effect |
|---|---|
| `search_keywords` | finds breakout videos from channels you don't track (100 units each) |
| `lookback_hours` | 48 = very fresh, 168 = weekly view |
| `min_duration_sec` | minimum duration; combine with `video_format` to filter content type |
| `video_format` | Legacy selector: `all`, `shorts`, or `long_form` |
| `include_shorts` / `include_long` | Independently include each format; Shorts also use `search.list`'s `videoDuration=short` |
| `shorts_max_duration_sec` | Exact Shorts classification cutoff (default `180` seconds); YouTube search's `short` filter is broader |
| `shorts_weight` | Multiplier on Shorts video scores so they can be prioritized beside long-form |
| `velocity_weight` | balance between channel-relative outlier performance and recent velocity (`0`–`1`) |
| `age_decay_days` | older videos' velocity is smoothly reduced with an exponential age decay |
| `settings.state_path` | JSON history file (default `data/trend_state.json`) |
| `settings.dedup_days` | history window for repeat-topic/entity down-ranking and ONGOING labels (default `7`) |
| `settings.retention_days` | how long snapshots, channel baselines, and reports are kept (default `14`, must be ≥ `dedup_days`) |
| `weights` | e.g. raise `novelty` to stop repeats, raise `coverage` for broad trends |
| `prompts/*.md` | the LLM instructions. Edit freely; `$placeholders` must stay |

For defense coverage, use a niche name such as `2BitDefence` and specific search phrases such as
platform names, weapons systems, tests/deals, and geopolitical events. The clustering prompt asks
Gemini to keep distinct platforms and flashpoints separate; the keyword fallback prefers repeated
specific phrases over generic military terms.
The shipped `2BitDefence` settings include Shorts and long-form, score them against separate channel
baselines, and give Shorts a small ranking boost. Slack labels each example's format and highlights a
Shorts inspiration pick; Gemini also supplies a Short hook/angle when available. Shorts are classified
by duration because YouTube's API does not expose a definitive Shorts flag.

To track more niches, add another block under `niches:`. Give it its own `slack_webhook_env` if it should post to a different channel.

### Step 3: Run it locally with Docker

```bash
cd ~/Projects/yt-trends
cp .env.example .env                 # replace blank values with your real keys
python auto_shorts.py                # standalone Pollinations story-to-video flow

docker compose --profile test build              # build images (re-run after code changes)
docker compose --profile test run --rm test       # offline tests; no database service
docker compose run --rm yt-trends --dry-run       # real data, prints the report, no Slack
docker compose run --rm yt-trends                 # posts to Slack

docker build --target auto-shorts -t yt-trends-auto-shorts .
docker run --rm --env-file .env -v "$PWD/output:/app/output" yt-trends-auto-shorts \
  --channel new_channel --sample-20s
```

For local `python auto_shorts.py` runs, `.env` is loaded automatically from the same directory as
`config.yaml`. `.env.example` is only a blank template; fill `POLLINATIONS_API_KEY` and
`SLACK_WEBHOOK_URL` in the ignored `.env` file. Variables already exported in the shell take
precedence over values in `.env`.

The JSON state file is created automatically at `settings.state_path`. Keep it between local runs to
preserve view velocity, channel baselines, and topic cooldowns. Writes use an atomic file replacement.

### Step 4: Put it on GitHub

1. Create an empty repo at https://github.com/new, e.g. `yt-trends`.
   - **Public**: unlimited Actions minutes. The JSON history is visible in the repository and contains public YouTube statistics.
   - **Private**: 2,000 free minutes/month, and this job uses about 90.
2. Push the code:

```bash
cd ~/Projects/yt-trends
git init -b main
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/<you>/yt-trends.git
git push -u origin main
```

`.env` is in `.gitignore`, so your keys never leave your machine.

### Step 5: Add secrets on GitHub

Repo **Settings → Secrets and variables → Actions → New repository secret**. Add:

| Name | Value |
|---|---|
| `YT_API_KEY` | YouTube key |
| `SLACK_WEBHOOK_URL` | Slack webhook |
| `GEMINI_API_KEY` | Gemini key (optional) |
| `GROQ_API_KEY` | Groq key (optional) |

The workflow needs **Read and write** repository contents permission so it can commit
`data/trend_state.json` after each run and preserve history on the next ephemeral runner.

### Step 6: First run on GitHub

1. Repo **Actions** tab, then **daily-trends**, then **Run workflow**.
2. Tick **dry_run** for the first try. The report appears in the job log under "Run pipeline".
3. Run it again without dry_run. The message lands in Slack.

Every run builds the test image and runs the offline tests, then builds the runtime image and runs the
pipeline. The workflow commits the updated JSON state file back to the repository (`[skip ci]`).

### Step 7: The schedule

`.github/workflows/daily.yml` runs at `30 3 * * *` (03:30 UTC = 09:00 IST). Cron times are in UTC.
Convert at https://crontab.guru. GitHub can start scheduled runs a few minutes late at busy times.

---

## JSON trend state

`data/trend_state.json` contains cached handle-to-channel IDs, dated view snapshots, recent per-channel
view baselines, and ranked topic reports with their evidence/details. It is pruned automatically to
`settings.retention_days`. Do not put credentials in this file; it only contains public video/report data.

## How a video is scored

```
outlier   = video views / channel's median views (uploads aged 7–90 days)   "3x their usual"
views_24h = views now − views at last snapshot (≥12h old), scaled to 24h
            (first sighting: lifetime average, age clamped to ≥24h)
pace      = views_24h / (channel median / 7)
age_decay = exp(-age_hours / (age_decay_days × 24))
velocity  = pace × age_decay
score     = (1 - velocity_weight)·ln(1+outlier) + velocity_weight·ln(1+velocity)
```

Topics are then ranked by the `weights` in `config.yaml`:
- **performance**: mean score of the topic's best 3 videos
- **velocity**: displayed signal; average decay-adjusted pace of its best videos
- **coverage**: number of distinct channels covering the topic
- **novelty**: 1 − similarity to saved topic keywords in the last `dedup_days`. Repeats are down-ranked and marked 🔁 ONGOING.
- **search demand**: share of autocomplete suggestions that mention the topic

The report shows the score signals, each evidence video's Shorts/long-form estimate, channel/views/velocity,
and—when an LLM is available—a short hook suggestion for manual use. The daily pipeline does not invoke
or depend on `auto_shorts.py`.

## Standalone auto_shorts story-video generator

`auto_shorts.py` is independent of the daily trends pipeline. It selects a channel profile, uses
the shared Google GenAI text client for topic/idea and structured workplace story generation, and uses
Pollinations only for scene images and narration audio. Pillow draws the captions and FFmpeg
assembles a vertical MP4 with subtle per-scene zoom/pan, constant 30fps `yuv420p` output,
normalized narration, and fast-start metadata. Set `GEMINI_API_KEY` and `POLLINATIONS_API_KEY` (and
`SLACK_WEBHOOK_URL` if profile notifications are enabled). To upload the completed MP4, configure
`SLACK_BOT_TOKEN` and `SLACK_CHANNEL_ID` for the same Slack channel. The bot needs the `files:write`
and `chat:write` scopes and must be a member of that channel. Run:

```bash
python auto_shorts.py --config config.yaml --channel new_channel
python auto_shorts.py --config config.yaml --channel new_channel --topic "A lost signal in the Arctic"
python auto_shorts.py --config config.yaml --channel new_channel --script-only
python auto_shorts.py --config config.yaml --channel new_channel --sample-20s
python auto_shorts.py --config config.yaml --channel new_channel --dry-run
```

Outputs use the configured `auto_shorts.output_dir` or channel `output_dir`. Set
`AUTO_SHORTS_OUTPUT_DIR` (or `OUTPUT_DIR`) to override the base; channel output is placed beneath
`<base>/<channel>`. If the configured or overridden path cannot be created or written, the generator
tries `./output/<channel>` and then uses a channel-specific directory under the system temporary
directory (for example, `/tmp/yt_trends_output/story_board`).

Pollinations defaults live in the top-level `pollinations` section; channel-specific niche, style,
character anchor, Gemini model override, Pollinations image/audio models, voice, image limit, and output directory live under
`auto_shorts.channels`. The included `new_channel` and `story_board` profiles use separate output
directories; edit or add profiles there before selecting them in either workflow. Each channel has a
separate cache root and run directory. Re-running with
the same `--topic` resumes its stable cache; runs without a topic resume that channel's latest
incomplete run. `--script-only` saves a script without making image/audio/video calls, while
`--dry-run` prints the selected settings without making any API call. `--force` bypasses caches and
overrides `auto_shorts.enabled: false`. `--sample-20s` (or `--max-seconds 20`) asks for a 3–4-scene
2D comic story with 45–55 narration words and caps the assembled video at 20 seconds. `story_board`
uses the `onyx` narration voice by default; `STORY_VOICE` overrides `POLLINATIONS_AUDIO_VOICE`,
which overrides the configured voice. In GitHub Actions, set either value as an environment
variable to override the default. Gemini is used only for text and script generation, while
Pollinations at `https://gen.pollinations.ai` handles image and narration-media generation.

When `auto_shorts.channels.<name>.upload.enabled` is true, the video is shared to Slack after
assembly. Webhook notifications report generation failures and upload errors. Incoming webhooks
cannot upload files, so file sharing uses Slack's external file upload API and requires the bot token
and channel ID; keep these values in `.env` locally and repository secrets in GitHub Actions.
The auto-shorts GitHub workflows use the same `YTAI_KEY` environment as the daily workflow, so
environment-scoped secrets there are available to both. Add `GEMINI_API_KEY` and
`POLLINATIONS_API_KEY` to that environment (or as repository Actions secrets). The workflow warns if
the Pollinations secret is missing, then reports the generator error without an extra Python
traceback. `SLACK_WEBHOOK_URL` is optional, but is required for Slack status and error notifications;
`SLACK_BOT_TOKEN` and `SLACK_CHANNEL_ID` are additionally required for MP4 uploads. The configured
`gemini-4-hydrogen` model is tried first, followed by the configured Gemini fallbacks.

The configured cron/timezone values are metadata for an external scheduler. An OS crontab can invoke
`python auto_shorts.py --config config.yaml --channel new_channel`; GitHub Actions schedule triggers
are UTC, so convert the configured local time. The `auto-shorts.yml` and
`auto-shorts-sample.yml` GitHub workflows are manual-only and separate from the daily trends workflow.
Both accept a channel and default to `story_board`; the selected channel is passed explicitly to
`yt_trends.auto_shorts`. Runs are serialized per channel to prevent cache/output collisions. Both
workflows upload the selected channel's full `output/shorts_runs/<channel>/**` tree as an Actions
artifact with `if: always()`, so generated MP4s, manifests, voiceover, images, and intermediate files
are available even when generation fails. Artifacts are retained for 14 days.
The standalone `story-shorts.yml` workflow is also manual-only, supports full runs or the 20-second
sample mode, and uploads `output/shorts_runs/**` as an Actions artifact without setting up Google
Drive.

Google Drive upload uses OAuth refresh-token credentials and is optional: configure all four
environment variables `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, `GDRIVE_REFRESH_TOKEN`, and
`GDRIVE_FOLDER_ID` to enable it. The manual `story-shorts.yml` workflow passes the corresponding
GitHub environment/repository secrets to the generator. When any value is missing, the upload is
skipped with a warning and video generation still completes. Otherwise, each completed video is
uploaded directly through the Google Drive API as
`<channel>_<run_id>_final_short.mp4`; its status and file ID are recorded in `manifest.json`.

### Local Story Board web UI

The optional FastAPI UI generates videos only for the `story_board` profile. Set `UI_PATH_SLUG` to
exactly 12 URL-safe characters, and set `GEMINI_API_KEY` and `POLLINATIONS_API_KEY` in `.env`. For
example, generate a slug with
`python -c "import secrets; print(secrets.token_urlsafe(9))"`. Then run from the repository root:

```bash
PYTHONPATH=src uvicorn yt_trends.ui_app:app --host localhost --port 8000
```

Open `http://localhost:8000/<UI_PATH_SLUG>` and submit a story outline with an optional JPEG, PNG, or
WebP reference image. The root and wrong UI paths return 404. The slug
protects only the HTML page: `POST /generate` and `GET /videos/{run_id}` are direct, unauthenticated
endpoints. Bind to localhost or protect the service at a trusted network layer; do not expose these
generation endpoints publicly, since callers can consume API quota. Pillow validates the reference
image locally; Gemini uses it only to create visual text guidance, while Pollinations generates the
video media. Completed videos are available from the page's download link and remain in the
`story_board` run directory.

Pollinations scene images are retried when appropriate and validated with Pillow. If any beat
still has a missing, corrupt, empty, or flat image, the run is marked failed before voiceover or
FFmpeg assembly. When `SLACK_BOT_TOKEN` and `SLACK_CHANNEL_ID` are configured, the generator
sends a Slack message for scene-generation failures and successful runs; missing or failing Slack
notifications do not fail video generation. The `story_board` profile generates original workplace
loyalty-and-comeback arcs with a consistent recurring character and captions kept above the lower
safe zone.

## Project layout

```
config.yaml              behaviour (niches, weights, models)
prompts/cluster.md       LLM prompt: group videos into topics
prompts/details.md       LLM prompt: why trending, questions, angles, titles
src/yt_trends/
  __main__.py            CLI: --dry-run, --niche NAME, --config, --log-level
  pipeline.py            one niche end to end
  state.py               atomic JSON snapshots, channel baselines, handles, and reports
  auto_shorts/           standalone Pollinations story-to-video generator
  ui_app.py              secret-path Story Board web UI
  youtube.py             YouTube Data API client (quota accounting, no key in errors)
  discovery.py           YouTube autocomplete (unofficial endpoint, fail-soft)
  scoring.py             video + topic scoring (pure functions)
  topics.py              LLM clustering, keyword fallback, enrichment
  llm.py                 Gemini / Groq clients + fallback chain
  slack.py               Block Kit message + text rendering
tests/                   offline tests (fake YouTube/LLM/HTTP)
Dockerfile               targets: test, runtime (default)
.github/workflows/daily.yml
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `configuration error: YT_API_KEY is not set` | Secret missing or misnamed (Step 5), or `.env` missing locally |
| `HTTP 400: API key not valid` | Wrong key, or key restricted to a different API |
| `HTTP 403 ... quotaExceeded` | Daily quota used up. Fewer `search_keywords`, or wait for the reset (midnight Pacific time) |
| `no channel found for '@x'` | Copy the handle exactly from the channel page, or use the `UC...` id |
| `no videos matched the configured filters` | Raise `lookback_hours`, add keywords, or review `min_duration_sec` / `video_format` |
| Message has topics but no angles/titles | No LLM key, or both LLMs failed. See the warnings in the log. Check model names in `config.yaml` against AI Studio / Groq docs |
| History does not persist between GitHub runs | Check that `data/trend_state.json` is committed and workflow contents permission is **Read and write** |
| Scheduled runs stopped | GitHub pauses schedules in repos with no activity for 60 days. Re-enable from the Actions tab |
| Slack shows ⚠️ "yt-trends failed" | The error text is in the message. The job also shows red in Actions |
| `trend state unavailable` | Check `settings.state_path` is writable and the JSON file is valid; malformed state is reported, not silently reset |

Exit codes: `0` ok, `1` at least one niche failed (a Slack alert is sent), `2` bad config.
