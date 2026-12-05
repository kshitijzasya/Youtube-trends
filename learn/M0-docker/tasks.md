# M0 tasks

Work from the repo root: `cd ~/Projects/yt-trends`. Write every answer in `answers.md`.
Paste command output where a task asks for it. **Never paste values from `.env`**: no API keys, no webhook URLs.

## T0. Upgrade your tools

Your Docker Compose (v2.2.3) is from 2021 and your Node (18.19) is too old for current Vite.

1. Update Docker Desktop to the latest version, then check: `docker compose version` (want 2.22 or newer).
2. Install Node 22 with nvm:
   ```
   brew install nvm            # if you don't have it; follow the printed shell setup
   nvm install 22 && nvm alias default 22
   node --version              # want v22.x
   ```
   You won't need Node until M3, but install it now.

## T1. Read the Dockerfile

Open `Dockerfile` and answer:

1. How many stages are there, and what's the name of each?
2. Which stage does `docker compose run --rm yt-trends` use? Where in `docker-compose.yml` is that decided?
3. Why is `requirements.txt` copied and installed **before** `COPY src/ src/`?
4. What does `PYTHONPATH=/app/src` let Python do? (Hint: look at how `__main__.py` imports things.)
5. Why does the image switch to `USER app` instead of running as root?

## T2. Watch the build cache

1. `docker compose build yt-trends` and note how long it takes.
2. Run it again right away. What changed in the output? (Look for `CACHED`.)
3. Add a blank line at the end of `src/yt_trends/slack.py`, then rebuild. Which steps were cached and
   which ran again? Remove the blank line afterwards.
4. Without running it: if you add a package to `requirements.txt`, which steps rebuild, and why?

## T3. Images vs containers

1. `docker images | grep yt-trends`: what images exist, and how big are they?
2. Run the help screen **without** `--rm`: `docker compose run yt-trends --help`.
3. `docker ps -a | grep yt-trends`: what do you see? Why is it still listed after the command finished?
4. Remove it with `docker rm <container id>`. Explain in one line what `--rm` saves you from.

## T4. Look inside a container

1. Open a shell in a fresh container, overriding the entrypoint:
   `docker compose run --rm --entrypoint sh yt-trends`
2. Inside it, run and record the output of: `pwd`, `whoami`, `ls -la`, `python --version`.
3. `echo $PYTHONPATH`: where did that value come from?
4. `touch /app/config.yaml`: what error do you get, and which line of `docker-compose.yml` causes it?
5. `touch /app/data/hello.txt`, then `exit`. Is `data/hello.txt` on your Mac? Why? Delete it afterwards.

## T5. Run the test suite (two containers talking)

1. `docker compose --profile test build`
2. `docker compose --profile test run --rm test` and paste the last line (the pass/skip count).
   (Earlier the 20 Postgres tests were skipped because Docker wasn't running. They should run now.)
3. How does the `test` container find the database? Point at the exact text in `docker-compose.yml`.
4. `docker ps`: is Postgres still running after the tests finished? Why?
5. `docker compose --profile test down`. Then explain: what would `down -v` remove in addition, and
   does this project have anything for it to remove?

## T6. Real dry run

This spends real YouTube quota (a few hundred to a few thousand units) and one Gemini call per step.

1. `docker compose run --rm yt-trends --dry-run`
2. Paste the report for **one** topic, including its metadata package (the description, tags,
   hashtags and thumbnail text added on 2026-10-16).
3. Do the 🔎 tags look like things people would really search? Any that look wrong?
4. Change `lookback_hours` in `config.yaml` to `72` and run again **without rebuilding**. Did the
   change take effect? Which compose line made that possible? Set it back to `48`.

## T7. Predict M1

The API you'll build in M1 is a server that keeps running and listens on port 8000.

1. Why can't you just use `docker compose run --rm yt-trends` for it? (Look at the image's `ENTRYPOINT`.)
2. Which compose keys do you think the new `api` service will need that `yt-trends` doesn't have?
   Guess; there's no wrong answer here.

When everything is answered, tell me and I'll review `answers.md`.
