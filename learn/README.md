# Learning track: yt-trends UI

Build a web UI for yt-trends while learning Python, Docker, Docker Compose and React.
Backend: FastAPI. Frontend: React + Vite + TypeScript. Database: Supabase Postgres (SQLite locally).

## Rules of engagement

1. **You write the code.** I write the notes, the failing tests and skeletons with `TODO`s, then I review.
   Hints and pointing at the broken line are fine; solutions are not.
2. **Tests are the spec.** Each code milestone ships a failing test file. Don't edit it; make it green.
3. **Stuck for 15 minutes? Ask.** Before that, fight it.
4. **Green is not done.** I review the code itself, not just the test output.
5. **Run it after every save.** Most red runs are typos in the line next to the one you meant to change.

## Milestones

| #  | Milestone | You learn | Status |
|----|-----------|-----------|--------|
| M0 | Take apart the existing Docker setup | images, containers, layers, volumes, profiles, compose networking | **current** |
| M1 | `GET /api/health` running in compose with auto-reload | FastAPI basics, uvicorn, ports, bind mounts, adding dependencies | |
| M2 | Read endpoints + store read queries | SQL from Python, pydantic models, pytest | |
| M3 | React app in `web/`, running in compose; meet and fix CORS | Node in Docker, service-to-service traffic, CORS | |
| M4 | Report screen + copy buttons | React components, state, data fetching | |
| M5 | Run on demand: GitHub API client, cooldown, admin token | calling outside APIs, securing endpoints | |
| M6 | Deploy: Vercel (web) + Render (api) | env vars, builds, production vs dev | |

Auth (Supabase Auth) comes after M6, once the database is settled.

## Layout

```
learn/
├── README.md            ← this file
└── M0-docker/
    ├── notes.md         ← read first
    ├── tasks.md         ← do these in order
    └── answers.md       ← write your answers here; I review this file
```
