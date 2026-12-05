# M0 notes: Docker, using what yt-trends already has

You already use Docker at Fundo (`docker compose run --rm fundo-php-ci ...`). This milestone turns
"I type the command" into "I know what each piece does", using this repo's own `Dockerfile` and
`docker-compose.yml`.

## 1. Image vs container

| Docker | PHP / Laravel analogy |
|--------|-----------------------|
| **Image**: a read-only snapshot of a filesystem + a default command | a built release folder you could copy to a server |
| **Container**: a running (or stopped) instance of an image, with its own writable layer | one PHP-FPM process serving that release |
| **Dockerfile**: the recipe that builds an image | a deploy script |
| **Compose file**: several containers + their settings, started together | Laravel Sail's `docker-compose.yml` |

One image, many containers. Deleting a container doesn't delete the image. Anything a container writes
outside a volume disappears when the container is removed.

## 2. Layers and the build cache

Each `RUN`, `COPY` and `ADD` line in a Dockerfile creates a **layer**. On rebuild, Docker reuses a
layer if that line *and every line before it* are unchanged. The first changed line, and every line
after it, rebuilds.

That's why our `Dockerfile` does this:

```dockerfile
COPY requirements.txt .
RUN pip install -r requirements.txt   # slow, but cached until requirements.txt changes
COPY src/ src/                        # changes often, but cheap to copy
```

Code changes all the time, dependencies rarely. Put the rarely changing, slow steps first.
(Same idea as running `composer install` before copying `app/` in a PHP image.)

## 3. Multi-stage builds

Our `Dockerfile` has three stages: `base`, `test` and `runtime`. `test` and `runtime` both start
`FROM base`. `--target` (or `build.target` in compose) picks which stage becomes the image:

- `runtime`: app only, no pytest. Small, used for real runs.
- `test`: base + pytest + tests. Used by CI and the `test` compose service.

Same source, two images. Production never ships test tools.

## 4. Volumes and bind mounts

| Kind | Example in our compose file | What it's for |
|------|-----------------------------|---------------|
| **Bind mount** (host folder → container) | `./config.yaml:/app/config.yaml:ro` | edit on your Mac, the container sees it instantly; `:ro` = read-only |
| **Bind mount** | `./data:/app/data` | the SQLite file outlives the container |
| **Named volume** (managed by Docker) | none yet; you'll meet one in M3 | Docker-owned storage, removed by `down -v` |

## 5. Compose concepts in our file

- **services**: `yt-trends`, `test`, `postgres`. Each one becomes a container.
- **profiles**: `test` and `postgres` only start when you pass `--profile test`.
  Plain `docker compose up` ignores them.
- **env_file**: copies variables from `.env` into the container's environment.
- **depends_on + healthcheck**: `test` waits until Postgres answers `pg_isready`.
- **Networking**: compose puts all services on one private network, where **the service name is the
  hostname**. That's why the test URL says `@postgres:5432`, not `@localhost:5432`.
  Inside a container, `localhost` means *that container*, not your Mac.

## 6. `run` vs `up` vs `exec`

| Command | Does |
|---------|------|
| `docker compose run --rm SERVICE [args]` | new one-off container, runs a command, `--rm` deletes it after. Our daily job works this way. |
| `docker compose up` | starts long-running services (an API server, a database) and keeps them running |
| `docker compose exec SERVICE CMD` | runs a command inside an **already running** container |
| `docker compose down [-v]` | stops and removes the containers (and named volumes with `-v`) |

The batch job is `run`-shaped. The API you'll build in M1 is `up`-shaped. That difference is why M1 adds
a new service instead of reusing `yt-trends`.
