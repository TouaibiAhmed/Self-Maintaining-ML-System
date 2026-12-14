# Environment Configurations (`dev` / `staging` / `prod`)

| Environment | Template | Compose override | Purpose |
| --- | --- | --- | --- |
| `dev` | `configs/dev.env.example` | `docker-compose.yml` | Local iteration with fast polling and shorter cooldown. |
| `staging` | `configs/staging.env.example` | `docker-compose.staging.yml` | Pre-production verification using registry-pushed `:staging` images. |
| `prod` | `configs/prod.env.example` | `docker-compose.prod.yml` | Production serving using approved `:prod` images and strict 24h cooldown. |

## Usage

```powershell
# Staging stack using registry image tag
docker compose -f docker-compose.yml -f docker-compose.staging.yml --env-file .env --profile core up -d

# Production stack using approved image tag
docker compose -f docker-compose.yml -f docker-compose.prod.yml --env-file .env --profile full up -d
```
