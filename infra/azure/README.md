# Azure setup

The pipeline deploys the serving image to **Azure Container Apps**, pulling it from an
**Azure Container Registry** (ACR). The resources below were created once, by hand. After
that every deploy is automatic: on `main`, the GitHub workflow pushes a new image to the
registry and points the Container App at it.

```
GitHub Actions (main) ── Dagger ── push image ──────────► ACR  bkkzrtacr
        │                     └── az containerapp update ─► Container App  bkk-zrt
        │                                                   (pulls the image as bkk-zrt-pull)
        └── logs in as bkk-zrt-github with GitHub's OIDC token (no password stored anywhere)
```

## What exists

Everything lives in the resource group **`bkk-zrt`** (Sweden Central) of the Azure for
Students subscription.

| Resource                   | Name             | Purpose                                                                                                   |
| -------------------------- | ---------------- | --------------------------------------------------------------------------------------------------------- |
| Container Apps environment | `bkk-zrt-env`    | Hosts the app (Express mode) and its Log Analytics workspace                                              |
| Container App              | `bkk-zrt`        | Runs the serving image: 1 vCPU / 2 GiB, always 1 replica, public HTTPS ingress on port 5001               |
| Container registry (Basic) | `bkkzrtacr`      | Holds the `model-serve` images, tagged `sha-<commit>`                                                     |
| Managed identity           | `bkk-zrt-pull`   | The app pulls images as this identity: **AcrPull** on the registry                                        |
| Managed identity           | `bkk-zrt-github` | The pipeline logs in as this identity: **Contributor** on the resource group, **AcrPush** on the registry |

URL: https://bkk-zrt.whitedesert-e136af64.swedencentral.azurecontainerapps.io

The AcrPull role alone is not enough: the app also needs a **registry entry** saying which identity to pull from `bkkzrtacr` with (portal → bkk-zrt → Containers → Edit and deploy → container → Image source _Azure Container Registry_, Authentication _Managed identity_, Identity _bkk-zrt-pull_).

## GitHub settings

Repository → **Settings → Secrets and variables → Actions**:

| Kind     | Name                    | Value                                                                          |
| -------- | ----------------------- | ------------------------------------------------------------------------------ |
| Secret   | `AZURE_CLIENT_ID`       | Client ID of `bkk-zrt-github` (Managed Identities → bkk-zrt-github → Overview) |
| Secret   | `AZURE_TENANT_ID`       | Tenant ID (portal → Tenant properties)                                         |
| Secret   | `AZURE_SUBSCRIPTION_ID` | Subscription ID (portal → Subscriptions)                                       |
| Variable | `AZURE_REGISTRY`        | Login server of the registry, e.g. `bkkzrtacr.azurecr.io`                      |
| Variable | `AZURE_RESOURCE_GROUP`  | `bkk-zrt`                                                                      |
| Variable | `AZURE_CONTAINER_APP`   | `bkk-zrt`                                                                      |

The workflow has `id-token: write`, so GitHub issues it an OIDC token that Azure accepts
for `bkk-zrt-github`.

## After the first deploy: health probes

The placeholder image has no `/health`, so the probes are added once our image runs.
`app.yaml` in this folder is the app's full spec, probes included; apply it as its header
describes.

## Troubleshooting

- **`RequestDisallowedByAzure` / region not allowed:** the student subscription allows only
  `swedencentral`, `germanywestcentral`, `spaincentral`, `italynorth` and `polandcentral`.
- **`AADSTS700213` (no matching federated identity record):** the token's subject does not
  match the federated credential. The error message shows the subject GitHub sent; the
  credential only trusts runs on `main`.
- **`BuildFailed: Authentication failed when pulling container image`:** the app has no registry entry for `bkkzrtacr` (see above), even if `bkk-zrt-pull` has AcrPull.
- **`BuildFailed: Failed to map artifact version to a build request`:** the image reference had both a tag and a digest (`repo:tag@sha256:…`). Container Apps accepts only one; the pipeline deploys `repo@sha256:…`.
- **The deploy succeeds but the live smoke test fails:** look at the app's logs (portal →
  bkk-zrt → Monitoring → Log stream, or `az containerapp logs show -g bkk-zrt -n bkk-zrt`).
  Single revision mode keeps the old revision serving until the new one is healthy.
- **Costs:** one always-on replica bills around the clock; check the credit under Cost
  Management and set a budget alert. `az group delete -n bkk-zrt` removes everything.
