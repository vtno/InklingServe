# InklingServe

Serve Thinking Machines' Inkling 2 Mini on two NVLink-connected RTX 3090s using Docker Compose. The LiteLLM gateway serves `inkling-2-mini` via `http://inkling:8000/v1` on its Docker network. Qwenchana keeps its own model names and `http://vllm:8000/v1` backend.

## On the existing server

```sh
cd ~/thamtech/InklingServe
docker compose ps
curl -fsS http://127.0.0.1:8001/v1/models
docker compose logs --tail 30 inkling
```

The local `.env` selects the already downloaded checkpoint. The Compose project name (`inklingtrial`) and service name (`inkling`) intentionally match the live deployment. `docker compose up -d --no-build --wait inkling` applies this project's configuration and can recreate the container, incurring model warmup. Schedule it between requests and use this directory, not the original `~/inkling-rollout/trial.sh`, for Inkling service changes.

Inkling and Qwenchana use the same two GPUs and cannot run together with these profiles. To switch to Qwen on this server, run `docker compose stop inkling` here, then `docker start qwen38-vllm`. To switch back, stop `qwen38-vllm` before starting Inkling. The gateway keeps both routes configured, but only the running backend answers.

## New host with an existing LiteLLM gateway

Requires Linux, two free 24 GiB RTX 3090s with NVLink, a CUDA 13.0-compatible driver, Docker with the NVIDIA Container Toolkit, Compose v2 with Git build contexts, Python 3 and Bash. Allow at least 50 GB of disk plus build-cache headroom. `setup.sh` builds without using the GPUs and downloads the public checkpoint without credentials.

```sh
cp .env.example .env       # select model directory and existing gateway network
./setup.sh
docker compose up -d --no-build --wait inkling
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Name a primary color."}],"max_tokens":256}'
```

Inkling's direct API binds to `127.0.0.1:8001` and serves only `inkling-2-mini`. Set up the gateway's `inkling-2-mini` route against `http://inkling:8000/v1`; do not point Qwen model names at this endpoint. Qwenchana retains host port 8000.

## Serving profile and baseline

The [peaster tuned port](https://github.com/peaster/inkling-2-mini-vllm-2x3090/tree/fd4fed5108531b1a4dbbde722c4f929455506153) supplies the Ampere kernels. Both the build source and the [checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) are pinned. The profile uses tensor parallelism across both GPUs, BF16 KV cache, DSpark, a 262,144-token window, 4,096-token prefill chunks and up to eight active sequences. Cache capacity is shared across requests. Set `INKLING_MAX_NUM_BATCHED_TOKENS=2048` and `INKLING_MAX_NUM_SEQS=4` in `.env` to restore the previous scheduler settings without restoring the Qwen alias.

Initial acceptance with 2,048-token prefill chunks and four active sequences, one stream, three runs and 1,024 generated tokens each:

| Prompt tokens | Median generated tokens/s | Time to first token |
| --- | ---: | --- |
| ~1,585 | 108.49 | 14.66 s first run; 0.23–0.25 s on repeats |
| ~249,585 | 110.13 | 57.22–95.07 s |

Decode rate excludes prompt processing. The first run after startup can also include kernel compilation. To investigate interactive latency, compare equal prompt lengths and distinguish a fresh prompt from a follow-up with a cached prefix.
