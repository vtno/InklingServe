# InklingServe

Serve Thinking Machines' Inkling 2 Mini on two NVLink-connected RTX 3090s using Docker Compose. This project owns the vLLM backend. The existing LiteLLM gateway connects to `http://vllm:8000/v1` on its Docker network; credentials and client routes remain in the gateway project.

## On the existing server

```sh
cd ~/thamtech/InklingServe
docker compose ps
curl -fsS http://127.0.0.1:8000/v1/models
docker compose logs --tail 30 inkling
```

The local `.env` selects the already downloaded checkpoint. The Compose project name (`inklingtrial`) and service name (`inkling`) intentionally match the live deployment. No setup or restart is needed to inspect it. `docker compose up -d --no-build --wait inkling` applies this project's configuration; the **first apply can recreate the container** and incurs model warmup. Schedule it between requests. Use this directory for subsequent Inkling service changes. Avoid bringing up the old Qwen `vllm` service alongside Inkling: both require the same GPUs, port and gateway alias.

## New host with an existing LiteLLM gateway

Requires Linux, two free 24 GiB RTX 3090s with NVLink, a CUDA 13.0-compatible driver, Docker with the NVIDIA Container Toolkit, Compose v2 with Git build contexts, Python 3 and Bash. Allow at least 50 GB of disk plus build-cache headroom. `setup.sh` builds without using the GPUs and downloads the public checkpoint without credentials.

```sh
cp .env.example .env       # select model directory and existing gateway network
./setup.sh
docker compose up -d --no-build --wait inkling
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Name a primary color."}],"max_tokens":256}'
```

Port 8000 is the local API; 8001 is the same API for benchmark scripts. Both bind to loopback. `inkling-2-mini` is the direct model name; `qwen3.8-27b-w4a16` is a compatibility alias for existing gateway routes, **not** the loaded checkpoint. `docker compose stop inkling` releases the GPUs without deleting weights or caches.

## Serving profile and baseline

The [peaster tuned port](https://github.com/peaster/inkling-2-mini-vllm-2x3090/tree/fd4fed5108531b1a4dbbde722c4f929455506153) supplies the Ampere kernels. Both the build source and the [checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) are pinned. The profile uses tensor parallelism across both GPUs, BF16 KV cache, DSpark, 262,144 tokens, 2,048-token prefill chunks and up to four active sequences. Cache capacity is shared across requests.

Initial acceptance on the original host, one stream, three runs and 1,024 generated tokens each:

| Prompt tokens | Median generated tokens/s | Time to first token |
| --- | ---: | --- |
| ~1,585 | 108.49 | 14.66 s first run; 0.23–0.25 s on repeats |
| ~249,585 | 110.13 | 57.22–95.07 s |

Decode rate excludes prompt processing. The first run after startup can also include kernel compilation. To investigate interactive latency, compare equal prompt lengths and distinguish a fresh prompt from a follow-up with a cached prefix.
