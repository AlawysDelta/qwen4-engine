# qwen4-engine

An inference engine for one model on one machine: Qwen 4 35B-A3B (3-bit file) on a Radeon RX 9070 XT with 32 GB of RAM, on Windows.
C for the CPU side, HIP for the GPU side. Nothing to install: the kernels are compiled at start by the compiler inside AMD's driver.

Everything is sized for that one PC, so expect to change things to run it elsewhere. It has only been run there.

## What you need

- A Radeon RX 9070 XT with a recent Radeon driver on Windows 11. The engine uses `amdhip64_7.dll` and `amd_comgr_3.dll`, which come with the driver; no HIP SDK is needed. It picks the card by its name ("9070").
- 32 GB of RAM, and a CPU with AVX-512 (made on a Ryzen 9 9900X).
- Visual Studio 2022 Build Tools with the C++ workload. If they are not in the default folder, change the path in `build.cmd`, or run it from a developer prompt.
- About 48 GB of disk space: 37.3 GB for the weights and up to 10 GB for stored chats.

## Weights

The weights are not in this repository. They are two files from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), a 3-bit version of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), published there under Apache 2.0. Put both in a folder named `models` here.

| file | size | SHA-256 |
|---|---|---|
| [Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 15.5 GB | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| [Qwen4-35B-A3B-ngram-Q8_0.gguf](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | 21.8 GB | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

From this folder, in PowerShell:

    mkdir models
    curl.exe -L -C - -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
    curl.exe -L -C - -o models/Qwen4-35B-A3B-ngram-Q8_0.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf

Other quantizations of the model may use weight formats this engine does not have. The first name says "00001-of-00002", but the second part is the n-gram file above.

## Build and run

    .\build.cmd                   makes build\qwen4.exe
    .\start.cmd                   OpenAI-style API on http://127.0.0.1:9932/v1
    curl.exe -X POST http://127.0.0.1:9932/pause      save the chats to disk and give all GPU memory back (before a game)
    curl.exe -X POST http://127.0.0.1:9932/resume     load everything again

To try it, in PowerShell:

    Invoke-RestMethod http://127.0.0.1:9932/v1/chat/completions -Method Post -ContentType application/json -Body '{"messages":[{"role":"user","content":"Hello!"}]}' | ForEach-Object { $_.choices[0].message.content }

By default there is no password on the API and it listens on this PC only. Files elsewhere: `.\start.cmd --model FILE --ngram FILE`. The first runs are slower, until the engine has learned which experts your chats use. If the start hangs, close the window and start again: once here, the graphics driver reset itself during a start, for a reason not found yet.

Options: `--host 127.0.0.1 --port 9932 --ctx 262144 --vram GIB --draft 4 --shelf 10 --model FILE --ngram FILE`. Without `--vram` the engine takes what other programs leave free on the card. `--ctx` is the most tokens all chats together may keep on the card (they only take the room they use), `--shelf` the most disk space (GiB) for chats that no longer fit there.

## Metrics

`GET /metrics` gives Prometheus text with the names, types and meaning of llama.cpp's server (`llamacpp:prompt_tokens_total`, `llamacpp:predicted_tokens_seconds`, `llamacpp:requests_deferred`...), so its dashboards work here. It answers during a pause too. As in llama.cpp, a reply counts when it ends, and the two `..._tokens_seconds` gauges are averages since the previous scrape, whoever made it: for graphs, `rate(llamacpp:tokens_predicted_total[5m]) / rate(llamacpp:tokens_predicted_seconds_total[5m])` is steadier. Not there: `prompt_cache_disk_skips_total`, since this engine has no such reasons. Names that start with `qwen4:` are this engine's own: `paused`, `vram_used_bytes`, `context_max_tokens`, `steps_total`, `step_seconds_total`, `experts_swapped_total`.

Every reply ends with llama.cpp's `timings` (`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`...) plus `queue_ms`, the wait for a free place. With `"timings_per_token": true` every event of a stream carries them. The first token of a reply comes with the end of the prompt, so speeds leave it out.

## Linux

The [container](#container) is the way that does not depend on the distribution: the PC only gives a kernel with the `amdgpu` driver.

Without it: gcc, make and AMD's HIP runtime with its compiler library (`libamdhip64.so.7`, `libamd_comgr.so.3`), and access to `/dev/kfd` and `/dev/dri`, which on Debian and Ubuntu means being in the `render` group. On Arch the packages are `hip-runtime-amd` and `comgr`; elsewhere `amdrocm-runtime10.2` from [AMD's repository](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html), with `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib` if the libraries are not found. The weights go in the same places.

    make                          makes build/qwen4
    ./start.sh                    same options as start.cmd; Ctrl+C or SIGTERM saves the chats and stops

What the program needs from the system is in `src/os.h` and `src/os_linux.c`. The limits for VRAM and locked RAM were measured on Windows and are not adjusted yet. `build/shelf.bin` is a normal file here, so stored chats are written to the SSD.

Run on 22 December 2026 with a Ryzen 7 9700X, Arch Linux, kernel 7.3.9 and ROCm 10.2, `--vram 10.6`, second round (after `heat.bin` had learned from the same prompts): 225 tokens/s for one chat, 324 and 408 together for 2 and 4, reading 20,000 / 208,000 tokens at 4,530 / 4,098 tokens/s. The first round, with an empty `heat.bin`, gave 192, 250 and 291.

### Container

    podman build -t qwen4-engine .
    podman run -d --name qwen4 --device /dev/kfd --device /dev/dri -e QWEN4_API_KEY=... -p 127.0.0.1:9932:9932 -v ./models:/app/models:ro -v qwen4-state:/app/build qwen4-engine

The image (about 215 MB) is Debian 13 with only the C and C++ libraries, the engine and AMD's own HIP packages: no shell, user 1000, also with a read-only root and no capabilities. Where the render nodes belong to the `render` group (Debian, Ubuntu), be in that group and add `--group-add keep-groups` to `podman run`. HIP finds no card unless it can open the render nodes of all AMD graphics in the PC, the processor's own included. `/app/build` keeps `heat.bin`, the compiled kernels and the stored chats, so give it a volume.

`--host ADDRESS` lets other computers in, only with a key in `QWEN4_API_KEY`: every request except `/health` and `/ready` must then carry `Authorization: Bearer KEY`. `/ready` answers 503 while paused, `/health` always 200.

## How it works

| file | what it does |
|---|---|
| `src/kernels.hip` | every GPU kernel; one template per operation, instantiated for the weight formats this file uses |
| `src/args.h` | the argument structs, shared by C and the kernels |
| `src/gpu.c` | loads the driver's HIP and compiler libraries, caches the compiled kernels in `build\` |
| `src/model.c` | reads the GGUF files, places the weights, runs one step |
| `src/engine.c` | the chats: who runs next, guesses, snapshots, pause and resume |
| `src/tok.c`, `src/chat.c`, `src/server.c` | tokenizer, chat template and reply parser, HTTP |

- **Weights stay in the file's own format** and are decoded inside the matrix kernels, 16 rows by 16 tokens at a time.
- **Experts**: the 5.5 GiB used most stay in VRAM. The others live in page-locked RAM, where the GPU can read them directly. The rest of the card is cut into blocks that hold either a page of a chat or copies of experts. After every writing step the experts it missed replace the ones used least lately, copied while the next step runs. `build\heat.bin` remembers what writing uses (prompts are left out: they use everything). The driver fails (error 719) when this program locks about 8 GiB of RAM.
- **Reading ahead**: a small kernel on a second queue reads the weights of the next half layer into the card's 64 MB cache while the step works on the current one. For long prompts, the experts in RAM are copied to the card one layer ahead.
- **Guess and check**: the model's own drafter, and copies of earlier text, propose the next tokens; one step checks them all. A wrong guess is undone by position: the recurrent state is only stored up to the last sure token and replayed from there.
- **Prompts** are read in chunks of 2048 tokens, cut by layers, so chats that are writing get a step in between.
- **Chats share** pages of attention memory and snapshots of the recurrent state, so a common system prompt is read once.
- **Idle chats** leave the card when it is full and go to `build\shelf.bin`. The file is marked temporary, so Windows keeps it in free RAM and writes it to the SSD only when that RAM is needed. Coming back is a copy, not a new read of the prompt. The list of what is in the file is written on pause and on a normal exit, and removed at start, so a crash loses the stored chats but never restores a wrong one.

## Measured (22 December 2026, default options)

| | |
|---|---|
| 25 turns of real chats, one at a time | 224 tokens/s (154 to 302) |
| 4 of the shorter ones at a time | 84 tokens/s each |
| 1 / 2 / 4 chats at once, sample text | 195 / 277 / 356 tokens/s together |
| reading 20,000 / 210,000 tokens | 4,407 / 3,856 tokens/s |
| writing in a chat of 210,000 tokens | 145 tokens/s |
| a 7,400-token chat back from the shelf | 0.04 to 0.6 s, against 2.1 s to read it again |

The engine holds about 7 GB of RAM after starting. That grows with use (15.5 GB after a long test), which I put down to the n-gram file being mapped; Windows can take such pages back. Resuming after a pause takes 7 to 23 s, since the model file is no longer kept in RAM. The 25 turns overlap with the text that `heat.bin` had learned from, which may flatter the first two rows. DFlash 2, a separate draft model, was built in, compared and taken out again: slower here, 141 against 167 tokens/s for one chat and 67 against 77 per chat for four.

## Third-party code

`src/iq_tables.h` and `src/tok_unicode.h` are made from llama.cpp's tables (MIT License), see `THIRD_PARTY_NOTICES.md`.
