// HTTP server with the OpenAI API, for programs on this PC.
#pragma once

// Serves until the process ends; returns nonzero if it cannot listen. Call tok_open() and eng_open() first.
// host must be 127.0.0.1 (or localhost).
//   GET  /health                the engine's status
//   GET  /v1/models
//   POST /v1/chat/completions   also with "stream": true
//   POST /v1/completions        "prompt" is a string or an array of token ids; "ignore_eos": true for benchmarks
//   POST /pause, /resume        free the GPU, and take it back
int server_run(const char *host, int port, const char *model_alias);
