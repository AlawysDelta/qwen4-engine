// HTTP server with the OpenAI API.
#pragma once

// Where to listen, an IPv4 address. Other computers can only be let in with a key, which every request except /health and
// /ready must then carry as "Authorization: Bearer KEY". 0 = ok, message on stderr otherwise.
int server_setup(const char *host, int port, const char *model_alias, const char *key);

// Serves until the process ends; returns nonzero if it cannot listen. Call server_setup(), tok_open() and eng_open() first.
//   GET  /health                the engine's status
//   GET  /ready                 200 if it takes requests, 503 while paused
//   GET  /v1/models
//   POST /v1/chat/completions   also with "stream": true
//   POST /v1/completions        "prompt" is a string or an array of token ids; "ignore_eos": true for benchmarks
//   POST /pause, /resume        free the GPU, and take it back
int server_run(void);
