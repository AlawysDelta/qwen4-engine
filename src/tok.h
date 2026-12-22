// The model's tokenizer (byte-level BPE), giving the same ids as llama.cpp's "qwen4" pre-tokenizer.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct { size_t begin, end; } tok_span;

// Loads vocab and merges from a GGUF file. 0 = ok, message on stderr otherwise. Everything below needs it first;
// after that all functions may be called from any thread.
int tok_open(const char *gguf);

// Text (UTF-8) to ids, in a malloc'd array the caller frees. Control tokens such as <|im_end|> are recognized, except
// inside the `data` spans (in order, not overlapping): text from users and tools can never become a control token.
int32_t *tok_encode(const char *text, size_t n, const tok_span *data, int n_data, int *count);

const char *tok_bytes(int32_t id, int *len);   // the token's text; may be part of a UTF-8 character
int         tok_is_control(int32_t id);
int32_t     tok_control(const char *text);     // id of a control token such as "<|im_end|>", or -1
int         tok_vocab_size(void);
