// OpenAI chat JSON <-> the text Qwen4 reads and writes.
#pragma once
#include <stddef.h>
#include "tok.h"

// ---- growing string, always 0-terminated once something was added ----

typedef struct { char *p; size_t n, cap; } sbuf;

void sb_add(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_printf(sbuf *b, const char *fmt, ...);
void sb_json(sbuf *b, const char *s, size_t n);   // s as a quoted JSON string
void sb_cut(sbuf *b, size_t n);                   // remove the first n bytes
void sb_free(sbuf *b);

// ---- JSON ----

typedef enum { JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_INT, JSON_FLOAT, JSON_STRING, JSON_ARRAY, JSON_OBJECT } json_type;

typedef struct json {
    json_type    type;
    const char  *s, *key;       // text of a string (unescaped) or number; key inside an object
    size_t       n, key_n;
    struct json *child, *next;  // first element of an array or object; next sibling
} json;

typedef struct json_block json_block;
typedef struct { json_block *blocks; } json_doc;     // owns the memory of what was parsed into it; start with {0}

const json *json_parse(json_doc *doc, const char *text, size_t n);   // NULL if invalid; text must outlive the result
void        json_free(json_doc *doc);
const json *json_get(const json *obj, const char *key);              // NULL if missing or null
int         json_is(const json *v, const char *text);                // v is this string
double      json_num(const json *obj, const char *key, double def);
int         json_bool(const json *obj, const char *key, int def);
void        json_write(sbuf *b, const json *v);                      // same format as Python's json.dumps(ensure_ascii=False)

// ---- request -> prompt ----

typedef struct {
    sbuf        text;
    tok_span   *data;      // the parts of text that came from users and tools
    int         n_data;
    const json *tools;     // tools the model may call, or NULL
    int         thinking;  // the reply starts inside <think>
} chat_prompt;

// 0 = ok, otherwise the request is not acceptable and err says why. The prompt refers to memory of doc.
int  chat_render(json_doc *doc, const json *req, chat_prompt *out, char err[256]);
void chat_prompt_free(chat_prompt *p);

// ---- generated text -> reasoning, content, tool calls ----

// CHAT_CALL starts call number `call` and carries its name; CHAT_ARGS carries the next part of its JSON arguments.
typedef enum { CHAT_REASONING, CHAT_CONTENT, CHAT_CALL, CHAT_ARGS } chat_part;
typedef void (*chat_out)(void *user, chat_part part, int call, const char *s, size_t n);
typedef enum { CHAT_START_THINKING, CHAT_START_CONTENT, CHAT_RAW } chat_start;   // CHAT_RAW: everything is content

typedef struct chat_parser chat_parser;
chat_parser *chat_parser_new(const json *tools, chat_start start, chat_out out, void *user);
void         chat_parser_feed(chat_parser *p, const char *s, size_t n, int control);   // control: s is one control token
void         chat_parser_end(chat_parser *p);    // the reply is over: send what was held back, close open calls
int          chat_parser_calls(const chat_parser *p);
void         chat_parser_free(chat_parser *p);
