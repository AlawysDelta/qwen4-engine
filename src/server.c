#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define _CRT_RAND_S
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <strings.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include "os.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "chat.h"
#include "engine.h"
#include "server.h"
#include "tok.h"

#ifndef _WIN32
typedef int SOCKET;
#define INVALID_SOCKET (-1)
#define SD_SEND SHUT_WR
#define closesocket close
#define WSAGetLastError() errno
#define Sleep(ms) usleep((ms) * 1000)
#define _strnicmp strncasecmp
#define _time64(p) ((long long)time(p))
#define rand_s(r) getrandom(r, sizeof *(r), 0)
#endif

enum { MAX_HEADERS = 64 << 10, MAX_BODY = 64 << 20, MAX_CONNECTIONS = 64, MAX_STOPS = 8, KEEP_ALIVE_MS = 10000 };

static const char    *alias, *address, *api_key;     // api_key: NULL = none asked for
static struct sockaddr_in addr;
static volatile LONG  connections;

// ---- HTTP ----

typedef struct {
    SOCKET sock;
    sbuf   in;             // received and not used yet
    sbuf   out;            // body or event stream to send
    char   method[8], path[128];
    size_t body, body_n;   // where the body is in `in`
    int    keep_alive, gone;
} conn;

static void set_timeout(SOCKET s, int which, int ms) {
#ifdef _WIN32
    DWORD t = ms;
#else
    struct timeval t = {ms / 1000, ms % 1000 * 1000};
#endif
    setsockopt(s, SOL_SOCKET, which, (const char *)&t, sizeof t);
}

static void send_all(conn *c, const char *s, size_t n) {
    while (n && !c->gone) {
        int k = send(c->sock, s, n > 1 << 20 ? 1 << 20 : (int)n, 0);
        if (k <= 0) { c->gone = 1; return; }
        s += k;
        n -= k;
    }
}

static void reply(conn *c, int status, const char *json_text, size_t n) {
    const char *name = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 401 ? "Unauthorized" : status == 404 ? "Not Found" :
                       status == 405 ? "Method Not Allowed" : status == 411 ? "Length Required" :
                       status == 413 ? "Content Too Large" : status == 503 ? "Service Unavailable" : "Internal Server Error";
    char head[256];
    int k = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
                     "Content-Length: %zu\r\nConnection: %s\r\n\r\n", status, name, n, c->keep_alive ? "keep-alive" : "close");
    send_all(c, head, k);
    send_all(c, json_text, n);
}

static void add_error(sbuf *b, int status, const char *message, const char *type) {
    sb_printf(b, "{\"error\":{\"code\":%d,\"type\":\"%s\",\"message\":", status, type);
    sb_json(b, message, strlen(message));
    sb_puts(b, "}}");
}

static void reply_error(conn *c, int status, const char *message) {
    sbuf b = {0};
    add_error(&b, status, message, status == 401 ? "authentication_error" : status < 500 ? "invalid_request_error" : status == 503 ? "unavailable_error" : "server_error");
    reply(c, status, b.p, b.n);
    sb_free(&b);
}

// Reads more into c->in, making room for `want` bytes in total. 0 = the connection is over.
static int receive(conn *c, size_t want) {
    char buf[65536];
    if (want > c->in.cap) {   // one allocation for a large body
        c->in.p = realloc(c->in.p, want + 1);
        c->in.cap = want + 1;
        if (!c->in.p) abort();
    }
    int k = recv(c->sock, buf, sizeof buf, 0);
    if (k <= 0) return 0;
    sb_add(&c->in, buf, k);
    return 1;
}

// Value of a header (name in lower case), or NULL. The head of the request is 0-terminated and split into lines by "\r\n".
static const char *header(const char *head, const char *name) {
    size_t n = strlen(name);
    for (const char *line = strstr(head, "\r\n"); line; line = strstr(line + 2, "\r\n"))
        if (!_strnicmp(line + 2, name, n) && line[2 + n] == ':') return line + 3 + n + strspn(line + 3 + n, " \t");
    return NULL;
}

// Whether the request may go on: it carries the key, there is none, or it only asks for the state of the server.
static int allowed(const conn *c) {
    const char *given = header(c->in.p, "authorization");
    if (!api_key || !strcmp(c->path, "/health") || !strcmp(c->path, "/ready")) return 1;
    if (!given || _strnicmp(given, "bearer ", 7)) return 0;
    given += 7;
    size_t n = strcspn(given, "\r\n"), want = strlen(api_key);
    unsigned char differ = n != want;
    for (size_t i = 0; i < n; i++) differ |= given[i] ^ api_key[i % want];      // the same time wherever the first difference is
    return !differ;
}

// Reads one request. 1 = ok, 0 = the connection is over (an error was answered if there was one).
static int read_request(conn *c) {
    const char *end;
    while (!c->in.n || (end = strstr(c->in.p, "\r\n\r\n")) == NULL) {
        if (c->in.n > MAX_HEADERS || !receive(c, 0)) return 0;
    }
    c->body = end + 4 - c->in.p;
    c->in.p[c->body - 2] = 0;            // the head is now a string that ends with "\r\n"
    c->keep_alive = 0;
    if (sscanf(c->in.p, "%7s %127s", c->method, c->path) != 2) {
        reply_error(c, 400, "not an HTTP request");
        return 0;
    }
    c->path[strcspn(c->path, "?")] = 0;
    if (!allowed(c)) { reply_error(c, 401, "Invalid API Key"); return 0; }     // before the body, which may be large
    const char *length = header(c->in.p, "content-length"), *conn_header = header(c->in.p, "connection");
    const char *expect = header(c->in.p, "expect");
    unsigned long long n = length ? strtoull(length, NULL, 10) : 0;
    if (header(c->in.p, "transfer-encoding")) { reply_error(c, 411, "send the body with a Content-Length"); return 0; }
    if (n > MAX_BODY) { reply_error(c, 413, "the request is larger than 64 MB"); return 0; }
    c->body_n = (size_t)n;
    c->keep_alive = strstr(c->in.p, " HTTP/1.1") && !(conn_header && !_strnicmp(conn_header, "close", 5));
    if (expect && c->in.n < c->body + c->body_n) send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    while (c->in.n < c->body + c->body_n) if (!receive(c, c->body + c->body_n)) return 0;
    return 1;
}

static int readable(SOCKET s) {     // now, without waiting
#ifdef _WIN32
    fd_set set;
    struct timeval now = {0};
    FD_ZERO(&set);
    FD_SET(s, &set);
    return select(0, &set, NULL, NULL, &now) == 1;
#else
    struct pollfd p = {s, POLLIN, 0};
    return poll(&p, 1, 0) == 1;
#endif
}

static int client_left(conn *c) {
    char byte;
    if (!c->gone && readable(c->sock) && recv(c->sock, &byte, 1, MSG_PEEK) <= 0) c->gone = 1;
    return c->gone;
}

// ---- one reply of the engine ----

typedef struct { const char *s; size_t n; } stop_string;

typedef struct {
    conn        *c;
    const json  *req;
    int          chat, stream, usage, per_token;    // per_token: every event of the stream carries timings
    char         id[40];
    long long    created;

    SRWLOCK      lock;       // guards the part that the engine's thread writes
    CONDITION_VARIABLE changed;
    int32_t     *tokens;
    int          n_tokens, cap, done;
    eng_event    end;
    eng_stats    stats;

    chat_parser *parser;
    stop_string  stops[MAX_STOPS];
    int          n_stops, stopped;
    sbuf         held;       // text that may be the start of a stop string
    sbuf         reasoning, content, calls;   // the whole reply, when not streaming
    int          n_calls;
    eng_stats    now;        // stats as of the tokens being passed on
} job;

static void on_event(void *user, eng_event ev, int32_t token, const eng_stats *stats) {
    job *j = user;
    AcquireSRWLockExclusive(&j->lock);
    if (stats) j->stats = *stats;
    if (ev == ENG_TOKEN) {
        if (j->n_tokens == j->cap) {
            j->cap = j->cap ? j->cap * 2 : 1024;
            j->tokens = realloc(j->tokens, j->cap * sizeof *j->tokens);
            if (!j->tokens) abort();
        }
        j->tokens[j->n_tokens++] = token;
    } else {
        j->end = ev;
        j->done = 1;
    }
    WakeConditionVariable(&j->changed);
    ReleaseSRWLockExclusive(&j->lock);
}

static void event_begin(job *j) {
    sbuf *b = &j->c->out;
    sb_printf(b, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":", j->id,
              j->chat ? "chat.completion.chunk" : "text_completion", j->created);
    sb_json(b, alias, strlen(alias));
}

static void event_end(job *j) { sb_puts(&j->c->out, "}\n\n"); }

static double per_second(int n, double s) { return s > 0 ? n / s : 0; }

// The first line of fields is llama.cpp's, with its meaning: the first token of a reply is left out of its speed.
static void add_timings(sbuf *b, const eng_stats *s) {
    int read = s->prompt_tokens - s->cached_tokens, timed = s->timed_tokens;
    double read_speed = per_second(read, s->prompt_s);
    sb_printf(b, "\"timings\":{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.2f,"
              "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.2f,\"draft_n\":%d,\"draft_n_accepted\":%d,"
              "\"prompt_tokens_per_second\":%.2f,\"queue_ms\":%.1f}",
              s->cached_tokens, read, s->prompt_s * 1e3, read ? s->prompt_s * 1e3 / read : 0, read_speed,
              s->output_tokens, s->decode_s * 1e3, timed ? s->decode_s * 1e3 / timed : 0, per_second(timed, s->decode_s), s->drafted, s->accepted,
              read_speed, s->queue_s * 1e3);
}

static void part_end(job *j) {
    if (j->per_token) {
        sb_puts(&j->c->out, ",");
        add_timings(&j->c->out, &j->now);
    }
    event_end(j);
}

static void add_call_id(sbuf *b) {
    static const char letters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    char id[] = "call_xxxxxxxxxxxxxxxxxxxxxxxx";
    for (char *p = id + 5; *p; p++) { unsigned r = 0; rand_s(&r); *p = letters[r % 62]; }
    sb_puts(b, id);
}

// Takes a piece of the reply from the parser: sends it as an event, or keeps it for the end.
static void on_part(void *user, chat_part part, int call, const char *s, size_t n) {
    job *j = user;
    sbuf *b = &j->c->out;
    if (!j->stream) {
        if (part == CHAT_REASONING) sb_add(&j->reasoning, s, n);
        else if (part == CHAT_CONTENT) sb_add(&j->content, s, n);
        else if (part == CHAT_CALL) {
            sb_puts(&j->calls, j->n_calls++ ? "\"}},{\"id\":\"" : "{\"id\":\"");
            add_call_id(&j->calls);
            sb_puts(&j->calls, "\",\"type\":\"function\",\"function\":{\"name\":");
            sb_json(&j->calls, s, n);
            sb_puts(&j->calls, ",\"arguments\":\"");
        } else {
            size_t quote = j->calls.n;     // add the JSON string without its quotes
            sb_json(&j->calls, s, n);
            memmove(j->calls.p + quote, j->calls.p + quote + 1, j->calls.n - quote);
            j->calls.p[j->calls.n -= 2] = 0;
        }
        return;
    }
    event_begin(j);
    if (!j->chat) {
        sb_puts(b, ",\"choices\":[{\"index\":0,\"text\":");
        sb_json(b, s, n);
        sb_puts(b, ",\"finish_reason\":null}]");
        part_end(j);
        return;
    }
    sb_puts(b, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (part == CHAT_CALL) {
        sb_printf(b, "\"tool_calls\":[{\"index\":%d,\"id\":\"", call);
        add_call_id(b);
        sb_puts(b, "\",\"type\":\"function\",\"function\":{\"name\":");
        sb_json(b, s, n);
        sb_puts(b, ",\"arguments\":\"\"}}]");
    } else if (part == CHAT_ARGS) {
        sb_printf(b, "\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", call);
        sb_json(b, s, n);
        sb_puts(b, "}}]");
    } else {
        sb_puts(b, part == CHAT_REASONING ? "\"reasoning_content\":" : "\"content\":");
        sb_json(b, s, n);
    }
    sb_puts(b, "},\"finish_reason\":null}]");
    part_end(j);
}

// Gives held text to the parser, up to a stop string if there is one. What may be the start of one waits, unless final.
static void pass_text(job *j, int final) {
    sbuf *h = &j->held;
    size_t ready = h->n;
    for (size_t i = 0; i < ready && j->n_stops; i++) {
        for (int k = 0; k < j->n_stops; k++) {
            size_t n = j->stops[k].n, left = h->n - i;
            if (memcmp(h->p + i, j->stops[k].s, left < n ? left : n)) continue;
            if (left >= n) j->stopped = 1;
            else if (final) continue;
            ready = i;
            break;
        }
    }
    if (ready) chat_parser_feed(j->parser, h->p, ready, 0);
    sb_cut(h, j->stopped ? h->n : ready);
}

static void take_tokens(job *j, const int32_t *tokens, int n) {
    for (int i = 0; i < n && !j->stopped; i++) {
        int len;
        const char *s = tok_bytes(tokens[i], &len);
        if (tok_is_control(tokens[i])) {
            pass_text(j, 1);
            if (!j->stopped) chat_parser_feed(j->parser, s, len, 1);
        } else {
            sb_add(&j->held, s, len);
            pass_text(j, 0);
        }
    }
}

static void add_usage(sbuf *b, const eng_stats *s) {
    sb_printf(b, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
              "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
              s->prompt_tokens, s->output_tokens, s->prompt_tokens + s->output_tokens, s->cached_tokens);
}

static void finish_stream(job *j, const char *reason, const char *error) {
    sbuf *b = &j->c->out;
    if (error) {
        sb_puts(b, "data: ");
        add_error(b, 503, error, "server_error");
        sb_puts(b, "\n\n");
    } else {
        event_begin(j);
        sb_printf(b, ",\"choices\":[{\"index\":0,%s,\"finish_reason\":\"%s\"}]", j->chat ? "\"delta\":{}" : "\"text\":\"\"", reason);
        if (j->usage) {     // OpenAI sends usage in an event of its own, with no choices
            event_end(j);
            event_begin(j);
            sb_puts(b, ",\"choices\":[],");
            add_usage(b, &j->stats);
        }
        sb_puts(b, ",");
        add_timings(b, &j->stats);
        event_end(j);
    }
    sb_puts(b, "data: [DONE]\n\n");
}

static void finish_whole(job *j, const char *reason, const char *error) {
    sbuf *b = &j->c->out;
    if (error) { reply_error(j->c, 503, error); return; }
    sb_printf(b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":", j->id,
              j->chat ? "chat.completion" : "text_completion", j->created);
    sb_json(b, alias, strlen(alias));
    sb_puts(b, ",\"choices\":[{\"index\":0,");
    if (j->chat) {
        sb_puts(b, "\"message\":{\"role\":\"assistant\",\"content\":");
        if (j->content.n || !j->n_calls) sb_json(b, j->content.p, j->content.n);
        else sb_puts(b, "null");
        if (j->reasoning.n) {
            sb_puts(b, ",\"reasoning_content\":");
            sb_json(b, j->reasoning.p, j->reasoning.n);
        }
        if (j->n_calls) {
            sb_puts(b, ",\"tool_calls\":[");
            sb_add(b, j->calls.p, j->calls.n);
            sb_puts(b, "\"}}]");
        }
        sb_puts(b, "}");
    } else {
        sb_puts(b, "\"text\":");
        sb_json(b, j->content.p, j->content.n);
    }
    sb_printf(b, ",\"finish_reason\":\"%s\"}],", reason);
    add_usage(b, &j->stats);
    sb_puts(b, ",");
    add_timings(b, &j->stats);
    sb_puts(b, "}");
    reply(j->c, 200, b->p, b->n);
}

static void send_events(conn *c) {   // as one HTTP chunk
    char size[16];
    if (!c->out.n) return;
    send_all(c, size, snprintf(size, sizeof size, "%zx\r\n", c->out.n));
    sb_puts(&c->out, "\r\n");
    send_all(c, c->out.p, c->out.n);
    c->out.n = 0;
}

static double now_ms(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1e3 * t.QuadPart / f.QuadPart;
}

// Passes the reply on as it comes. The engine must have accepted the request `id`.
static void run_job(job *j, int id) {
    conn *c = j->c;
    int32_t batch[256];
    int used = 0, cancelled = 0, done = 0;
    double last_sent = now_ms();

    if (j->stream) {
        const char *head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
                           "Transfer-Encoding: chunked\r\nConnection: ";
        sbuf b = {0};
        sb_printf(&b, "%s%s\r\n\r\n", head, c->keep_alive ? "keep-alive" : "close");
        send_all(c, b.p, b.n);
        sb_free(&b);
        if (j->chat) {
            event_begin(j);
            sb_puts(&c->out, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]");
            event_end(j);
        }
    }
    while (!done) {
        AcquireSRWLockExclusive(&j->lock);
        if (used == j->n_tokens && !j->done) SleepConditionVariableSRW(&j->changed, &j->lock, 250, 0);
        int n = j->n_tokens - used;
        if (n > 256) n = 256;
        if (n) memcpy(batch, j->tokens + used, n * sizeof *batch);
        used += n;
        done = j->done && used == j->n_tokens;
        j->now = j->stats;
        ReleaseSRWLockExclusive(&j->lock);

        if (!cancelled) {
            take_tokens(j, batch, n);
            if (j->stream && !c->out.n && now_ms() - last_sent > KEEP_ALIVE_MS) sb_puts(&c->out, ": working\n\n");
            if (j->stream && c->out.n) {
                send_events(c);
                last_sent = now_ms();
            }
            if (!done && (j->stopped || client_left(c))) {
                eng_cancel(id);
                cancelled = 1;    // the engine may still use the job: wait for its last event
            }
        }
    }
    if (c->gone) return;
    if (!j->stopped) pass_text(j, 1);
    chat_parser_end(j->parser);
    const char *reason = j->end == ENG_LENGTH && !j->stopped ? "length" : chat_parser_calls(j->parser) ? "tool_calls" : "stop";
    const char *error = j->stopped || j->end == ENG_STOP || j->end == ENG_LENGTH ? NULL :
                        j->end == ENG_CANCELLED ? "the server was paused during the reply; ask again after it resumes" :
                        "the engine failed during the reply; its log says why";
    if (j->stream) {
        finish_stream(j, reason, error);
        send_events(c);
        send_all(c, "0\r\n\r\n", 5);
    } else finish_whole(j, reason, error);
}

// ---- requests ----

static const char paused_message[] = "The model is paused to free the GPU for something else. It answers again after POST /resume.";

static int read_stops(job *j, const json *stop) {
    int single = stop && stop->type == JSON_STRING;
    if (stop && !single && stop->type != JSON_ARRAY) return -1;
    for (const json *s = single ? stop : stop ? stop->child : NULL; s; s = single ? NULL : s->next) {
        if (s->type != JSON_STRING || j->n_stops == MAX_STOPS) return -1;
        if (s->n) j->stops[j->n_stops++] = (stop_string){s->s, s->n};
    }
    return 0;
}

static eng_sampling read_sampling(const json *req) {
    static const char *names[] = {"<|im_end|>", "<|endoftext|>", "<|im_start|>"};
    static int32_t stop_ids[3];     // every request writes the same values
    eng_sampling s = {0};
    s.temp = (float)json_num(req, "temperature", 1.0);
    s.top_p = (float)json_num(req, "top_p", 0.95);
    s.min_p = (float)json_num(req, "min_p", 0);
    double top_k = json_num(req, "top_k", 20), seed = json_num(req, "seed", 0);
    s.top_k = top_k < 1 || top_k > 64 ? 64 : (int)top_k;     // 0 means no limit, and the engine's limit is 64
    s.seed = seed > 0 && seed < 1e18 ? (uint64_t)seed : 0;
    double max = json_num(req, "max_completion_tokens", json_num(req, "max_tokens", 0));
    s.max_tokens = max < 1 || max > 1e9 ? 0 : (int)max;
    for (int i = 0; i < 3; i++) stop_ids[i] = tok_control(names[i]);
    s.stop = stop_ids;
    s.n_stop = json_bool(req, "ignore_eos", 0) ? 0 : 3;
    return s;
}

// The prompt of /v1/completions as ids, or NULL.
static int32_t *read_prompt(const json *prompt, int *count) {
    if (prompt && prompt->type == JSON_ARRAY && prompt->child && prompt->child->type == JSON_STRING && !prompt->child->next)
        prompt = prompt->child;
    if (!prompt) return NULL;
    if (prompt->type == JSON_STRING) return tok_encode(prompt->s, prompt->n, NULL, 0, count);
    if (prompt->type != JSON_ARRAY) return NULL;
    int n = 0;
    for (const json *t = prompt->child; t; t = t->next) n++;
    int32_t *ids = malloc((n + 1) * sizeof *ids);
    if (!ids) abort();
    *count = 0;
    for (const json *t = prompt->child; t; t = t->next) {
        long id = t->type == JSON_INT ? strtol(t->s, NULL, 10) : -1;
        if (id < 0 || id >= tok_vocab_size()) { free(ids); return NULL; }
        ids[(*count)++] = id;
    }
    return ids;
}

static void log_job(const job *j) {
    static const char *names[] = {"?", "stop", "length", "cancelled", "error"};
    const eng_stats *s = &j->stats;
    fprintf(stderr, "%s %s: prompt %d (%d cached) at %.0f t/s, reply %d at %.1f t/s, waited %.1f s\n",
            j->id, j->stopped ? "stop string" : names[j->end], s->prompt_tokens, s->cached_tokens,
            per_second(s->prompt_tokens - s->cached_tokens, s->prompt_s), s->output_tokens,
            per_second(s->timed_tokens, s->decode_s), s->queue_s);
}

static void handle_completion(conn *c, int chat) {
    static volatile LONG counter;
    json_doc doc = {0};
    chat_prompt prompt = {0};
    char err[256] = "";
    int n = 0;
    int32_t *ids = NULL;
    job j = {.c = c, .chat = chat, .created = _time64(NULL)};
    InitializeSRWLock(&j.lock);
    InitializeConditionVariable(&j.changed);
    snprintf(j.id, sizeof j.id, "%s-%llx-%lx", chat ? "chatcmpl" : "cmpl", j.created, (unsigned long)InterlockedIncrement(&counter));

    const json *req = json_parse(&doc, c->in.p + c->body, c->body_n), *format = json_get(req, "response_format");
    if (eng_paused()) { reply_error(c, 503, paused_message); goto end; }
    if (!req || req->type != JSON_OBJECT) { reply_error(c, 400, "the request body is not a valid JSON object"); goto end; }
    if (format && !json_is(json_get(format, "type"), "text")) { reply_error(c, 400, "response_format is not supported"); goto end; }
    if (json_num(req, "n", 1) != 1) { reply_error(c, 400, "n must be 1"); goto end; }
    if (read_stops(&j, json_get(req, "stop"))) { reply_error(c, 400, "stop must be a string or an array of at most 8 strings"); goto end; }

    if (chat) {
        if (chat_render(&doc, req, &prompt, err)) { reply_error(c, 400, err); goto end; }
        ids = tok_encode(prompt.text.p, prompt.text.n, prompt.data, prompt.n_data, &n);
    } else ids = read_prompt(json_get(req, "prompt"), &n);
    if (!ids || !n) { reply_error(c, 400, "prompt must be a non-empty string or array of token ids"); goto end; }
    if (n >= eng_max_ctx()) {    // clients such as Pi look for these words, to shorten the chat and try again
        snprintf(err, sizeof err, "request (%d tokens) exceeds the available context size (%d tokens)", n, eng_max_ctx());
        reply_error(c, 400, err);
        goto end;
    }

    j.stream = json_bool(req, "stream", 0);
    j.usage = json_bool(json_get(req, "stream_options"), "include_usage", 0);
    j.per_token = json_bool(req, "timings_per_token", 0);
    j.parser = chat_parser_new(prompt.tools, !chat ? CHAT_RAW : prompt.thinking ? CHAT_START_THINKING : CHAT_START_CONTENT, on_part, &j);
    eng_sampling sampling = read_sampling(req);
    int id = eng_submit(ids, n, &sampling, on_event, &j);
    if (id > 0) {
        run_job(&j, id);
        log_job(&j);
    } else reply_error(c, 503, eng_paused() ? paused_message : "the engine refused the request; its log says why");
end:
    c->out.n = 0;
    chat_parser_free(j.parser);
    free(j.tokens);
    sb_free(&j.held);
    sb_free(&j.reasoning);
    sb_free(&j.content);
    sb_free(&j.calls);
    free(ids);
    chat_prompt_free(&prompt);
    json_free(&doc);
}

// ---- metrics ----

static void metric(sbuf *b, const char *name, const char *type, const char *help, double value) {
    sb_printf(b, "# HELP %s %s\n# TYPE %s %s\n%s ", name, help, name, type, name);
    sb_printf(b, value == (double)(long long)value ? "%.0f\n" : "%.6f\n", value);
}

// Prometheus text. The llamacpp: names, types and meaning are those of llama.cpp's server, so its dashboards work here.
static void reply_metrics(conn *c) {
    static const char C[] = "counter", G[] = "gauge";
    eng_metrics m;
    sbuf b = {0};
    char head[256];
    eng_measure(&m);
    metric(&b, "llamacpp:prompt_tokens_total", C, "Number of prompt tokens processed, excluding cached tokens", m.prompt_tokens);
    metric(&b, "llamacpp:prompt_tokens_cached_total", C, "Number of prompt tokens reused from the cache", m.cached_tokens);
    metric(&b, "llamacpp:prompt_seconds_total", C, "Total time spent processing prompts", m.prompt_s);
    metric(&b, "llamacpp:tokens_predicted_total", C, "Number of generation tokens processed", m.output_tokens);
    metric(&b, "llamacpp:tokens_predicted_seconds_total", C, "Total time spent generating tokens", m.output_s);
    metric(&b, "llamacpp:n_decode_total", C, "Total number of runs of the model (writing steps and prompt chunks), excluding the drafter", m.passes);
    metric(&b, "llamacpp:n_tokens_max", C, "Largest observed sequence length (prompt + generation)", m.longest);
    metric(&b, "llamacpp:kv_preemptions_total", C, "Requests paused to recompute later because the chat memory was full", m.preempted);
    metric(&b, "llamacpp:kv_preempted_tokens_total", C, "Tokens whose chat memory was freed by preemption and must be recomputed", m.preempted_tokens);
    metric(&b, "llamacpp:spec_decode_num_draft_tokens_total", C, "Speculative: Total draft tokens checked by the model", m.drafted);
    metric(&b, "llamacpp:spec_decode_num_accepted_tokens_total", C, "Speculative: Total draft tokens accepted by the model", m.accepted);
    metric(&b, "llamacpp:spec_decode_num_drafts_total", C, "Speculative: Total speculative decoding verification steps", m.drafts);
    metric(&b, "llamacpp:prompt_cache_disk_saves_total", C, "Disk prompt cache: Number of chats saved", m.saves);
    metric(&b, "llamacpp:prompt_cache_disk_save_bytes_total", C, "Disk prompt cache: Number of bytes written", m.saved_bytes);
    metric(&b, "llamacpp:prompt_cache_disk_save_seconds_total", C, "Disk prompt cache: Total time spent saving chats", m.save_s);
    metric(&b, "llamacpp:prompt_cache_disk_loads_total", C, "Disk prompt cache: Number of chats loaded", m.loads);
    metric(&b, "llamacpp:prompt_cache_disk_load_bytes_total", C, "Disk prompt cache: Number of bytes read", m.loaded_bytes);
    metric(&b, "llamacpp:prompt_cache_disk_load_seconds_total", C, "Disk prompt cache: Total time spent loading chats", m.load_s);
    metric(&b, "llamacpp:prompt_cache_disk_evictions_total", C, "Disk prompt cache: Number of chats removed to stay under the size limit", m.evicted);
    metric(&b, "llamacpp:prompt_tokens_seconds", G, "Average prompt throughput in tokens/s", m.prompt_rate);
    metric(&b, "llamacpp:predicted_tokens_seconds", G, "Average generation throughput in tokens/s", m.output_rate);
    metric(&b, "llamacpp:requests_processing", G, "Number of requests processing", m.active);
    metric(&b, "llamacpp:requests_deferred", G, "Number of requests deferred", m.waiting);
    metric(&b, "llamacpp:n_busy_slots_per_decode", G, "Average number of busy slots per run of the model", m.passes ? (double)m.busy / m.passes : 0);
    metric(&b, "llamacpp:prompt_cache_disk_files", G, "Disk prompt cache: Number of chats stored (all in one file)", m.stored);
    metric(&b, "llamacpp:prompt_cache_disk_bytes", G, "Disk prompt cache: Bytes in use", m.stored_bytes);
    if (m.drafts) {
        static const char name[] = "llamacpp:spec_decode_num_accepted_tokens_per_pos_total";
        sb_printf(&b, "# HELP %s Accepted tokens per draft position\n# TYPE %s counter\n", name, name);
        for (int i = 0; i < ENG_GUESSES; i++) sb_printf(&b, "%s{position=\"%d\"} %llu\n", name, i, (unsigned long long)m.accepted_at[i]);
    }
    metric(&b, "qwen4:paused", G, "1 while the engine is paused and its GPU memory is free", m.paused);
    metric(&b, "qwen4:vram_used_bytes", G, "GPU memory the engine holds", m.vram);
    metric(&b, "qwen4:context_max_tokens", G, "Longest prompt + reply one chat may have", m.max_ctx);
    metric(&b, "qwen4:steps_total", C, "Writing steps, each shared by all chats that are replying", m.steps);
    metric(&b, "qwen4:step_seconds_total", C, "Total time of the writing steps", m.step_s);
    metric(&b, "qwen4:experts_swapped_total", C, "Experts copied into GPU memory in place of others", m.swapped);
    send_all(c, head, snprintf(head, sizeof head, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                               b.n, c->keep_alive ? "keep-alive" : "close"));
    send_all(c, b.p, b.n);
    sb_free(&b);
}

static void handle(conn *c) {
    int get = !strcmp(c->method, "GET"), post = !strcmp(c->method, "POST");
    char text[4096] = "";
    #define PATH(p) (!strcmp(c->path, p))
    if (PATH("/health") && get) {
        eng_status(text, sizeof text);
        reply(c, 200, text, strlen(text));
    } else if (PATH("/ready") && get) {      // for a load balancer: /health also answers 200 while paused
        if (eng_paused()) reply_error(c, 503, paused_message);
        else reply(c, 200, "{\"ready\":true}", 14);
    } else if ((PATH("/v1/models") || PATH("/models")) && get) {
        sbuf b = {0};
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_json(&b, alias, strlen(alias));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"local\",\"meta\":{\"n_ctx\":%d,\"n_vocab\":%d}}]}",
                  _time64(NULL), eng_max_ctx(), tok_vocab_size());
        reply(c, 200, b.p, b.n);
        sb_free(&b);
    } else if (PATH("/metrics")) get ? reply_metrics(c) : reply_error(c, 405, "wrong method for this path");
    else if (PATH("/v1/chat/completions") && post) handle_completion(c, 1);
    else if (PATH("/v1/completions") && post) handle_completion(c, 0);
    else if ((PATH("/pause") || PATH("/resume")) && post) {
        int pause = PATH("/pause");
        if (pause ? eng_pause() : eng_resume()) reply_error(c, 500, pause ? "could not pause; the log says why" : "could not resume; the log says why");
        else {
            snprintf(text, sizeof text, "{\"paused\":%s}", eng_paused() ? "true" : "false");
            reply(c, 200, text, strlen(text));
        }
    } else if (PATH("/health") || PATH("/ready") || PATH("/v1/models") || PATH("/models") || PATH("/v1/chat/completions") || PATH("/v1/completions") ||
               PATH("/pause") || PATH("/resume")) reply_error(c, 405, "wrong method for this path");
    else reply_error(c, 404, "no such path");
    #undef PATH
}

static unsigned __stdcall serve(void *arg) {
    conn c = {.sock = (SOCKET)(uintptr_t)arg};
    while (!c.gone && read_request(&c)) {
        handle(&c);
        if (!c.keep_alive) break;
        sb_cut(&c.in, c.body + c.body_n);
        if (c.in.cap > 1 << 20 && !c.in.n) sb_free(&c.in);    // do not keep a large body's memory
    }
    // Closing with unread input would reset the connection and could lose the last answer.
    shutdown(c.sock, SD_SEND);
    set_timeout(c.sock, SO_RCVTIMEO, 1000);
    char drop[4096];
    for (int i = 0; i < 1000 && !c.gone && recv(c.sock, drop, sizeof drop, 0) > 0; i++) {}
    closesocket(c.sock);
    sb_free(&c.in);
    sb_free(&c.out);
    InterlockedDecrement(&connections);
    return 0;
}

int server_setup(const char *host, int port, const char *model_alias, const char *key) {
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    alias = model_alias;
    address = host;
    api_key = key && *key ? key : NULL;
    if (inet_pton(AF_INET, strcmp(host, "localhost") ? host : "127.0.0.1", &addr.sin_addr) != 1) {
        fprintf(stderr, "server: %s is not an IPv4 address\n", host);
        return 1;
    }
    if (ntohl(addr.sin_addr.s_addr) >> 24 != 127 && !api_key) {
        fprintf(stderr, "server: listening on %s needs a key in QWEN4_API_KEY\n", host);
        return 1;
    }
    return 0;
}

int server_run(void) {
    int yes = 1, port = ntohs(addr.sin_port);
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) return 1;
    int alone = SO_EXCLUSIVEADDRUSE;
#else
    signal(SIGPIPE, SIG_IGN);       // writing to a client that left is an error of send, not the end of the program
    int alone = SO_REUSEADDR;       // a port in use is still refused; this only skips the wait after a restart
#endif
    SOCKET listener = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(listener, SOL_SOCKET, alone, (const char *)&yes, sizeof yes);
    if (bind(listener, (struct sockaddr *)&addr, sizeof addr) || listen(listener, SOMAXCONN)) {
        fprintf(stderr, "server: cannot listen on %s:%d (error %d)\n", address, port, WSAGetLastError());
        closesocket(listener);
        return 1;
    }
    fprintf(stderr, "server: http://%s:%d/v1%s\n", address, port, api_key ? ", with an API key" : "");
    for (;;) {
        SOCKET s = accept(listener, NULL, NULL);
        if (s == INVALID_SOCKET) { Sleep(10); continue; }
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&yes, sizeof yes);
        set_timeout(s, SO_RCVTIMEO, 10 * 60 * 1000);
        set_timeout(s, SO_SNDTIMEO, 30 * 1000);      // a client that reads nothing for 30 s is gone
        InterlockedIncrement(&connections);
        uintptr_t t = connections <= MAX_CONNECTIONS ? _beginthreadex(NULL, 0, serve, (void *)(uintptr_t)s, 0, NULL) : 0;
        if (t) CloseHandle((HANDLE)t);
        else {
            closesocket(s);
            InterlockedDecrement(&connections);
        }
    }
}
