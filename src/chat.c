#include "chat.h"
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *must(void *p) {
    if (!p) { fprintf(stderr, "chat: out of memory\n"); abort(); }
    return p;
}

// ---- growing string ----

static void sb_room(sbuf *b, size_t n) {
    if (b->n + n + 1 <= b->cap) return;
    b->cap = (b->n + n + 1) * 2;
    b->p = must(realloc(b->p, b->cap));
}

void sb_add(sbuf *b, const char *s, size_t n) {
    sb_room(b, n);
    if (n) memcpy(b->p + b->n, s, n);
    b->p[b->n += n] = 0;
}

void sb_puts(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }

void sb_printf(sbuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    sb_room(b, n);
    va_start(ap, fmt);
    vsnprintf(b->p + b->n, (size_t)n + 1, fmt, ap);
    va_end(ap);
    b->n += n;
}

static void sb_escape(sbuf *b, const char *s, size_t n) {
    size_t from = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i];
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        sb_add(b, s + from, i - from);
        from = i + 1;
        const char *esc = c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\r' ? "\\r" :
                          c == '\t' ? "\\t" : c == '\b' ? "\\b" : c == '\f' ? "\\f" : NULL;
        if (esc) sb_add(b, esc, 2);
        else sb_printf(b, "\\u%04x", c);
    }
    sb_add(b, s + from, n - from);
}

void sb_json(sbuf *b, const char *s, size_t n) {
    sb_puts(b, "\"");
    sb_escape(b, s, n);
    sb_puts(b, "\"");
}

void sb_cut(sbuf *b, size_t n) {
    if (!n) return;
    memmove(b->p, b->p + n, b->n - n + 1);
    b->n -= n;
}

void sb_free(sbuf *b) {
    free(b->p);
    *b = (sbuf){0};
}

// ---- UTF-8 ----

// Length of the character at s, 0 if it is cut off by the end of the text, -1 if it is invalid.
static int utf8_len(const char *text, size_t n) {
    const unsigned char *s = (const unsigned char *)text;
    if (s[0] < 0x80) return 1;
    if (s[0] < 0xC2 || s[0] > 0xF4) return -1;
    if (n < 2) return 0;
    if ((s[0] == 0xE0 && s[1] < 0xA0) || (s[0] == 0xF0 && s[1] < 0x90) ||        // longer than needed
        (s[0] == 0xED && s[1] > 0x9F) || (s[0] == 0xF4 && s[1] > 0x8F)) return -1;   // surrogate, above U+10FFFF
    int k = s[0] >= 0xF0 ? 4 : s[0] >= 0xE0 ? 3 : 2;
    for (int i = 1; i < k; i++) {
        if ((size_t)i == n) return 0;
        if ((s[i] & 0xC0) != 0x80) return -1;
    }
    return k;
}

static int utf8_put(char *out, uint32_t c) {
    if (c < 0x80) { out[0] = (char)c; return 1; }
    int k = c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
    for (int i = k - 1; i; i--, c >>= 6) out[i] = (char)(0x80 | (c & 0x3F));
    out[0] = (char)((0xF00 >> k) | c);
    return k;
}

// Length of the white space character at s, as Python's str.strip() sees it, or 0.
static int space_len(const char *text, size_t n) {
    const unsigned char *s = (const unsigned char *)text;
    if (!n) return 0;
    if (s[0] < 0x80) return (s[0] >= 9 && s[0] <= 13) || (s[0] >= 28 && s[0] <= 32);
    if (n >= 2 && s[0] == 0xC2) return s[1] == 0x85 || s[1] == 0xA0 ? 2 : 0;
    if (n < 3 || s[0] < 0xE0 || s[0] >= 0xF0) return 0;
    uint32_t c = (s[0] & 0xFu) << 12 | (s[1] & 0x3Fu) << 6 | (s[2] & 0x3Fu);
    return c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
           c == 0x3000 ? 3 : 0;
}

static size_t leading_space(const char *s, size_t n) {
    size_t i = 0;
    for (int k; (k = space_len(s + i, n - i)) != 0;) i += k;
    return i;
}

// Length of the text without the white space at its end.
static size_t trimmed_len(const char *s, size_t n) {
    while (n) {
        size_t k = 1;
        while (k < 4 && k < n && (s[n - k] & 0xC0) == 0x80) k++;
        if (space_len(s + n - k, k) != (int)k) break;
        n -= k;
    }
    return n;
}

// ---- JSON ----

struct json_block { json_block *next; size_t used, cap; };   // the memory follows

static void *doc_alloc(json_doc *doc, size_t n) {
    json_block *b = doc->blocks;
    n = (n + 7) & ~(size_t)7;
    if (!b || b->used + n > b->cap) {
        size_t cap = n > 65536 ? n : 65536;
        b = must(malloc(sizeof *b + cap));
        *b = (json_block){doc->blocks, 0, cap};
        doc->blocks = b;
    }
    b->used += n;
    return (char *)(b + 1) + b->used - n;
}

void json_free(json_doc *doc) {
    for (json_block *b = doc->blocks, *next; b; b = next) { next = b->next; free(b); }
    doc->blocks = NULL;
}

typedef struct { json_doc *doc; const char *p, *end; int depth; } reader;

static int peek(reader *r) {      // next character after white space, or -1
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\n' || *r->p == '\r' || *r->p == '\t')) r->p++;
    return r->p < r->end ? (unsigned char)*r->p : -1;
}

static int hex4(const char *s, const char *end, uint32_t *v) {
    *v = 0;
    if (end - s < 4) return 0;
    for (int i = 0; i < 4; i++) {
        int c = s[i] | 32, d = s[i] >= '0' && s[i] <= '9' ? s[i] - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (d < 0) return 0;
        *v = *v << 4 | (uint32_t)d;
    }
    return 1;
}

static int parse_string(reader *r, const char **s, size_t *n) {
    const char *from = ++r->p;
    int escapes = 0;
    for (;; r->p++) {
        if (r->p >= r->end || (unsigned char)*r->p < 0x20) return 0;
        if (*r->p == '"') break;
        if (*r->p == '\\') { escapes = 1; r->p++; }
    }
    const char *end = r->p++;
    *s = from;
    *n = end - from;
    if (!escapes) return 1;
    char *out = doc_alloc(r->doc, *n), *o = out;
    while (from < end) {
        if (*from != '\\') { *o++ = *from++; continue; }
        char c = from[1];
        from += 2;
        if (c == 'u') {
            uint32_t v, low;
            if (!hex4(from, end, &v)) return 0;
            from += 4;
            if (v >= 0xD800 && v < 0xDC00 && end - from >= 6 && from[0] == '\\' && from[1] == 'u' &&
                hex4(from + 2, end, &low) && low >= 0xDC00 && low < 0xE000) {
                v = 0x10000 + ((v - 0xD800) << 10) + (low - 0xDC00);
                from += 6;
            }
            if (v >= 0xD800 && v < 0xE000) v = 0xFFFD;   // half of a pair: JavaScript clients can send these
            o += utf8_put(o, v);
        } else {
            const char *names = "\"\\/bfnrt", *at = c ? strchr(names, c) : NULL;
            if (!at) return 0;
            *o++ = "\"\\/\b\f\n\r\t"[at - names];
        }
    }
    *s = out;
    *n = o - out;
    return 1;
}

static int parse_digits(reader *r) {
    const char *from = r->p;
    while (r->p < r->end && *r->p >= '0' && *r->p <= '9') r->p++;
    return r->p > from;
}

static int parse_number(reader *r, json *v) {
    v->type = JSON_INT;
    v->s = r->p;
    if (*r->p == '-') r->p++;
    if (r->p < r->end && *r->p == '0') r->p++;
    else if (!parse_digits(r)) return 0;
    if (r->p < r->end && *r->p == '.') {
        v->type = JSON_FLOAT;
        r->p++;
        if (!parse_digits(r)) return 0;
    }
    if (r->p < r->end && (*r->p | 32) == 'e') {
        v->type = JSON_FLOAT;
        r->p++;
        if (r->p < r->end && (*r->p == '+' || *r->p == '-')) r->p++;
        if (!parse_digits(r)) return 0;
    }
    v->n = r->p - v->s;
    return 1;
}

static json *parse_value(reader *r);

// The elements of an array or object, up to and including the closing bracket.
static int parse_elements(reader *r, json *v, int close) {
    json *last = NULL;
    r->p++;
    if (peek(r) == close) { r->p++; return 1; }
    for (;;) {
        const char *key = NULL;
        size_t key_n = 0;
        if (v->type == JSON_OBJECT) {
            if (peek(r) != '"' || !parse_string(r, &key, &key_n) || peek(r) != ':') return 0;
            r->p++;
        }
        json *e = parse_value(r);
        if (!e) return 0;
        e->key = key;
        e->key_n = key_n;
        json *old = v->type == JSON_OBJECT ? v->child : NULL;
        while (old && (old->key_n != key_n || memcmp(old->key, key, key_n))) old = old->next;
        if (old) {                       // a repeated key: the last value counts, in the first one's place
            e->next = old->next;
            *old = *e;
        } else {
            if (last) last->next = e; else v->child = e;
            last = e;
        }
        int c = peek(r);
        r->p++;
        if (c == close) return 1;
        if (c != ',') return 0;
    }
}

static json *parse_value(reader *r) {
    int c = peek(r);
    size_t left = r->end - r->p;
    json *v = doc_alloc(r->doc, sizeof *v);
    *v = (json){0};
    if (c < 0) return NULL;
    if (c == '"') {
        v->type = JSON_STRING;
        return parse_string(r, &v->s, &v->n) ? v : NULL;
    }
    if (c == '{' || c == '[') {
        v->type = c == '{' ? JSON_OBJECT : JSON_ARRAY;
        if (++r->depth > 200 || !parse_elements(r, v, c == '{' ? '}' : ']')) return NULL;
        r->depth--;
        return v;
    }
    if (left >= 4 && !memcmp(r->p, "null", 4)) { r->p += 4; return v; }
    if (left >= 4 && !memcmp(r->p, "true", 4)) { r->p += 4; v->type = JSON_TRUE; return v; }
    if (left >= 5 && !memcmp(r->p, "false", 5)) { r->p += 5; v->type = JSON_FALSE; return v; }
    return parse_number(r, v) ? v : NULL;
}

const json *json_parse(json_doc *doc, const char *text, size_t n) {
    for (size_t i = 0; i < n;) {
        int k = utf8_len(text + i, n - i);
        if (k <= 0) return NULL;
        i += k;
    }
    reader r = {doc, text, text + n, 0};
    json *v = parse_value(&r);
    return v && peek(&r) < 0 ? v : NULL;
}

// Like json_get, but gives nulls and takes keys that are not 0-terminated.
static const json *member(const json *obj, const char *key, size_t n) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (const json *v = obj->child; v; v = v->next) if (v->key_n == n && !memcmp(v->key, key, n)) return v;
    return NULL;
}

const json *json_get(const json *obj, const char *key) {
    const json *v = member(obj, key, strlen(key));
    return v && v->type != JSON_NULL ? v : NULL;
}

int json_is(const json *v, const char *text) {
    return v && v->type == JSON_STRING && v->n == strlen(text) && !memcmp(v->s, text, v->n);
}

static int same_string(const json *a, const json *b) {
    return a && b && a->type == JSON_STRING && b->type == JSON_STRING && a->n == b->n && !memcmp(a->s, b->s, a->n);
}

static double number(const json *v) {
    char buf[400];
    size_t n = v->n < sizeof buf ? v->n : sizeof buf - 1;
    memcpy(buf, v->s, n);
    buf[n] = 0;
    return strtod(buf, NULL);
}

double json_num(const json *obj, const char *key, double def) {
    const json *v = json_get(obj, key);
    return v && (v->type == JSON_INT || v->type == JSON_FLOAT) ? number(v) : def;
}

int json_bool(const json *obj, const char *key, int def) {
    const json *v = json_get(obj, key);
    return v && v->type == JSON_TRUE ? 1 : v && v->type == JSON_FALSE ? 0 : def;
}

// A float as Python prints it: the fewest digits that read back as the same number.
static void write_float(sbuf *b, double v) {
    char buf[40], digit[24];
    int n = 0;
    if (signbit(v)) sb_puts(b, "-");
    v = fabs(v);
    if (isinf(v)) { sb_puts(b, "Infinity"); return; }
    for (int prec = 0; prec < 17; prec++) {
        snprintf(buf, sizeof buf, "%.*e", prec, v);
        if (strtod(buf, NULL) == v) break;
    }
    const char *e = strchr(buf, 'e');
    for (const char *p = buf; p < e; p++) if (*p != '.') digit[n++] = *p;
    int point = atoi(e + 1) + 1;   // digits before the decimal point
    if (point <= -4 || point > 16) {
        sb_add(b, digit, 1);
        if (n > 1) sb_puts(b, ".");
        sb_add(b, digit + 1, n - 1);
        sb_printf(b, "e%c%02d", point < 1 ? '-' : '+', abs(point - 1));
    } else if (point <= 0) {
        sb_puts(b, "0.");
        for (int i = point; i < 0; i++) sb_puts(b, "0");
        sb_add(b, digit, n);
    } else {
        for (int i = 0; i < point; i++) sb_add(b, i < n ? digit + i : "0", 1);
        sb_puts(b, ".");
        if (n > point) sb_add(b, digit + point, n - point);
        else sb_puts(b, "0");
    }
}

void json_write(sbuf *b, const json *v) {
    switch (v->type) {
    case JSON_NULL:   sb_puts(b, "null"); break;
    case JSON_TRUE:   sb_puts(b, "true"); break;
    case JSON_FALSE:  sb_puts(b, "false"); break;
    case JSON_INT:    if (v->n == 2 && !memcmp(v->s, "-0", 2)) sb_puts(b, "0"); else sb_add(b, v->s, v->n); break;
    case JSON_FLOAT:  write_float(b, number(v)); break;
    case JSON_STRING: sb_json(b, v->s, v->n); break;
    case JSON_ARRAY:
    case JSON_OBJECT:
        sb_puts(b, v->type == JSON_ARRAY ? "[" : "{");
        for (const json *e = v->child; e; e = e->next) {
            if (v->type == JSON_OBJECT) { sb_json(b, e->key, e->key_n); sb_puts(b, ": "); }
            json_write(b, e);
            if (e->next) sb_puts(b, ", ");
        }
        sb_puts(b, v->type == JSON_ARRAY ? "]" : "}");
    }
}

// ---- request -> prompt ----
//
// The text is what the Jinja template in the GGUF gives. The data spans are the pieces that Qwen's own encoder
// (encoding_qwen4.py in the model's repository) encodes by themselves, without control tokens. That matters for
// speed too: a reply sent back as history must give the ids the model wrote, or the saved chat cannot be reused.

#define FAIL(...) do { snprintf(err, 256, __VA_ARGS__); return -1; } while (0)

static void data_from(chat_prompt *p, size_t begin) {
    if (p->text.n == begin) return;
    if (p->n_data % 64 == 0) p->data = must(realloc(p->data, (p->n_data + 64) * sizeof *p->data));
    p->data[p->n_data++] = (tok_span){begin, p->text.n};
}

static void add_data(chat_prompt *p, const char *s, size_t n) {
    size_t begin = p->text.n;
    sb_add(&p->text, s, n);
    data_from(p, begin);
}

static int check_content(const json *content, char *err) {
    if (!content || content->type == JSON_STRING) return 0;
    if (content->type != JSON_ARRAY) FAIL("message content must be a string or an array of parts");
    for (const json *part = content->child; part; part = part->next) {
        const json *type = json_get(part, "type"), *text = json_get(part, "text");
        if (part->type == JSON_STRING) continue;
        if (type && type->type == JSON_STRING && !json_is(type, "text"))
            FAIL("this server only reads text: content of type \"%.*s\" (images, audio, files) is not supported",
                 (int)(type->n < 40 ? type->n : 40), type->s);
        if (!type || (text && text->type != JSON_STRING)) FAIL("a content part must be {\"type\": \"text\", \"text\": \"...\"}");
    }
    return 0;
}

// Adds message text; with trim, without the white space around the whole of it.
static void add_content(chat_prompt *p, const json *content, int trim) {
    if (!content) return;
    size_t begin = p->text.n;
    int first = p->n_data, single = content->type == JSON_STRING;
    for (const json *part = single ? content : content->child; part; part = single ? NULL : part->next) {
        const json *text = part->type == JSON_STRING ? part : json_get(part, "text");
        if (!text) continue;
        size_t skip = trim && p->text.n == begin ? leading_space(text->s, text->n) : 0;
        add_data(p, text->s + skip, text->n - skip);
    }
    if (!trim) return;
    p->text.n = begin + trimmed_len(p->text.p + begin, p->text.n - begin);
    p->text.p[p->text.n] = 0;
    while (p->n_data > first && p->data[p->n_data - 1].begin >= p->text.n) p->n_data--;
    if (p->n_data > first && p->data[p->n_data - 1].end > p->text.n) p->data[p->n_data - 1].end = p->text.n;
}

static int add_tools(chat_prompt *p, const json *tools, char *err) {
    sbuf *b = &p->text;
    sb_puts(b, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const json *t = tools->child; t; t = t->next) {
        const json *f = json_get(t, "function"), *name = json_get(f ? f : t, "name");
        if (!name || name->type != JSON_STRING) FAIL("each tool needs a function with a name");
        size_t begin = b->n;
        if (f && json_is(json_get(t, "type"), "function")) json_write(b, t);
        else {
            sb_puts(b, "{\"type\": \"function\", \"function\": ");
            json_write(b, f ? f : t);
            sb_puts(b, "}");
        }
        data_from(p, begin);
        sb_puts(b, "\n");
    }
    sb_puts(b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
    const char *example = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
    add_data(p, example, strlen(example));
    sb_puts(b, "</tool_call>");
    return 0;
}

static int add_tool_calls(json_doc *doc, chat_prompt *p, const json *calls, char *err) {
    static const json none = {JSON_OBJECT};
    sbuf *b = &p->text;
    if (calls && calls->type != JSON_ARRAY) FAIL("tool_calls must be an array");
    for (const json *c = calls ? calls->child : NULL; c; c = c->next) {
        const json *f = json_get(c, "function");
        const json *name = json_get(f ? f : c, "name"), *args = json_get(f ? f : c, "arguments");
        if (!name || name->type != JSON_STRING) FAIL("a tool call needs a function name");
        if (args && args->type == JSON_STRING && leading_space(args->s, args->n) == args->n) args = NULL;
        if (args && args->type == JSON_STRING) args = json_parse(doc, args->s, args->n);
        else if (!args) args = &none;
        if (!args || args->type != JSON_OBJECT)
            FAIL("arguments of the tool call \"%.*s\" are not a JSON object", (int)(name->n < 80 ? name->n : 80), name->s);
        sb_puts(b, "<tool_call>\n");
        size_t begin = b->n;
        sb_puts(b, "<function=");
        sb_add(b, name->s, name->n);
        sb_puts(b, ">\n");
        for (const json *a = args->child; a; a = a->next) {
            sb_puts(b, "<parameter=");
            sb_add(b, a->key, a->key_n);
            sb_puts(b, ">\n");
            if (a->type == JSON_STRING) sb_add(b, a->s, a->n);
            else json_write(b, a);
            sb_puts(b, "\n</parameter>\n");
        }
        sb_puts(b, "</function>\n");
        data_from(p, begin);
        sb_puts(b, "</tool_call>");
    }
    return 0;
}

// The model expects a run of n tool results in the order of its calls. A run with an unknown id stays as it is.
static void sort_results(const json **m, int n, const json *calls) {
    int *pos = must(malloc(n * sizeof *pos));
    for (int i = 0; i < n; i++) {
        const json *id = json_get(m[i], "tool_call_id"), *c = calls ? calls->child : NULL;
        for (pos[i] = 0; c && !same_string(id, json_get(c, "id")); c = c->next) pos[i]++;
        if (!c) { free(pos); return; }
    }
    for (int i = 1; i < n; i++) {
        const json *mi = m[i];
        int pi = pos[i], k = i;
        for (; k && pos[k - 1] > pi; k--) { pos[k] = pos[k - 1]; m[k] = m[k - 1]; }
        pos[k] = pi;
        m[k] = mi;
    }
    free(pos);
}

// "xhigh", "high", "low" or "off", from the names that clients use.
static const char *effort_name(const json *req) {
    static const char *map[][2] = {{"off", "off"}, {"none", "off"}, {"minimal", "low"}, {"low", "low"}, {"medium", "high"},
                                   {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}};
    const json *extra = json_get(req, "chat_template_kwargs"), *effort = json_get(req, "reasoning_effort");
    if (!json_bool(extra, "enable_thinking", json_bool(req, "enable_thinking", 1))) return "off";
    if (!effort) effort = json_get(extra, "reasoning_effort");
    if (!effort) return "high";
    for (int i = 0; i < 8; i++) if (json_is(effort, map[i][0])) return map[i][1];
    return NULL;
}

static int is_role(const json *msg, const char *role) { return json_is(json_get(msg, "role"), role); }

static int render(json_doc *doc, const json *req, chat_prompt *p, const json **msgs, int n, char *err) {
    sbuf *b = &p->text;
    const json *tools = json_get(req, "tools"), *choice = json_get(req, "tool_choice"), *calls = NULL;
    const char *effort = effort_name(req);
    if (!effort) FAIL("reasoning_effort must be off, low, high or xhigh (none, minimal, medium and max also work)");
    if (tools && tools->type != JSON_ARRAY) FAIL("tools must be an array");
    if (tools && !tools->child) tools = NULL;
    if (choice && !json_is(choice, "auto") && !json_is(choice, "none")) FAIL("tool_choice can only be \"auto\" or \"none\" on this server");
    p->tools = json_is(choice, "none") ? NULL : tools;
    p->thinking = strcmp(effort, "off") != 0;

    sb_puts(b, "<|im_start|>system\n");
    size_t begin = b->n;
    sb_printf(b, "Reasoning effort is set to %s.", effort);
    data_from(p, begin);
    if (tools && add_tools(p, tools, err)) return -1;
    sb_puts(b, "<|im_end|>\n");

    int last_user = -1;   // with preserve_thinking off, reasoning before the last user message is left out
    if (!json_bool(json_get(req, "chat_template_kwargs"), "preserve_thinking", 1))
        for (int i = 0; i < n; i++) if (is_role(msgs[i], "user")) last_user = i;

    for (int i = 0; i < n; i++) {
        if (is_role(msgs[i], "tool") && (i == 0 || !is_role(msgs[i - 1], "tool"))) {
            int run = 1;
            while (i + run < n && is_role(msgs[i + run], "tool")) run++;
            sort_results(msgs + i, run, calls);
        }
        const json *content = json_get(msgs[i], "content");
        if (check_content(content, err)) return -1;
        if (is_role(msgs[i], "user") || is_role(msgs[i], "system") || is_role(msgs[i], "developer")) {
            sb_puts(b, is_role(msgs[i], "user") ? "<|im_start|>user\n" : "<|im_start|>system\n");
            add_content(p, content, 0);
            sb_puts(b, "<|im_end|>\n");
        } else if (is_role(msgs[i], "tool")) {
            sb_puts(b, "<|im_start|>tool\n");
            add_content(p, content, 0);
            sb_puts(b, "\n<|im_end|>\n");
        } else if (is_role(msgs[i], "assistant")) {
            const json *reasoning = json_get(msgs[i], "reasoning_content");
            if (!member(msgs[i], "reasoning_content", 17)) reasoning = json_get(msgs[i], "reasoning");
            if (check_content(reasoning, err)) return -1;
            sb_puts(b, "<|im_start|>assistant\n<think>");
            if (i >= last_user) add_content(p, reasoning, 1);
            sb_puts(b, "</think>");
            add_content(p, content, 1);
            calls = json_get(msgs[i], "tool_calls");
            if (add_tool_calls(doc, p, calls, err)) return -1;
            sb_puts(b, "<|im_end|>\n");
        } else FAIL("each message needs a role: system, developer, user, assistant or tool");
    }
    sb_puts(b, p->thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    return 0;
}

int chat_render(json_doc *doc, const json *req, chat_prompt *out, char err[256]) {
    *out = (chat_prompt){0};
    const json *list = json_get(req, "messages");
    int n = 0;
    if (!list || list->type != JSON_ARRAY || !list->child) FAIL("messages must be an array with at least one message");
    for (const json *m = list->child; m; m = m->next) n++;
    const json **msgs = must(malloc(n * sizeof *msgs));
    n = 0;
    for (const json *m = list->child; m; m = m->next) msgs[n++] = m;
    int rc = render(doc, req, out, msgs, n, err);
    free(msgs);
    if (rc) chat_prompt_free(out);
    return rc;
}

void chat_prompt_free(chat_prompt *p) {
    sb_free(&p->text);
    free(p->data);
    *p = (chat_prompt){0};
}

// ---- types of tool parameters ----

enum { T_NULL = 1, T_BOOL = 2, T_NUMBER = 4, T_STRING = 8, T_ARRAY = 16, T_OBJECT = 32, T_ANY = 63 };

static int type_of(const json *v) {
    static const int t[] = {T_NULL, T_BOOL, T_BOOL, T_NUMBER, T_NUMBER, T_STRING, T_ARRAY, T_OBJECT};
    return t[v->type];
}

static int named_type(const json *v) {
    static const char *names[] = {"null", "boolean", "number", "string", "array", "object"};
    for (int i = 0; i < 6; i++) if (json_is(v, names[i])) return 1 << i;
    return json_is(v, "integer") ? T_NUMBER : T_ANY;
}

// Follows a reference like "#/$defs/Item" inside the schema `root`.
static const json *resolve(const json *root, const json *ref) {
    if (ref->type != JSON_STRING || ref->n < 2 || memcmp(ref->s, "#/", 2)) return NULL;
    for (const char *p = ref->s + 2, *end = ref->s + ref->n, *slash; root && p <= end; p = slash + 1) {
        slash = memchr(p, '/', end - p);
        if (!slash) slash = end;
        root = member(root, p, slash - p);
    }
    return root;
}

// The JSON types that a schema allows.
static int schema_types(const json *schema, const json *root, int depth) {
    static const char *lists[] = {"anyOf", "oneOf", "allOf", "enum", "type"};
    const json *v;
    int types = T_ANY;
    if (!schema || schema->type != JSON_OBJECT || depth > 16) return T_ANY;
    if ((v = json_get(schema, "$ref")) != NULL) types &= schema_types(resolve(root, v), root, depth + 1);
    if ((v = json_get(schema, "const")) != NULL) types &= type_of(v);
    if ((v = json_get(schema, "type")) != NULL && v->type == JSON_STRING) types &= named_type(v);
    for (int i = 0; i < 5; i++) {
        if ((v = json_get(schema, lists[i])) == NULL || v->type != JSON_ARRAY) continue;
        int any = 0;
        for (const json *e = v->child; e; e = e->next) {
            int t = i < 3 ? schema_types(e, root, depth + 1) : i == 3 ? type_of(e) : named_type(e);
            if (i == 2) types &= t; else any |= t;
        }
        if (i != 2) types &= any;
    }
    if (json_bool(schema, "nullable", 0)) types |= T_NULL;
    return types ? types : T_ANY;
}

static int param_types(const json *tools, const sbuf *tool, const char *name, size_t n) {
    for (const json *t = tools ? tools->child : NULL; t; t = t->next) {
        const json *f = json_get(t, "function");
        if (!f) f = t;
        if (!json_is(json_get(f, "name"), tool->p)) continue;
        const json *schema = json_get(f, "parameters");
        return schema_types(member(json_get(schema, "properties"), name, n), schema, 0);
    }
    return T_ANY;
}

// ---- generated text -> reasoning, content, tool calls ----
//
// The reply is: reasoning</think>content<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
// ...</function>\n</tool_call>, with more calls after it. </think>, <tool_call> and </tool_call> count only when the
// model wrote the control token; the same characters written as ordinary text stay text.

typedef enum { RAW, THINK, CONTENT, CALL_NAME, PARAMS, VALUE, CALL_DONE } state;

struct chat_parser {
    const json *tools;
    chat_out    out;
    void       *user;
    state       st;
    int         started;    // THINK, CONTENT: something was sent, so white space now counts. VALUE: first newline is gone
    int         calls;      // calls so far
    int         n_params;   // parameters of this call so far
    int         types;      // JSON types the current value may have
    char        cut[4];     // start of a UTF-8 character that the next token completes
    int         n_cut;
    sbuf        in;         // text that is not understood yet
    sbuf        name;       // name of the current tool
    sbuf        value;      // a value that cannot be sent before it is complete
    sbuf        tmp;        // empty between uses
};

chat_parser *chat_parser_new(const json *tools, chat_start start, chat_out out, void *user) {
    chat_parser *p = must(calloc(1, sizeof *p));
    p->tools = tools;
    p->out = out;
    p->user = user;
    p->st = start == CHAT_RAW ? RAW : start == CHAT_START_THINKING ? THINK : CONTENT;
    sb_puts(&p->in, "");
    sb_puts(&p->value, "");
    return p;
}

int chat_parser_calls(const chat_parser *p) { return p->calls; }

void chat_parser_free(chat_parser *p) {
    if (!p) return;
    sb_free(&p->in);
    sb_free(&p->name);
    sb_free(&p->value);
    sb_free(&p->tmp);
    free(p);
}

static void put(chat_parser *p, chat_part part, const char *s, size_t n) {
    if (n || part == CHAT_CALL) p->out(p->user, part, p->calls - 1, s, n);
}

static void put_tmp(chat_parser *p) {
    put(p, CHAT_ARGS, p->tmp.p, p->tmp.n);
    p->tmp.n = 0;
}

static void go(chat_parser *p, state st) {
    p->st = st;
    p->started = 0;
}

// Does s start with tag? 1 = yes, 0 = no, -1 = the text ends before that is clear.
static int starts(const char *s, size_t n, const char *tag) {
    size_t t = strlen(tag);
    if (memcmp(s, tag, n < t ? n : t)) return 0;
    return n >= t ? 1 : -1;
}

// Is s the end of a value: "\n</parameter>\n" with the next parameter or the end of the call after it? Asking for what
// follows lets a value contain "</parameter>". Gives the length up to what follows, 0 = no, -1 = not clear yet.
static int value_end(const char *s, size_t n, int final) {
    size_t i = s[0] == '\n';
    int tag = starts(s + i, n - i, "</parameter>");
    if (tag <= 0) return tag;
    i += 12;
    i += leading_space(s + i, n - i);
    if (final && i == n) return (int)i;
    int param = starts(s + i, n - i, "<parameter="), done = starts(s + i, n - i, "</function>");
    return param == 1 || done == 1 ? (int)i : param || done ? -1 : 0;
}

// Sends a complete value that is not simply a string, as a JSON type that the tool accepts.
static void put_value(chat_parser *p) {
    json_doc doc = {0};
    size_t skip = leading_space(p->value.p, p->value.n), n = trimmed_len(p->value.p + skip, p->value.n - skip);
    const char *s = p->value.p + skip;
    const json *v = json_parse(&doc, s, n);
    int wanted = v && (type_of(v) & p->types & ~T_STRING), text_ok = p->types & T_STRING;
    if (wanted || (v && !text_ok)) sb_add(&p->tmp, s, n);
    else if (!text_ok && n == 4 && !memcmp(s, "True", 4)) sb_puts(&p->tmp, "true");
    else if (!text_ok && n == 5 && !memcmp(s, "False", 5)) sb_puts(&p->tmp, "false");
    else if (!text_ok && n == 4 && !memcmp(s, "None", 4)) sb_puts(&p->tmp, "null");
    else sb_json(&p->tmp, p->value.p, p->value.n);
    json_free(&doc);
    p->value.n = 0;
    put_tmp(p);
}

static void end_value(chat_parser *p) {
    if (p->types == T_STRING) put(p, CHAT_ARGS, "\"", 1);
    else put_value(p);
    go(p, PARAMS);
}

static void end_call(chat_parser *p) {
    if (p->st == VALUE) end_value(p);
    if (p->st == PARAMS) put(p, CHAT_ARGS, p->n_params ? "}" : "{}", p->n_params ? 1 : 2);
    go(p, CALL_DONE);
}

// Each of these handles what is clear at the start of p->in and says if there may be more to do.
// With final, no more text comes before a control token or the end of the reply.

static int run_text(chat_parser *p) {
    sbuf *in = &p->in;
    if (!p->started) sb_cut(in, leading_space(in->p, in->n));
    size_t n = trimmed_len(in->p, in->n);   // white space at the end waits: it may be the last
    if (n) p->started = 1;
    put(p, p->st == THINK ? CHAT_REASONING : CHAT_CONTENT, in->p, n);
    sb_cut(in, n);
    return 0;
}

static int run_name(chat_parser *p, int final) {
    sbuf *in = &p->in;
    sb_cut(in, leading_space(in->p, in->n));
    int tag = starts(in->p, in->n, "<function=");
    const char *close = tag == 1 ? memchr(in->p, '>', in->n) : NULL;
    if (close) {
        p->name.n = 0;
        sb_add(&p->name, in->p + 10, close - in->p - 10);
        sb_cut(in, close - in->p + 1);
        p->calls++;
        p->n_params = 0;
        put(p, CHAT_CALL, p->name.p, p->name.n);
        go(p, PARAMS);
        return 1;
    }
    if (tag && !final) return 0;
    put(p, CHAT_CONTENT, "<tool_call>\n", 12);   // not a call after all: show it
    go(p, CONTENT);
    p->started = 1;
    return 1;
}

static int run_params(chat_parser *p) {
    sbuf *in = &p->in;
    sb_cut(in, leading_space(in->p, in->n));
    int param = starts(in->p, in->n, "<parameter="), done = starts(in->p, in->n, "</function>");
    const char *close = param == 1 ? memchr(in->p, '>', in->n) : NULL;
    if (done == 1) {
        sb_cut(in, 11);
        end_call(p);
    } else if (close) {
        const char *key = in->p + 11;
        p->types = param_types(p->tools, &p->name, key, close - key);
        sb_puts(&p->tmp, p->n_params++ ? "," : "{");
        sb_json(&p->tmp, key, close - key);
        sb_puts(&p->tmp, p->types == T_STRING ? ":\"" : ":");
        put_tmp(p);
        sb_cut(in, close - in->p + 1);
        go(p, VALUE);
    } else if (param || done) return 0;
    else sb_cut(in, 1);   // nothing else belongs here
    return 1;
}

static int run_value(chat_parser *p, int final) {
    sbuf *in = &p->in;
    int end = value_end(in->p, in->n, final);
    if (!p->started && end <= 0) {
        if (end < 0 && !final) return 0;
        if (in->p[0] == '\n') sb_cut(in, 1);
        p->started = 1;
        return 1;
    }
    size_t i = 0;
    while (!end && ++i < in->n) if (in->p[i] == '\n' || in->p[i] == '<') end = value_end(in->p + i, in->n - i, final);
    if (p->types == T_STRING) {
        sb_escape(&p->tmp, in->p, i);
        put_tmp(p);
    } else sb_add(&p->value, in->p, i);
    sb_cut(in, end > 0 ? i + end : i);
    if (end > 0) end_value(p);
    else if (final) in->n = 0;    // the reply was cut inside "</parameter>"
    return end > 0;
}

static void run(chat_parser *p, int final) {
    int more = 1;
    while (more && p->in.n) {
        switch (p->st) {
        case RAW:       put(p, CHAT_CONTENT, p->in.p, p->in.n); p->in.n = 0; break;
        case THINK:
        case CONTENT:   more = run_text(p); break;
        case CALL_NAME: more = run_name(p, final); break;
        case PARAMS:    more = run_params(p); break;
        case VALUE:     more = run_value(p, final); break;
        case CALL_DONE: p->in.n = 0; break;    // only white space is expected before </tool_call>
        }
    }
}

static void control(chat_parser *p, const char *s, size_t n) {
    int is_think = n == 7 && !memcmp(s, "<think>", 7), is_think_end = n == 8 && !memcmp(s, "</think>", 8);
    int is_call = n == 11 && !memcmp(s, "<tool_call>", 11), is_call_end = n == 12 && !memcmp(s, "</tool_call>", 12);
    int as_text = p->st == RAW || (p->st == CONTENT && !p->tools && (is_call || is_call_end));
    if (p->st == VALUE) {   // a value may quote these tokens: the call is over only if "</parameter>" came just before
        size_t end = trimmed_len(p->in.p, p->in.n);
        as_text = !is_call_end || end < 12 || memcmp(p->in.p + end - 12, "</parameter>", 12);
    }
    if (as_text) {
        sb_add(&p->in, s, n);
        run(p, 0);
        return;
    }
    if (!p->tools) is_call = is_call_end = 0;
    if (p->st == THINK && !is_call && !is_think_end) return;
    if (p->st == CONTENT && !is_call && !is_think) return;
    run(p, 1);
    p->in.n = 0;            // white space before a control token
    if (p->st >= PARAMS) end_call(p);
    go(p, is_call ? CALL_NAME : is_think ? THINK : CONTENT);
}

static void flush_cut(chat_parser *p) {
    if (p->n_cut) sb_puts(&p->in, "\xEF\xBF\xBD");   // U+FFFD
    p->n_cut = 0;
}

void chat_parser_feed(chat_parser *p, const char *s, size_t n, int is_control) {
    if (is_control) {
        flush_cut(p);
        control(p, s, n);
        return;
    }
    sbuf *t = &p->tmp;
    sb_add(t, p->cut, p->n_cut);
    sb_add(t, s, n);
    p->n_cut = 0;
    for (size_t i = 0; i < t->n;) {
        int k = utf8_len(t->p + i, t->n - i);
        if (k > 0) sb_add(&p->in, t->p + i, k);
        else if (k < 0) sb_puts(&p->in, "\xEF\xBF\xBD");
        else {
            p->n_cut = (int)(t->n - i);
            memcpy(p->cut, t->p + i, p->n_cut);
            break;
        }
        i += k > 0 ? k : 1;
    }
    t->n = 0;
    run(p, 0);
}

void chat_parser_end(chat_parser *p) {
    flush_cut(p);
    run(p, 1);
    if (p->st == CONTENT && p->started) put(p, CHAT_CONTENT, p->in.p, p->in.n);
    if (p->st == VALUE || p->st == PARAMS) end_call(p);
    p->in.n = 0;
}
