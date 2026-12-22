#ifndef _WIN32
#include "os.h"
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

void QueryPerformanceFrequency(LARGE_INTEGER *f) { f->QuadPart = 1000000000; }
void QueryPerformanceCounter(LARGE_INTEGER *t) {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC, &s);
    t->QuadPart = s.tv_sec * 1000000000ll + s.tv_nsec;
}

void os_sleep_on(pthread_cond_t *c, pthread_mutex_t *l, uint32_t ms) {
    if (ms == INFINITE) { pthread_cond_wait(c, l); return; }
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC, &s);
    s.tv_sec += ms / 1000;
    s.tv_nsec += ms % 1000 * 1000000l;
    if (s.tv_nsec >= 1000000000) { s.tv_sec++; s.tv_nsec -= 1000000000; }
    pthread_cond_clockwait(c, l, CLOCK_MONOTONIC, &s);
}

// ---- threads ----

typedef struct { unsigned (*fn)(void *); void *arg; } start;
static void *begin(void *p) {
    start s = *(start *)p;
    free(p);
    s.fn(s.arg);
    return NULL;
}
uintptr_t os_thread(unsigned (*fn)(void *), void *arg) {
    pthread_t t;
    start *s = malloc(sizeof *s);
    if (!s) return 0;
    *s = (start){fn, arg};
    if (pthread_create(&t, NULL, begin, s)) { free(s); return 0; }
    return (uintptr_t)t;
}

enum { POOL = 24 };
typedef struct task { struct task *next; void (*fn)(void *); void *arg; int *left; } task;      // left: unfinished tasks of an os_together, or NULL
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  more = PTHREAD_COND_INITIALIZER, finished = PTHREAD_COND_INITIALIZER;
static pthread_once_t  once = PTHREAD_ONCE_INIT;
static task *first, **last = &first;

static void *worker(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (!first) pthread_cond_wait(&more, &lock);
        task *t = first;
        if (!(first = t->next)) last = &first;
        pthread_mutex_unlock(&lock);
        t->fn(t->arg);
        pthread_mutex_lock(&lock);
        if (t->left && !--*t->left) pthread_cond_broadcast(&finished);
        free(t);
    }
    return NULL;
}
static void pool_start(void) {
    for (int i = 0; i < POOL; i++) {
        pthread_t t;
        if (!pthread_create(&t, NULL, worker, NULL)) pthread_detach(t);
    }
}
static void add(void (*fn)(void *), void *arg, int *left) {     // with the lock held
    task *t = malloc(sizeof *t);
    if (!t) abort();
    *t = (task){NULL, fn, arg, left};
    *last = t;
    last = &t->next;
    pthread_cond_signal(&more);
}
void os_task(void (*fn)(void *), void *arg) {
    pthread_once(&once, pool_start);
    pthread_mutex_lock(&lock);
    add(fn, arg, NULL);
    pthread_mutex_unlock(&lock);
}
void os_together(void (*fn)(void *), void *arg, int helpers) {
    int left = helpers;
    if (helpers) {
        pthread_once(&once, pool_start);
        pthread_mutex_lock(&lock);
        for (int i = 0; i < helpers; i++) add(fn, arg, &left);
        pthread_mutex_unlock(&lock);
    }
    fn(arg);
    if (!helpers) return;
    pthread_mutex_lock(&lock);
    for (task **p = &first; *p;) {      // the work is over: helpers that have not started need not
        task *t = *p;
        if (t->left == &left) { *p = t->next; free(t); left--; } else p = &t->next;
    }
    for (last = &first; *last; last = &(*last)->next) {}
    while (left) pthread_cond_wait(&finished, &lock);
    pthread_mutex_unlock(&lock);
}

// ---- files ----

const void *os_map(const char *path, uint64_t *size) {
    struct stat s;
    int f = open(path, O_RDONLY | O_CLOEXEC);
    if (f < 0) return NULL;
    void *p = fstat(f, &s) || !s.st_size ? MAP_FAILED : mmap(NULL, s.st_size, PROT_READ, MAP_SHARED, f, 0);
    close(f);
    if (p == MAP_FAILED) return NULL;
    *size = s.st_size;
    return p;
}
void os_unmap(const void *p, uint64_t size) { munmap((void *)p, size); }
#endif
