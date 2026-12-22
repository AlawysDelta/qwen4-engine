// qwen4 [--host ADDRESS] [--port N] [--ctx TOKENS] [--vram GIB] [--draft N] [--shelf GIB] [--model FILE] [--ngram FILE]
#include "engine.h"
#include "server.h"
#include "tok.h"
#include "os.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
static BOOL WINAPI on_close(DWORD type) { (void)type; eng_close(); ExitProcess(0); }
#else
#include <signal.h>
#include <unistd.h>
static volatile LONG opened;
static unsigned on_signal(void *set) {       // Ctrl+C, or Kubernetes stopping the pod: a thread, since saving the chats is too much for a signal handler
    int s; sigwait(set, &s); if (opened) eng_close();
    fflush(NULL); _exit(opened ? 0 : 128 + s);
}
#endif

int main(int argc, char **argv) {
    eng_cfg c = {"models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                 "models/Qwen4-35B-A3B-ngram-Q8_0.gguf", "src/kernels.hip", 262144, 0, 4, 1, 10};      // 0: as much of the card as is free
    int port = 9932; const char *host = "127.0.0.1";
    for (int i = 1; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(k, "--port")) port = atoi(v); else if (!strcmp(k, "--host")) host = v; else if (!strcmp(k, "--ctx")) c.ctx_pool = atoi(v); else if (!strcmp(k, "--vram")) c.vram_gib = (float)atof(v);
        else if (!strcmp(k, "--shelf")) c.shelf_gib = (float)atof(v); else if (!strcmp(k, "--draft")) c.draft = atoi(v); else if (!strcmp(k, "--model")) c.model = v; else if (!strcmp(k, "--ngram")) c.ngram = v;
        else { fprintf(stderr, "unknown option %s\n", k); return 2; }
    }
#ifdef _WIN32
    char dir[MAX_PATH]; GetModuleFileNameA(NULL, dir, MAX_PATH);           // the project folder is the parent of build
    for (int i = 0; i < 2; i++) { char *s = strrchr(dir, '\\'); if (s) *s = 0; }
    SetCurrentDirectoryA(dir);
#else
    char dir[4096]; ssize_t len = readlink("/proc/self/exe", dir, sizeof dir - 1); dir[len > 0 ? len : 0] = 0;
    for (int i = 0; i < 2; i++) { char *s = strrchr(dir, '/'); if (s) *s = 0; }
    if (chdir(dir)) { fprintf(stderr, "cannot enter %s\n", dir); return 1; }
    static sigset_t set; sigemptyset(&set); sigaddset(&set, SIGINT); sigaddset(&set, SIGTERM); sigaddset(&set, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &set, NULL);       // before any other thread exists, so that all of them leave the signals to on_signal
    if (!os_thread(on_signal, &set)) return 1;
#endif
    if (server_setup(host, port, "qwen4-35b-a3b", getenv("QWEN4_API_KEY")) || tok_open(c.model) || eng_open(&c)) return 1;
#ifdef _WIN32
    SetConsoleCtrlHandler(on_close, TRUE);
#else
    opened = 1;
#endif
    int r = server_run(); eng_close(); return r;
}
