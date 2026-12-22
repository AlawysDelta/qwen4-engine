#include "gpu.h"
#include "os.h"
#ifdef _WIN32
#include <pdh.h>
#include <pdhmsg.h>
#pragma comment(lib, "pdh")
#define HIP_LIB "amdhip64_7.dll"
#define COMGR_LIB "amd_comgr_3.dll"
#define GET_IT "update the Radeon driver"
#else
#include <dlfcn.h>
#include <unistd.h>
typedef void *HMODULE, *FARPROC;
#define LoadLibraryA(name) dlopen(name, RTLD_NOW | RTLD_LOCAL)
#define GetProcAddress dlsym
#define HIP_LIB "libamdhip64.so.7"
#define COMGR_LIB "libamd_comgr.so.3"
#define GET_IT "install ROCm 7 or later (hip-runtime-amd, comgr), or set LD_LIBRARY_PATH"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

double now_s(void) {
    static LARGE_INTEGER f; LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}
void die(const char *fmt, ...) {
    va_list a; va_start(a, fmt); fprintf(stderr, "fatal: "); vfprintf(stderr, fmt, a); fprintf(stderr, "\n"); va_end(a);
    fflush(stderr); exit(1);
}

// ---- HIP, only the calls we use ----
#define HIP_CALLS(X) \
    X(hipInit, (unsigned)) X(hipGetDeviceCount, (int *)) X(hipSetDevice, (int)) X(hipDeviceGetName, (char *, int, int)) \
    X(hipDeviceTotalMem, (size_t *, int)) X(hipModuleLoadData, (void **, const void *)) X(hipModuleUnload, (void *)) \
    X(hipModuleGetFunction, (void **, void *, const char *)) \
    X(hipModuleLaunchKernel, (void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **)) \
    X(hipMalloc, (void **, size_t)) X(hipFree, (void *)) X(hipHostMalloc, (void **, size_t, unsigned)) X(hipHostFree, (void *)) \
    X(hipHostGetDevicePointer, (void **, void *, unsigned)) X(hipMemcpyAsync, (void *, const void *, size_t, int, void *)) \
    X(hipMemsetAsync, (void *, int, size_t, void *)) \
    X(hipStreamCreate, (void **)) X(hipStreamSynchronize, (void *)) X(hipStreamQuery, (void *)) \
    X(hipEventCreate, (void **)) X(hipEventRecord, (void *, void *)) X(hipStreamWaitEvent, (void *, void *, unsigned)) X(hipEventElapsedTime, (float *, void *, void *)) \
    X(hipMemGetInfo, (size_t *, size_t *))
#define X(n, a) static int (*n) a;
HIP_CALLS(X)
#undef X
static const char *(*hipGetErrorString)(int);
static void *stream, *module;
static void *aside, *beside;      // a second queue, for copies while the kernels run

static void check(int e, const char *what) { if (e) die("%s: %s (%d)", what, hipGetErrorString(e), e); }
#define CHECK(call) check(call, #call)

// ---- the driver's compiler (comgr) ----
typedef struct { uint64_t h; } H;
#define COMGR_CALLS(X) \
    X(amd_comgr_create_data, (int, H *)) X(amd_comgr_set_data, (H, size_t, const char *)) X(amd_comgr_set_data_name, (H, const char *)) \
    X(amd_comgr_create_data_set, (H *)) X(amd_comgr_data_set_add, (H, H)) X(amd_comgr_create_action_info, (H *)) \
    X(amd_comgr_action_info_set_language, (H, int)) X(amd_comgr_action_info_set_isa_name, (H, const char *)) \
    X(amd_comgr_action_info_set_option_list, (H, const char **, size_t)) X(amd_comgr_action_info_set_logging, (H, unsigned char)) \
    X(amd_comgr_do_action, (int, H, H, H)) X(amd_comgr_action_data_count, (H, int, size_t *)) \
    X(amd_comgr_action_data_get_data, (H, int, size_t, H *)) X(amd_comgr_get_data, (H, size_t *, char *))
#define X(n, a) static int (*n) a;
COMGR_CALLS(X)
#undef X

static char *comgr_get(H set, int kind, size_t *size) {
    size_t n = 0; H d; *size = 0;
    if (amd_comgr_action_data_count(set, kind, &n) || !n || amd_comgr_action_data_get_data(set, kind, 0, &d)) return NULL;
    amd_comgr_get_data(d, size, NULL);
    char *p = malloc(*size + 1);
    amd_comgr_get_data(d, size, p); p[*size] = 0;
    return p;
}
static char *compile(const char *src, size_t len, size_t *out_size) {
    HMODULE m = LoadLibraryA(COMGR_LIB);
    if (!m) die(COMGR_LIB " not found: " GET_IT);
#define X(n, a) if (!(*(FARPROC *)&n = GetProcAddress(m, #n))) die("driver compiler lacks %s", #n);
    COMGR_CALLS(X)
#undef X
    const char *opt[] = {"-O3", "-std=c++17", "-nogpuinc", "-nogpulib", "-ffast-math", "-fno-gpu-rdc", "-mcode-object-version=5", "-Wno-pass-failed", "-Wno-cuda-compat", "-munsafe-fp-atomics"};
    const char *none[] = {""};
    H src_d, in, rel, exe, act;
    amd_comgr_create_data(1, &src_d); amd_comgr_set_data(src_d, len, src); amd_comgr_set_data_name(src_d, "kernels.hip");
    amd_comgr_create_data_set(&in); amd_comgr_data_set_add(in, src_d);
    amd_comgr_create_data_set(&rel); amd_comgr_create_data_set(&exe);
    amd_comgr_create_action_info(&act); amd_comgr_action_info_set_logging(act, 1);
    amd_comgr_action_info_set_language(act, 3); amd_comgr_action_info_set_isa_name(act, "amdgcn-amd-amdhsa--gfx1201");
    amd_comgr_action_info_set_option_list(act, opt, sizeof opt / sizeof *opt);
    int e = amd_comgr_do_action(0xD, act, in, rel);
    size_t ls; char *log = comgr_get(rel, 5, &ls);
    if (log && ls > 1) fprintf(stderr, "%s\n", log);
    free(log);
    if (e) die("kernels do not compile (%d)", e);
    amd_comgr_action_info_set_option_list(act, none, 0);
    e = amd_comgr_do_action(7, act, rel, exe);
    if (e) { log = comgr_get(exe, 5, &ls); die("kernels do not link (%d): %s", e, log ? log : ""); }
    char *co = comgr_get(exe, 8, out_size);
    if (!co) die("the driver compiler returned nothing");
    return co;
}

static char *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); *size = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    char *p = malloc(*size + 1); *size = fread(p, 1, *size, f); p[*size] = 0; fclose(f);
    return p;
}

// the kernel file, preceded by args.h from the same folder if there is one
static char *read_source(const char *path, size_t *len) {
    char dir[512]; snprintf(dir, sizeof dir - 16, "%s", path);
    char *slash = strrchr(dir, '/'); if (!slash) slash = strrchr(dir, '\\');
    strcpy(slash ? slash + 1 : dir, "args.h");
    size_t a = 0, b; char *h = read_file(dir, &a), *k = read_file(path, &b);
    if (!k) die("cannot read %s", path);
    char *s = malloc(a + b + 64);
    size_t n = sprintf(s, "#define GPU\n");
    if (h) { memcpy(s + n, h, a); n += a; }
    n += sprintf(s + n, "\n#line 1 \"kernels.hip\"\n");
    memcpy(s + n, k, b + 1); *len = n + b;
    free(h); free(k);
    return s;
}

static int device;
#ifdef _WIN32
static int is_navi48(int i) { (void)i; return 0; }
#else
static int (*hipDeviceGetPCIBusId)(char *, int, int);
static double sysfs(int i, const char *what) {     // a number the kernel driver tells about the card, or -1
    char bus[32] = "", path[128]; if (hipDeviceGetPCIBusId(bus, sizeof bus, i)) return -1;
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/%s", bus, what);
    FILE *f = fopen(path, "r"); double v = -1; if (!f) return -1;
    if (fscanf(f, "%lf", &v) != 1) v = -1;       // reads 0x7550 too
    fclose(f); return v;
}
static int is_navi48(int i) { return sysfs(i, "device") == 0x7550; }        // in a container the name can be missing
#endif

int gpu_open(const char *kernel_file, const char *cache_file) {
    if (!stream) {
#ifdef _WIN32
        _putenv_s("GPU_RESOURCE_CACHE_SIZE", "0");      // give freed memory back to Windows at once, for games
#endif
        HMODULE m = LoadLibraryA(HIP_LIB);
        if (!m) die(HIP_LIB " not found: " GET_IT);
#define X(n, a) if (!(*(FARPROC *)&n = GetProcAddress(m, #n))) die("driver lacks %s", #n);
        HIP_CALLS(X)
#undef X
        *(FARPROC *)&hipGetErrorString = GetProcAddress(m, "hipGetErrorString");
#ifndef _WIN32
        if (!(*(FARPROC *)&hipDeviceGetPCIBusId = GetProcAddress(m, "hipDeviceGetPCIBusId"))) die("driver lacks hipDeviceGetPCIBusId");
#endif
        CHECK(hipInit(0));
        int n, best = -1; size_t mem = 0; CHECK(hipGetDeviceCount(&n));
        for (int i = 0; i < n; i++) {   // the Ryzen's own graphics is a device too: take the big one
            char name[128] = ""; size_t t = 0;
            hipDeviceGetName(name, sizeof name, i); hipDeviceTotalMem(&t, i);
            if ((strstr(name, "9070") || is_navi48(i)) && t > mem) best = i, mem = t;
        }
        if (best < 0) die("no RX 9070 XT found");
        CHECK(hipSetDevice(best)); device = best;
        CHECK(hipStreamCreate(&stream)); CHECK(hipStreamCreate(&aside)); CHECK(hipStreamCreate(&beside));
    }
    size_t len, co_len, c_len;
    char *src = read_source(kernel_file, &len);
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) hash = (hash ^ (uint8_t)src[i]) * 1099511628211ull;
    char *cache = read_file(cache_file, &c_len), *co;
    if (cache && c_len > 8 && *(uint64_t *)cache == hash) co = cache + 8;
    else {
        double t = now_s();
        co = compile(src, len, &co_len);
        fprintf(stderr, "compiled kernels in %.1f s\n", now_s() - t);
        FILE *f = fopen(cache_file, "wb");
        if (f) { fwrite(&hash, 8, 1, f); fwrite(co, 1, co_len, f); fclose(f); }
    }
    if (module) hipModuleUnload(module);
    CHECK(hipModuleLoadData(&module, co));
    free(src);
    return 0;
}
void gpu_close(void) { if (module) hipModuleUnload(module); module = NULL; }

gpu_kernel gpu_find(const char *name) {
    void *k; if (hipModuleGetFunction(&k, module, name)) die("no kernel named %s", name);
    return k;
}
static struct { void *p; int host; size_t n; } held[4096]; static int nheld;       // everything allocated, so that pausing can give it all back
static void *hold(void *p, int host, size_t n) { if (p) { if (nheld == 4096) die("too many allocations"); held[nheld].p = p; held[nheld].n = n; held[nheld++].host = host; } return p; }
void *gpu_alloc(size_t n) { void *p = NULL; return hold(hipMalloc(&p, n) ? NULL : p, 0, n); }
void *gpu_host_alloc(size_t n, void **dev) {
    void *p = NULL;
    if (hipHostMalloc(&p, n, 0x80000000u /* non-coherent: the GPU may cache it within a kernel */)) return NULL;
    if (dev) CHECK(hipHostGetDevicePointer(dev, p, 0));
    return hold(p, 1, n);
}
void gpu_free(void *p) {
    for (int i = 0; i < nheld; i++) if (held[i].p == p) { if (held[i].host) hipHostFree(p); else hipFree(p); held[i] = held[--nheld]; return; }
}
#ifdef _WIN32
void gpu_free_all(void) { while (nheld) gpu_free(held[nheld - 1].p); }
#else
void gpu_free_all(void) {      // Linux takes the memory back a second or two later: wait for it, so that a pause is only over when the card is free
    double was = sysfs(device, "mem_info_vram_used"), mine = 0; for (int i = 0; i < nheld; i++) if (!held[i].host) mine += (double)held[i].n;
    while (nheld) gpu_free(held[nheld - 1].p);
    for (int i = 0; i < 50 && sysfs(device, "mem_info_vram_used") > was - 0.95 * mine; i++) usleep(100000);
}
#endif
void gpu_run2(gpu_kernel k, uint32_t gx, uint32_t gy, uint32_t size, const void *args, size_t n) {
    void *extra[] = {(void *)1, (void *)args, (void *)2, &n, (void *)3};
    if (gx && gy) CHECK(hipModuleLaunchKernel(k, gx, gy, 1, size, 1, 1, 0, stream, NULL, extra));
}
void gpu_run_beside(gpu_kernel k, uint32_t groups, uint32_t size, const void *args, size_t n) {
    void *extra[] = {(void *)1, (void *)args, (void *)2, &n, (void *)3};
    CHECK(hipModuleLaunchKernel(k, groups, 1, 1, size, 1, 1, 0, beside, NULL, extra)); hipStreamQuery(beside);
}
void gpu_run(gpu_kernel k, uint32_t groups, uint32_t size, const void *args, size_t n) { gpu_run2(k, groups, 1, size, args, n); }
void gpu_upload_async(void *d, const void *s, size_t n) { CHECK(hipMemcpyAsync(d, s, n, 1, stream)); }
void gpu_upload(void *d, const void *s, size_t n) { gpu_upload_async(d, s, n); gpu_sync(); }
void gpu_download(void *d, const void *s, size_t n) { CHECK(hipMemcpyAsync(d, s, n, 2, stream)); gpu_sync(); }
void gpu_download_async(void *d, const void *s, size_t n) { CHECK(hipMemcpyAsync(d, s, n, 2, stream)); }
void gpu_aside(void *d, const void *s, size_t n) { CHECK(hipMemcpyAsync(d, s, n, 1, aside)); }
void gpu_aside_wait(void) { CHECK(hipStreamSynchronize(aside)); }
void gpu_copy(void *d, const void *s, size_t n) { CHECK(hipMemcpyAsync(d, s, n, 3, stream)); }
void gpu_zero(void *d, size_t n) { CHECK(hipMemsetAsync(d, 0, n, stream)); }
void gpu_sync(void) { CHECK(hipStreamSynchronize(stream)); }
void gpu_flush(void) { hipStreamQuery(stream); }
gpu_event gpu_event_new(void) { void *e; CHECK(hipEventCreate(&e)); return e; }
void gpu_event_mark(gpu_event e) { CHECK(hipEventRecord(e, stream)); }
void gpu_event_await(gpu_event e) { CHECK(hipStreamWaitEvent(stream, e, 0)); }
void gpu_aside_mark(gpu_event e) { CHECK(hipEventRecord(e, aside)); hipStreamQuery(aside); }
void gpu_aside_await(gpu_event e) { CHECK(hipStreamWaitEvent(aside, e, 0)); }
double gpu_event_ms(gpu_event a, gpu_event b) { float ms = 0; hipEventElapsedTime(&ms, a, b); return ms; }
// GiB of the card in use right now, from the counters Task Manager shows (Linux: from the kernel driver). The driver only knows its own.
double gpu_used_by_others(void) {
#ifndef _WIN32
    double b = sysfs(device, "mem_info_vram_used"); return b > 0 ? b / 1073741824.0 : 4.5;
#else
    PDH_HQUERY q; PDH_HCOUNTER c; double most = 0; DWORD size = 0, n = 0;
    if (PdhOpenQueryA(NULL, 0, &q)) return 4.5;
    if (!PdhAddEnglishCounterA(q, "\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &c) && !PdhCollectQueryData(q) && PdhGetFormattedCounterArrayA(c, PDH_FMT_LARGE, &size, &n, NULL) == PDH_MORE_DATA) {
        PDH_FMT_COUNTERVALUE_ITEM_A *v = malloc(size);
        if (!PdhGetFormattedCounterArrayA(c, PDH_FMT_LARGE, &size, &n, v)) for (DWORD i = 0; i < n; i++) if ((double)v[i].FmtValue.largeValue > most) most = (double)v[i].FmtValue.largeValue;
        free(v);
    }
    PdhCloseQuery(q); return most > 0 ? most / 1073741824.0 : 4.5;
#endif
}
void gpu_memory(size_t *f, size_t *t) { CHECK(hipMemGetInfo(f, t)); }
