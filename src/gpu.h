// The thin layer between C and the graphics card: AMD's driver DLLs (HIP + its compiler), loaded at run time.
// Nothing to install: both DLLs come with the Radeon driver.
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef void *gpu_kernel;
typedef void *gpu_event;

int    gpu_open(const char *kernel_file, const char *cache_file);   // compile (or load the cached) kernels; 0 = ok
void   gpu_close(void);
gpu_kernel gpu_find(const char *name);                  // exits if missing
void  *gpu_alloc(size_t bytes);                         // VRAM, NULL if it does not fit
void   gpu_free(void *p);                                // either kind
void   gpu_free_all(void);
void  *gpu_host_alloc(size_t bytes, void **device_ptr); // page-locked RAM the GPU can read directly
void   gpu_run(gpu_kernel k, uint32_t groups, uint32_t group_size, const void *args, size_t args_size);
void   gpu_run_beside(gpu_kernel k, uint32_t groups, uint32_t group_size, const void *args, size_t args_size);     // on a queue of its own
void   gpu_run2(gpu_kernel k, uint32_t gx, uint32_t gy, uint32_t group_size, const void *args, size_t args_size);
void   gpu_upload(void *dst, const void *src, size_t bytes);         // in order with kernels, returns when copied
void   gpu_upload_async(void *dst, const void *pinned_src, size_t bytes);
void   gpu_download(void *dst, const void *src, size_t bytes);
void   gpu_download_async(void *pinned_dst, const void *src, size_t bytes);
void   gpu_aside(void *dst, const void *pinned_src, size_t bytes);     // to VRAM next to the kernels, in no order with them; done after gpu_aside_wait
void   gpu_aside_wait(void);
void   gpu_copy(void *dst, const void *src, size_t bytes);           // VRAM to VRAM, in order
void   gpu_zero(void *dst, size_t bytes);
void   gpu_sync(void);
void   gpu_flush(void);
gpu_event gpu_event_new(void);
void   gpu_event_mark(gpu_event e);
void   gpu_event_await(gpu_event e);      // later kernels wait until e is reached
void   gpu_aside_mark(gpu_event e);       // the same for the copies beside the kernels
void   gpu_aside_await(gpu_event e);
double gpu_used_by_others(void);          // GiB of VRAM other programs hold
double gpu_event_ms(gpu_event a, gpu_event b);
void   gpu_memory(size_t *free_bytes, size_t *total_bytes);

#define GPU_RUN(k, groups, size, args) gpu_run(k, groups, size, &(args), sizeof(args))
double now_s(void);
void   die(const char *fmt, ...);
