// The operating system. On Windows this is just windows.h. On Linux it gives the few Windows names this program uses
// (locks, threads, clock) the same meaning on top of pthreads, so that the rest of the source stays the same for both.
#pragma once
#ifdef _WIN32
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef int32_t LONG;                   // 32 bits, as on Windows
typedef void *HANDLE;
#define InterlockedIncrement(p) __atomic_add_fetch(p, 1, __ATOMIC_SEQ_CST)
#define InterlockedDecrement(p) __atomic_sub_fetch(p, 1, __ATOMIC_SEQ_CST)
#define _strdup strdup

typedef pthread_mutex_t CRITICAL_SECTION, SRWLOCK;
typedef pthread_cond_t CONDITION_VARIABLE;
#define INFINITE 0xFFFFFFFFu
#define InitializeCriticalSection(l) pthread_mutex_init(l, NULL)
#define EnterCriticalSection(l) pthread_mutex_lock(l)
#define LeaveCriticalSection(l) pthread_mutex_unlock(l)
#define InitializeSRWLock(l) pthread_mutex_init(l, NULL)
#define AcquireSRWLockExclusive(l) pthread_mutex_lock(l)
#define ReleaseSRWLockExclusive(l) pthread_mutex_unlock(l)
#define InitializeConditionVariable(c) pthread_cond_init(c, NULL)
#define WakeConditionVariable(c) pthread_cond_signal(c)
#define WakeAllConditionVariable(c) pthread_cond_broadcast(c)
#define SleepConditionVariableCS(c, l, ms) os_sleep_on(c, l, ms)
#define SleepConditionVariableSRW(c, l, ms, flags) os_sleep_on(c, l, ms)
void os_sleep_on(pthread_cond_t *c, pthread_mutex_t *l, uint32_t ms);

#define __stdcall
#define _beginthreadex(security, stack, fn, arg, flags, id) os_thread(fn, arg)
#define CloseHandle(t) pthread_detach((pthread_t)(t))
#define WaitForSingleObject(t, ms) pthread_join((pthread_t)(t), NULL)
uintptr_t os_thread(unsigned (*fn)(void *), void *arg);         // 0 = failed

typedef union { int64_t QuadPart; } LARGE_INTEGER;
void QueryPerformanceFrequency(LARGE_INTEGER *f);
void QueryPerformanceCounter(LARGE_INTEGER *t);

// A pool of threads that may wait for the disk.
void os_task(void (*fn)(void *), void *arg);                    // some time soon, on another thread
void os_together(void (*fn)(void *), void *arg, int helpers);   // here and on up to `helpers` others; returns when all are done

const void *os_map(const char *path, uint64_t *size);           // a whole file, read only; NULL = failed
void os_unmap(const void *p, uint64_t size);
#endif
