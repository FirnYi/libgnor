#ifndef _LIBNVMF_LOG_
#define _LIBNVMF_LOG_

#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <sys/time.h>

#define log_impl(tag, fmt, args...)                                                                \
    do {                                                                                           \
        struct timeval _tv;                                                                        \
        time_t _t;                                                                                 \
        struct tm _tm;                                                                             \
        char _ts[96];                                                                              \
        char _name[17] = {0};                                                                      \
        if (gettimeofday(&_tv, NULL) == 0) {                                                       \
            _t = _tv.tv_sec;                                                                       \
            localtime_r(&_t, &_tm);                                                                \
            snprintf(_ts, sizeof(_ts), "[%04d-%02d-%02d %02d:%02d:%02d.%03ld]",                    \
                     _tm.tm_year + 1900, _tm.tm_mon + 1, _tm.tm_mday, _tm.tm_hour, _tm.tm_min,     \
                     _tm.tm_sec, (long)(_tv.tv_usec / 1000));                                      \
        } else {                                                                                   \
            snprintf(_ts, sizeof(_ts), "[----:--:-- --:--:--.---]");                                \
        }                                                                                          \
        pthread_getname_np(pthread_self(), _name, sizeof(_name) - 1);                              \
        fprintf(stdout, "%16s %s[%s]%s %d " fmt, _name, _ts, tag, __func__, __LINE__, ##args);      \
    } while (0)

#define log_error(fmt, args...) log_impl("ERROR", fmt, ##args)
#define log_info(fmt, args...) log_impl("INFO", fmt, ##args)
#define log_warn(fmt, args...) log_impl("WARN", fmt, ##args)

#ifdef DEBUG
#define log_debug(fmt, args...) log_impl("debug", fmt, ##args)

#define log_trace() log_impl("trace", "\n")
#else
#define log_debug(fmt, args...)                                                                    \
    do {                                                                                           \
    } while (0)

#define log_trace()                                                                                \
    do {                                                                                           \
    } while (0)
#endif

#endif /* _LIBNVMF_LOG_ */
