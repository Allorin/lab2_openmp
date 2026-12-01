#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

static bool read_number(const char *text, unsigned long long *number) {
    if (*text < '0' || *text > '9') {
        return false;
    }

    char *end;
    errno = 0;
    *number = strtoull(text, &end, 10);
    return errno != ERANGE && *end == '\0' && *number <= UINT64_MAX;
}

static double uniform(uint64_t index, uint64_t seed) {
    uint64_t value = seed + (index + 1) * 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return (double)(value >> 11) * 0x1p-53;
}

int main(int argc, char *argv[]) {
    unsigned long long samples = 0;
    unsigned long long seed = 42;
    if (argc < 2 || argc > 3 || !read_number(argv[1], &samples)
        || samples == 0 || samples > (1ULL << 63)
        || (argc == 3 && !read_number(argv[2], &seed))) {
        fputs("Usage: task1_pi N [seed], 1 <= N <= 2^63\n", stderr);
        return 1;
    }

    omp_set_dynamic(0);
    unsigned long long hits = 0;
    double start = omp_get_wtime();

    #pragma omp parallel for schedule(static) reduction(+:hits)
    for (unsigned long long i = 0; i < samples; ++i) {
        double x = 2.0 * uniform(2 * i, seed) - 1.0;
        double y = 2.0 * uniform(2 * i + 1, seed) - 1.0;
        if (x * x + y * y <= 1.0) {
            ++hits;
        }
    }

    double seconds = omp_get_wtime() - start;
    double fraction = (double)hits / (double)samples;
    double pi = 4.0 * fraction;
    double error = fabs(pi - acos(-1.0));
    double std_error = 4.0 * sqrt(fraction * (1.0 - fraction) / (double)samples);

    printf("samples=%llu\nhits=%llu\npi=%.15g\n", samples, hits, pi);
    printf("abs_error=%.15g\nstd_error=%.15g\ntime_s=%.15g\n", error, std_error, seconds);
    return 0;
}
