#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct {
    int iterations;
    double max_change;
    double seconds;
} Result;

typedef enum {
    SOURCE_SINE,
    SOURCE_POLY,
    SOURCE_ZERO,
    SOURCE_GRID
} Source;

static int min_int(int a, int b) {
    return a < b ? a : b;
}

static Result solve(double *u, const double *rhs, int n, int block,
                    double tolerance, int limit) {
    int blocks = (n - 2) / block + 1;
    size_t stride = (size_t)n + 1;
    Result result = {0};
    double max_change = 0.0;
    bool done = false;
    double start = omp_get_wtime();

    #pragma omp parallel
    {
        do {
            for (int wave = 0; wave < 2 * blocks - 1; ++wave) {
                int first = wave < blocks ? 0 : wave - blocks + 1;
                int last = min_int(wave, blocks - 1);

                #pragma omp for schedule(static) reduction(max:max_change)
                for (int row = first; row <= last; ++row) {
                    int col = wave - row;
                    int first_i = 1 + row * block;
                    int first_j = 1 + col * block;
                    int end_i = first_i + min_int(block, n - first_i);
                    int end_j = first_j + min_int(block, n - first_j);

                    for (int i = first_i; i < end_i; ++i) {
                        for (int j = first_j; j < end_j; ++j) {
                            size_t k = (size_t)i * stride + j;
                            double next = 0.25 * (u[k - stride] + u[k + stride]
                                                 + u[k - 1] + u[k + 1] - rhs[k]);
                            double change = fabs(next - u[k]);
                            if (change > max_change) {
                                max_change = change;
                            }
                            u[k] = next;
                        }
                    }
                }
            }

            #pragma omp single
            {
                result.max_change = max_change;
                ++result.iterations;
                done = result.iterations == limit
                    || (tolerance > 0.0 && max_change <= tolerance);
                max_change = 0.0;
            }
        } while (!done);
    }

    result.seconds = omp_get_wtime() - start;
    return result;
}

static bool read_int(const char *text, int *value) {
    char *end;
    errno = 0;
    const long number = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || number < INT_MIN || number > INT_MAX) {
        return false;
    }
    *value = (int)number;
    return true;
}

static bool read_double(const char *text, double *value) {
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return end != text && *end == '\0' && errno != ERANGE && isfinite(*value);
}

static bool read_source(const char *text, Source *source) {
    const char *names[] = {"sine", "poly", "zero", "grid"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (strcmp(text, names[i]) == 0) {
            *source = (Source)i;
            return true;
        }
    }
    return false;
}

static bool initialize_grid(double *u, double *rhs, int n, double boundary, Source source) {
    const size_t stride = (size_t)n + 1;
    const double h = 1.0 / n;
    const double h2 = h * h;
    const double pi = acos(-1.0);
    for (size_t k = 0; k < stride * stride; ++k) {
        u[k] = boundary;
    }
    for (int i = 1; i < n; ++i) {
        const double y = i * h;
        for (int j = 1; j < n; ++j) {
            const double x = j * h;
            double f = 0.0;
            if (source == SOURCE_SINE) {
                f = -2.0 * pi * pi * sin(pi * x) * sin(pi * y);
            } else if (source == SOURCE_POLY) {
                f = -2.0 * (x * (1.0 - x) + y * (1.0 - y));
            } else if (source == SOURCE_GRID && (scanf("%lf", &f) != 1 || !isfinite(f))) {
                return false;
            }
            rhs[(size_t)i * stride + j] = h2 * f;
        }
    }
    return true;
}

static bool solution_errors(const double *u, const double *rhs, int n, double boundary,
                            Source source, double *residual, double *exact_error) {
    const size_t stride = (size_t)n + 1;
    const double h = 1.0 / n;
    const double h2 = h * h;
    const double pi = acos(-1.0);
    *residual = 0.0;
    *exact_error = 0.0;
    for (int i = 1; i < n; ++i) {
        const double y = i * h;
        for (int j = 1; j < n; ++j) {
            const double x = j * h;
            const size_t k = (size_t)i * stride + j;
            const double defect = (u[k - stride] + u[k + stride]
                                  + u[k - 1] + u[k + 1] - 4.0 * u[k] - rhs[k]) / h2;
            if (!isfinite(defect)) {
                return false;
            }
            *residual = fmax(*residual, fabs(defect));
            double exact = boundary;
            if (source == SOURCE_SINE) {
                exact += sin(pi * x) * sin(pi * y);
            } else if (source == SOURCE_POLY) {
                exact += x * (1.0 - x) * y * (1.0 - y);
            }
            *exact_error = fmax(*exact_error, fabs(u[k] - exact));
        }
    }
    return true;
}

static bool write_field(const char *path, const double *u, size_t stride) {
    FILE *file = fopen(path, "w");
    if (file == NULL) {
        return false;
    }
    for (size_t i = 0; i < stride && !ferror(file); ++i) {
        for (size_t j = 0; j < stride; ++j) {
            fprintf(file, j == 0 ? "%.17g" : ",%.17g", u[i * stride + j]);
        }
        fputc('\n', file);
    }
    const bool written = !ferror(file);
    const int closed = fclose(file);
    return written && closed == 0;
}

int main(int argc, char *argv[]) {
    if (argc < 7 || argc > 8) {
        fputs("Usage: task3_dirichlet n block c tolerance max_iterations sine|poly|zero|grid [field.csv]\n",
              stderr);
        return 1;
    }

    int n, block, limit;
    double boundary, tolerance;
    Source source;
    if (!read_int(argv[1], &n) || !read_int(argv[2], &block)
        || !read_double(argv[3], &boundary) || !read_double(argv[4], &tolerance)
        || !read_int(argv[5], &limit) || !read_source(argv[6], &source)
        || n < 2 || n > INT_MAX / 2 || block < 1 || tolerance < 0.0 || limit < 1) {
        fputs("invalid grid, tolerance, iteration limit or source\n", stderr);
        return 1;
    }

    const size_t stride = (size_t)n + 1;
    if (stride > SIZE_MAX / sizeof(double) / stride) {
        fputs("grid is too large\n", stderr);
        return 1;
    }
    double *u = malloc(stride * stride * sizeof(*u));
    double *rhs = malloc(stride * stride * sizeof(*rhs));
    const char *error = NULL;
    int status = 1;

    omp_set_dynamic(0);
    if (u == NULL || rhs == NULL) {
        error = "could not allocate the grid";
    } else if (!initialize_grid(u, rhs, n, boundary, source)) {
        error = "expected a finite source value for every interior node";
    } else {
        Result result = solve(u, rhs, n, block, tolerance, limit);
        double residual, exact_error;
        if (!solution_errors(u, rhs, n, boundary, source, &residual, &exact_error)) {
            error = "non-finite numerical solution";
        } else if (argc == 8 && !write_field(argv[7], u, stride)) {
            error = "could not write the temperature field";
        } else {
            bool converged = tolerance > 0.0 && result.max_change <= tolerance;
            const char *state = "limit";
            if (tolerance == 0.0) {
                state = "fixed";
            } else if (converged) {
                state = "converged";
            }

            printf("iterations=%d\nstatus=%s\nmax_change=%.15g\nmax_residual=%.15g\n",
                   result.iterations, state, result.max_change, residual);
            printf("center=%.15g\ntime_s=%.15g\n", u[(size_t)(n / 2) * stride + n / 2], result.seconds);
            if (source != SOURCE_GRID) {
                printf("max_exact_error=%.15g\n", exact_error);
            }
            status = tolerance == 0.0 || converged ? 0 : 2;
        }
    }
    if (error != NULL) {
        fprintf(stderr, "%s\n", error);
    }
    free(rhs);
    free(u);
    return status;
}
