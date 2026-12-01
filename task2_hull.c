#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef uint32_t Index;

typedef struct {
    double x;
    double y;
} Point;

typedef struct {
    Index *items;
    size_t size;
} Chain;

typedef struct {
    Chain lower;
    Chain upper;
} Hull;

typedef struct {
    char *text;
    size_t capacity;
} Token;

typedef struct {
    uint64_t significand;
    int exponent;
    bool negative;
} BinaryNumber;

typedef struct {
    long double min_x;
    long double min_y;
    long double span;
    long double x_margin;
    long double y_margin;
} Projection;

enum { TASK_SIZE = 32768, WORD_COUNT = 132 };

static bool read_token(Token *token) {
    int ch;
    do {
        ch = getchar();
    } while (isspace(ch));
    if (ch == EOF) {
        return false;
    }

    size_t length = 0;
    while (ch != EOF && !isspace(ch)) {
        if (ch == '\0') {
            return false;
        }
        if (length + 1 >= token->capacity) {
            if (token->capacity > SIZE_MAX / 2) {
                return false;
            }
            size_t capacity = token->capacity == 0 ? 64 : 2 * token->capacity;
            char *text = realloc(token->text, capacity);
            if (text == NULL) {
                return false;
            }
            token->text = text;
            token->capacity = capacity;
        }
        token->text[length++] = (char)ch;
        ch = getchar();
    }
    token->text[length] = '\0';
    return !ferror(stdin);
}

static bool read_count(Token *token, Index *count) {
    if (!read_token(token)) {
        return false;
    }
    const char *text = token->text;
    if (*text == '+') {
        ++text;
    }
    if (*text < '0' || *text > '9') {
        return false;
    }
    char *end;
    errno = 0;
    const uintmax_t number = strtoumax(text, &end, 10);
    if (*end != '\0' || errno == ERANGE || number == 0 || number > 100000000) {
        return false;
    }
    *count = (Index)number;
    return true;
}

static bool read_coordinate(Token *token, double *value) {
    if (!read_token(token)) {
        return false;
    }
    const char *text = token->text;
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return end != text && *end == '\0' && isfinite(*value)
        && (errno != ERANGE || *value != 0.0);
}

static BinaryNumber binary_number(double value) {
    _Static_assert(sizeof(double) == sizeof(uint64_t) && FLT_RADIX == 2
                   && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
                   "IEEE 754 binary64 is required");
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const int biased = (int)((bits >> 52) & 2047);
    const uint64_t fraction = bits & ((UINT64_C(1) << 52) - 1);
    return (BinaryNumber){biased == 0 ? fraction : fraction | (UINT64_C(1) << 52),
                          biased == 0 ? -1074 : biased - 1075, (bits >> 63) != 0};
}

static void add_words(uint32_t *words, int index, uint64_t value) {
    while (value != 0) {
        value += words[index];
        words[index++] = (uint32_t)value;
        value >>= 32;
    }
}

static void add_product(uint32_t *positive, uint32_t *negative, BinaryNumber a,
                        BinaryNumber b, bool subtract) {
    uint32_t *words = ((a.negative != b.negative) != subtract) ? negative : positive;
    const int shift = a.exponent + b.exponent + 2148;
    for (int i = 0; i < 2; ++i) {
        const uint64_t first = (uint32_t)(a.significand >> (32 * i));
        for (int j = 0; j < 2; ++j) {
            const uint64_t second = (uint32_t)(b.significand >> (32 * j));
            const uint64_t product = first * second;
            const int index = shift / 32 + i + j;
            const int offset = shift % 32;
            add_words(words, index, (uint64_t)(uint32_t)product << offset);
            add_words(words, index + 1, (product >> 32) << offset);
        }
    }
}

static int exact_turn(Point a, Point b, Point c) {
    const BinaryNumber ax = binary_number(a.x), ay = binary_number(a.y);
    const BinaryNumber bx = binary_number(b.x), by = binary_number(b.y);
    const BinaryNumber cx = binary_number(c.x), cy = binary_number(c.y);
    uint32_t positive[WORD_COUNT] = {0};
    uint32_t negative[WORD_COUNT] = {0};
    add_product(positive, negative, ax, by, false);
    add_product(positive, negative, bx, cy, false);
    add_product(positive, negative, cx, ay, false);
    add_product(positive, negative, ax, cy, true);
    add_product(positive, negative, ay, bx, true);
    add_product(positive, negative, by, cx, true);
    for (int i = WORD_COUNT - 1; i >= 0; --i) {
        if (positive[i] != negative[i]) {
            return positive[i] > negative[i] ? 1 : -1;
        }
    }
    return 0;
}

static int compare(double a, double b) {
    return (a > b) - (a < b);
}

static int turn(Point a, Point b, Point c) {
    if (a.x == b.x) {
        return compare(a.y, b.y) * compare(c.x, a.x);
    }
    if (a.y == b.y) {
        return compare(b.x, a.x) * compare(c.y, a.y);
    }
    const long double left = ((long double)b.x - a.x) * ((long double)c.y - a.y);
    const long double right = ((long double)b.y - a.y) * ((long double)c.x - a.x);
    const long double det = left - right;
    const long double bound = 8 * LDBL_EPSILON * (fabsl(left) + fabsl(right)) + LDBL_MIN;
    if (isfinite(bound) && fabsl(det) > bound) {
        return det > 0.0L ? 1 : -1;
    }
    return exact_turn(a, b, c);
}

static int compare_points(const void *first, const void *second) {
    const Point *a = first;
    const Point *b = second;
    const int x = compare(a->x, b->x);
    return x != 0 ? x : compare(a->y, b->y);
}

static void merge_points(Point *points, Index begin, Index middle, Index end) {
    const size_t left_size = (size_t)(middle - begin);
    Point *left = malloc(left_size * sizeof(*left));
    if (left == NULL) {
        qsort(points + begin, end - begin, sizeof(*points), compare_points);
        return;
    }
    memcpy(left, points + begin, left_size * sizeof(*left));
    size_t i = 0;
    Index j = middle;
    Index k = begin;
    while (i < left_size && j < end) {
        if (compare_points(&left[i], &points[j]) <= 0) {
            points[k++] = left[i++];
        } else {
            points[k++] = points[j++];
        }
    }
    if (i < left_size) {
        memcpy(points + k, left + i, (left_size - i) * sizeof(*left));
    }
    free(left);
}

static void sort_points(Point *points, Index begin, Index end) {
    if (end - begin <= TASK_SIZE || omp_get_num_threads() == 1) {
        qsort(points + begin, end - begin, sizeof(*points), compare_points);
        return;
    }
    const Index middle = begin + (end - begin) / 2;
    #pragma omp task firstprivate(points, begin, middle)
    sort_points(points, begin, middle);
    #pragma omp task firstprivate(points, middle, end)
    sort_points(points, middle, end);
    #pragma omp taskwait
    merge_points(points, begin, middle, end);
}

static Index unique_points(Point *points, Index count) {
    Index unique = 1;
    for (Index i = 1; i < count; ++i) {
        if (compare_points(&points[unique - 1], &points[i]) != 0) {
            points[unique++] = points[i];
        }
    }
    return unique;
}

static void append_point(const Point *points, Chain *chain, Index index, int direction) {
    while (chain->size >= 2
           && direction * turn(points[chain->items[chain->size - 2]],
                               points[chain->items[chain->size - 1]], points[index]) <= 0) {
        --chain->size;
    }
    chain->items[chain->size++] = index;
}

static Chain merge_chains(const Point *points, Chain left, Chain right, int direction) {
    size_t i = left.size - 1;
    size_t j = 0;
    bool moved;
    do {
        moved = false;
        while (i > 0 && direction * turn(points[left.items[i - 1]], points[left.items[i]],
                                         points[right.items[j]]) <= 0) {
            --i;
            moved = true;
        }
        while (j + 1 < right.size
               && direction * turn(points[left.items[i]], points[right.items[j]],
                                   points[right.items[j + 1]]) <= 0) {
            ++j;
            moved = true;
        }
    } while (moved);

    const size_t suffix = right.size - j;
    Chain result = {malloc((i + 1 + suffix) * sizeof(Index)), i + 1 + suffix};
    if (result.items != NULL) {
        memcpy(result.items, left.items, (i + 1) * sizeof(Index));
        memcpy(result.items + i + 1, right.items + j, suffix * sizeof(Index));
    }
    return result;
}

static void free_hull(Hull hull) {
    free(hull.lower.items);
    free(hull.upper.items);
}

static Hull build_hull(const Point *points, Index begin, Index end) {
    const Index size = end - begin;
    Hull hull = {0};
    if (size <= 64) {
        hull.lower.items = malloc((size_t)size * sizeof(Index));
        hull.upper.items = malloc((size_t)size * sizeof(Index));
        if (hull.lower.items == NULL || hull.upper.items == NULL) {
            free_hull(hull);
            return (Hull){0};
        }
        for (Index k = begin; k < end; ++k) {
            append_point(points, &hull.lower, k, 1);
            append_point(points, &hull.upper, k, -1);
        }
        return hull;
    }

    const Index middle = begin + size / 2;
    Hull left, right;
    if (size > TASK_SIZE && omp_get_num_threads() > 1) {
        #pragma omp task shared(left) firstprivate(points, begin, middle)
        left = build_hull(points, begin, middle);
        #pragma omp task shared(right) firstprivate(points, middle, end)
        right = build_hull(points, middle, end);
        #pragma omp taskwait
    } else {
        left = build_hull(points, begin, middle);
        right = build_hull(points, middle, end);
    }
    if (left.lower.items != NULL && right.lower.items != NULL) {
        hull.lower = merge_chains(points, left.lower, right.lower, 1);
        if (hull.lower.items != NULL) {
            hull.upper = merge_chains(points, left.upper, right.upper, -1);
        }
    }
    free_hull(left);
    free_hull(right);
    if (hull.upper.items == NULL) {
        free_hull(hull);
        return (Hull){0};
    }
    return hull;
}

static size_t vertex_count(Hull hull) {
    return hull.lower.size + (hull.upper.size > 2 ? hull.upper.size - 2 : 0);
}

static Index vertex_at(Hull hull, size_t i) {
    if (i < hull.lower.size) {
        return hull.lower.items[i];
    }
    return hull.upper.items[hull.upper.size - 2 - (i - hull.lower.size)];
}

static Projection project_points(const Point *points, Index count) {
    double min_y = points[0].y;
    double max_y = min_y;
    for (Index i = 1; i < count; ++i) {
        if (points[i].y < min_y) {
            min_y = points[i].y;
        }
        if (points[i].y > max_y) {
            max_y = points[i].y;
        }
    }
    const long double width = (long double)points[count - 1].x - points[0].x;
    const long double height = (long double)max_y - min_y;
    const long double span = fmaxl(width, height);
    const long double x_margin = span == 0 ? 360 : 360 - 305 * (width / span);
    const long double y_margin = span == 0 ? 385 : 385 + 305 * (height / span);
    return (Projection){points[0].x, min_y, span, x_margin, y_margin};
}

static long double screen_x(Projection p, Point point) {
    return p.x_margin + (p.span == 0 ? 0 : 610 * ((point.x - p.min_x) / p.span));
}

static long double screen_y(Projection p, Point point) {
    return p.y_margin - (p.span == 0 ? 0 : 610 * ((point.y - p.min_y) / p.span));
}

static bool write_svg(const char *path, const Point *points, Index count, Hull hull) {
    FILE *file = fopen(path, "w");
    if (file == NULL) {
        return false;
    }
    const Projection p = project_points(points, count);
    const size_t shown = count < 20000 ? count : 20000;
    const size_t vertices = vertex_count(hull);
    fputs("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"720\" height=\"740\" viewBox=\"0 0 720 740\">\n"
          "<rect width=\"720\" height=\"740\" fill=\"white\"/>\n"
          "<text x=\"32\" y=\"42\" fill=\"#172c40\" font-family=\"sans-serif\" font-size=\"25\">Convex hull</text>\n"
          "<g fill=\"#8da6ba\" fill-opacity=\"0.7\">\n", file);
    for (size_t i = 0; i < shown; ++i) {
        const Point point = points[(uint64_t)i * count / shown];
        fprintf(file, "<circle cx=\"%.3Lf\" cy=\"%.3Lf\" r=\"2\"/>\n", screen_x(p, point), screen_y(p, point));
    }
    fputs("</g>\n<polyline fill=\"none\" stroke=\"#007a72\" stroke-width=\"2.5\" points=\"", file);
    for (size_t i = 0; i < vertices; ++i) {
        const Point point = points[vertex_at(hull, i)];
        fprintf(file, "%.3Lf,%.3Lf ", screen_x(p, point), screen_y(p, point));
    }
    if (vertices > 2) {
        const Point first = points[vertex_at(hull, 0)];
        fprintf(file, "%.3Lf,%.3Lf", screen_x(p, first), screen_y(p, first));
    }
    fputs("\"/>\n<g fill=\"#007a72\">\n", file);
    for (size_t i = 0; i < vertices; ++i) {
        const Point point = points[vertex_at(hull, i)];
        fprintf(file, "<circle cx=\"%.3Lf\" cy=\"%.3Lf\" r=\"4\"/>\n", screen_x(p, point), screen_y(p, point));
    }
    fprintf(file, "</g>\n<text x=\"32\" y=\"712\" fill=\"#344e62\" font-family=\"sans-serif\" font-size=\"16\">"
            "%zu/%" PRIu32 " unique points shown. Hull vertices: %zu</text>\n</svg>\n", shown, count, vertices);
    const bool written = !ferror(file);
    const int closed = fclose(file);
    return written && closed == 0;
}

static bool write_vertices(const Point *points, Hull hull) {
    static char buffer[1 << 20];
    setvbuf(stdout, buffer, _IOFBF, sizeof(buffer));
    const size_t count = vertex_count(hull);
    if (printf("%zu\n", count) < 0) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const Point point = points[vertex_at(hull, i)];
        if (printf("%.17g %.17g\n", point.x, point.y) < 0) {
            return false;
        }
    }
    return fflush(stdout) == 0;
}

int main(int argc, char *argv[]) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--svg") != 0)) {
        fputs("Usage: task2_hull [--svg output.svg] < points.txt\n", stderr);
        return 1;
    }

    static char input_buffer[1 << 20];
    setvbuf(stdin, input_buffer, _IOFBF, sizeof(input_buffer));
    Token token = {0};
    Index count;
    if (!read_count(&token, &count)) {
        free(token.text);
        fputs("expected 1 <= N <= 100000000\n", stderr);
        return 1;
    }
    Point *points = malloc((size_t)count * sizeof(*points));
    if (points == NULL) {
        free(token.text);
        fputs("could not allocate points\n", stderr);
        return 1;
    }
    for (Index i = 0; i < count; ++i) {
        if (!read_coordinate(&token, &points[i].x) || !read_coordinate(&token, &points[i].y)) {
            free(token.text);
            free(points);
            fputs("expected N pairs of finite coordinates\n", stderr);
            return 1;
        }
    }
    free(token.text);

    omp_set_dynamic(0);
    Hull hull = {0};
    double prep_seconds = 0.0;
    const double started = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        {
            sort_points(points, 0, count);
            count = unique_points(points, count);
            prep_seconds = omp_get_wtime() - started;
            hull = build_hull(points, 0, count);
        }
    }
    const double seconds = omp_get_wtime() - started;
    const char *error = NULL;
    if (hull.lower.items == NULL) {
        error = "could not allocate hull chains";
    } else if (argc == 3 && !write_svg(argv[2], points, count, hull)) {
        error = "could not write the SVG";
    } else if (!write_vertices(points, hull)) {
        error = "could not write hull vertices";
    } else {
        fprintf(stderr, "sort_unique_time_s=%.15g\ntime_s=%.15g\n", prep_seconds, seconds);
    }
    free_hull(hull);
    free(points);
    if (error != NULL) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    return 0;
}
