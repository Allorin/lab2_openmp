#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static const uint64_t mcg_factor = UINT64_C(302875106592253);
static const uint64_t mcg_mask = (UINT64_C(1) << 59) - 1;
static const uint64_t chunk_size = 16384;

typedef struct {
    uint64_t index;
    uint64_t bits[2];
} Sobol;

typedef struct {
    double spot;
    double spread;
} Stock;

typedef struct {
    double price;
    double seconds;
} Estimate;

static uint64_t directions[64][2];

static double maximum(double a, double b) {
    return a < b ? b : a;
}

static uint64_t power_mcg(uint64_t exponent) {
    uint64_t result = 1;
    uint64_t factor = mcg_factor;
    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            result = (result * factor) & mcg_mask;
        }
        factor = (factor * factor) & mcg_mask;
        exponent >>= 1;
    }
    return result;
}

static double open_unit(uint64_t binary_fraction) {
    return ((double)(binary_fraction >> 12) + 0.5) * 0x1p-52;
}

static double next_mcg(uint64_t *state) {
    const double result = open_unit(*state << 5);
    *state = (mcg_factor * *state) & mcg_mask;
    return result;
}

static void make_directions(void) {
    directions[0][0] = UINT64_C(1) << 63;
    directions[0][1] = directions[0][0];
    for (int i = 1; i < 64; ++i) {
        const uint64_t previous = directions[i - 1][1];
        directions[i][0] = UINT64_C(1) << (63 - i);
        directions[i][1] = previous ^ (previous >> 1);
    }
}

static void shift_sobol(Sobol *sequence, int bit, bool two_assets) {
    sequence->bits[0] ^= directions[bit][0];
    if (two_assets) {
        sequence->bits[1] ^= directions[bit][1];
    }
}

static Sobol start_sobol(uint64_t start, bool two_assets) {
    Sobol sequence = {start, {0, 0}};
    uint64_t gray = start ^ (start >> 1);
    for (int bit = 0; gray != 0; ++bit, gray >>= 1) {
        if ((gray & 1) != 0) {
            shift_sobol(&sequence, bit, two_assets);
        }
    }
    return sequence;
}

static void advance_sobol(Sobol *sequence, bool two_assets) {
    uint64_t rest = ++sequence->index;
    int bit = 0;
    while ((rest & 1) == 0) {
        rest >>= 1;
        ++bit;
    }
    shift_sobol(sequence, bit, two_assets);
}

static double polynomial(const double *coefficients, size_t size, double x) {
    double value = coefficients[0];
    for (size_t i = 1; i < size; ++i) {
        value = value * x + coefficients[i];
    }
    return value;
}

static double normal_quantile(double p) {
    static const double a[] = {-39.69683028665376, 220.9460984245205,
        -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239};
    static const double b[] = {-54.47609879822406, 161.5858368580409,
        -155.6989798598866, 66.80131188771972, -13.28068155288572, 1.0};
    static const double c[] = {-0.007784894002430293, -0.3223964580411365,
        -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783};
    static const double d[] = {0.007784695709041462, 0.3224671290700398,
        2.445134137142996, 3.754408661907416, 1.0};

    const double tail = 0.02425;
    if (p < tail || p > 1.0 - tail) {
        const bool upper = p > 0.5;
        const double q = sqrt(-2.0 * (upper ? log1p(-p) : log(p)));
        const double z = polynomial(c, sizeof(c) / sizeof(c[0]), q)
                         / polynomial(d, sizeof(d) / sizeof(d[0]), q);
        return upper ? -z : z;
    }
    const double q = p - 0.5;
    const double q2 = q * q;
    return q * polynomial(a, sizeof(a) / sizeof(a[0]), q2)
           / polynomial(b, sizeof(b) / sizeof(b[0]), q2);
}

static double normal_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

static double discounted_price(Stock stock, double z) {
    return stock.spot * exp(stock.spread * (z - 0.5 * stock.spread));
}

static double black_scholes(Stock stock, double strike) {
    if (stock.spread == 0.0) {
        return maximum(stock.spot - strike, 0.0);
    }
    const double log_moneyness = log(stock.spot) - log(strike);
    const double ratio = log_moneyness / stock.spread;
    const double d1 = ratio + 0.5 * stock.spread;
    const double d2 = ratio - 0.5 * stock.spread;
    return maximum(stock.spot * normal_cdf(d1) - strike * normal_cdf(d2), 0.0);
}

static Estimate simulate(uint64_t samples, uint64_t seed, Stock first, Stock second, double strike,
                         bool quasi, bool two_assets) {
    uint64_t blocks = (samples - 1) / chunk_size + 1;
    double total = 0.0;
    double start = omp_get_wtime();

    #pragma omp parallel for schedule(static) reduction(+:total)
    for (uint64_t block = 0; block < blocks; ++block) {
        uint64_t begin = block * chunk_size;
        uint64_t end = samples - begin < chunk_size ? samples : begin + chunk_size;
        double block_sum = 0.0;
        Sobol sequence = {0};
        uint64_t state = 0;
        if (quasi) {
            sequence = start_sobol(begin, two_assets);
        } else {
            uint64_t offset = two_assets ? 2 * begin : begin;
            state = (seed * power_mcg(offset)) & mcg_mask;
        }

        for (uint64_t i = begin; i < end; ++i) {
            double u = quasi ? open_unit(sequence.bits[0]) : next_mcg(&state);
            double price = discounted_price(first, normal_quantile(u));
            if (two_assets) {
                double v = quasi ? open_unit(sequence.bits[1]) : next_mcg(&state);
                double other_price = discounted_price(second, normal_quantile(v));
                price = maximum(price, other_price);
            }
            block_sum += maximum(price - strike, 0.0);
            if (quasi) {
                advance_sobol(&sequence, two_assets);
            }
        }
        total += block_sum;
    }

    return (Estimate){total / (double)samples, omp_get_wtime() - start};
}

static bool simpson(Stock first, Stock second, double strike, int panels, double *price) {
    const double step = 20.0 / panels;
    const double density_factor = 1.0 / sqrt(2.0 * acos(-1.0));
    const size_t count = (size_t)panels + 1;
    double *weights = malloc(3 * count * sizeof(*weights));
    if (weights == NULL) {
        return false;
    }
    double *prices_first = weights + count;
    double *prices_second = prices_first + count;
    for (int i = 0; i <= panels; ++i) {
        const double z = -10.0 + i * step;
        const int coefficient = i == 0 || i == panels ? 1 : i % 2 == 0 ? 2 : 4;
        weights[i] = coefficient * (step / 3.0) * density_factor * exp(-0.5 * z * z);
        prices_first[i] = discounted_price(first, z);
        prices_second[i] = discounted_price(second, z);
    }
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total)
    for (int i = 0; i <= panels; ++i) {
        double row = 0.0;
        for (int j = 0; j <= panels; ++j) {
            const double payoff = maximum(maximum(prices_first[i], prices_second[j]) - strike, 0.0);
            row += weights[j] * payoff;
        }
        total += weights[i] * row;
    }
    free(weights);
    *price = total;
    return true;
}

static bool read_uint(const char *text, uint64_t *value) {
    if (*text < '0' || *text > '9') {
        return false;
    }
    char *end;
    errno = 0;
    const uintmax_t number = strtoumax(text, &end, 10);
    if (errno == ERANGE || *end != '\0' || number > UINT64_MAX) {
        return false;
    }
    *value = (uint64_t)number;
    return true;
}

static bool read_double(const char *text, double *value) {
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return end != text && *end == '\0' && errno != ERANGE && isfinite(*value);
}

int main(int argc, char *argv[]) {
    bool multi = argc > 1 && strcmp(argv[1], "multi") == 0;
    int required = multi ? 11 : 7;
    if (argc != required && argc != required + 1) {
        fputs("Usage: task4_option N S K r sigma T [odd_seed]\n"
              "       task4_option multi N S1 S2 K r sigma1 sigma2 T panels [odd_seed]\n", stderr);
        return 1;
    }

    uint64_t samples, panels = 0, seed = 7777777;
    double first_spot, second_spot, strike, rate, first_volatility, second_volatility, maturity;
    int arg = multi ? 2 : 1;
    if (!read_uint(argv[arg++], &samples)
        || !read_double(argv[arg++], &first_spot)
        || (multi && !read_double(argv[arg++], &second_spot))
        || !read_double(argv[arg++], &strike)
        || !read_double(argv[arg++], &rate)
        || !read_double(argv[arg++], &first_volatility)
        || (multi && !read_double(argv[arg++], &second_volatility))
        || !read_double(argv[arg++], &maturity)
        || (multi && !read_uint(argv[arg++], &panels))
        || (arg < argc && !read_uint(argv[arg], &seed))) {
        fputs("invalid sample count, seed or model parameter\n", stderr);
        return 1;
    }
    if (!multi) {
        second_spot = first_spot;
        second_volatility = first_volatility;
    }
    if (samples == 0 || samples > (UINT64_C(1) << 52) || seed > mcg_mask || (seed & 1) == 0
        || first_spot <= 0.0 || second_spot <= 0.0 || strike <= 0.0
        || first_volatility < 0.0 || second_volatility < 0.0 || maturity < 0.0
        || (multi && (panels < 2 || panels > 8192 || panels % 2 != 0))) {
        fputs("invalid sample count, seed, model parameter or Simpson panel count\n", stderr);
        return 1;
    }

    const double root_time = sqrt(maturity);
    const Stock first = {first_spot, first_volatility * root_time};
    const Stock second = {second_spot, second_volatility * root_time};
    const double discounted_strike = strike * exp(-rate * maturity);
    if (!isfinite(discounted_strike) || discounted_strike <= 0.0
        || !isfinite(first.spread) || !isfinite(second.spread)) {
        fputs("discounted strike or volatility cannot be represented\n", stderr);
        return 1;
    }

    omp_set_dynamic(0);
    make_directions();
    printf("samples=%" PRIu64 "\n", samples);
    double reference;
    if (multi) {
        double coarse;
        const double started = omp_get_wtime();
        if (!simpson(first, second, discounted_strike, (int)panels, &coarse)
            || !simpson(first, second, discounted_strike, 2 * (int)panels, &reference)) {
            fputs("could not allocate Simpson quadrature arrays\n", stderr);
            return 1;
        }
        const double seconds = omp_get_wtime() - started;
        printf("simpson=%.15g\nsimpson_fine=%.15g\nsimpson_abs_difference=%.15g\nsimpson_time_s=%.15g\n",
               coarse, reference, fabs(coarse - reference), seconds);
    } else {
        reference = black_scholes(first, discounted_strike);
        printf("black_scholes=%.15g\n", reference);
    }

    const Estimate pseudo = simulate(samples, seed, first, second, discounted_strike, false, multi);
    const Estimate quasi = simulate(samples, seed, first, second, discounted_strike, true, multi);
    if (!isfinite(reference) || !isfinite(pseudo.price) || !isfinite(quasi.price)) {
        fputs("option price cannot be represented\n", stderr);
        return 1;
    }
    printf("mcg59=%.15g\nsobol=%.15g\nmcg59_abs_error=%.15g\nsobol_abs_error=%.15g\n"
           "mcg59_time_s=%.15g\nsobol_time_s=%.15g\n",
           pseudo.price, quasi.price, fabs(pseudo.price - reference), fabs(quasi.price - reference),
           pseudo.seconds, quasi.seconds);
    return 0;
}
