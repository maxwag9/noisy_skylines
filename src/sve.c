#include <arm_sve.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#define OP_INPUT_X 0u
#define OP_INPUT_Z 1u
#define OP_CONSTANT 2u
#define OP_ADD 3u
#define OP_SUB 4u
#define OP_MUL 5u
#define OP_DIV 6u
#define OP_FBM 7u
#define OP_RIDGE 8u
#define OP_ABS 9u

#define NOISE_SCALE_F32 1.41421356237309504880f
#define NOISE_SCALE_F64 1.41421356237309504880168872420969808
#define DIAGONAL_F32 0.70710678118654752440f
#define DIAGONAL_F64 0.70710678118654752440084436210484904

static const float GRADIENT_X_F32[8] = {
    1.0f, -1.0f, 0.0f, 0.0f,
    DIAGONAL_F32, -DIAGONAL_F32, DIAGONAL_F32, -DIAGONAL_F32
};

static const float GRADIENT_Z_F32[8] = {
    0.0f, 0.0f, 1.0f, -1.0f,
    DIAGONAL_F32, DIAGONAL_F32, -DIAGONAL_F32, -DIAGONAL_F32
};

static const double GRADIENT_X_F64[8] = {
    1.0, -1.0, 0.0, 0.0,
    DIAGONAL_F64, -DIAGONAL_F64, DIAGONAL_F64, -DIAGONAL_F64
};

static const double GRADIENT_Z_F64[8] = {
    0.0, 0.0, 1.0, -1.0,
    DIAGONAL_F64, DIAGONAL_F64, -DIAGONAL_F64, -DIAGONAL_F64
};

typedef struct {
    uint32_t op;
    uint32_t dst;
    uint32_t a;
    uint32_t b;
    uint32_t noise;
    float value_f32;
    double value_f64;
} SveInstruction;

typedef struct {
    int32_t seed;
    size_t octaves;
    double frequency;
    double lacunarity;
    double gain;
} SveNoiseConfig;

static inline uint32_t hash2_u32(uint32_t x, uint32_t z, uint32_t seed) {
    uint32_t h = x * 0x8da6b343u ^ z * 0xd8163841u ^ seed;
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return h;
}

static inline uint32_t hash2_i64_bits(uint64_t x, uint64_t z, uint32_t seed) {
    const uint64_t negative_i32_min = UINT64_MAX - (uint64_t)INT32_MAX;
    const int x_fits = x <= (uint64_t)INT32_MAX || x >= negative_i32_min;
    const int z_fits = z <= (uint64_t)INT32_MAX || z >= negative_i32_min;

    if (x_fits && z_fits) {
        return hash2_u32((uint32_t)x, (uint32_t)z, seed);
    }

    uint64_t h = x * UINT64_C(0x9E3779B185EBCA87)
        ^ z * UINT64_C(0xC2B2AE3D27D4EB4F)
        ^ (uint64_t)seed;

    h ^= h >> 30;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27;
    h *= UINT64_C(0x94D049BB133111EB);
    h ^= h >> 31;

    return (uint32_t)h ^ (uint32_t)(h >> 32);
}

static inline int split_cell(double value, int64_t *cell, double *fraction) {
    if (!__builtin_isfinite(value)) {
        return 0;
    }

    const double floored = __builtin_floor(value);
    const double limit = 0x1p63;

    if (floored < -limit || floored >= limit) {
        return 0;
    }

    *cell = (int64_t)floored;
    *fraction = value - floored;
    return 1;
}

static inline uint32_t hash_cell_corners_i64(int64_t x, int64_t z, int dx, int dz, uint32_t seed) {
    return hash2_i64_bits((uint64_t)x + (uint64_t)dx, (uint64_t)z + (uint64_t)dz, seed) & 7u;
}

static inline uint32_t hash_cell_corners_i32(int32_t x, int32_t z, int dx, int dz, uint32_t seed) {
    return hash2_u32((uint32_t)x + (uint32_t)dx, (uint32_t)z + (uint32_t)dz, seed) & 7u;
}

static inline int32_t saturating_f32_to_i32(float value) {
    if (value >= 2147483648.0f) return INT32_MAX;
    if (value <= -2147483648.0f) return INT32_MIN;
    return (int32_t)value;
}

static inline svfloat32_t fade_f32_sve(svbool_t pg, svfloat32_t t) {
    svfloat32_t t2 = svmul_f32_x(pg, t, t);
    svfloat32_t t3 = svmul_f32_x(pg, t2, t);
    svfloat32_t inner = svadd_f32_x(
        pg,
        svmul_f32_x(
            pg,
            t,
            svsub_f32_x(pg, svmul_n_f32_x(pg, t, 6.0f), svdup_n_f32(15.0f))
        ),
        svdup_n_f32(10.0f)
    );
    return svmul_f32_x(pg, t3, inner);
}

static inline svfloat32_t lerp_f32_sve(svbool_t pg, svfloat32_t a, svfloat32_t b, svfloat32_t t) {
    return svadd_f32_x(pg, a, svmul_f32_x(pg, t, svsub_f32_x(pg, b, a)));
}

static inline svfloat32_t noise_from_grad_f32_sve(
    svbool_t pg,
    svfloat32_t fx,
    svfloat32_t fz,
    const float *gx00,
    const float *gz00,
    const float *gx10,
    const float *gz10,
    const float *gx01,
    const float *gz01,
    const float *gx11,
    const float *gz11
) {
    svfloat32_t one = svdup_n_f32(1.0f);
    svfloat32_t fxm1 = svsub_f32_x(pg, fx, one);
    svfloat32_t fzm1 = svsub_f32_x(pg, fz, one);

    svfloat32_t n00 = svadd_f32_x(pg,
        svmul_f32_x(pg, svld1_f32(pg, gx00), fx),
        svmul_f32_x(pg, svld1_f32(pg, gz00), fz));
    svfloat32_t n10 = svadd_f32_x(pg,
        svmul_f32_x(pg, svld1_f32(pg, gx10), fxm1),
        svmul_f32_x(pg, svld1_f32(pg, gz10), fz));
    svfloat32_t n01 = svadd_f32_x(pg,
        svmul_f32_x(pg, svld1_f32(pg, gx01), fx),
        svmul_f32_x(pg, svld1_f32(pg, gz01), fzm1));
    svfloat32_t n11 = svadd_f32_x(pg,
        svmul_f32_x(pg, svld1_f32(pg, gx11), fxm1),
        svmul_f32_x(pg, svld1_f32(pg, gz11), fzm1));

    svfloat32_t u = fade_f32_sve(pg, fx);
    svfloat32_t v = fade_f32_sve(pg, fz);
    svfloat32_t lower = lerp_f32_sve(pg, n00, n10, u);
    svfloat32_t upper = lerp_f32_sve(pg, n01, n11, u);

    return svmul_n_f32_x(pg, lerp_f32_sve(pg, lower, upper, v), NOISE_SCALE_F32);
}

static svfloat32_t fbm_vec2_f32_sve(
    svbool_t pg,
    const SveNoiseConfig *config,
    const float *x,
    const float *z,
    size_t base,
    size_t count
) {
    const size_t lanes = svcntw();
    float fx[64], fz[64];
    float gx00[64], gz00[64], gx10[64], gz10[64];
    float gx01[64], gz01[64], gx11[64], gz11[64];

    float frequency = (float)config->frequency;
    const float lacunarity = (float)config->lacunarity;
    const float gain = (float)config->gain;
    float amplitude = 1.0f;
    float amplitude_sum = 0.0f;
    svfloat32_t value = svdup_n_f32(0.0f);

    for (size_t octave = 0; octave < config->octaves; ++octave) {
        const uint32_t seed = (uint32_t)config->seed + (uint32_t)octave * 1013u;

        for (size_t lane = 0; lane < lanes && base + lane < count; ++lane) {
            float sx = x[base + lane] * frequency;
            float sz = z[base + lane] * frequency;
            float floor_x = __builtin_floorf(sx);
            float floor_z = __builtin_floorf(sz);
            int32_t ix = saturating_f32_to_i32(floor_x);
            int32_t iz = saturating_f32_to_i32(floor_z);
            fx[lane] = sx - floor_x;
            fz[lane] = sz - floor_z;

            uint32_t i00 = hash_cell_corners_i32(ix, iz, 0, 0, seed);
            uint32_t i10 = hash_cell_corners_i32(ix, iz, 1, 0, seed);
            uint32_t i01 = hash_cell_corners_i32(ix, iz, 0, 1, seed);
            uint32_t i11 = hash_cell_corners_i32(ix, iz, 1, 1, seed);

            gx00[lane] = GRADIENT_X_F32[i00]; gz00[lane] = GRADIENT_Z_F32[i00];
            gx10[lane] = GRADIENT_X_F32[i10]; gz10[lane] = GRADIENT_Z_F32[i10];
            gx01[lane] = GRADIENT_X_F32[i01]; gz01[lane] = GRADIENT_Z_F32[i01];
            gx11[lane] = GRADIENT_X_F32[i11]; gz11[lane] = GRADIENT_Z_F32[i11];
        }

        svfloat32_t noise = noise_from_grad_f32_sve(
            pg,
            svld1_f32(pg, fx),
            svld1_f32(pg, fz),
            gx00, gz00, gx10, gz10,
            gx01, gz01, gx11, gz11
        );

        value = svadd_f32_x(pg, value, svmul_n_f32_x(pg, noise, amplitude));
        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    return amplitude_sum > 0.0f
        ? svdiv_n_f32_x(pg, value, amplitude_sum)
        : svdup_n_f32(0.0f);
}

static svfloat32_t fbm_dvec2_f32_sve(
    svbool_t pg,
    const SveNoiseConfig *config,
    const double *x,
    const double *z,
    size_t base,
    size_t count,
    size_t *error_index
) {
    const size_t lanes = svcntw();
    float fx[64], fz[64];
    float gx00[64], gz00[64], gx10[64], gz10[64];
    float gx01[64], gz01[64], gx11[64], gz11[64];

    double frequency = config->frequency;
    const double lacunarity = config->lacunarity;
    const float gain = (float)config->gain;
    float amplitude = 1.0f;
    float amplitude_sum = 0.0f;
    svfloat32_t value = svdup_n_f32(0.0f);

    for (size_t octave = 0; octave < config->octaves; ++octave) {
        const uint32_t seed = (uint32_t)config->seed + (uint32_t)octave * 1013u;

        for (size_t lane = 0; lane < lanes && base + lane < count; ++lane) {
            int64_t ix, iz;
            double fraction_x, fraction_z;
            double sx = x[base + lane] * frequency;
            double sz = z[base + lane] * frequency;

            if (!split_cell(sx, &ix, &fraction_x) || !split_cell(sz, &iz, &fraction_z)) {
                *error_index = base + lane;
                return svdup_n_f32(0.0f);
            }

            fx[lane] = (float)fraction_x;
            fz[lane] = (float)fraction_z;

            uint32_t i00 = hash_cell_corners_i64(ix, iz, 0, 0, seed);
            uint32_t i10 = hash_cell_corners_i64(ix, iz, 1, 0, seed);
            uint32_t i01 = hash_cell_corners_i64(ix, iz, 0, 1, seed);
            uint32_t i11 = hash_cell_corners_i64(ix, iz, 1, 1, seed);

            gx00[lane] = GRADIENT_X_F32[i00]; gz00[lane] = GRADIENT_Z_F32[i00];
            gx10[lane] = GRADIENT_X_F32[i10]; gz10[lane] = GRADIENT_Z_F32[i10];
            gx01[lane] = GRADIENT_X_F32[i01]; gz01[lane] = GRADIENT_Z_F32[i01];
            gx11[lane] = GRADIENT_X_F32[i11]; gz11[lane] = GRADIENT_Z_F32[i11];
        }

        svfloat32_t noise = noise_from_grad_f32_sve(
            pg,
            svld1_f32(pg, fx),
            svld1_f32(pg, fz),
            gx00, gz00, gx10, gz10,
            gx01, gz01, gx11, gz11
        );

        value = svadd_f32_x(pg, value, svmul_n_f32_x(pg, noise, amplitude));
        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    return amplitude_sum > 0.0f
        ? svdiv_n_f32_x(pg, value, amplitude_sum)
        : svdup_n_f32(0.0f);
}

static inline svfloat64_t fade_f64_sve(svbool_t pg, svfloat64_t t) {
    svfloat64_t t2 = svmul_f64_x(pg, t, t);
    svfloat64_t t3 = svmul_f64_x(pg, t2, t);
    svfloat64_t inner = svadd_f64_x(
        pg,
        svmul_f64_x(
            pg,
            t,
            svsub_f64_x(pg, svmul_n_f64_x(pg, t, 6.0), svdup_n_f64(15.0))
        ),
        svdup_n_f64(10.0)
    );
    return svmul_f64_x(pg, t3, inner);
}

static inline svfloat64_t lerp_f64_sve(svbool_t pg, svfloat64_t a, svfloat64_t b, svfloat64_t t) {
    return svadd_f64_x(pg, a, svmul_f64_x(pg, t, svsub_f64_x(pg, b, a)));
}

static inline svfloat64_t noise_from_grad_f64_sve(
    svbool_t pg,
    svfloat64_t fx,
    svfloat64_t fz,
    const double *gx00,
    const double *gz00,
    const double *gx10,
    const double *gz10,
    const double *gx01,
    const double *gz01,
    const double *gx11,
    const double *gz11
) {
    svfloat64_t one = svdup_n_f64(1.0);
    svfloat64_t fxm1 = svsub_f64_x(pg, fx, one);
    svfloat64_t fzm1 = svsub_f64_x(pg, fz, one);

    svfloat64_t n00 = svadd_f64_x(pg,
        svmul_f64_x(pg, svld1_f64(pg, gx00), fx),
        svmul_f64_x(pg, svld1_f64(pg, gz00), fz));
    svfloat64_t n10 = svadd_f64_x(pg,
        svmul_f64_x(pg, svld1_f64(pg, gx10), fxm1),
        svmul_f64_x(pg, svld1_f64(pg, gz10), fz));
    svfloat64_t n01 = svadd_f64_x(pg,
        svmul_f64_x(pg, svld1_f64(pg, gx01), fx),
        svmul_f64_x(pg, svld1_f64(pg, gz01), fzm1));
    svfloat64_t n11 = svadd_f64_x(pg,
        svmul_f64_x(pg, svld1_f64(pg, gx11), fxm1),
        svmul_f64_x(pg, svld1_f64(pg, gz11), fzm1));

    svfloat64_t u = fade_f64_sve(pg, fx);
    svfloat64_t v = fade_f64_sve(pg, fz);
    svfloat64_t lower = lerp_f64_sve(pg, n00, n10, u);
    svfloat64_t upper = lerp_f64_sve(pg, n01, n11, u);

    return svmul_n_f64_x(pg, lerp_f64_sve(pg, lower, upper, v), NOISE_SCALE_F64);
}

static svfloat64_t fbm_dvec2_f64_sve(
    svbool_t pg,
    const SveNoiseConfig *config,
    const double *x,
    const double *z,
    size_t base,
    size_t count,
    size_t *error_index
) {
    const size_t lanes = svcntd();
    double fx[32], fz[32];
    double gx00[32], gz00[32], gx10[32], gz10[32];
    double gx01[32], gz01[32], gx11[32], gz11[32];

    double frequency = config->frequency;
    double amplitude = 1.0;
    double amplitude_sum = 0.0;
    svfloat64_t value = svdup_n_f64(0.0);

    for (size_t octave = 0; octave < config->octaves; ++octave) {
        const uint32_t seed = (uint32_t)config->seed + (uint32_t)octave * 1013u;

        for (size_t lane = 0; lane < lanes && base + lane < count; ++lane) {
            int64_t ix, iz;
            double fraction_x, fraction_z;
            double sx = x[base + lane] * frequency;
            double sz = z[base + lane] * frequency;

            if (!split_cell(sx, &ix, &fraction_x) || !split_cell(sz, &iz, &fraction_z)) {
                *error_index = base + lane;
                return svdup_n_f64(0.0);
            }

            fx[lane] = fraction_x;
            fz[lane] = fraction_z;

            uint32_t i00 = hash_cell_corners_i64(ix, iz, 0, 0, seed);
            uint32_t i10 = hash_cell_corners_i64(ix, iz, 1, 0, seed);
            uint32_t i01 = hash_cell_corners_i64(ix, iz, 0, 1, seed);
            uint32_t i11 = hash_cell_corners_i64(ix, iz, 1, 1, seed);

            gx00[lane] = GRADIENT_X_F64[i00]; gz00[lane] = GRADIENT_Z_F64[i00];
            gx10[lane] = GRADIENT_X_F64[i10]; gz10[lane] = GRADIENT_Z_F64[i10];
            gx01[lane] = GRADIENT_X_F64[i01]; gz01[lane] = GRADIENT_Z_F64[i01];
            gx11[lane] = GRADIENT_X_F64[i11]; gz11[lane] = GRADIENT_Z_F64[i11];
        }

        svfloat64_t noise = noise_from_grad_f64_sve(
            pg,
            svld1_f64(pg, fx),
            svld1_f64(pg, fz),
            gx00, gz00, gx10, gz10,
            gx01, gz01, gx11, gz11
        );

        value = svadd_f64_x(pg, value, svmul_n_f64_x(pg, noise, amplitude));
        amplitude_sum += amplitude;
        frequency *= config->lacunarity;
        amplitude *= config->gain;
    }

    return amplitude_sum > 0.0
        ? svdiv_n_f64_x(pg, value, amplitude_sum)
        : svdup_n_f64(0.0);
}

size_t noisy_sve_execute_f32(
    const SveInstruction *instructions,
    size_t instruction_count,
    const SveNoiseConfig *noises,
    size_t noise_count,
    size_t register_count,
    uint32_t output_register,
    const float *x,
    const float *z,
    const double *x64,
    const double *z64,
    int precise_fbm,
    float *output,
    size_t count
) {
    if (count == 0) return 0;

    const size_t lanes = svcntw();
    if (register_count > SIZE_MAX / lanes / sizeof(float)) return SIZE_MAX;

    float *registers = (float *)malloc(register_count * lanes * sizeof(float));
    if (registers == NULL) return SIZE_MAX;

    for (size_t base = 0; base < count; base += lanes) {
        svbool_t pg = svwhilelt_b32((uint64_t)base, (uint64_t)count);

        for (size_t index = 0; index < instruction_count; ++index) {
            const SveInstruction *ins = &instructions[index];
            float *dst = registers + (size_t)ins->dst * lanes;
            svfloat32_t result;

            switch (ins->op) {
                case OP_INPUT_X:
                    result = svld1_f32(pg, x + base);
                    break;
                case OP_INPUT_Z:
                    result = svld1_f32(pg, z + base);
                    break;
                case OP_CONSTANT:
                    result = svdup_n_f32(ins->value_f32);
                    break;
                case OP_ADD: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    const float *b = registers + (size_t)ins->b * lanes;
                    result = svadd_f32_x(pg, svld1_f32(pg, a), svld1_f32(pg, b));
                    break;
                }
                case OP_SUB: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    const float *b = registers + (size_t)ins->b * lanes;
                    result = svsub_f32_x(pg, svld1_f32(pg, a), svld1_f32(pg, b));
                    break;
                }
                case OP_MUL: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    const float *b = registers + (size_t)ins->b * lanes;
                    result = svmul_f32_x(pg, svld1_f32(pg, a), svld1_f32(pg, b));
                    break;
                }
                case OP_DIV: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    const float *b = registers + (size_t)ins->b * lanes;
                    result = svdiv_f32_x(pg, svld1_f32(pg, a), svld1_f32(pg, b));
                    break;
                }
                case OP_FBM: {
                    if (ins->noise >= noise_count) {
                        free(registers);
                        return SIZE_MAX;
                    }
                    size_t error_index = count;
                    if (precise_fbm) {
                        result = fbm_dvec2_f32_sve(pg, &noises[ins->noise], x64, z64, base, count, &error_index);
                    } else {
                        result = fbm_vec2_f32_sve(pg, &noises[ins->noise], x, z, base, count);
                    }
                    if (error_index != count) {
                        free(registers);
                        return error_index;
                    }
                    break;
                }
                case OP_RIDGE: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    result = svsub_f32_x(pg, svdup_n_f32(1.0f), svabs_f32_x(pg, svld1_f32(pg, a)));
                    break;
                }
                case OP_ABS: {
                    const float *a = registers + (size_t)ins->a * lanes;
                    result = svabs_f32_x(pg, svld1_f32(pg, a));
                    break;
                }
                default:
                    free(registers);
                    return SIZE_MAX;
            }

            svst1_f32(pg, dst, result);
        }

        const float *final_register = registers + (size_t)output_register * lanes;
        svst1_f32(pg, output + base, svld1_f32(pg, final_register));
    }

    free(registers);
    return count;
}

size_t noisy_sve_execute_f64(
    const SveInstruction *instructions,
    size_t instruction_count,
    const SveNoiseConfig *noises,
    size_t noise_count,
    size_t register_count,
    uint32_t output_register,
    const double *x,
    const double *z,
    double *output,
    size_t count
) {
    if (count == 0) return 0;

    const size_t lanes = svcntd();
    if (register_count > SIZE_MAX / lanes / sizeof(double)) return SIZE_MAX;

    double *registers = (double *)malloc(register_count * lanes * sizeof(double));
    if (registers == NULL) return SIZE_MAX;

    for (size_t base = 0; base < count; base += lanes) {
        svbool_t pg = svwhilelt_b64((uint64_t)base, (uint64_t)count);

        for (size_t index = 0; index < instruction_count; ++index) {
            const SveInstruction *ins = &instructions[index];
            double *dst = registers + (size_t)ins->dst * lanes;
            svfloat64_t result;

            switch (ins->op) {
                case OP_INPUT_X:
                    result = svld1_f64(pg, x + base);
                    break;
                case OP_INPUT_Z:
                    result = svld1_f64(pg, z + base);
                    break;
                case OP_CONSTANT:
                    result = svdup_n_f64(ins->value_f64);
                    break;
                case OP_ADD: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    const double *b = registers + (size_t)ins->b * lanes;
                    result = svadd_f64_x(pg, svld1_f64(pg, a), svld1_f64(pg, b));
                    break;
                }
                case OP_SUB: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    const double *b = registers + (size_t)ins->b * lanes;
                    result = svsub_f64_x(pg, svld1_f64(pg, a), svld1_f64(pg, b));
                    break;
                }
                case OP_MUL: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    const double *b = registers + (size_t)ins->b * lanes;
                    result = svmul_f64_x(pg, svld1_f64(pg, a), svld1_f64(pg, b));
                    break;
                }
                case OP_DIV: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    const double *b = registers + (size_t)ins->b * lanes;
                    result = svdiv_f64_x(pg, svld1_f64(pg, a), svld1_f64(pg, b));
                    break;
                }
                case OP_FBM: {
                    if (ins->noise >= noise_count) {
                        free(registers);
                        return SIZE_MAX;
                    }
                    size_t error_index = count;
                    result = fbm_dvec2_f64_sve(pg, &noises[ins->noise], x, z, base, count, &error_index);
                    if (error_index != count) {
                        free(registers);
                        return error_index;
                    }
                    break;
                }
                case OP_RIDGE: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    result = svsub_f64_x(pg, svdup_n_f64(1.0), svabs_f64_x(pg, svld1_f64(pg, a)));
                    break;
                }
                case OP_ABS: {
                    const double *a = registers + (size_t)ins->a * lanes;
                    result = svabs_f64_x(pg, svld1_f64(pg, a));
                    break;
                }
                default:
                    free(registers);
                    return SIZE_MAX;
            }

            svst1_f64(pg, dst, result);
        }

        const double *final_register = registers + (size_t)output_register * lanes;
        svst1_f64(pg, output + base, svld1_f64(pg, final_register));
    }

    free(registers);
    return count;
}
