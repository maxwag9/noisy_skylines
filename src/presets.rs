use std::collections::BTreeMap;

use crate::compiler::{Program, compile_expression};
use serde::Deserialize;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::path::Path;
use glam::{DVec2, Vec2};

#[derive(Deserialize)]
pub struct PresetFile { // This is the YAML
    name: String,
    #[serde(default)]
    noises: BTreeMap<String, NoiseDefinition>,
    outputs: BTreeMap<String, String>,
}
impl Default for PresetFile {
    fn default() -> Self {
        let mut noises = BTreeMap::new();

        noises.insert(
            "continents".to_owned(),
            NoiseDefinition {
                seed: 1741,
                frequency: 0.00050,
                octaves: 5,
                lacunarity: 2.0,
                gain: 1.0,
            },
        );

        noises.insert(
            "mountains".to_owned(),
            NoiseDefinition {
                seed: 8197,
                frequency: 0.00180,
                octaves: 4,
                lacunarity: 2.05,
                gain: 1.0,
            },
        );

        let mut outputs = BTreeMap::new();

        outputs.insert(
            "height".to_owned(),
            "fbm(continents) * 1.10 + (ridge(fbm(mountains)) - 0.72)".to_owned(),
        );

        Self {
            name: "Default".to_owned(),
            noises,
            outputs
        }
    }
}
#[derive(Deserialize)]
pub struct NoiseDefinition {
    pub seed: i32,
    pub frequency: f64,
    pub octaves: usize,
    pub lacunarity: f64,
    pub gain: f64,
}

#[derive(Clone, Debug)]
pub struct NoiseConfig {
    pub seed: i32,
    pub frequency: f64,
    pub octaves: usize,
    pub lacunarity: f64,
    pub gain: f64,
}

#[derive(Clone)]
pub struct CompiledPreset {
    pub name: String,
    pub noises: Vec<NoiseConfig>,
    pub noise_ids: BTreeMap<String, u16>,
    pub program: Program,
    pub expression: String,
}
impl Default for CompiledPreset {
    fn default() -> Self {
        let file = PresetFile::default();
        compile_preset_file_default(file)
    }
}

pub fn compile_preset(path: impl AsRef<Path>) -> Result<CompiledPreset, String> {
    let path = path.as_ref();
    let contents = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(err) => {
            return Err(format!(
                "Failed to read Terrain Preset file '{}'. Error: {}",
                path.display(),
                err
            ));
        }
    };

    let parsed = match serde_yaml::from_str::<PresetFile>(&contents) {
        Ok(sfx) => sfx,
        Err(err) => {
            return Err(format!(
                "Failed to deserialize Terrain Preset file '{}'. Expected a valid PresetFile YAML. Error: {}",
                path.display(),
                err
            ));
        }
    };
    compile_preset_file(parsed)
}
pub fn compile_preset_file(parsed: PresetFile) -> Result<CompiledPreset, String> {
    let mut noises = Vec::with_capacity(parsed.noises.len());
    let mut noise_names = BTreeMap::new();

    for (index, (name, definition)) in parsed.noises.iter().enumerate() {
        if !definition.frequency.is_finite() || definition.frequency <= 0.0 {
            return Err(format!("Noise '{name}' has an invalid frequency"));
        }
        if !(1..=12).contains(&definition.octaves) {
            return Err(format!("Noise '{name}' must use between 1 and 12 octaves"));
        }
        if !definition.lacunarity.is_finite() || definition.lacunarity <= 0.0 {
            return Err(format!("Noise '{name}' has an invalid lacunarity"));
        }
        if !definition.gain.is_finite() || !(0.0..=1.0).contains(&definition.gain) {
            return Err(format!("Noise '{name}' gain must be between 0 and 1"));
        }
        let id = u16::try_from(index).map_err(|_| "Too many noise sources".to_owned())?;
        noise_names.insert(name.clone(), id);
        noises.push(NoiseConfig {
            seed: definition.seed,
            frequency: definition.frequency,
            octaves: definition.octaves,
            lacunarity: definition.lacunarity,
            gain: definition.gain,
        });
    }

    let expression = parsed
        .outputs
        .get("height")
        .cloned()
        .ok_or_else(|| "The preset must define outputs.height".to_owned())?;
    let program = compile_expression(&expression, &noise_names)?;

    Ok(CompiledPreset {
        name: parsed.name,
        noises,
        noise_ids: noise_names,
        program,
        expression,
    })
}
pub fn compile_preset_file_default(parsed: PresetFile) -> CompiledPreset {
    let mut noises = Vec::with_capacity(parsed.noises.len());
    let mut noise_names = BTreeMap::new();

    for (index, (name, definition)) in parsed.noises.iter().enumerate() {
        let Ok(id) = u16::try_from(index) else {
            break;
        };

        let frequency = if definition.frequency.is_finite() && definition.frequency > 0.0 {
            definition.frequency
        } else {
            0.001
        };

        let octaves = definition.octaves.clamp(1, 12);

        let lacunarity = if definition.lacunarity.is_finite() && definition.lacunarity > 0.0 {
            definition.lacunarity
        } else {
            2.0
        };

        let gain = if definition.gain.is_finite() && (0.0..=1.0).contains(&definition.gain) {
            definition.gain
        } else {
            0.5
        };

        noise_names.insert(name.clone(), id);

        noises.push(NoiseConfig {
            seed: definition.seed,
            frequency,
            octaves,
            lacunarity,
            gain,
        });
    }

    let expression = parsed
        .outputs
        .get("height")
        .cloned()
        .unwrap_or_else(|| "0.0".to_owned());

    let (expression, program) = match compile_expression(&expression, &noise_names) {
        Ok(program) => (expression, program),
        Err(_) => {
            let expression = "0.0".to_owned();
            let program = compile_expression(&expression, &noise_names)
                .expect("The constant fallback expression must compile");

            (expression, program)
        }
    };

    CompiledPreset {
        name: parsed.name,
        noises,
        noise_ids: noise_names,
        program,
        expression,
    }
}

const GRADIENT_X: [f32; 8] = [1.0, -1.0, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2];
const GRADIENT_Z: [f32; 8] = [0.0, 0.0, 1.0, -1.0, std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2];
const NOISE_SCALE: f32 = std::f32::consts::SQRT_2;

#[inline]
fn hash2(x: i32, z: i32, seed: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (z as u32).wrapping_mul(0xd816_3841)
        ^ seed as u32;
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 16;
    h
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

#[inline]
fn gradient_dot(ix: i32, iz: i32, dx: f32, dz: f32, seed: i32) -> f32 {
    let index = (hash2(ix, iz, seed) & 7) as usize;
    GRADIENT_X[index] * dx + GRADIENT_Z[index] * dz
}

#[inline]
pub fn noise2d(point: Vec2, seed: i32) -> f32 {
    let floor_x = point.x.floor();
    let floor_z = point.y.floor();

    let ix = floor_x as i32;
    let iz = floor_z as i32;

    let fx = point.x - floor_x;
    let fz = point.y - floor_z;

    let n00 = gradient_dot(ix, iz, fx, fz, seed);
    let n10 = gradient_dot(ix.wrapping_add(1), iz, fx - 1.0, fz, seed);
    let n01 = gradient_dot(ix, iz.wrapping_add(1), fx, fz - 1.0, seed);
    let n11 = gradient_dot(
        ix.wrapping_add(1),
        iz.wrapping_add(1),
        fx - 1.0,
        fz - 1.0,
        seed,
    );

    let u = fade(fx);
    let v = fade(fz);

    lerp(
        lerp(n00, n10, u),
        lerp(n01, n11, u),
        v,
    ) * NOISE_SCALE
}

#[inline]
pub fn fbm_scalar(config: &NoiseConfig, point: Vec2) -> f32 {
    let mut frequency = config.frequency as f32;
    let lacunarity = config.lacunarity as f32;
    let gain = config.gain as f32;

    let mut amplitude = 1.0_f32;
    let mut amplitude_sum = 0.0_f32;
    let mut value = 0.0_f32;

    for octave in 0..config.octaves {
        let seed = config.seed.wrapping_add(
            (octave as i32).wrapping_mul(1013),
        );

        value += noise2d(point * frequency, seed) * amplitude;

        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    if amplitude_sum > 0.0 {
        value / amplitude_sum
    } else {
        0.0
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash2_avx2(x: __m256i, z: __m256i, seed: i32) -> __m256i {
    let mut h = _mm256_xor_si256(
        _mm256_mullo_epi32(x, _mm256_set1_epi32(0x8da6_b343_u32 as i32)),
        _mm256_mullo_epi32(z, _mm256_set1_epi32(0xd816_3841_u32 as i32)),
    );
    h = _mm256_xor_si256(h, _mm256_set1_epi32(seed));
    h = _mm256_xor_si256(h, _mm256_srli_epi32::<13>(h));
    h = _mm256_mullo_epi32(h, _mm256_set1_epi32(0x85eb_ca6b_u32 as i32));
    _mm256_xor_si256(h, _mm256_srli_epi32::<16>(h))
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash2_i32x4_avx2(
    x: __m128i,
    z: __m128i,
    seed: i32,
) -> __m128i {
    unsafe {
        let mut h = _mm_xor_si128(
            _mm_mullo_epi32(
                x,
                _mm_set1_epi32(0x8da6_b343_u32 as i32),
            ),
            _mm_mullo_epi32(
                z,
                _mm_set1_epi32(0xd816_3841_u32 as i32),
            ),
        );

        h = _mm_xor_si128(h, _mm_set1_epi32(seed));
        h = _mm_xor_si128(h, _mm_srli_epi32::<13>(h));

        h = _mm_mullo_epi32(
            h,
            _mm_set1_epi32(0x85eb_ca6b_u32 as i32),
        );

        _mm_xor_si128(h, _mm_srli_epi32::<16>(h))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gradient_pair_avx2_f64(
    ix: __m128i,
    iz: __m128i,
    seed: i32,
) -> (__m256d, __m256d) {
    unsafe {
        let indices = _mm_and_si128(
            hash2_i32x4_avx2(ix, iz, seed),
            _mm_set1_epi32(7),
        );

        let indices_f64 = _mm256_cvtepi32_pd(indices);

        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let diagonal = _mm256_set1_pd(
            std::f64::consts::FRAC_1_SQRT_2,
        );

        let two = _mm256_set1_pd(2.0);
        let three = _mm256_set1_pd(3.0);
        let four = _mm256_set1_pd(4.0);
        let six = _mm256_set1_pd(6.0);

        let x_unit = _mm256_cmp_pd::<_CMP_LT_OQ>(
            indices_f64,
            two,
        );

        let x_diagonal = _mm256_cmp_pd::<_CMP_GE_OQ>(
            indices_f64,
            four,
        );

        let gx_unit = _mm256_blendv_pd(
            zero,
            one,
            x_unit,
        );

        let gx_abs = _mm256_blendv_pd(
            gx_unit,
            diagonal,
            x_diagonal,
        );

        let odd_indices = _mm_and_si128(
            indices,
            _mm_set1_epi32(1),
        );

        let odd_values = _mm256_cvtepi32_pd(odd_indices);

        let gx_negative = _mm256_cmp_pd::<_CMP_GT_OQ>(
            odd_values,
            zero,
        );

        let gx = _mm256_blendv_pd(
            gx_abs,
            _mm256_sub_pd(zero, gx_abs),
            gx_negative,
        );

        let z_unit = _mm256_cmp_pd::<_CMP_GE_OQ>(
            indices_f64,
            two,
        );

        let z_diagonal = _mm256_cmp_pd::<_CMP_GE_OQ>(
            indices_f64,
            four,
        );

        let gz_unit = _mm256_blendv_pd(
            zero,
            one,
            z_unit,
        );

        let gz_abs = _mm256_blendv_pd(
            gz_unit,
            diagonal,
            z_diagonal,
        );

        let z_is_three = _mm256_cmp_pd::<_CMP_EQ_OQ>(
            indices_f64,
            three,
        );

        let z_is_six_or_more = _mm256_cmp_pd::<_CMP_GE_OQ>(
            indices_f64,
            six,
        );

        let gz_negative = _mm256_or_pd(
            z_is_three,
            z_is_six_or_more,
        );

        let gz = _mm256_blendv_pd(
            gz_abs,
            _mm256_sub_pd(zero, gz_abs),
            gz_negative,
        );

        (gx, gz)
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gradient_dot_avx2(
    ix: __m256i,
    iz: __m256i,
    dx: __m256,
    dz: __m256,
    seed: i32,
) -> __m256 {
    let indices = _mm256_and_si256(unsafe {hash2_avx2(ix, iz, seed)}, _mm256_set1_epi32(7));
    let gx = unsafe {_mm256_i32gather_ps(GRADIENT_X.as_ptr(), indices, 4)};
    let gz = unsafe {_mm256_i32gather_ps(GRADIENT_Z.as_ptr(), indices, 4)};
    _mm256_add_ps(_mm256_mul_ps(gx, dx), _mm256_mul_ps(gz, dz))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fade_avx2(t: __m256) -> __m256 {
    let six = _mm256_set1_ps(6.0);
    let fifteen = _mm256_set1_ps(15.0);
    let ten = _mm256_set1_ps(10.0);
    let t2 = _mm256_mul_ps(t, t);
    let t3 = _mm256_mul_ps(t2, t);
    let inner = _mm256_add_ps(
        _mm256_mul_ps(t, _mm256_sub_ps(_mm256_mul_ps(t, six), fifteen)),
        ten,
    );
    _mm256_mul_ps(t3, inner)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lerp_avx2(a: __m256, b: __m256, t: __m256) -> __m256 {
    _mm256_add_ps(a, _mm256_mul_ps(t, _mm256_sub_ps(b, a)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lerp_fma(a: __m256, b: __m256, t: __m256) -> __m256 {
    _mm256_fmadd_ps(t, _mm256_sub_ps(b, a), a)
}
#[cfg(target_arch = "x86_64")]
unsafe fn lerp_ext(a: __m256, b: __m256, t: __m256) -> __m256 { unsafe {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        lerp_fma(a, b, t)
    } else if is_x86_feature_detected!("avx2") {
        lerp_avx2(a, b, t)
    } else {
        // Scalar fallback or another implementation.
        unreachable!("AVX2 implementation called without AVX2 support")
    }}
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn noise2d_avx2(x: __m256, z: __m256, seed: i32) -> __m256 { unsafe {
    let floor_x = _mm256_floor_ps(x);
    let floor_z = _mm256_floor_ps(z);
    let ix = _mm256_cvttps_epi32(floor_x);
    let iz = _mm256_cvttps_epi32(floor_z);
    let fx = _mm256_sub_ps(x, floor_x);
    let fz = _mm256_sub_ps(z, floor_z);
    let one = _mm256_set1_ps(1.0);

    let n00 = gradient_dot_avx2(ix, iz, fx, fz, seed);
    let n10 = gradient_dot_avx2(
        _mm256_add_epi32(ix, _mm256_set1_epi32(1)),
        iz,
        _mm256_sub_ps(fx, one),
        fz,
        seed,
    );
    let n01 = gradient_dot_avx2(
        ix,
        _mm256_add_epi32(iz, _mm256_set1_epi32(1)),
        fx,
        _mm256_sub_ps(fz, one),
        seed,
    );
    let n11 = gradient_dot_avx2(
        _mm256_add_epi32(ix, _mm256_set1_epi32(1)),
        _mm256_add_epi32(iz, _mm256_set1_epi32(1)),
        _mm256_sub_ps(fx, one),
        _mm256_sub_ps(fz, one),
        seed,
    );

    let u = fade_avx2(fx);
    let v = fade_avx2(fz);
    let lower = lerp_avx2(n00, n10, u);
    let upper = lerp_avx2(n01, n11, u);
    _mm256_mul_ps(lerp_ext(lower, upper, v), _mm256_set1_ps(NOISE_SCALE))
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn fbm_avx2(config: &NoiseConfig, x: __m256, z: __m256) -> __m256 { unsafe {
    let mut frequency = config.frequency as f32;
    let lacunarity = config.lacunarity as f32;
    let gain = config.gain as f32;

    let mut amplitude = 1.0_f32;
    let mut amplitude_sum = 0.0_f32;
    let mut value = _mm256_setzero_ps();

    for octave in 0..config.octaves {
        let seed = config.seed.wrapping_add((octave as i32).wrapping_mul(1013));
        let sx = _mm256_mul_ps(x, _mm256_set1_ps(frequency));
        let sz = _mm256_mul_ps(z, _mm256_set1_ps(frequency));
        let octave_value = noise2d_avx2(sx, sz, seed);
        value = _mm256_add_ps(
            value,
            _mm256_mul_ps(octave_value, _mm256_set1_ps(amplitude)),
        );
        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    if amplitude_sum > 0.0 {
        _mm256_div_ps(value, _mm256_set1_ps(amplitude_sum))
    } else {
        _mm256_setzero_ps()
    }

}}

pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}


#[inline(always)]
fn noise2d_fma_scalar(x: f32, z: f32, seed: i32) -> f32 {
    let floor_x = x.floor();
    let floor_z = z.floor();
    let ix = floor_x as i32;
    let iz = floor_z as i32;
    let fx = x - floor_x;
    let fz = z - floor_z;

    let dot = |ix: i32, iz: i32, dx: f32, dz: f32| {
        let index = (hash2(ix, iz, seed) & 7) as usize;
        GRADIENT_X[index].mul_add(dx, GRADIENT_Z[index] * dz)
    };

    let n00 = dot(ix, iz, fx, fz);
    let n10 = dot(ix.wrapping_add(1), iz, fx - 1.0, fz);
    let n01 = dot(ix, iz.wrapping_add(1), fx, fz - 1.0);
    let n11 = dot(ix.wrapping_add(1), iz.wrapping_add(1), fx - 1.0, fz - 1.0);

    let fade_fma = |t: f32| {
        let inner = t.mul_add(t.mul_add(6.0, -15.0), 10.0);
        (t * t * t) * inner
    };

    let lerp_fma = |a: f32, b: f32, t: f32| {
        (b - a).mul_add(t, a)
    };

    let u = fade_fma(fx);
    let v = fade_fma(fz);

    lerp_fma(
        lerp_fma(n00, n10, u),
        lerp_fma(n01, n11, u),
        v,
    ) * NOISE_SCALE
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
pub unsafe fn fbm_scalar_fma(
    config: &NoiseConfig,
    x: f32,
    z: f32,
) -> f32 {
    let mut frequency = config.frequency as f32;
    let lacunarity = config.lacunarity as f32;
    let gain = config.gain as f32;

    let mut amplitude = 1.0_f32;
    let mut amplitude_sum = 0.0_f32;
    let mut value = 0.0_f32;

    for octave in 0..config.octaves {
        let seed = config.seed.wrapping_add((octave as i32).wrapping_mul(1013));
        value = noise2d_fma_scalar(x * frequency, z * frequency, seed)
            .mul_add(amplitude, value);

        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    if amplitude_sum > 0.0 {
        value / amplitude_sum
    } else {
        0.0
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gradient_dot_avx2_fma(
    ix: __m256i,
    iz: __m256i,
    dx: __m256,
    dz: __m256,
    seed: i32,
    gradient_x: __m256,
    gradient_z: __m256,
) -> __m256 {
    unsafe {
        let indices = _mm256_and_si256(
            hash2_avx2(ix, iz, seed),
            _mm256_set1_epi32(7),
        );

        let gx = _mm256_permutevar8x32_ps(gradient_x, indices);
        let gz = _mm256_permutevar8x32_ps(gradient_z, indices);

        _mm256_fmadd_ps(gx, dx, _mm256_mul_ps(gz, dz))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fade_avx2_fma(t: __m256) -> __m256 {
    let six = _mm256_set1_ps(6.0);
    let fifteen = _mm256_set1_ps(-15.0);
    let ten = _mm256_set1_ps(10.0);

    let t2 = _mm256_mul_ps(t, t);
    let t3 = _mm256_mul_ps(t2, t);

    let inner = _mm256_fmadd_ps(
        t,
        _mm256_fmadd_ps(t, six, fifteen),
        ten,
    );

    _mm256_mul_ps(t3, inner)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lerp_avx2_fma(a: __m256, b: __m256, t: __m256) -> __m256 {
    _mm256_fmadd_ps(t, _mm256_sub_ps(b, a), a)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn noise2d_avx2_fma(
    x: __m256,
    z: __m256,
    seed: i32,
) -> __m256 {
    unsafe {
        let floor_x = _mm256_floor_ps(x);
        let floor_z = _mm256_floor_ps(z);

        let ix = _mm256_cvttps_epi32(floor_x);
        let iz = _mm256_cvttps_epi32(floor_z);

        let fx = _mm256_sub_ps(x, floor_x);
        let fz = _mm256_sub_ps(z, floor_z);
        let one = _mm256_set1_ps(1.0);
        let gradient_x = _mm256_loadu_ps(GRADIENT_X.as_ptr());
        let gradient_z = _mm256_loadu_ps(GRADIENT_Z.as_ptr());
        let n00 = gradient_dot_avx2_fma(ix, iz, fx, fz, seed, gradient_x, gradient_z);

        let n10 = gradient_dot_avx2_fma(
            _mm256_add_epi32(ix, _mm256_set1_epi32(1)),
            iz,
            _mm256_sub_ps(fx, one),
            fz,
            seed, gradient_x, gradient_z
        );

        let n01 = gradient_dot_avx2_fma(
            ix,
            _mm256_add_epi32(iz, _mm256_set1_epi32(1)),
            fx,
            _mm256_sub_ps(fz, one),
            seed, gradient_x, gradient_z
        );

        let n11 = gradient_dot_avx2_fma(
            _mm256_add_epi32(ix, _mm256_set1_epi32(1)),
            _mm256_add_epi32(iz, _mm256_set1_epi32(1)),
            _mm256_sub_ps(fx, one),
            _mm256_sub_ps(fz, one),
            seed, gradient_x, gradient_z
        );

        let u = fade_avx2_fma(fx);
        let v = fade_avx2_fma(fz);

        let lower = lerp_avx2_fma(n00, n10, u);
        let upper = lerp_avx2_fma(n01, n11, u);

        _mm256_mul_ps(
            lerp_avx2_fma(lower, upper, v),
            _mm256_set1_ps(NOISE_SCALE),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fbm_avx2_fma(
    config: &NoiseConfig,
    x: __m256,
    z: __m256,
) -> __m256 {
    unsafe {
        let mut frequency = config.frequency as f32;
        let lacunarity = config.lacunarity as f32;
        let gain = config.gain as f32;

        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;
        let mut value = _mm256_setzero_ps();

        for octave in 0..config.octaves {
            let seed = config.seed.wrapping_add((octave as i32).wrapping_mul(1013));

            let sx = _mm256_mul_ps(x, _mm256_set1_ps(frequency));
            let sz = _mm256_mul_ps(z, _mm256_set1_ps(frequency));

            let octave_value = noise2d_avx2_fma(sx, sz, seed);

            value = _mm256_fmadd_ps(
                octave_value,
                _mm256_set1_ps(amplitude),
                value,
            );

            amplitude_sum += amplitude;
            frequency *= lacunarity;
            amplitude *= gain;
        }

        if amplitude_sum > 0.0 {
            _mm256_div_ps(value, _mm256_set1_ps(amplitude_sum))
        } else {
            _mm256_setzero_ps()
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hash2_avx512(
    x: __m512i,
    z: __m512i,
    seed: i32,
) -> __m512i {
    let mut h = _mm512_xor_si512(
        _mm512_mullo_epi32(
            x,
            _mm512_set1_epi32(0x8da6_b343_u32 as i32),
        ),
        _mm512_mullo_epi32(
            z,
            _mm512_set1_epi32(0xd816_3841_u32 as i32),
        ),
    );

    h = _mm512_xor_si512(h, _mm512_set1_epi32(seed));
    h = _mm512_xor_si512(h, _mm512_srli_epi32::<13>(h));

    h = _mm512_mullo_epi32(
        h,
        _mm512_set1_epi32(0x85eb_ca6b_u32 as i32),
    );

    _mm512_xor_si512(h, _mm512_srli_epi32::<16>(h))

}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gradient_dot_avx512(
    ix: __m512i,
    iz: __m512i,
    dx: __m512,
    dz: __m512,
    seed: i32,
) -> __m512 {
    unsafe {
        let indices = _mm512_and_si512(
            hash2_avx512(ix, iz, seed),
            _mm512_set1_epi32(7),
        );

        let gx = _mm512_i32gather_ps(indices, GRADIENT_X.as_ptr(), 4);
        let gz = _mm512_i32gather_ps(indices, GRADIENT_Z.as_ptr(), 4);

        _mm512_fmadd_ps(gx, dx, _mm512_mul_ps(gz, dz))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fade_avx512(t: __m512) -> __m512 {
    let six = _mm512_set1_ps(6.0);
    let fifteen = _mm512_set1_ps(-15.0);
    let ten = _mm512_set1_ps(10.0);

    let t2 = _mm512_mul_ps(t, t);
    let t3 = _mm512_mul_ps(t2, t);

    let inner = _mm512_fmadd_ps(
        t,
        _mm512_fmadd_ps(t, six, fifteen),
        ten,
    );

    _mm512_mul_ps(t3, inner)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn lerp_avx512(a: __m512, b: __m512, t: __m512) -> __m512 {
    _mm512_fmadd_ps(t, _mm512_sub_ps(b, a), a)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn noise2d_avx512(
    x: __m512,
    z: __m512,
    seed: i32,
) -> __m512 {
    unsafe {
        let floor_x = _mm512_roundscale_ps::<
            { _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }
        >(x);

        let floor_z = _mm512_roundscale_ps::<
            { _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }
        >(z);

        let ix = _mm512_cvttps_epi32(floor_x);
        let iz = _mm512_cvttps_epi32(floor_z);

        let fx = _mm512_sub_ps(x, floor_x);
        let fz = _mm512_sub_ps(z, floor_z);
        let one = _mm512_set1_ps(1.0);

        let n00 = gradient_dot_avx512(ix, iz, fx, fz, seed);

        let n10 = gradient_dot_avx512(
            _mm512_add_epi32(ix, _mm512_set1_epi32(1)),
            iz,
            _mm512_sub_ps(fx, one),
            fz,
            seed,
        );

        let n01 = gradient_dot_avx512(
            ix,
            _mm512_add_epi32(iz, _mm512_set1_epi32(1)),
            fx,
            _mm512_sub_ps(fz, one),
            seed,
        );

        let n11 = gradient_dot_avx512(
            _mm512_add_epi32(ix, _mm512_set1_epi32(1)),
            _mm512_add_epi32(iz, _mm512_set1_epi32(1)),
            _mm512_sub_ps(fx, one),
            _mm512_sub_ps(fz, one),
            seed,
        );

        let u = fade_avx512(fx);
        let v = fade_avx512(fz);

        let lower = lerp_avx512(n00, n10, u);
        let upper = lerp_avx512(n01, n11, u);

        _mm512_mul_ps(
            lerp_avx512(lower, upper, v),
            _mm512_set1_ps(NOISE_SCALE),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn fbm_avx512_fma(
    config: &NoiseConfig,
    x: __m512,
    z: __m512,
) -> __m512 {
    unsafe {
        let mut frequency = config.frequency as f32;
        let lacunarity = config.lacunarity as f32;
        let gain = config.gain as f32;

        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;
        let mut value = _mm512_setzero_ps();

        for octave in 0..config.octaves {
            let seed = config.seed.wrapping_add((octave as i32).wrapping_mul(1013));

            let sx = _mm512_mul_ps(x, _mm512_set1_ps(frequency));
            let sz = _mm512_mul_ps(z, _mm512_set1_ps(frequency));

            let octave_value = noise2d_avx512(sx, sz, seed);

            value = _mm512_fmadd_ps(
                octave_value,
                _mm512_set1_ps(amplitude),
                value,
            );

            amplitude_sum += amplitude;
            frequency *= lacunarity;
            amplitude *= gain;
        }

        if amplitude_sum > 0.0 {
            _mm512_div_ps(value, _mm512_set1_ps(amplitude_sum))
        } else {
            _mm512_setzero_ps()
        }
    }
}

const GRADIENT_X_F64: [f64; 8] = [
    1.0,
    -1.0,
    0.0,
    0.0,
    std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
];

const GRADIENT_Z_F64: [f64; 8] = [
    0.0,
    0.0,
    1.0,
    -1.0,
    std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
    -std::f64::consts::FRAC_1_SQRT_2,
];

const NOISE_SCALE_F64: f64 = std::f64::consts::SQRT_2;
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fade_avx2_f64_fma(t: __m256d) -> __m256d {
    unsafe {
        let six = _mm256_set1_pd(6.0);
        let fifteen = _mm256_set1_pd(-15.0);
        let ten = _mm256_set1_pd(10.0);

        let t2 = _mm256_mul_pd(t, t);
        let t3 = _mm256_mul_pd(t2, t);

        let inner = _mm256_fmadd_pd(
            t,
            _mm256_fmadd_pd(t, six, fifteen),
            ten,
        );

        _mm256_mul_pd(t3, inner)
    }
}
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_dvec2_avx2_permuted(
    points: &[DVec2; 8],
) -> (__m256d, __m256d, __m256d, __m256d) {
    unsafe {
        let ptr = points.as_ptr().cast::<f64>();

        let p0 = _mm256_loadu_pd(ptr);
        let p1 = _mm256_loadu_pd(ptr.add(4));
        let p2 = _mm256_loadu_pd(ptr.add(8));
        let p3 = _mm256_loadu_pd(ptr.add(12));

        (
            _mm256_unpacklo_pd(p0, p1),
            _mm256_unpacklo_pd(p2, p3),
            _mm256_unpackhi_pd(p0, p1),
            _mm256_unpackhi_pd(p2, p3),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cell_and_fraction_avx2(
    low: __m256d,
    high: __m256d,
    frequency: __m256d,
) -> (__m256i, __m256) {
    unsafe {
        let scaled_low = _mm256_mul_pd(low, frequency);
        let scaled_high = _mm256_mul_pd(high, frequency);

        let floor_low = _mm256_floor_pd(scaled_low);
        let floor_high = _mm256_floor_pd(scaled_high);

        let cells = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm256_cvttpd_epi32(floor_low)),
            _mm256_cvttpd_epi32(floor_high),
        );

        let fraction = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(_mm256_cvtpd_ps(
                _mm256_sub_pd(scaled_low, floor_low),
            )),
            _mm256_cvtpd_ps(_mm256_sub_pd(scaled_high, floor_high)),
        );

        (cells, fraction)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hash_to_gradient_index_avx2(h: __m256i) -> __m256i {
    unsafe {
        let mixed = _mm256_mullo_epi32(
            _mm256_xor_si256(h, _mm256_srli_epi32::<13>(h)),
            _mm256_set1_epi32(0x85eb_ca6b_u32 as i32),
        );

        _mm256_and_si256(
            _mm256_xor_si256(mixed, _mm256_srli_epi32::<16>(mixed)),
            _mm256_set1_epi32(7),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn corner_dot_avx2_fma(
    index: __m256i,
    dx: __m256,
    dz: __m256,
    gradient_x: __m256,
    gradient_z: __m256,
) -> __m256 {
    unsafe {
        let gx = _mm256_permutevar8x32_ps(gradient_x, index);
        let gz = _mm256_permutevar8x32_ps(gradient_z, index);

        _mm256_fmadd_ps(gx, dx, _mm256_mul_ps(gz, dz))
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lerp_avx2_f64_fma(
    a: __m256d,
    b: __m256d,
    t: __m256d,
) -> __m256d {
    unsafe {
        _mm256_fmadd_pd(
            t,
            _mm256_sub_pd(b, a),
            a,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn noise2d_cells_avx2_f64_fma(
    fx: __m256d,
    fz: __m256d,
    gx00: __m256d,
    gz00: __m256d,
    gx10: __m256d,
    gz10: __m256d,
    gx01: __m256d,
    gz01: __m256d,
    gx11: __m256d,
    gz11: __m256d,
) -> __m256d {
    unsafe {
        let one = _mm256_set1_pd(1.0);

        let dx1 = _mm256_sub_pd(fx, one);
        let dz1 = _mm256_sub_pd(fz, one);

        let n00 = _mm256_fmadd_pd(
            gx00,
            fx,
            _mm256_mul_pd(gz00, fz),
        );

        let n10 = _mm256_fmadd_pd(
            gx10,
            dx1,
            _mm256_mul_pd(gz10, fz),
        );

        let n01 = _mm256_fmadd_pd(
            gx01,
            fx,
            _mm256_mul_pd(gz01, dz1),
        );

        let n11 = _mm256_fmadd_pd(
            gx11,
            dx1,
            _mm256_mul_pd(gz11, dz1),
        );

        let u = fade_avx2_f64_fma(fx);
        let v = fade_avx2_f64_fma(fz);

        let lower = lerp_avx2_f64_fma(n00, n10, u);
        let upper = lerp_avx2_f64_fma(n01, n11, u);

        _mm256_mul_pd(
            lerp_avx2_f64_fma(lower, upper, v),
            _mm256_set1_pd(NOISE_SCALE_F64),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fbm_dvec2_f64_avx2_fma(
    config: &NoiseConfig,
    points: &[DVec2; 4],
) -> Option<[f64; 4]> {
    unsafe {
        let x_coordinates: [f64; 4] =
            std::array::from_fn(|lane| points[lane].x);

        let z_coordinates: [f64; 4] =
            std::array::from_fn(|lane| points[lane].y);

        let x = _mm256_loadu_pd(x_coordinates.as_ptr());
        let z = _mm256_loadu_pd(z_coordinates.as_ptr());

        let minimum_cell = _mm256_set1_pd(i32::MIN as f64);
        let maximum_cell = _mm256_set1_pd(i32::MAX as f64);

        let one_i = _mm_set1_epi32(1);

        let mut frequency = config.frequency;
        let mut amplitude = 1.0_f64;
        let mut amplitude_sum = 0.0_f64;

        let mut value = _mm256_setzero_pd();

        for octave in 0..config.octaves {
            let scaled_x = _mm256_mul_pd(
                x,
                _mm256_set1_pd(frequency),
            );

            let scaled_z = _mm256_mul_pd(
                z,
                _mm256_set1_pd(frequency),
            );

            let floor_x = _mm256_floor_pd(scaled_x);
            let floor_z = _mm256_floor_pd(scaled_z);

            let valid_x = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(
                    floor_x,
                    minimum_cell,
                ),
                _mm256_cmp_pd::<_CMP_LT_OQ>(
                    floor_x,
                    maximum_cell,
                ),
            );

            let valid_z = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(
                    floor_z,
                    minimum_cell,
                ),
                _mm256_cmp_pd::<_CMP_LT_OQ>(
                    floor_z,
                    maximum_cell,
                ),
            );

            if _mm256_movemask_pd(
                _mm256_and_pd(valid_x, valid_z),
            ) != 0xF {
                return None;
            }

            let ix = _mm256_cvttpd_epi32(floor_x);
            let iz = _mm256_cvttpd_epi32(floor_z);

            let ix1 = _mm_add_epi32(ix, one_i);
            let iz1 = _mm_add_epi32(iz, one_i);

            let fx = _mm256_sub_pd(scaled_x, floor_x);
            let fz = _mm256_sub_pd(scaled_z, floor_z);

            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            let (gx00, gz00) =
                gradient_pair_avx2_f64(ix, iz, seed);

            let (gx10, gz10) =
                gradient_pair_avx2_f64(ix1, iz, seed);

            let (gx01, gz01) =
                gradient_pair_avx2_f64(ix, iz1, seed);

            let (gx11, gz11) =
                gradient_pair_avx2_f64(ix1, iz1, seed);

            let noise = noise2d_cells_avx2_f64_fma(
                fx,
                fz,
                gx00,
                gz00,
                gx10,
                gz10,
                gx01,
                gz01,
                gx11,
                gz11,
            );

            value = _mm256_fmadd_pd(
                noise,
                _mm256_set1_pd(amplitude),
                value,
            );

            amplitude_sum += amplitude;
            frequency *= config.lacunarity;
            amplitude *= config.gain;
        }

        if amplitude_sum > 0.0 {
            value = _mm256_div_pd(
                value,
                _mm256_set1_pd(amplitude_sum),
            );
        }

        let mut result = [0.0_f64; 4];

        _mm256_storeu_pd(result.as_mut_ptr(), value);

        Some(result)
    }
}
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn noise2d_cells_unscaled_avx2_fma(
    ix: __m256i,
    iz: __m256i,
    fx: __m256,
    fz: __m256,
    seed: i32,
    gradient_x: __m256,
    gradient_z: __m256,
) -> __m256 {
    unsafe {
        let multiplier_x = _mm256_set1_epi32(0x8da6_b343_u32 as i32);
        let multiplier_z = _mm256_set1_epi32(0xd816_3841_u32 as i32);
        let seed_vector = _mm256_set1_epi32(seed);

        let product_x = _mm256_mullo_epi32(ix, multiplier_x);
        let product_z = _mm256_mullo_epi32(iz, multiplier_z);

        let hx0 = _mm256_xor_si256(product_x, seed_vector);
        let hx1 = _mm256_xor_si256(
            _mm256_add_epi32(product_x, multiplier_x),
            seed_vector,
        );
        let hz0 = product_z;
        let hz1 = _mm256_add_epi32(product_z, multiplier_z);

        let index00 = hash_to_gradient_index_avx2(_mm256_xor_si256(hx0, hz0));
        let index10 = hash_to_gradient_index_avx2(_mm256_xor_si256(hx1, hz0));
        let index01 = hash_to_gradient_index_avx2(_mm256_xor_si256(hx0, hz1));
        let index11 = hash_to_gradient_index_avx2(_mm256_xor_si256(hx1, hz1));

        let one = _mm256_set1_ps(1.0);
        let dx1 = _mm256_sub_ps(fx, one);
        let dz1 = _mm256_sub_ps(fz, one);

        let n00 = corner_dot_avx2_fma(index00, fx, fz, gradient_x, gradient_z);
        let n10 = corner_dot_avx2_fma(index10, dx1, fz, gradient_x, gradient_z);
        let n01 = corner_dot_avx2_fma(index01, fx, dz1, gradient_x, gradient_z);
        let n11 = corner_dot_avx2_fma(index11, dx1, dz1, gradient_x, gradient_z);

        let u = fade_avx2_fma(fx);
        let v = fade_avx2_fma(fz);

        let lower = lerp_avx2_fma(n00, n10, u);
        let upper = lerp_avx2_fma(n01, n11, u);

        lerp_avx2_fma(lower, upper, v)
    }
}
#[inline]
fn hash2_i64(x: i64, z: i64, seed: i32) -> u32 {
    if let (Ok(x32), Ok(z32)) = (i32::try_from(x), i32::try_from(z)) {
        return hash2(x32, z32, seed);
    }

    let mut h = (x as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (z as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (seed as u32 as u64);

    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);

    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);

    h ^= h >> 31;

    (h as u32) ^ (h >> 32) as u32
}

#[inline]
fn split_cell(value: f64) -> Option<(i64, f64)> {
    const I64_LIMIT: f64 = i64::MAX as f64;

    if !value.is_finite() {
        return None;
    }

    let floor = value.floor();

    if floor < -I64_LIMIT || floor >= I64_LIMIT {
        return None;
    }

    Some((floor as i64, value - floor))
}

#[inline]
fn fade_f64(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    a + t * (b - a)
}

#[inline]
fn gradient_dot_i64_f64(
    ix: i64,
    iz: i64,
    dx: f64,
    dz: f64,
    seed: i32,
) -> f64 {
    let index = (hash2_i64(ix, iz, seed) & 7) as usize;

    GRADIENT_X_F64[index] * dx
        + GRADIENT_Z_F64[index] * dz
}

#[inline]
fn noise2d_dvec2_f64(point: DVec2, seed: i32) -> Option<f64> {
    let (ix, fx) = split_cell(point.x)?;
    let (iz, fz) = split_cell(point.y)?;

    let n00 = gradient_dot_i64_f64(ix, iz, fx, fz, seed);

    let n10 = gradient_dot_i64_f64(
        ix.wrapping_add(1),
        iz,
        fx - 1.0,
        fz,
        seed,
    );

    let n01 = gradient_dot_i64_f64(
        ix,
        iz.wrapping_add(1),
        fx,
        fz - 1.0,
        seed,
    );

    let n11 = gradient_dot_i64_f64(
        ix.wrapping_add(1),
        iz.wrapping_add(1),
        fx - 1.0,
        fz - 1.0,
        seed,
    );

    let u = fade_f64(fx);
    let v = fade_f64(fz);

    Some(
        lerp_f64(
            lerp_f64(n00, n10, u),
            lerp_f64(n01, n11, u),
            v,
        ) * NOISE_SCALE_F64,
    )
}

pub fn fbm_f64(config: &NoiseConfig, point: DVec2) -> Option<f64> {
    let mut frequency = config.frequency;
    let mut amplitude = 1.0_f64;
    let mut amplitude_sum = 0.0_f64;
    let mut value = 0.0_f64;

    for octave in 0..config.octaves {
        let seed = config.seed.wrapping_add(
            (octave as i32).wrapping_mul(1013),
        );

        let sample = DVec2::new(
            point.x * frequency,
            point.y * frequency,
        );

        value += noise2d_dvec2_f64(sample, seed)? * amplitude;

        amplitude_sum += amplitude;
        frequency *= config.lacunarity;
        amplitude *= config.gain;
    }

    Some(if amplitude_sum > 0.0 {
        value / amplitude_sum
    } else {
        0.0
    })
}

#[inline]
fn gradient_dot_i64_f32(
    ix: i64,
    iz: i64,
    dx: f32,
    dz: f32,
    seed: i32,
) -> f32 {
    let index = (hash2_i64(ix, iz, seed) & 7) as usize;

    GRADIENT_X[index] * dx
        + GRADIENT_Z[index] * dz
}

#[inline]
fn noise2d_dvec2_f32(point: DVec2, seed: i32) -> Option<f32> {
    let (ix, fx64) = split_cell(point.x)?;
    let (iz, fz64) = split_cell(point.y)?;

    let fx = fx64 as f32;
    let fz = fz64 as f32;

    let n00 = gradient_dot_i64_f32(ix, iz, fx, fz, seed);

    let n10 = gradient_dot_i64_f32(
        ix.wrapping_add(1),
        iz,
        fx - 1.0,
        fz,
        seed,
    );

    let n01 = gradient_dot_i64_f32(
        ix,
        iz.wrapping_add(1),
        fx,
        fz - 1.0,
        seed,
    );

    let n11 = gradient_dot_i64_f32(
        ix.wrapping_add(1),
        iz.wrapping_add(1),
        fx - 1.0,
        fz - 1.0,
        seed,
    );

    let u = fade(fx);
    let v = fade(fz);

    Some(
        lerp(
            lerp(n00, n10, u),
            lerp(n01, n11, u),
            v,
        ) * NOISE_SCALE,
    )
}

pub fn fbm_dvec2_f32(
    config: &NoiseConfig,
    point: DVec2,
) -> Option<f32> {
    let mut frequency = config.frequency;
    let lacunarity = config.lacunarity;
    let gain = config.gain as f32;

    let mut amplitude = 1.0_f32;
    let mut amplitude_sum = 0.0_f32;
    let mut value = 0.0_f32;

    for octave in 0..config.octaves {
        let seed = config.seed.wrapping_add(
            (octave as i32).wrapping_mul(1013),
        );

        let sample = DVec2::new(
            point.x * frequency,
            point.y * frequency,
        );

        value += noise2d_dvec2_f32(sample, seed)? * amplitude;

        amplitude_sum += amplitude;
        frequency *= lacunarity;
        amplitude *= gain;
    }

    Some(if amplitude_sum > 0.0 {
        value / amplitude_sum
    } else {
        0.0
    })
}
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn hash2_neon(
    x: uint32x4_t,
    z: uint32x4_t,
    seed: i32,
) -> uint32x4_t {
    unsafe {
        let mut h = veorq_u32(
            vmulq_u32(x, vdupq_n_u32(0x8da6_b343)),
            vmulq_u32(z, vdupq_n_u32(0xd816_3841)),
        );

        h = veorq_u32(h, vdupq_n_u32(seed as u32));
        h = veorq_u32(h, vshrq_n_u32::<13>(h));
        h = vmulq_u32(h, vdupq_n_u32(0x85eb_ca6b));

        veorq_u32(h, vshrq_n_u32::<16>(h))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gradient_dot_neon(
    ix: uint32x4_t,
    iz: uint32x4_t,
    dx: float32x4_t,
    dz: float32x4_t,
    seed: i32,
) -> float32x4_t {
    unsafe {
        let indices = vandq_u32(
            hash2_neon(ix, iz, seed),
            vdupq_n_u32(7),
        );

        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let diagonal = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);

        let two_i = vdupq_n_u32(2);
        let four_i = vdupq_n_u32(4);

        let x_unit = vcltq_u32(indices, two_i);
        let x_diagonal = vcgeq_u32(indices, four_i);
        let x_negative = vtstq_u32(indices, vdupq_n_u32(1));

        let gx_abs = vbslq_f32(
            x_unit,
            one,
            vbslq_f32(x_diagonal, diagonal, zero),
        );

        let gx = vbslq_f32(
            x_negative,
            vnegq_f32(gx_abs),
            gx_abs,
        );

        let z_nonzero = vcgeq_u32(indices, two_i);
        let z_unit = vcltq_u32(indices, four_i);

        let z_negative = vorrq_u32(
            vceqq_u32(indices, vdupq_n_u32(3)),
            vandq_u32(
                vcgeq_u32(indices, four_i),
                vtstq_u32(indices, two_i),
            ),
        );

        let gz_abs = vbslq_f32(z_unit, one, diagonal);

        let gz_signed = vbslq_f32(
            z_negative,
            vnegq_f32(gz_abs),
            gz_abs,
        );

        let gz = vbslq_f32(z_nonzero, gz_signed, zero);

        vaddq_f32(
            vmulq_f32(gx, dx),
            vmulq_f32(gz, dz),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fade_neon(t: float32x4_t) -> float32x4_t {
    unsafe {
        let t2 = vmulq_f32(t, t);
        let t3 = vmulq_f32(t2, t);

        let inner = vaddq_f32(
            vmulq_f32(
                t,
                vsubq_f32(
                    vmulq_f32(t, vdupq_n_f32(6.0)),
                    vdupq_n_f32(15.0),
                ),
            ),
            vdupq_n_f32(10.0),
        );

        vmulq_f32(t3, inner)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn lerp_neon(
    a: float32x4_t,
    b: float32x4_t,
    t: float32x4_t,
) -> float32x4_t {
    unsafe {
        vaddq_f32(
            a,
            vmulq_f32(t, vsubq_f32(b, a)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn noise2d_cells_neon(
    ix: uint32x4_t,
    iz: uint32x4_t,
    fx: float32x4_t,
    fz: float32x4_t,
    seed: i32,
) -> float32x4_t {
    unsafe {
        let one_i = vdupq_n_u32(1);
        let one = vdupq_n_f32(1.0);

        let ix1 = vaddq_u32(ix, one_i);
        let iz1 = vaddq_u32(iz, one_i);

        let n00 = gradient_dot_neon(
            ix, iz, fx, fz, seed,
        );

        let n10 = gradient_dot_neon(
            ix1,
            iz,
            vsubq_f32(fx, one),
            fz,
            seed,
        );

        let n01 = gradient_dot_neon(
            ix,
            iz1,
            fx,
            vsubq_f32(fz, one),
            seed,
        );

        let n11 = gradient_dot_neon(
            ix1,
            iz1,
            vsubq_f32(fx, one),
            vsubq_f32(fz, one),
            seed,
        );

        let u = fade_neon(fx);
        let v = fade_neon(fz);

        let lower = lerp_neon(n00, n10, u);
        let upper = lerp_neon(n01, n11, u);

        vmulq_f32(
            lerp_neon(lower, upper, v),
            vdupq_n_f32(NOISE_SCALE),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn noise2d_neon(
    x: float32x4_t,
    z: float32x4_t,
    seed: i32,
) -> float32x4_t {
    unsafe {
        let floor_x = vrndmq_f32(x);
        let floor_z = vrndmq_f32(z);

        let ix = vreinterpretq_u32_s32(
            vcvtq_s32_f32(floor_x),
        );

        let iz = vreinterpretq_u32_s32(
            vcvtq_s32_f32(floor_z),
        );

        let fx = vsubq_f32(x, floor_x);
        let fz = vsubq_f32(z, floor_z);

        noise2d_cells_neon(ix, iz, fx, fz, seed)
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn fbm_neon(
    config: &NoiseConfig,
    x: float32x4_t,
    z: float32x4_t,
) -> float32x4_t {
    unsafe {
        let mut frequency = config.frequency as f32;
        let lacunarity = config.lacunarity as f32;
        let gain = config.gain as f32;

        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;
        let mut value = vdupq_n_f32(0.0);

        for octave in 0..config.octaves {
            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            let sx = vmulq_f32(
                x,
                vdupq_n_f32(frequency),
            );

            let sz = vmulq_f32(
                z,
                vdupq_n_f32(frequency),
            );

            let octave_value = noise2d_neon(sx, sz, seed);

            value = vaddq_f32(
                value,
                vmulq_f32(
                    octave_value,
                    vdupq_n_f32(amplitude),
                ),
            );

            amplitude_sum += amplitude;
            frequency *= lacunarity;
            amplitude *= gain;
        }

        if amplitude_sum > 0.0 {
            vdivq_f32(value, vdupq_n_f32(amplitude_sum))
        } else {
            vdupq_n_f32(0.0)
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn fbm_dvec2_f32_neon(
    config: &NoiseConfig,
    points: &[DVec2; 4],
) -> Option<[f32; 4]> {
    unsafe {
        let mut frequency = config.frequency;
        let lacunarity = config.lacunarity;
        let gain = config.gain as f32;

        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;
        let mut value = vdupq_n_f32(0.0);

        for octave in 0..config.octaves {
            let mut ix_values = [0_u32; 4];
            let mut iz_values = [0_u32; 4];
            let mut fx_values = [0.0_f32; 4];
            let mut fz_values = [0.0_f32; 4];

            for lane in 0..4 {
                let (ix, fx) = split_cell(
                    points[lane].x * frequency,
                )?;

                let (iz, fz) = split_cell(
                    points[lane].y * frequency,
                )?;

                if ix < i32::MIN as i64
                    || ix >= i32::MAX as i64
                    || iz < i32::MIN as i64
                    || iz >= i32::MAX as i64
                {
                    return None;
                }

                ix_values[lane] = ix as i32 as u32;
                iz_values[lane] = iz as i32 as u32;
                fx_values[lane] = fx as f32;
                fz_values[lane] = fz as f32;
            }

            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            let noise = noise2d_cells_neon(
                vld1q_u32(ix_values.as_ptr()),
                vld1q_u32(iz_values.as_ptr()),
                vld1q_f32(fx_values.as_ptr()),
                vld1q_f32(fz_values.as_ptr()),
                seed,
            );

            value = vaddq_f32(
                value,
                vmulq_f32(
                    noise,
                    vdupq_n_f32(amplitude),
                ),
            );

            amplitude_sum += amplitude;
            frequency *= lacunarity;
            amplitude *= gain;
        }

        if amplitude_sum > 0.0 {
            value = vdivq_f32(
                value,
                vdupq_n_f32(amplitude_sum),
            );
        }

        let mut result = [0.0_f32; 4];
        vst1q_f32(result.as_mut_ptr(), value);

        Some(result)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fade_neon_f64(t: float64x2_t) -> float64x2_t {
    unsafe {
        let t2 = vmulq_f64(t, t);
        let t3 = vmulq_f64(t2, t);

        let inner = vaddq_f64(
            vmulq_f64(
                t,
                vsubq_f64(
                    vmulq_f64(t, vdupq_n_f64(6.0)),
                    vdupq_n_f64(15.0),
                ),
            ),
            vdupq_n_f64(10.0),
        );

        vmulq_f64(t3, inner)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn lerp_neon_f64(
    a: float64x2_t,
    b: float64x2_t,
    t: float64x2_t,
) -> float64x2_t {
    unsafe {
        vaddq_f64(
            a,
            vmulq_f64(t, vsubq_f64(b, a)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn fbm_dvec2_f64_neon(
    config: &NoiseConfig,
    points: &[DVec2; 2],
) -> Option<[f64; 2]> {
    unsafe {
        let mut frequency = config.frequency;
        let mut amplitude = 1.0_f64;
        let mut amplitude_sum = 0.0_f64;
        let mut value = vdupq_n_f64(0.0);

        for octave in 0..config.octaves {
            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            let mut fx_values = [0.0_f64; 2];
            let mut fz_values = [0.0_f64; 2];

            let mut gx00 = [0.0_f64; 2];
            let mut gz00 = [0.0_f64; 2];
            let mut gx10 = [0.0_f64; 2];
            let mut gz10 = [0.0_f64; 2];
            let mut gx01 = [0.0_f64; 2];
            let mut gz01 = [0.0_f64; 2];
            let mut gx11 = [0.0_f64; 2];
            let mut gz11 = [0.0_f64; 2];

            for lane in 0..2 {
                let (ix, fx) = split_cell(
                    points[lane].x * frequency,
                )?;

                let (iz, fz) = split_cell(
                    points[lane].y * frequency,
                )?;

                let ix1 = ix.wrapping_add(1);
                let iz1 = iz.wrapping_add(1);

                let i00 = (hash2_i64(ix, iz, seed) & 7) as usize;
                let i10 = (hash2_i64(ix1, iz, seed) & 7) as usize;
                let i01 = (hash2_i64(ix, iz1, seed) & 7) as usize;
                let i11 = (hash2_i64(ix1, iz1, seed) & 7) as usize;

                fx_values[lane] = fx;
                fz_values[lane] = fz;

                gx00[lane] = GRADIENT_X_F64[i00];
                gz00[lane] = GRADIENT_Z_F64[i00];

                gx10[lane] = GRADIENT_X_F64[i10];
                gz10[lane] = GRADIENT_Z_F64[i10];

                gx01[lane] = GRADIENT_X_F64[i01];
                gz01[lane] = GRADIENT_Z_F64[i01];

                gx11[lane] = GRADIENT_X_F64[i11];
                gz11[lane] = GRADIENT_Z_F64[i11];
            }

            let fx = vld1q_f64(fx_values.as_ptr());
            let fz = vld1q_f64(fz_values.as_ptr());

            let n00 = vaddq_f64(
                vmulq_f64(vld1q_f64(gx00.as_ptr()), fx),
                vmulq_f64(vld1q_f64(gz00.as_ptr()), fz),
            );

            let n10 = vaddq_f64(
                vmulq_f64(vld1q_f64(gx10.as_ptr()), vsubq_f64(fx, vdupq_n_f64(1.0))),
                vmulq_f64(vld1q_f64(gz10.as_ptr()), fz),
            );

            let n01 = vaddq_f64(
                vmulq_f64(vld1q_f64(gx01.as_ptr()), fx),
                vmulq_f64(vld1q_f64(gz01.as_ptr()), vsubq_f64(fz, vdupq_n_f64(1.0))),
            );

            let n11 = vaddq_f64(
                vmulq_f64(vld1q_f64(gx11.as_ptr()), vsubq_f64(fx, vdupq_n_f64(1.0))),
                vmulq_f64(vld1q_f64(gz11.as_ptr()), vsubq_f64(fz, vdupq_n_f64(1.0))),
            );

            let u = fade_neon_f64(fx);
            let v = fade_neon_f64(fz);

            let lower = lerp_neon_f64(n00, n10, u);
            let upper = lerp_neon_f64(n01, n11, u);

            let noise = vmulq_f64(
                lerp_neon_f64(lower, upper, v),
                vdupq_n_f64(NOISE_SCALE_F64),
            );

            value = vaddq_f64(
                value,
                vmulq_f64(noise, vdupq_n_f64(amplitude)),
            );

            amplitude_sum += amplitude;
            frequency *= config.lacunarity;
            amplitude *= config.gain;
        }

        if amplitude_sum > 0.0 {
            value = vdivq_f64(
                value,
                vdupq_n_f64(amplitude_sum),
            );
        }

        let mut result = [0.0_f64; 2];
        vst1q_f64(result.as_mut_ptr(), value);

        Some(result)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn fbm_dvec2_f32_avx2(
    config: &NoiseConfig,
    points: &[DVec2; 8],
) -> Option<[f32; 8]> {
    unsafe {
        let mut frequency = config.frequency;
        let lacunarity = config.lacunarity;
        let gain = config.gain as f32;

        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;
        let mut value = _mm256_setzero_ps();

        let mut fx_values = [0.0_f32; 8];
        let mut fz_values = [0.0_f32; 8];

        let mut gx00 = [0.0_f32; 8];
        let mut gz00 = [0.0_f32; 8];
        let mut gx10 = [0.0_f32; 8];
        let mut gz10 = [0.0_f32; 8];
        let mut gx01 = [0.0_f32; 8];
        let mut gz01 = [0.0_f32; 8];
        let mut gx11 = [0.0_f32; 8];
        let mut gz11 = [0.0_f32; 8];

        for octave in 0..config.octaves {
            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            for lane in 0..8 {
                let x = points[lane].x * frequency;
                let z = points[lane].y * frequency;

                let (ix, fx64) = split_cell(x)?;
                let (iz, fz64) = split_cell(z)?;

                let fx = fx64 as f32;
                let fz = fz64 as f32;

                fx_values[lane] = fx;
                fz_values[lane] = fz;

                let i00 = (hash2_i64(ix, iz, seed) & 7) as usize;
                let i10 = (hash2_i64(ix.wrapping_add(1), iz, seed) & 7) as usize;
                let i01 = (hash2_i64(ix, iz.wrapping_add(1), seed) & 7) as usize;
                let i11 = (hash2_i64(ix.wrapping_add(1), iz.wrapping_add(1), seed) & 7) as usize;

                gx00[lane] = GRADIENT_X[i00];
                gz00[lane] = GRADIENT_Z[i00];

                gx10[lane] = GRADIENT_X[i10];
                gz10[lane] = GRADIENT_Z[i10];

                gx01[lane] = GRADIENT_X[i01];
                gz01[lane] = GRADIENT_Z[i01];

                gx11[lane] = GRADIENT_X[i11];
                gz11[lane] = GRADIENT_Z[i11];
            }

            let fx = _mm256_loadu_ps(fx_values.as_ptr());
            let fz = _mm256_loadu_ps(fz_values.as_ptr());

            let one = _mm256_set1_ps(1.0);

            let dx0 = fx;
            let dz0 = fz;
            let dx1 = _mm256_sub_ps(fx, one);
            let dz1 = _mm256_sub_ps(fz, one);

            let n00 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(gx00.as_ptr()), dx0),
                _mm256_mul_ps(_mm256_loadu_ps(gz00.as_ptr()), dz0),
            );

            let n10 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(gx10.as_ptr()), dx1),
                _mm256_mul_ps(_mm256_loadu_ps(gz10.as_ptr()), dz0),
            );

            let n01 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(gx01.as_ptr()), dx0),
                _mm256_mul_ps(_mm256_loadu_ps(gz01.as_ptr()), dz1),
            );

            let n11 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(gx11.as_ptr()), dx1),
                _mm256_mul_ps(_mm256_loadu_ps(gz11.as_ptr()), dz1),
            );

            let u = fade_avx2(fx);
            let v = fade_avx2(fz);

            let lower = lerp_avx2(n00, n10, u);
            let upper = lerp_avx2(n01, n11, u);

            let noise = _mm256_mul_ps(
                lerp_avx2(lower, upper, v),
                _mm256_set1_ps(NOISE_SCALE),
            );

            value = _mm256_add_ps(
                value,
                _mm256_mul_ps(noise, _mm256_set1_ps(amplitude)),
            );

            amplitude_sum += amplitude;
            frequency *= lacunarity;
            amplitude *= gain;
        }

        if amplitude_sum > 0.0 {
            value = _mm256_div_ps(value, _mm256_set1_ps(amplitude_sum));
        }

        let mut result = [0.0_f32; 8];
        _mm256_storeu_ps(result.as_mut_ptr(), value);

        Some(result)
    }
}



#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fbm_dvec2_f32_avx2_fma(
    config: &NoiseConfig,
    points: &[DVec2; 8],
) -> Option<[f32; 8]> {
    unsafe {
        let gain = config.gain as f32;

        let mut max_frequency = 0.0_f64;
        let mut frequency = config.frequency;
        let mut amplitude = 1.0_f32;
        let mut amplitude_sum = 0.0_f32;

        for _ in 0..config.octaves {
            if !frequency.is_finite() {
                return None;
            }

            max_frequency = max_frequency.max(frequency.abs());
            amplitude_sum += amplitude;
            frequency *= config.lacunarity;
            amplitude *= gain;
        }

        if !(amplitude_sum > 0.0) {
            return Some([0.0_f32; 8]);
        }

        let (x_low, x_high, z_low, z_high) =
            deinterleave_dvec2_avx2_permuted(points);

        let abs_mask = _mm256_castsi256_pd(
            _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF),
        );
        let coordinate_limit = _mm256_set1_pd(2.0e9 / max_frequency);

        let x_valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(
                _mm256_and_pd(x_low, abs_mask),
                coordinate_limit,
            ),
            _mm256_cmp_pd::<_CMP_LT_OQ>(
                _mm256_and_pd(x_high, abs_mask),
                coordinate_limit,
            ),
        );

        let z_valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LT_OQ>(
                _mm256_and_pd(z_low, abs_mask),
                coordinate_limit,
            ),
            _mm256_cmp_pd::<_CMP_LT_OQ>(
                _mm256_and_pd(z_high, abs_mask),
                coordinate_limit,
            ),
        );

        if _mm256_movemask_pd(_mm256_and_pd(x_valid, z_valid)) != 0xF {
            return None;
        }

        let gradient_x = _mm256_loadu_ps(GRADIENT_X.as_ptr());
        let gradient_z = _mm256_loadu_ps(GRADIENT_Z.as_ptr());

        let mut frequency = config.frequency;
        let mut amplitude = 1.0_f32;
        let mut value = _mm256_setzero_ps();

        for octave in 0..config.octaves {
            let frequency_pd = _mm256_set1_pd(frequency);

            let (ix, fx) = cell_and_fraction_avx2(x_low, x_high, frequency_pd);
            let (iz, fz) = cell_and_fraction_avx2(z_low, z_high, frequency_pd);

            let seed = config.seed.wrapping_add(
                (octave as i32).wrapping_mul(1013),
            );

            let noise = noise2d_cells_unscaled_avx2_fma(
                ix,
                iz,
                fx,
                fz,
                seed,
                gradient_x,
                gradient_z,
            );

            value = _mm256_fmadd_ps(
                noise,
                _mm256_set1_ps(amplitude),
                value,
            );

            frequency *= config.lacunarity;
            amplitude *= gain;
        }

        let normalized = _mm256_mul_ps(
            value,
            _mm256_set1_ps(NOISE_SCALE / amplitude_sum),
        );

        let ordered = _mm256_permutevar8x32_ps(
            normalized,
            _mm256_setr_epi32(0, 2, 1, 3, 4, 6, 5, 7),
        );

        let mut result = [0.0_f32; 8];
        _mm256_storeu_ps(result.as_mut_ptr(), ordered);

        Some(result)
    }
}