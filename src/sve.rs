use crate::compiler::{Axis, GenPoint, GenerationError, Instruction};
use crate::presets::CompiledPreset;

#[repr(C)]
struct SveInstruction {
    op: u32,
    dst: u32,
    a: u32,
    b: u32,
    noise: u32,
    value_f32: f32,
    value_f64: f64,
}

#[repr(C)]
struct SveNoiseConfig {
    seed: i32,
    octaves: usize,
    frequency: f64,
    lacunarity: f64,
    gain: f64,
}

unsafe extern "C" {
    fn noisy_sve_execute_f32(
        instructions: *const SveInstruction,
        instruction_count: usize,
        noises: *const SveNoiseConfig,
        noise_count: usize,
        register_count: usize,
        output_register: u32,
        x: *const f32,
        z: *const f32,
        x64: *const f64,
        z64: *const f64,
        precise_fbm: i32,
        output: *mut f32,
        count: usize,
    ) -> usize;

    fn noisy_sve_execute_f64(
        instructions: *const SveInstruction,
        instruction_count: usize,
        noises: *const SveNoiseConfig,
        noise_count: usize,
        register_count: usize,
        output_register: u32,
        x: *const f64,
        z: *const f64,
        output: *mut f64,
        count: usize,
    ) -> usize;
}

fn prepare(preset: &CompiledPreset) -> (Vec<SveInstruction>, Vec<SveNoiseConfig>) {
    let instructions = preset
        .program
        .instructions
        .iter()
        .map(|instruction| {
            let mut result = SveInstruction {
                op: 0,
                dst: 0,
                a: 0,
                b: 0,
                noise: 0,
                value_f32: 0.0,
                value_f64: 0.0,
            };

            match *instruction {
                Instruction::Input { dst, axis } => {
                    result.op = match axis {
                        Axis::X => 0,
                        Axis::Z => 1,
                    };
                    result.dst = dst as u32;
                }
                Instruction::Constant {
                    dst,
                    value_f32,
                    value_f64,
                } => {
                    result.op = 2;
                    result.dst = dst as u32;
                    result.value_f32 = value_f32;
                    result.value_f64 = value_f64;
                }
                Instruction::Add { dst, a, b } => {
                    result.op = 3;
                    result.dst = dst as u32;
                    result.a = a as u32;
                    result.b = b as u32;
                }
                Instruction::Sub { dst, a, b } => {
                    result.op = 4;
                    result.dst = dst as u32;
                    result.a = a as u32;
                    result.b = b as u32;
                }
                Instruction::Mul { dst, a, b } => {
                    result.op = 5;
                    result.dst = dst as u32;
                    result.a = a as u32;
                    result.b = b as u32;
                }
                Instruction::Div { dst, a, b } => {
                    result.op = 6;
                    result.dst = dst as u32;
                    result.a = a as u32;
                    result.b = b as u32;
                }
                Instruction::Fbm { dst, noise } => {
                    result.op = 7;
                    result.dst = dst as u32;
                    result.noise = noise as u32;
                }
                Instruction::Ridge { dst, source } => {
                    result.op = 8;
                    result.dst = dst as u32;
                    result.a = source as u32;
                }
                Instruction::Abs { dst, source } => {
                    result.op = 9;
                    result.dst = dst as u32;
                    result.a = source as u32;
                }
            }

            result
        })
        .collect();

    let noises = preset
        .noises
        .iter()
        .map(|noise| SveNoiseConfig {
            seed: noise.seed,
            octaves: noise.octaves,
            frequency: noise.frequency,
            lacunarity: noise.lacunarity,
            gain: noise.gain,
        })
        .collect();

    (instructions, noises)
}

fn finish<T>(status: usize, count: usize, output: Vec<T>) -> Result<Vec<T>, GenerationError> {
    if status == count {
        Ok(output)
    } else if status < count {
        Err(GenerationError::CoordinateOutOfRange { index: status })
    } else {
        Err(GenerationError::InvalidProgram)
    }
}

pub fn execute_f32<P: GenPoint>(
    preset: &CompiledPreset,
    points: &[P],
) -> Result<Vec<f32>, GenerationError> {
    let (instructions, noises) = prepare(preset);

    let x = points
        .iter()
        .map(|point| point.coordinates_f32().0)
        .collect::<Vec<_>>();
    let z = points
        .iter()
        .map(|point| point.coordinates_f32().1)
        .collect::<Vec<_>>();

    let precise = P::PRECISE_F32_FBM;
    let x64 = if precise {
        points
            .iter()
            .map(|point| point.coordinates_f64().0)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let z64 = if precise {
        points
            .iter()
            .map(|point| point.coordinates_f64().1)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let mut output = vec![0.0_f32; points.len()];

    let status = unsafe {
        noisy_sve_execute_f32(
            instructions.as_ptr(),
            instructions.len(),
            noises.as_ptr(),
            noises.len(),
            preset.program.register_count,
            preset.program.output as u32,
            x.as_ptr(),
            z.as_ptr(),
            if precise { x64.as_ptr() } else { std::ptr::null() },
            if precise { z64.as_ptr() } else { std::ptr::null() },
            i32::from(precise),
            output.as_mut_ptr(),
            points.len(),
        )
    };

    finish(status, points.len(), output)
}

pub fn execute_f64<P: GenPoint>(
    preset: &CompiledPreset,
    points: &[P],
) -> Result<Vec<f64>, GenerationError> {
    let (instructions, noises) = prepare(preset);

    let x = points
        .iter()
        .map(|point| point.coordinates_f64().0)
        .collect::<Vec<_>>();
    let z = points
        .iter()
        .map(|point| point.coordinates_f64().1)
        .collect::<Vec<_>>();

    let mut output = vec![0.0_f64; points.len()];

    let status = unsafe {
        noisy_sve_execute_f64(
            instructions.as_ptr(),
            instructions.len(),
            noises.as_ptr(),
            noises.len(),
            preset.program.register_count,
            preset.program.output as u32,
            x.as_ptr(),
            z.as_ptr(),
            output.as_mut_ptr(),
            points.len(),
        )
    };

    finish(status, points.len(), output)
}
