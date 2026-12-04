//! Fused interleaved rotary on Metal.
//!
//! The reference path is contiguous + reshape + narrow + neg + cat +
//! broadcast_mul + add. On f32 those views hit Candle's strided/braodcast
//! kernels, whose per-element index math is the dominant cost of a RoFormer
//! attention block. One kernel reads the strided q/k directly and writes a
//! contiguous result on Candle's own command queue.

use std::sync::Mutex;

use candle_core::metal_backend::MetalDevice;
use candle_core::{DType, Device, Error, Result, Storage, Tensor};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RotaryParams {
    uint b;
    uint h;
    uint s;
    uint d;
    int st0;
    int st1;
    int st2;
    int st3;
    uint offset;
};

kernel void rotary_f32(
    const device float* x [[buffer(0)]],
    const device float* cos_t [[buffer(1)]],
    const device float* sin_t [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant RotaryParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    uint total = p.b * p.h * p.s * p.d;
    if (idx >= total) return;
    uint d_i = idx % p.d;
    uint t = idx / p.d;
    uint s_i = t % p.s;
    t /= p.s;
    uint h_i = t % p.h;
    uint b_i = t / p.h;
    uint xi = p.offset + b_i * uint(p.st0) + h_i * uint(p.st1) + s_i * uint(p.st2) + d_i * uint(p.st3);
    float v = x[xi];
    float rot = (d_i % 2 == 0) ? -x[xi + uint(p.st3)] : x[xi - uint(p.st3)];
    uint ci = s_i * p.d + d_i;
    y[idx] = v * cos_t[ci] + rot * sin_t[ci];
}
"#;

#[repr(C)]
struct RotaryParams {
    b: u32,
    h: u32,
    s: u32,
    d: u32,
    st0: i32,
    st1: i32,
    st2: i32,
    st3: i32,
    offset: u32,
}

static PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

fn pipeline(device: &MetalDevice) -> Result<ComputePipeline> {
    let mut guard = PIPELINE
        .lock()
        .map_err(|_| Error::Msg("metal rotary pipeline lock poisoned".to_string()))?;
    if let Some(pipeline) = guard.as_ref() {
        return Ok(pipeline.clone());
    }
    let library = device
        .metal_device()
        .new_library_with_source(SOURCE, None)
        .map_err(|error| Error::Msg(format!("metal compile: {error}")))?;
    let function = library
        .get_function("rotary_f32", None)
        .map_err(|error| Error::Msg(format!("metal function: {error}")))?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|error| Error::Msg(format!("metal pipeline: {error}")))?;
    *guard = Some(pipeline.clone());
    Ok(pipeline)
}

fn metal_buffer(tensor: &Tensor) -> Result<Buffer> {
    let (storage, _) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(storage) => Ok(storage.buffer().clone()),
        _ => Err(Error::Msg("rotary kernel requires Metal storage".to_string())),
    }
}

/// `x * cos + rotate_half_interleaved(x) * sin` for (b, h, s, d).
pub fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32 || cos.dtype() != DType::F32 || sin.dtype() != DType::F32 {
        return Ok(None);
    }
    if !matches!(x.device(), Device::Metal(_)) {
        return Ok(None);
    }
    let (b, h, s, d) = x.dims4()?;
    if d % 2 != 0 {
        return Ok(None);
    }
    let (cos_s, cos_d) = cos.dims2()?;
    if cos_s < s || cos_d != d {
        return Ok(None);
    }
    let device = x
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let (storage, layout) = x.storage_and_layout();
    let Storage::Metal(storage) = &*storage else {
        return Ok(None);
    };
    let strides = layout.stride();
    let count = b * h * s * d;
    let output = Tensor::zeros((b, h, s, d), DType::F32, x.device())?;
    let output_buffer = metal_buffer(&output)?;
    let input_buffer = storage.buffer().clone();
    let cos_buffer = metal_buffer(&cos.contiguous()?)?;
    let sin_buffer = metal_buffer(&sin.contiguous()?)?;
    let pipeline = pipeline(device)?;
    let params = RotaryParams {
        b: u32::try_from(b).unwrap_or(u32::MAX),
        h: u32::try_from(h).unwrap_or(u32::MAX),
        s: u32::try_from(s).unwrap_or(u32::MAX),
        d: u32::try_from(d).unwrap_or(u32::MAX),
        st0: i32::try_from(strides[0]).unwrap_or(i32::MAX),
        st1: i32::try_from(strides[1]).unwrap_or(i32::MAX),
        st2: i32::try_from(strides[2]).unwrap_or(i32::MAX),
        st3: i32::try_from(strides[3]).unwrap_or(i32::MAX),
        offset: u32::try_from(layout.start_offset()).unwrap_or(u32::MAX),
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder
        .as_ref()
        .set_input_buffer(0, Some(&input_buffer), 0);
    encoder
        .as_ref()
        .set_input_buffer(1, Some(&cos_buffer), 0);
    encoder
        .as_ref()
        .set_input_buffer(2, Some(&sin_buffer), 0);
    encoder.as_ref().set_output_buffer(3, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(4, &params);
    encoder.as_ref().dispatch_threads(
        MTLSize {
            width: count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    drop(encoder);
    Ok(Some(output))
}
