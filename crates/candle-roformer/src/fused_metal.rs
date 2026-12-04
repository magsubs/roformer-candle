//! Small fused Metal kernels for the RoFormer hot path.
//!
//! Candle's f32 strided/broadcast kernels do per-element index math and cost
//! milliseconds at these shapes. Norm, bias and the attention gate are the
//! repeated ones, so each becomes a single contiguous kernel on Candle's own
//! command queue.

use std::sync::Mutex;

use candle_core::metal_backend::MetalDevice;
use candle_core::{DType, Device, Error, Result, Storage, Tensor};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::MTLSize;

const RMS_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct RmsParams { uint rows; uint cols; float scale; };
kernel void rms_norm_f32(
    const device float* x [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    uint row = tg_pos.y;
    if (row >= p.rows) return;
    threadgroup float scratch[256];
    uint base = row * p.cols;
    float s = 0.0f;
    for (uint i = lane; i < p.cols; i += tg_size.x) {
        float v = x[base + i];
        s += v * v;
    }
    scratch[lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tg_size.x / 2; step > 0; step >>= 1) {
        if (lane < step) scratch[lane] += scratch[lane + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float factor = p.scale * rsqrt(scratch[0] + 1e-12f);
    for (uint i = lane; i < p.cols; i += tg_size.x) {
        y[base + i] = x[base + i] * factor * gamma[i];
    }
}
"#;

const BIAS_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct BiasParams { uint rows; uint cols; };
kernel void bias_add_f32(
    const device float* x [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant BiasParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.rows * p.cols) return;
    uint c = idx % p.cols;
    y[idx] = x[idx] + bias[c];
}
"#;

const GATE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct GateParams { uint b; uint h; uint s; uint d; };
kernel void gate_permute_f32(
    const device float* out [[buffer(0)]],
    const device float* gates [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GateParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint inner = p.h * p.d;
    uint total = p.b * p.s * inner;
    if (idx >= total) return;
    uint d_i = idx % p.d;
    uint t = idx / p.d;
    uint h_i = t % p.h;
    t /= p.h;
    uint s_i = t % p.s;
    uint b_i = t / p.s;
    uint si = ((b_i * p.h + h_i) * p.s + s_i) * p.d + d_i;
    uint gi = (b_i * p.h + h_i) * p.s + s_i;
    y[idx] = out[si] * gates[gi];
}
"#;

#[repr(C)]
struct RmsParams {
    rows: u32,
    cols: u32,
    scale: f32,
}

#[repr(C)]
struct BiasParams {
    rows: u32,
    cols: u32,
}

#[repr(C)]
struct GateParams {
    b: u32,
    h: u32,
    s: u32,
    d: u32,
}

static RMS_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);
static BIAS_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);
static GATE_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

fn pipeline(
    device: &MetalDevice,
    slot: &'static Mutex<Option<ComputePipeline>>,
    source: &str,
    name: &str,
) -> Result<ComputePipeline> {
    let mut guard = slot
        .lock()
        .map_err(|_| Error::Msg("metal fused pipeline lock poisoned".to_string()))?;
    if let Some(pipeline) = guard.as_ref() {
        return Ok(pipeline.clone());
    }
    let library = device
        .metal_device()
        .new_library_with_source(source, None)
        .map_err(|error| Error::Msg(format!("metal compile: {error}")))?;
    let function = library
        .get_function(name, None)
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
        _ => Err(Error::Msg("fused kernel requires Metal storage".to_string())),
    }
}

fn contiguous_f32(tensor: &Tensor) -> bool {
    tensor.dtype() == DType::F32
        && matches!(tensor.device(), Device::Metal(_))
        && tensor.layout().is_contiguous()
        && tensor.layout().start_offset() == 0
}

/// `x * scale * rsqrt(mean(x^2)) * gamma` over the last dim.
pub fn rms_norm(x: &Tensor, gamma: &Tensor, scale: f64) -> Result<Option<Tensor>> {
    if !contiguous_f32(x) || !contiguous_f32(gamma) {
        return Ok(None);
    }
    let dims = x.dims().to_vec();
    let Some(&cols) = dims.last() else {
        return Ok(None);
    };
    if cols == 0 || cols > 65_536 || gamma.elem_count() != cols {
        return Ok(None);
    }
    let rows = x.elem_count() / cols;
    let device = x
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros(dims, DType::F32, x.device())?;
    let input_buffer = metal_buffer(x)?;
    let gamma_buffer = metal_buffer(gamma)?;
    let output_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &RMS_PIPELINE, RMS_SOURCE, "rms_norm_f32")?;
    let params = RmsParams {
        rows: u32::try_from(rows).unwrap_or(u32::MAX),
        cols: u32::try_from(cols).unwrap_or(u32::MAX),
        scale: scale as f32,
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder
        .as_ref()
        .set_input_buffer(0, Some(&input_buffer), 0);
    encoder
        .as_ref()
        .set_input_buffer(1, Some(&gamma_buffer), 0);
    encoder.as_ref().set_output_buffer(2, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(3, &params);
    encoder.as_ref().dispatch_threads(
        MTLSize {
            width: 256,
            height: rows,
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

/// `x + bias` over the last dim of a contiguous 2-D tensor.
pub fn bias_add(x: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    if !contiguous_f32(x) || !contiguous_f32(bias) {
        return Ok(None);
    }
    let (rows, cols) = x.dims2()?;
    if bias.elem_count() != cols {
        return Ok(None);
    }
    let device = x
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros((rows, cols), DType::F32, x.device())?;
    let input_buffer = metal_buffer(x)?;
    let bias_buffer = metal_buffer(bias)?;
    let output_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &BIAS_PIPELINE, BIAS_SOURCE, "bias_add_f32")?;
    let params = BiasParams {
        rows: u32::try_from(rows).unwrap_or(u32::MAX),
        cols: u32::try_from(cols).unwrap_or(u32::MAX),
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder
        .as_ref()
        .set_input_buffer(0, Some(&input_buffer), 0);
    encoder.as_ref().set_input_buffer(1, Some(&bias_buffer), 0);
    encoder.as_ref().set_output_buffer(2, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(3, &params);
    encoder.as_ref().dispatch_threads(
        MTLSize {
            width: rows * cols,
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

/// `out[b,h,s,d] * gates[b,h,s]` written as contiguous `(b, s, h*d)`.
pub fn gate_permute(out: &Tensor, gates: &Tensor) -> Result<Option<Tensor>> {
    if !contiguous_f32(out) || !contiguous_f32(gates) {
        return Ok(None);
    }
    let (b, h, s, d) = out.dims4()?;
    if gates.dims() != [b, h, s] {
        return Ok(None);
    }
    let device = out
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros((b, s, h * d), DType::F32, out.device())?;
    let out_buffer = metal_buffer(out)?;
    let gates_buffer = metal_buffer(gates)?;
    let output_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &GATE_PIPELINE, GATE_SOURCE, "gate_permute_f32")?;
    let params = GateParams {
        b: u32::try_from(b).unwrap_or(u32::MAX),
        h: u32::try_from(h).unwrap_or(u32::MAX),
        s: u32::try_from(s).unwrap_or(u32::MAX),
        d: u32::try_from(d).unwrap_or(u32::MAX),
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder
        .as_ref()
        .set_input_buffer(0, Some(&out_buffer), 0);
    encoder
        .as_ref()
        .set_input_buffer(1, Some(&gates_buffer), 0);
    encoder.as_ref().set_output_buffer(2, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(3, &params);
    encoder.as_ref().dispatch_threads(
        MTLSize {
            width: b * h * s * d,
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

const ATTN_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define ROWS 16
#define BK 32
#define D 64
#define NTHREADS 256

struct AttnParams {
    uint b;
    uint h;
    uint s;
    uint heads;
    float scale;
};

kernel void flash_attn_f32(
    const device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qt = tg.x;
    uint bh = tg.y;
    uint b_i = bh / p.heads;
    uint h_i = bh % p.heads;
    uint q0 = qt * ROWS;
    if (q0 >= p.s) return;
    uint rows = min((uint)ROWS, p.s - q0);

    threadgroup float sQ[ROWS * D];
    threadgroup float sK[BK * D];
    threadgroup float sV[BK * D];
    threadgroup float sS[ROWS * BK];
    threadgroup float sO[ROWS * D];
    threadgroup float sM[ROWS];
    threadgroup float sL[ROWS];
    threadgroup float sA[ROWS];

    uint qbase = (bh * p.s + q0) * D;
    for (uint idx = tid; idx < rows * D; idx += NTHREADS) {
        sQ[idx] = q[qbase + idx];
    }
    for (uint idx = tid; idx < rows; idx += NTHREADS) {
        sM[idx] = -INFINITY;
        sL[idx] = 0.0f;
    }
    for (uint idx = tid; idx < ROWS * D; idx += NTHREADS) {
        sO[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < p.s; k0 += BK) {
        uint klen = min((uint)BK, p.s - k0);
        uint kbase = (bh * p.s + k0) * D;
        for (uint idx = tid; idx < klen * D; idx += NTHREADS) {
            sK[idx] = k[kbase + idx];
            sV[idx] = v[kbase + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < rows * BK; idx += NTHREADS) {
            uint r = idx / BK;
            uint c = idx % BK;
            float acc = 0.0f;
            if (c < klen) {
                for (uint d = 0; d < D; d++) {
                    acc += sQ[r * D + d] * sK[c * D + d];
                }
            }
            sS[idx] = acc * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < rows) {
            uint r = tid;
            float tile_max = -INFINITY;
            for (uint c = 0; c < klen; c++) {
                tile_max = max(tile_max, sS[r * BK + c]);
            }
            float old_m = sM[r];
            float new_m = max(old_m, tile_max);
            float alpha = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
            sM[r] = new_m;
            sL[r] *= alpha;
            sA[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < rows * D; idx += NTHREADS) {
            uint r = idx / D;
            sO[idx] *= sA[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < rows * BK; idx += NTHREADS) {
            uint r = idx / BK;
            uint c = idx % BK;
            float pval = (c < klen) ? exp(sS[idx] - sM[r]) : 0.0f;
            sS[idx] = pval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < rows) {
            uint r = tid;
            float sum = 0.0f;
            for (uint c = 0; c < klen; c++) sum += sS[r * BK + c];
            sL[r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < rows * D; idx += NTHREADS) {
            uint r = idx / D;
            uint d = idx % D;
            float acc = 0.0f;
            for (uint c = 0; c < klen; c++) {
                acc += sS[r * BK + c] * sV[c * D + d];
            }
            sO[idx] += acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ybase = (bh * p.s + q0) * D;
    for (uint idx = tid; idx < rows * D; idx += NTHREADS) {
        uint r = idx / D;
        y[ybase + idx] = sO[idx] / sL[r];
    }
}
"#;

static ATTN_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

/// Non-causal f32 FlashAttention for head_dim 64, contiguous q/k/v.
/// Spike only: measured ~10x slower than candle's sdpa; kept for reference.
pub fn flash_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Option<Tensor>> {
    if !contiguous_f32(q) || !contiguous_f32(k) || !contiguous_f32(v) {
        return Ok(None);
    }
    let (b, heads, s, d) = q.dims4()?;
    if d != 64 || k.dims() != q.dims() || v.dims() != q.dims() {
        return Ok(None);
    }
    let device = q
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros((b, heads, s, d), DType::F32, q.device())?;
    let q_buffer = metal_buffer(q)?;
    let k_buffer = metal_buffer(k)?;
    let v_buffer = metal_buffer(v)?;
    let y_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &ATTN_PIPELINE, ATTN_SOURCE, "flash_attn_f32")?;
    let params = AttnParams {
        b: u32::try_from(b).unwrap_or(u32::MAX),
        h: u32::try_from(heads).unwrap_or(u32::MAX),
        s: u32::try_from(s).unwrap_or(u32::MAX),
        heads: u32::try_from(heads).unwrap_or(u32::MAX),
        scale: scale as f32,
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.as_ref().set_input_buffer(0, Some(&q_buffer), 0);
    encoder.as_ref().set_input_buffer(1, Some(&k_buffer), 0);
    encoder.as_ref().set_input_buffer(2, Some(&v_buffer), 0);
    encoder.as_ref().set_output_buffer(3, Some(&y_buffer), 0);
    encoder.as_ref().set_bytes(4, &params);
    encoder.as_ref().dispatch_thread_groups(
        MTLSize {
            width: (s + 15) / 16,
            height: b * heads,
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

#[repr(C)]
struct AttnParams {
    b: u32,
    h: u32,
    s: u32,
    heads: u32,
    scale: f32,
}

const COPY_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct CopyParams {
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
kernel void copy_strided_f32(
    const device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant CopyParams& p [[buffer(2)]],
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
    y[idx] = x[xi];
}
"#;

static COPY_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

#[repr(C)]
struct CopyParams {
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

/// Strided 4-D copy to a contiguous `(b,h,s,d)` tensor.
pub fn copy_strided(x: &Tensor) -> Result<Option<Tensor>> {
    if x.dtype() != DType::F32 || !matches!(x.device(), Device::Metal(_)) {
        return Ok(None);
    }
    let (b, h, s, d) = x.dims4()?;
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
    let input_buffer = storage.buffer().clone();
    let output_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &COPY_PIPELINE, COPY_SOURCE, "copy_strided_f32")?;
    let params = CopyParams {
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
    encoder.as_ref().set_input_buffer(0, Some(&input_buffer), 0);
    encoder.as_ref().set_output_buffer(1, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(2, &params);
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

const TRANSPOSE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct TransposeParams {
    uint b;
    uint t;
    uint bands;
    uint d4;
};
kernel void transpose_bt_f32(
    const device float4* x [[buffer(0)]],
    device float4* y [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tile[32][33];
    uint tx = tid.x;
    uint ty = tid.y;
    uint b_i = tg.z / p.d4;
    uint dd = tg.z % p.d4;
    uint t0 = tg.x * 32;
    uint b0 = tg.y * 32;
    for (uint k = 0; k < 4; k++) {
        uint r = ty + k * 8;
        if (t0 + r < p.t && b0 + tx < p.bands) {
            uint idx = ((b_i * p.t + (t0 + r)) * p.bands + (b0 + tx)) * p.d4 + dd;
            tile[r][tx] = x[idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4; k++) {
        uint rb = ty + k * 8;
        if (b0 + rb < p.bands && t0 + tx < p.t) {
            uint idx = ((b_i * p.bands + (b0 + rb)) * p.t + (t0 + tx)) * p.d4 + dd;
            y[idx] = tile[tx][rb];
        }
    }
}
"#;

static TRANSPOSE_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

#[repr(C)]
struct TransposeParams {
    b: u32,
    t: u32,
    bands: u32,
    d4: u32,
}

/// Swap the middle dims of a contiguous `(b, t, bands, d)` tensor into
/// `(b, bands, t, d)`; requires `d % 4 == 0`.
pub fn transpose_bt(x: &Tensor) -> Result<Option<Tensor>> {
    if std::env::var("ROFORMER_NO_TRANSPOSE").as_deref() == Ok("1") {
        return Ok(None);
    }
    if !contiguous_f32(x) {
        return Ok(None);
    }
    let (b, t, bands, d) = x.dims4()?;
    if d % 4 != 0 {
        return Ok(None);
    }
    let d4 = d / 4;
    let device = x
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros((b, bands, t, d), DType::F32, x.device())?;
    let x_buffer = metal_buffer(x)?;
    let y_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(
        &device,
        &TRANSPOSE_PIPELINE,
        TRANSPOSE_SOURCE,
        "transpose_bt_f32",
    )?;
    let params = TransposeParams {
        b: u32::try_from(b).unwrap_or(u32::MAX),
        t: u32::try_from(t).unwrap_or(u32::MAX),
        bands: u32::try_from(bands).unwrap_or(u32::MAX),
        d4: u32::try_from(d4).unwrap_or(u32::MAX),
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.as_ref().set_input_buffer(0, Some(&x_buffer), 0);
    encoder.as_ref().set_output_buffer(1, Some(&y_buffer), 0);
    encoder.as_ref().set_bytes(2, &params);
    encoder.as_ref().dispatch_thread_groups(
        MTLSize {
            width: (t + 31) / 32,
            height: (bands + 31) / 32,
            depth: b * d4,
        },
        MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        },
    );
    drop(encoder);
    Ok(Some(output))
}

const ATTN_SG_SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define BQ 16
#define BK 32
#define D 64
#define NTHREADS 64

struct AttnSgParams {
    uint heads;
    uint s;
    float scale;
};

kernel void flash_attn_sg_f32(
    const device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AttnSgParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    uint qt = tg.x;
    uint bh = tg.y;
    uint tid = tid3.x;
    uint q0 = qt * BQ;
    if (q0 >= p.s) return;
    uint rows = min((uint)BQ, p.s - q0);

    threadgroup float sQ[BQ * D];
    threadgroup float sK[BK * D];
    threadgroup float sV[BK * D];
    threadgroup float sS[BQ * BK];
    threadgroup float sO[BQ * D];
    threadgroup float sM[BQ];
    threadgroup float sL[BQ];
    threadgroup float sA[BQ];

    uint qbase = (bh * p.s + q0) * D;
    for (uint i = tid; i < rows * D; i += NTHREADS) sQ[i] = q[qbase + i];
    for (uint i = tid; i < rows; i += NTHREADS) {
        sM[i] = -INFINITY;
        sL[i] = 0.0f;
    }
    for (uint i = tid; i < BQ * D; i += NTHREADS) sO[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < p.s; k0 += BK) {
        uint klen = min((uint)BK, p.s - k0);
        uint kbase = (bh * p.s + k0) * D;
        for (uint i = tid; i < klen * D; i += NTHREADS) {
            sK[i] = k[kbase + i];
            sV[i] = v[kbase + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row0 = sgid * 8;
        for (uint kc = 0; kc < 4; kc++) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint dc = 0; dc < 8; dc++) {
                simdgroup_float8x8 qm, km;
                simdgroup_load(qm, sQ + row0 * D + dc * 8, D);
                simdgroup_load(km, sK + (kc * 8) * D + dc * 8, D, true);
                simdgroup_multiply_accumulate(acc, qm, km, acc);
            }
            simdgroup_store(acc, sS + row0 * BK + kc * 8, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < rows) {
            uint r = tid;
            float mx = -INFINITY;
            for (uint c = 0; c < klen; c++) mx = max(mx, sS[r * BK + c] * p.scale);
            float old_m = sM[r];
            float new_m = max(old_m, mx);
            float alpha = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
            sM[r] = new_m;
            sA[r] = alpha;
            sL[r] *= alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < rows * D; i += NTHREADS) {
            sO[i] *= sA[i / D];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < rows * BK; i += NTHREADS) {
            uint r = i / BK;
            uint c = i % BK;
            sS[i] = (c < klen) ? exp(sS[i] * p.scale - sM[r]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < rows) {
            uint r = tid;
            float sum = 0.0f;
            for (uint c = 0; c < klen; c++) sum += sS[r * BK + c];
            sL[r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dc = 0; dc < 8; dc++) {
            simdgroup_float8x8 acc;
            simdgroup_load(acc, sO + row0 * D + dc * 8, D);
            for (uint kc = 0; kc < 4; kc++) {
                simdgroup_float8x8 pm, vm;
                simdgroup_load(pm, sS + row0 * BK + kc * 8, BK);
                simdgroup_load(vm, sV + (kc * 8) * D + dc * 8, D);
                simdgroup_multiply_accumulate(acc, pm, vm, acc);
            }
            simdgroup_store(acc, sO + row0 * D + dc * 8, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ybase = (bh * p.s + q0) * D;
    for (uint i = tid; i < rows * D; i += NTHREADS) {
        uint r = i / D;
        y[ybase + i] = sO[i] / sL[r];
    }
}
"#;

static ATTN_SG_PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

#[repr(C)]
struct AttnSgParams {
    heads: u32,
    s: u32,
    scale: f32,
}

/// simdgroup FlashAttention (f32, head_dim 64, non-causal).
pub fn flash_attention_sg(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Option<Tensor>> {
    if !contiguous_f32(q) || !contiguous_f32(k) || !contiguous_f32(v) {
        return Ok(None);
    }
    let (b, heads, s, d) = q.dims4()?;
    if d != 64 || k.dims() != q.dims() || v.dims() != q.dims() {
        return Ok(None);
    }
    let device = q
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let output = Tensor::zeros((b, heads, s, d), DType::F32, q.device())?;
    let q_buffer = metal_buffer(q)?;
    let k_buffer = metal_buffer(k)?;
    let v_buffer = metal_buffer(v)?;
    let y_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(&device, &ATTN_SG_PIPELINE, ATTN_SG_SOURCE, "flash_attn_sg_f32")?;
    let params = AttnSgParams {
        heads: u32::try_from(heads).unwrap_or(u32::MAX),
        s: u32::try_from(s).unwrap_or(u32::MAX),
        scale: scale as f32,
    };
    let encoder = device.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.as_ref().set_input_buffer(0, Some(&q_buffer), 0);
    encoder.as_ref().set_input_buffer(1, Some(&k_buffer), 0);
    encoder.as_ref().set_input_buffer(2, Some(&v_buffer), 0);
    encoder.as_ref().set_output_buffer(3, Some(&y_buffer), 0);
    encoder.as_ref().set_bytes(4, &params);
    encoder.as_ref().dispatch_thread_groups(
        MTLSize {
            width: (s + 15) / 16,
            height: b * heads,
            depth: 1,
        },
        MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    drop(encoder);
    Ok(Some(output))
}
