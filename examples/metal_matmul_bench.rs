//! Metal micro-benchmarks for the ops used by BS-RoFormer inference
//! (matmul, elementwise, RoPE, SDPA, fused kernels). macOS + `--features metal` only.
//!
//! Run: `cargo run --release --features metal --example metal_matmul_bench`

use std::time::Instant;

use candle_core::{DType, Device, Tensor};

fn bench(name: &str, m: usize, k: usize, n: usize, iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let a = Tensor::randn(0f32, 1.0, (m, k), &dev)?;
    let b = Tensor::randn(0f32, 1.0, (k, n), &dev)?;
    let _ = a.matmul(&b)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        let c = a.matmul(&b)?;
        std::hint::black_box(&c);
    }
    dev.synchronize()?;
    let secs = t.elapsed().as_secs_f64();
    let gflops = 2.0 * (m * k * n) as f64 * iters as f64 / secs / 1e9;
    println!(
        "{name}: {m}x{k}x{n} x{iters} {:.3}s {gflops:.1} GFLOP/s",
        secs
    );
    Ok(())
}

fn bench_f16(name: &str, m: usize, k: usize, n: usize, iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let a = Tensor::randn(0f32, 1.0, (m, k), &dev)?.to_dtype(DType::F16)?;
    let b = Tensor::randn(0f32, 1.0, (k, n), &dev)?.to_dtype(DType::F16)?;
    let _ = a.matmul(&b)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        let c = a.matmul(&b)?;
        std::hint::black_box(&c);
    }
    dev.synchronize()?;
    let secs = t.elapsed().as_secs_f64();
    let gflops = 2.0 * (m * k * n) as f64 * iters as f64 / secs / 1e9;
    println!(
        "{name}: {m}x{k}x{n} x{iters} {:.3}s {gflops:.1} GFLOP/s",
        secs
    );
    Ok(())
}

fn bench_t(name: &str, m: usize, k: usize, n: usize, iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let a = Tensor::randn(0f32, 1.0, (m, k), &dev)?;
    let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
    let wt = w.t()?;
    let _ = a.matmul(&wt)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        let c = a.matmul(&wt)?;
        std::hint::black_box(&c);
    }
    dev.synchronize()?;
    println!(
        "{name} (transposed w): {:.3} ms/op",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
    Ok(())
}

fn bench_ops(iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let a = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
    let b = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
    macro_rules! timed {
        ($name:expr, $op:expr) => {{
            let _ = $op;
            dev.synchronize()?;
            let t = Instant::now();
            for _ in 0..iters {
                let c = $op;
                std::hint::black_box(&c);
            }
            dev.synchronize()?;
            let secs = t.elapsed().as_secs_f64();
            println!("{}: {:.3} ms/op", $name, secs * 1000.0 / iters as f64);
        }};
    }
    timed!("add", (&a + &b)?);
    timed!("mul_scalar", (&a * 0.5)?);
    timed!("gelu_erf", a.gelu_erf()?);
    timed!("exp", a.exp()?);
    timed!("copy2d", a.contiguous()?);
    timed!("cat_self", Tensor::cat(&[&a, &a], 0)?);
    let wide = Tensor::randn(0f32, 1.0, (3840, 1024), &dev)?;
    let bias = Tensor::randn(0f32, 1.0, (1024,), &dev)?;
    timed!("bias_add", wide.broadcast_add(&bias)?);
    let bias2 = Tensor::randn(0f32, 1.0, (256,), &dev)?;
    timed!("bias_add256", a.broadcast_add(&bias2)?);
    Ok(())
}

fn bench_rotate(iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let x = Tensor::randn(0f32, 1.0, (64, 8, 60, 64), &dev)?;
    let f = Tensor::randn(0f32, 1.0, (32,), &dev)?;
    let t = Instant::now();
    for _ in 0..iters {
        let seq_len = x.dim(2)?;
        let pos = Tensor::arange(0i64, seq_len as i64, &dev)?.to_dtype(DType::F32)?;
        let angles = pos.unsqueeze(1)?.broadcast_mul(&f.unsqueeze(0)?)?;
        let half = angles.dim(1)?;
        let angles = angles
            .unsqueeze(2)?
            .broadcast_as((seq_len, half, 2))?
            .reshape((seq_len, half * 2))?;
        let cos = angles.cos()?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = angles.sin()?.unsqueeze(0)?.unsqueeze(0)?;
        let dims = x.dims().to_vec();
        let last = *dims.last().unwrap();
        let half = last / 2;
        let xc = x.contiguous()?;
        let nd: Vec<usize> = dims[..dims.len() - 1]
            .iter()
            .copied()
            .chain(std::iter::once(half))
            .chain(std::iter::once(2))
            .collect();
        let xr = xc.reshape(nd)?;
        let x1 = xr.narrow(4, 0, 1)?;
        let x2 = xr.narrow(4, 1, 1)?;
        let nx2 = x2.neg()?;
        let stacked = Tensor::cat(&[&nx2, &x1], 4)?;
        let rot = stacked.reshape(dims)?;
        let out = (x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?)?;
        std::hint::black_box(&out);
    }
    dev.synchronize()?;
    println!(
        "rotate shape: {:.3} ms/op",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
    Ok(())
}

fn bench_rotate_parts(iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let x = Tensor::randn(0f32, 1.0, (64, 8, 60, 64), &dev)?;
    let f = Tensor::randn(0f32, 1.0, (32,), &dev)?;
    let xc = x.contiguous()?;
    let dims = x.dims().to_vec();
    let nd: Vec<usize> = dims[..dims.len() - 1]
        .iter()
        .copied()
        .chain(std::iter::once(32))
        .chain(std::iter::once(2))
        .collect();
    let xr = xc.reshape(nd.clone())?;
    let x1 = xr.narrow(4, 0, 1)?;
    let x2 = xr.narrow(4, 1, 1)?;
    let nx2 = x2.neg()?;
    let stacked = Tensor::cat(&[&nx2, &x1], 4)?;
    let rot = stacked.reshape(dims.clone())?;
    let pos = Tensor::arange(0i64, 60i64, &dev)?.to_dtype(DType::F32)?;
    let angles = pos.unsqueeze(1)?.broadcast_mul(&f.unsqueeze(0)?)?;
    let angles = angles
        .unsqueeze(2)?
        .broadcast_as((60, 32, 2))?
        .reshape((60, 64))?;
    let cos = angles.cos()?.unsqueeze(0)?.unsqueeze(0)?;
    let sin = angles.sin()?.unsqueeze(0)?.unsqueeze(0)?;

    let run = |name: &str,
               f: &mut dyn FnMut() -> candle_core::Result<Tensor>|
     -> candle_core::Result<()> {
        dev.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            let o = f()?;
            std::hint::black_box(&o);
        }
        dev.synchronize()?;
        println!(
            "{name}: {:.3} ms/op",
            t.elapsed().as_secs_f64() * 1000.0 / iters as f64
        );
        Ok(())
    };
    run("rot_angles", &mut || {
        let pos = Tensor::arange(0i64, 60i64, &dev)?.to_dtype(DType::F32)?;
        let a = pos.unsqueeze(1)?.broadcast_mul(&f.unsqueeze(0)?)?;
        let a = a
            .unsqueeze(2)?
            .broadcast_as((60, 32, 2))?
            .reshape((60, 64))?;
        a.cos()? + a.sin()?
    })?;
    run("rot_half", &mut || {
        let xc = x.contiguous()?;
        let xr = xc.reshape(nd.clone())?;
        let x1 = xr.narrow(4, 0, 1)?;
        let x2 = xr.narrow(4, 1, 1)?;
        let nx2 = x2.neg()?;
        let s = Tensor::cat(&[&nx2, &x1], 4)?;
        s.reshape(dims.clone())
    })?;
    run("rot_apply", &mut || {
        x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?
    })?;
    Ok(())
}

fn bench_sdpa_f16(batch: usize, seq: usize, iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let q = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?.to_dtype(DType::F16)?;
    let k = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?.to_dtype(DType::F16)?;
    let v = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?.to_dtype(DType::F16)?;
    let _ = candle_nn::ops::sdpa(&q, &k, &v, None, false, 0.125, 1.0)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        let o = candle_nn::ops::sdpa(&q, &k, &v, None, false, 0.125, 1.0)?;
        std::hint::black_box(&o);
    }
    dev.synchronize()?;
    println!(
        "sdpa f16 b{batch} s{seq}: {:.3} ms/op",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
    Ok(())
}

fn bench_concurrent(threads: usize, iters: usize) -> candle_core::Result<()> {
    let start = std::sync::Arc::new(std::sync::Barrier::new(threads));
    let mut handles = Vec::new();
    for tid in 0..threads {
        let barrier = start.clone();
        handles.push(std::thread::spawn(move || -> candle_core::Result<f64> {
            let dev = Device::new_metal(0)?;
            let a = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
            let b = Tensor::randn(0f32, 1.0, (256, 1024), &dev)?;
            let _ = a.matmul(&b)?;
            dev.synchronize()?;
            barrier.wait();
            let t = Instant::now();
            for _ in 0..iters {
                let c = a.matmul(&b)?;
                std::hint::black_box(&c);
            }
            dev.synchronize()?;
            let _ = tid;
            Ok(t.elapsed().as_secs_f64())
        }));
    }
    let mut total = 0f64;
    for handle in handles {
        total += handle.join().unwrap()?;
    }
    println!(
        "concurrent {threads} threads: mean {:.3}s per thread, aggregate {:.1} GFLOP/s",
        total / threads as f64,
        2.0 * (3840 * 256 * 1024) as f64 * iters as f64 * threads as f64
            / (total / threads as f64)
            / 1e9
    );
    Ok(())
}

fn bench_concurrent_ops(threads: usize, iters: usize) -> candle_core::Result<()> {
    let start = std::sync::Arc::new(std::sync::Barrier::new(threads));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let barrier = start.clone();
        handles.push(std::thread::spawn(move || -> candle_core::Result<f64> {
            let dev = Device::new_metal(0)?;
            let a = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
            let _ = a.gelu_erf()?;
            dev.synchronize()?;
            barrier.wait();
            let t = Instant::now();
            for _ in 0..iters {
                let c = a.gelu_erf()?;
                std::hint::black_box(&c);
            }
            dev.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        }));
    }
    let mut total = 0f64;
    for handle in handles {
        total += handle.join().unwrap()?;
    }
    println!(
        "concurrent_ops {threads} threads: mean {:.3}s, {:.0} ops/s aggregate",
        total / threads as f64,
        iters as f64 * threads as f64 / (total / threads as f64)
    );
    Ok(())
}

fn bench_istft() -> candle_core::Result<()> {
    let frames = 1783usize;
    let bins = 1025usize;
    let n_fft = 2048usize;
    let hop = 441usize;
    let len = 785_920usize;
    let re = vec![0.1f32; bins * frames];
    let im = vec![0.05f32; bins * frames];
    let spec = candle_roformer::dsp::StftResult {
        re,
        im,
        frames,
        bins,
    };
    let t = Instant::now();
    let y = candle_roformer::dsp::istft(&spec, n_fft, hop, n_fft, len)
        .map_err(|e| candle_core::Error::Msg(format!("{e}")))?;
    println!(
        "istft 1 signal: {:.3}s len={} first={}",
        t.elapsed().as_secs_f64(),
        y.len(),
        y.first().copied().unwrap_or(0.0)
    );
    Ok(())
}

fn bench_chain(iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let mut x = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
    let _ = x.gelu_erf()?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        x = x.gelu_erf()?;
    }
    dev.synchronize()?;
    println!(
        "chain gelu x{iters}: {:.3} ms/op",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );

    let w = Tensor::randn(0f32, 1.0, (256, 256), &dev)?;
    let mut x = Tensor::randn(0f32, 1.0, (3840, 256), &dev)?;
    let _ = x.matmul(&w)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        x = x.matmul(&w)?.gelu_erf()?;
    }
    dev.synchronize()?;
    println!(
        "chain matmul+gelu x{iters}: {:.3} ms/pair",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
    Ok(())
}

#[cfg(any())]
fn bench_fused_kernels(iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let x = Tensor::randn(0f32, 1.0, (3968, 256), &dev)?;
    let gamma = Tensor::randn(0f32, 1.0, (256,), &dev)?;
    let bias = Tensor::randn(0f32, 1.0, (256,), &dev)?;
    let out = Tensor::randn(0f32, 1.0, (64, 8, 62, 64), &dev)?;
    let gates = Tensor::randn(0f32, 1.0, (64, 8, 62), &dev)?;
    let cos = Tensor::randn(0f32, 1.0, (62, 64), &dev)?;
    let sin = Tensor::randn(0f32, 1.0, (62, 64), &dev)?;
    let mut run = |name: &str,
                   f: &mut dyn FnMut() -> candle_core::Result<Tensor>|
     -> candle_core::Result<()> {
        let _ = f()?;
        dev.synchronize()?;
        let t = Instant::now();
        for _ in 0..iters {
            let v = f()?;
            std::hint::black_box(&v);
        }
        dev.synchronize()?;
        println!(
            "{name}: {:.3} ms/op",
            t.elapsed().as_secs_f64() * 1000.0 / iters as f64
        );
        Ok(())
    };
    run("fused_rms_norm", &mut || {
        Ok(candle_roformer::fused_metal::rms_norm(&x, &gamma, 16.0)?.unwrap())
    })?;
    run("fused_bias", &mut || {
        Ok(candle_roformer::fused_metal::bias_add(&x, &bias)?.unwrap())
    })?;
    run("fused_gate", &mut || {
        Ok(candle_roformer::fused_metal::gate_permute(&out, &gates)?.unwrap())
    })?;
    run("fused_rotary", &mut || {
        Ok(candle_roformer::rotary_metal::rotate(&out, &cos, &sin)?.unwrap())
    })?;
    Ok(())
}

fn bench_sdpa(batch: usize, seq: usize, iters: usize) -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let q = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?;
    let k = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?;
    let v = Tensor::randn(0f32, 1.0, (batch, 8, seq, 64), &dev)?;
    let _ = candle_nn::ops::sdpa(&q, &k, &v, None, false, 0.125, 1.0)?;
    dev.synchronize()?;
    let t = Instant::now();
    for _ in 0..iters {
        let o = candle_nn::ops::sdpa(&q, &k, &v, None, false, 0.125, 1.0)?;
        std::hint::black_box(&o);
    }
    dev.synchronize()?;
    println!(
        "sdpa b{batch} s{seq}: {:.3} ms/op",
        t.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
    Ok(())
}

fn main() -> candle_core::Result<()> {
    // (batch*seq, dim) x (dim, 3*dim) for qkv and (batch*seq, dim) x (dim, ff)
    bench("qkv f32", 3840, 256, 768, 20)?;
    bench("ffn1 f32", 3840, 256, 1024, 20)?;
    bench("ffn2 f32", 3840, 1024, 256, 20)?;
    bench_t("qkv", 3840, 256, 768, 20)?;
    bench_t("ffn1", 3840, 256, 1024, 20)?;
    bench_t("ffn1-big", 14264, 256, 1024, 10)?;
    bench_t("ffn2-big", 14264, 1024, 256, 10)?;
    bench_f16("qkv f16", 3840, 256, 768, 20)?;
    bench_f16("ffn1 f16", 3840, 256, 1024, 20)?;
    bench_f16("ffn2 f16", 3840, 1024, 256, 20)?;
    bench_ops(100)?;
    bench_sdpa(64, 60, 20)?;
    bench_sdpa(801, 60, 10)?;
    bench_sdpa(8, 801, 5)?;
    bench_sdpa_f16(64, 60, 10)?;
    bench_sdpa_f16(8, 801, 5)?;
    bench_rotate(20)?;
    bench_rotate_parts(10)?;
    bench_concurrent(1, 100)?;
    bench_concurrent(4, 100)?;
    bench_concurrent_ops(1, 1000)?;
    bench_concurrent_ops(4, 1000)?;
    bench_istft()?;
    bench_chain(100)?;
    #[cfg(any())]
    bench_fused_kernels(20)?;
    Ok(())
}
