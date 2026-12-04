use crate::config::InferenceConfig;
use crate::error::Error;
use crate::model::RoformerModel;
use candle_core::Tensor;

/// Upstream audio.chunk_size for the v7 profile (8 s at 44100 Hz).
pub const CHUNK_SIZE: usize = 352800;
/// Chunk size derived from the model's STFT hop: 800 hops per chunk.
/// For the v7 profile (hop = 441) this is exactly 352800 samples.
pub fn chunk_size_for(model: &dyn RoformerModel) -> usize {
    // Upstream uses 8 s chunks (800 hops). CANDLE_ROFORMER_CHUNK_HOPS is a
    // debugging/tuning override; it changes overlap-add granularity only.
    let hops = std::env::var("CANDLE_ROFORMER_CHUNK_HOPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(800);
    model.hop().max(1) * hops
}

pub fn separate(
    model: &dyn RoformerModel,
    input: &[f32],
    channels: usize,
) -> Result<Vec<f32>, Error> {
    let mut all = separate_all_with_config(model, input, channels, &InferenceConfig::default())?;
    Ok(all.pop().unwrap_or_default())
}

/// Separate and return **every** stem the model produces (one `Vec<f32>` per
/// stem, each in planar `channels x frames` layout at the input's length).
/// Used by the public multi-stem API; `separate_with_config` keeps the
/// single-stem (first stem) convenience for callers that only want vocals.

fn attenuate_peak(v: &mut [f32], limit: f32) {
    let peak = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak > limit && peak.is_finite() && peak > 0.0 {
        let g = limit / peak;
        for x in v.iter_mut() {
            *x *= g;
        }
    }
}

pub fn separate_all_with_config(
    model: &dyn RoformerModel,
    input: &[f32],
    channels: usize,
    cfg: &InferenceConfig,
) -> Result<Vec<Vec<f32>>, Error> {
    cfg.validate()?;
    let n = input.len() / channels;
    if n == 0 {
        return Err(Error::Audio(crate::error::AudioError::EmptyInput(
            "empty input".into(),
        )));
    }
    if channels != model.audio_channels() {
        return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
            format!(
                "model expects {} channels, got {}",
                model.audio_channels(),
                channels
            ),
        )));
    }

    let sr = cfg.sample_rate as u32;

    // Apply input-level processing (amplification then normalization) up front.
    // Pitch shift path handles its own (recursive) processing on the shifted
    // signal.
    let input = if cfg.pitch_shift.abs() <= 1e-9 {
        let mut v = input.to_vec();
        if cfg.amplification > 0.0 {
            crate::dsp::amplify_quiet(&mut v, cfg.amplification);
        }
        if cfg.normalization > 0.0 {
            attenuate_peak(&mut v, cfg.normalization);
        }
        v
    } else {
        input.to_vec()
    };

    // Pitch shift: shift the input to a shifted sample rate, run inference on
    // that shifted-rate signal, then map every stem back to the original
    // length/rate. A default of 0.0 skips entirely (bit-identical).
    if cfg.pitch_shift.abs() > 1e-9 {
        let factor = 2f64.powf(cfg.pitch_shift as f64 / 12.0);
        let shifted_sr = ((sr as f64) * factor).round().max(1.0) as u32;
        let shifted_input = crate::resample::resample_planar(&input, channels, sr, shifted_sr);
        let mut inner_cfg = cfg.clone();
        inner_cfg.pitch_shift = 0.0;
        let shifted_outs = separate_all_with_config(model, &shifted_input, channels, &inner_cfg)?;
        let mut backs = Vec::with_capacity(shifted_outs.len());
        for out in shifted_outs {
            let mut back = crate::resample::resample_planar(&out, channels, shifted_sr, sr);
            let target = channels * n;
            if back.len() > target {
                back.truncate(target);
            } else {
                back.resize(target, 0.0);
            }
            if cfg.normalization > 0.0 {
                attenuate_peak(&mut back, cfg.normalization);
            }
            backs.push(back);
        }
        return Ok(backs);
    }

    let chunk = cfg.chunk_size(model);
    let step = cfg.step_for(chunk);
    let fade = cfg.fade_for(chunk);
    if std::env::var("ROFORMER_TIMING").as_deref() == Ok("1") {
        let calls = if n <= chunk { 1 } else { (n - chunk + step - 1) / step + 1 };
        eprintln!(
            "ola: samples={n} chunk={chunk} step={step} fade={fade} calls={calls} hop={}",
            model.hop()
        );
    }
    let batch_size = std::env::var("ROFORMER_BATCH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(cfg.batch_size)
        .max(1);
    let num_stems = model.num_stems().max(1);
    let run =
        |pcm: &[f32]| -> Result<Vec<f32>, Error> { infer_chunk(model, cfg, pcm, channels, chunk) };
    let mut outs = ola_all_with_batch(
        &input, channels, chunk, step, fade, batch_size, num_stems, &run,
    )?;
    if cfg.normalization > 0.0 {
        for stem in outs.iter_mut() {
            attenuate_peak(stem, cfg.normalization);
        }
    }
    Ok(outs)
}

pub fn separate_with_config(
    model: &dyn RoformerModel,
    input: &[f32],
    channels: usize,
    cfg: &InferenceConfig,
) -> Result<Vec<f32>, Error> {
    let mut all = separate_all_with_config(model, input, channels, cfg)?;
    Ok(all.into_iter().next().unwrap_or_default())
}

pub fn chunk_size_for_config(model: &dyn RoformerModel, cfg: &InferenceConfig) -> usize {
    cfg.chunk_size(model)
}

/// Weighted overlap-add over chunks. `model_fn` receives a chunk padded to
/// `chunk` frames (planar, `channels` x `chunk`) and must return the same shape.
pub fn ola<F>(input: &[f32], channels: usize, chunk: usize, model_fn: &F) -> Result<Vec<f32>, Error>
where
    F: Fn(&[f32]) -> Result<Vec<f32>, Error>,
{
    ola_with(
        input,
        channels,
        chunk,
        (chunk / 2).max(1),
        (chunk / 10).max(1),
        model_fn,
    )
}

pub fn ola_with<F>(
    input: &[f32],
    channels: usize,
    chunk: usize,
    step: usize,
    fade: usize,
    model_fn: &F,
) -> Result<Vec<f32>, Error>
where
    F: Fn(&[f32]) -> Result<Vec<f32>, Error>,
{
    ola_with_batch(input, channels, chunk, step, fade, 1, model_fn)
}

pub fn ola_with_batch<F>(
    input: &[f32],
    channels: usize,
    chunk: usize,
    step: usize,
    fade: usize,
    batch_size: usize,
    model_fn: &F,
) -> Result<Vec<f32>, Error>
where
    F: Fn(&[f32]) -> Result<Vec<f32>, Error>,
{
    if chunk == 0 {
        return Err(Error::Audio(crate::error::AudioError::EmptyInput(
            "chunk size is zero".into(),
        )));
    }
    let step = step.max(1);
    let fade = fade.max(1).min(chunk.max(1));
    let batch_size = batch_size.max(1);
    let n = input.len() / channels;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out_acc = vec![0f32; channels * n];
    let mut weight_acc = vec![0f32; n];
    let num_chunks = (n + step - 1) / step;

    // audio-separator roformer OLA uses a full-length Hamming window.
    let fade_w: Vec<f32> = (0..chunk)
        .map(|t| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * t as f32 / chunk as f32).cos())
        .collect();
    let _ = fade;

    let mut ci = 0usize;
    while ci < num_chunks {
        // collect a batch of chunk indices
        let mut indices: Vec<usize> = Vec::new();
        let mut b = 0usize;
        while b < batch_size && ci + b < num_chunks {
            let start = (ci + b) * step;
            if start >= n {
                break;
            }
            indices.push(ci + b);
            b += 1;
        }
        if indices.is_empty() {
            break;
        }
        let actual = indices.len();
        let mut pcm_batch = vec![0f32; channels * chunk * actual];
        let mut seg_lens = vec![0usize; actual];
        for (bi, &chunk_idx) in indices.iter().enumerate() {
            let start = chunk_idx * step;
            let seg_len = (n - start).min(chunk);
            seg_lens[bi] = seg_len;
            for ch in 0..channels {
                for i in 0..seg_len {
                    pcm_batch[(bi * channels + ch) * chunk + i] = input[ch * n + start + i];
                }
            }
        }
        let model_out = model_fn(&pcm_batch)?;
        if model_out.len() != channels * chunk * actual {
            return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
                format!(
                    "model returned {} samples, expected {}",
                    model_out.len(),
                    channels * chunk * actual
                ),
            )));
        }
        for (bi, &chunk_idx) in indices.iter().enumerate() {
            let start = chunk_idx * step;
            let seg_len = seg_lens[bi];
            let out_slice = &model_out[bi * channels * chunk..(bi + 1) * channels * chunk];
            for ch in 0..channels {
                for i in 0..seg_len {
                    let t = start + i;
                    let w = fade_w[i];
                    out_acc[ch * n + t] += out_slice[ch * chunk + i] * w;
                    if ch == 0 {
                        weight_acc[t] += w;
                    }
                }
            }
        }
        ci += actual;
    }

    for ch in 0..channels {
        for t in 0..n {
            let w = weight_acc[t];
            if w > 1e-8 {
                out_acc[ch * n + t] /= w;
            }
        }
    }
    Ok(out_acc)
}

/// Chunk start offsets for model inference, aligned with the reference
/// `audio-separator` RoFormer schedule (`_roformer_chunk_starts`): march by
/// `step`, and when the next window would run past the end, place the final
/// window so that it *ends* at the input end instead of emitting a trailing
/// partial window. Every window therefore has full `chunk` samples of context
/// (zeros only past the end of the input), which is what the model was trained
/// for; a partial window would feed it a zero tail and contaminate the output
/// with its own padded context. `n <= chunk` yields a single window.
pub(crate) fn chunk_starts(n: usize, chunk: usize, step: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let step = step.max(1);
    let mut offset = 0usize;
    while offset < n {
        if offset + chunk >= n {
            let tail_start = n.saturating_sub(chunk);
            if starts.last() != Some(&tail_start) {
                starts.push(tail_start);
            }
            break;
        }
        starts.push(offset);
        offset += step;
    }
    starts
}

/// Multi-stem overlap-add: `model_fn` returns `num_stems * channels * chunk *
/// batch` samples (all stems flattened) and this accumulates each stem into its
/// own output buffer, sharing one weight envelope.
///
/// Window placement follows [`chunk_starts`], so the tail is covered by a full
/// window that ends at the input end.
pub fn ola_all_with_batch<F>(
    input: &[f32],
    channels: usize,
    chunk: usize,
    step: usize,
    fade: usize,
    batch_size: usize,
    num_stems: usize,
    model_fn: &F,
) -> Result<Vec<Vec<f32>>, Error>
where
    F: Fn(&[f32]) -> Result<Vec<f32>, Error>,
{
    if chunk == 0 {
        return Err(Error::Audio(crate::error::AudioError::EmptyInput(
            "chunk size is zero".into(),
        )));
    }
    let step = step.max(1);
    let fade = fade.max(1).min(chunk.max(1));
    let batch_size = batch_size.max(1);
    let num_stems = num_stems.max(1);
    let n = input.len() / channels;
    if n == 0 {
        return Ok((0..num_stems).map(|_| Vec::new()).collect());
    }
    let mut out_accs: Vec<Vec<f32>> = (0..num_stems).map(|_| vec![0f32; channels * n]).collect();
    let mut weight_acc = vec![0f32; n];
    let starts = chunk_starts(n, chunk, step);

    // audio-separator roformer OLA uses a full-length Hamming window.
    let fade_w: Vec<f32> = (0..chunk)
        .map(|t| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * t as f32 / chunk as f32).cos())
        .collect();
    let _ = fade;

    let mut ci = 0usize;
    while ci < starts.len() {
        let actual = batch_size.min(starts.len() - ci);
        let batch_starts = &starts[ci..ci + actual];
        let mut pcm_batch = vec![0f32; channels * chunk * actual];
        let mut seg_lens = vec![0usize; actual];
        for (bi, &start) in batch_starts.iter().enumerate() {
            let seg_len = (n - start).min(chunk);
            seg_lens[bi] = seg_len;
            for ch in 0..channels {
                for i in 0..seg_len {
                    pcm_batch[(bi * channels + ch) * chunk + i] = input[ch * n + start + i];
                }
            }
        }
        let model_out = model_fn(&pcm_batch)?;
        if model_out.len() != num_stems * channels * chunk * actual {
            return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
                format!(
                    "model returned {} samples, expected {}",
                    model_out.len(),
                    num_stems * channels * chunk * actual
                ),
            )));
        }
        for (bi, &start) in batch_starts.iter().enumerate() {
            let seg_len = seg_lens[bi];
            for s in 0..num_stems {
                let stem_base = (bi * num_stems + s) * channels * chunk;
                let out_slice = &model_out[stem_base..stem_base + channels * chunk];
                if std::env::var("ROFORMER_OLA_DEBUG").as_deref() == Ok("1") {
                    let r = (out_slice.iter().map(|x| x * x).sum::<f32>() / out_slice.len() as f32).sqrt();
                    eprintln!("chunk_out bi={bi} start={start} rms={r:.6e}");
                }
                for ch in 0..channels {
                    for i in 0..seg_len {
                        let t = start + i;
                        let w = fade_w[i];
                        out_accs[s][ch * n + t] += out_slice[ch * chunk + i] * w;
                    }
                }
            }
            for i in 0..seg_len {
                let t = start + i;
                weight_acc[t] += fade_w[i];
            }
        }
        ci += actual;
    }

    if std::env::var("ROFORMER_OLA_DEBUG").as_deref() == Ok("1") {
        let mn = weight_acc.iter().cloned().fold(f32::INFINITY, f32::min);
        let mx = weight_acc.iter().cloned().fold(0f32, f32::max);
        let near = weight_acc.iter().filter(|w| **w < 1e-6).count();
        let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
        eprintln!(
            "ola_debug batch_size={batch_size} n={n} starts={} in_rms={:.3e} wmin={mn:.6} wmax={mx:.6} near0={near} out_rms={:.3e}",
            starts.len(),
            (input.iter().map(|x| x * x).sum::<f32>() / input.len().max(1) as f32).sqrt(),
            rms(&out_accs[0])
        );
    }
    for s in 0..num_stems {
        for ch in 0..channels {
            for t in 0..n {
                let w = weight_acc[t];
                if w > 1e-8 {
                    out_accs[s][ch * n + t] /= w;
                }
            }
        }
    }
    Ok(out_accs)
}

pub fn ola_overlap<F>(
    input: &[f32],
    channels: usize,
    chunk: usize,
    overlap: usize,
    model_fn: &F,
) -> Result<Vec<f32>, Error>
where
    F: Fn(&[f32]) -> Result<Vec<f32>, Error>,
{
    let k = overlap.max(1);
    let step = (chunk / k).max(1);
    ola_with(input, channels, chunk, step, (chunk / 10).max(1), model_fn)
}

pub fn infer_chunk(
    model: &dyn RoformerModel,
    cfg: &InferenceConfig,
    pcm: &[f32],
    channels: usize,
    chunk: usize,
) -> Result<Vec<f32>, Error> {
    cfg.validate().map_err(Error::Config)?;
    let device = model.device().clone();
    let denoise = cfg.denoise;
    let tta = cfg.tta;
    let b = pcm.len() / (channels * chunk).max(1);
    let b = b.max(1);
    let num_stems = model.num_stems().max(1);
    if denoise {
        let t =
            Tensor::from_vec(pcm.to_vec(), (b, channels, chunk), &device).map_err(Error::Candle)?;
        let out_pos = model.forward(&t).map_err(Error::Candle)?;
        let vpos: Vec<f32> = out_pos
            .flatten_all()
            .map_err(Error::Candle)?
            .to_vec1()
            .map_err(Error::Candle)?;
        let neg: Vec<f32> = pcm.iter().map(|x| -x).collect();
        let t2 = Tensor::from_vec(neg, (b, channels, chunk), &device).map_err(Error::Candle)?;
        let out_neg = model.forward(&t2).map_err(Error::Candle)?;
        let vneg: Vec<f32> = out_neg
            .flatten_all()
            .map_err(Error::Candle)?
            .to_vec1()
            .map_err(Error::Candle)?;
        let v: Vec<f32> = vpos
            .iter()
            .zip(vneg.iter())
            .map(|(a, b)| (a - b) * 0.5)
            .collect();
        Ok(v)
    } else if tta {
        let total = b * num_stems * channels * chunk;
        let mut acc = vec![0f32; total];
        let mut ncount = 0usize;
        // identity
        {
            let t = Tensor::from_vec(pcm.to_vec(), (b, channels, chunk), &device)
                .map_err(Error::Candle)?;
            let out = model.forward(&t).map_err(Error::Candle)?;
            let v: Vec<f32> = out
                .flatten_all()
                .map_err(Error::Candle)?
                .to_vec1()
                .map_err(Error::Candle)?;
            if v.len() != total {
                return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
                    format!("model returned {} samples, expected {}", v.len(), total),
                )));
            }
            for i in 0..acc.len() {
                acc[i] += v[i];
            }
            ncount += 1;
        }
        // phase inversion
        {
            let neg: Vec<f32> = pcm.iter().map(|x| -x).collect();
            let t = Tensor::from_vec(neg, (b, channels, chunk), &device).map_err(Error::Candle)?;
            let out = model.forward(&t).map_err(Error::Candle)?;
            let v: Vec<f32> = out
                .flatten_all()
                .map_err(Error::Candle)?
                .to_vec1()
                .map_err(Error::Candle)?;
            if v.len() != total {
                return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
                    format!("model returned {} samples, expected {}", v.len(), total),
                )));
            }
            for i in 0..acc.len() {
                acc[i] -= v[i];
            }
            ncount += 1;
        }
        // channel swap (if stereo+)
        if channels >= 2 {
            let mut swapped = vec![0f32; b * channels * chunk];
            for bi in 0..b {
                for ch in 0..channels {
                    for i in 0..chunk {
                        swapped[bi * channels * chunk + ch * chunk + i] =
                            pcm[bi * channels * chunk + (channels - 1 - ch) * chunk + i];
                    }
                }
            }
            let t =
                Tensor::from_vec(swapped, (b, channels, chunk), &device).map_err(Error::Candle)?;
            let out = model.forward(&t).map_err(Error::Candle)?;
            let v: Vec<f32> = out
                .flatten_all()
                .map_err(Error::Candle)?
                .to_vec1()
                .map_err(Error::Candle)?;
            if v.len() != total {
                return Err(Error::Audio(crate::error::AudioError::UnsupportedFormat(
                    format!("model returned {} samples, expected {}", v.len(), total),
                )));
            }
            let mut unswapped = vec![0f32; total];
            for bi in 0..b {
                for s in 0..num_stems {
                    for ch in 0..channels {
                        for i in 0..chunk {
                            unswapped[bi * num_stems * channels * chunk
                                + s * channels * chunk
                                + ch * chunk
                                + i] = v[bi * num_stems * channels * chunk
                                + s * channels * chunk
                                + (channels - 1 - ch) * chunk
                                + i];
                        }
                    }
                }
            }
            for i in 0..acc.len() {
                acc[i] += unswapped[i];
            }
            ncount += 1;
        }
        for x in &mut acc {
            *x /= ncount as f32;
        }
        Ok(acc)
    } else {
        let t =
            Tensor::from_vec(pcm.to_vec(), (b, channels, chunk), &device).map_err(Error::Candle)?;
        let out = model.forward(&t).map_err(Error::Candle)?;
        let v: Vec<f32> = out
            .flatten_all()
            .map_err(Error::Candle)?
            .to_vec1()
            .map_err(Error::Candle)?;
        Ok(v)
    }
}

#[cfg(test)]
mod debug_tests {
    use super::*;
    #[test]
    fn det() {
        // can't easily build model here; skip
    }
}
