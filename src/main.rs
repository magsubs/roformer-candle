//! `roformer-candle`: separate vocals / instrumental from an audio file with a
//! BS-RoFormer (or MelBand-RoFormer) checkpoint, in pure Rust on candle.
//!
//! See `roformer-candle --help` and the README for usage.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use candle_roformer::{DeviceChoice, LocalSeparationAssets, Separator};

const USAGE: &str = "\
roformer-candle: BS-RoFormer vocal/instrumental separation (candle, pure Rust)

USAGE:
    roformer-candle --input <AUDIO> --config <YAML> --weights <SAFETENSORS> --out-dir <DIR> [OPTIONS]

REQUIRED:
    --input <AUDIO>          Input audio (wav, flac, mp3, m4a/aac, ogg)
    --config <YAML>          Model config YAML (ZFTurbo / audio-separator format)
    --weights <SAFETENSORS>  Model weights converted to .safetensors
    --out-dir <DIR>          Output directory (vocals.wav, instrumental.wav)

OPTIONS:
    --device <auto|cpu|metal|cuda>  Compute device [default: auto]
                                    auto = metal when built with `--features metal`,
                                    cuda when built with `--features cuda`, else cpu
    --vocals-only                   Only write vocals.wav (skips the residual stem)
    --repeat <N>                    Run separation N times and report the last timing
    -h, --help                      Print this help

Prints one JSON line with timings and output shape to stdout; progress goes to stderr.
";

#[derive(Debug)]
struct Args {
    input: PathBuf,
    config: PathBuf,
    weights: PathBuf,
    out_dir: PathBuf,
    device: DeviceChoice,
    repeat: usize,
    vocals_only: bool,
}

fn default_device() -> DeviceChoice {
    if cfg!(feature = "metal") {
        DeviceChoice::Metal
    } else if cfg!(feature = "cuda") {
        DeviceChoice::Cuda
    } else {
        DeviceChoice::Cpu
    }
}

fn parse_device(value: &str) -> Result<DeviceChoice> {
    Ok(match value {
        "auto" => default_device(),
        "cpu" => DeviceChoice::Cpu,
        "metal" => DeviceChoice::Metal,
        "cuda" => DeviceChoice::Cuda,
        other => bail!("unknown device `{other}` (expected auto, cpu, metal or cuda)"),
    })
}

/// `Ok(None)` means `--help` was requested.
fn parse_args<I: IntoIterator<Item = String>>(argv: I) -> Result<Option<Args>> {
    let mut input = None;
    let mut config = None;
    let mut weights = None;
    let mut out_dir = None;
    let mut device = default_device();
    let mut repeat = 1usize;
    let mut vocals_only = false;

    let mut args = argv.into_iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "-h" | "--help" => return Ok(None),
            "--vocals-only" => {
                vocals_only = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .ok_or_else(|| anyhow!("missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--config" => config = Some(PathBuf::from(value)),
            "--weights" => weights = Some(PathBuf::from(value)),
            "--out-dir" => out_dir = Some(PathBuf::from(value)),
            "--repeat" => {
                repeat = value
                    .parse::<usize>()
                    .with_context(|| format!("invalid --repeat value `{value}`"))?
                    .max(1);
            }
            "--device" => device = parse_device(&value)?,
            other => bail!("unknown argument {other}\n\n{USAGE}"),
        }
    }

    let required =
        |v: Option<PathBuf>, name: &str| v.ok_or_else(|| anyhow!("{name} is required\n\n{USAGE}"));
    Ok(Some(Args {
        input: required(input, "--input")?,
        config: required(config, "--config")?,
        weights: required(weights, "--weights")?,
        out_dir: required(out_dir, "--out-dir")?,
        device,
        repeat,
        vocals_only,
    }))
}

fn main() -> Result<()> {
    let Some(args) = parse_args(std::env::args().skip(1))? else {
        print!("{USAGE}");
        return Ok(());
    };

    let audio = candle_roformer::wav::read_audio(&args.input).context("read input audio")?;
    eprintln!(
        "input: {:.3}s, {} Hz, {} ch, device {:?}",
        audio.duration_secs(),
        audio.sample_rate,
        audio.channels,
        args.device
    );

    let load_started = Instant::now();
    let assets = LocalSeparationAssets::new(args.weights, args.config);
    let separator = Separator::load(&assets, args.device).context("load separator")?;
    let load_s = load_started.elapsed().as_secs_f64();

    std::fs::create_dir_all(&args.out_dir).context("create output directory")?;
    let vocals_path = args.out_dir.join("vocals.wav");
    let instrumental_path = args.out_dir.join("instrumental.wav");

    let mut elapsed_s = 0.0;
    let (vocals, instrumental) = if args.vocals_only {
        let mut out = None;
        for run in 0..args.repeat {
            let started = Instant::now();
            out = Some(
                separator
                    .separate_vocals_only(&audio)
                    .context("separate vocals")?,
            );
            elapsed_s = started.elapsed().as_secs_f64();
            eprintln!("run {}: elapsed_s={elapsed_s:.2}", run + 1);
        }
        (out.expect("repeat >= 1"), None)
    } else {
        let mut out = None;
        for run in 0..args.repeat {
            let started = Instant::now();
            out = Some(separator.separate(&audio).context("separate")?);
            elapsed_s = started.elapsed().as_secs_f64();
            eprintln!("run {}: elapsed_s={elapsed_s:.2}", run + 1);
        }
        let stems = out.expect("repeat >= 1");
        (stems.vocals, Some(stems.instrumental))
    };

    candle_roformer::wav::write_wav_f32(&vocals_path, &vocals).context("write vocals")?;
    if let Some(instrumental) = &instrumental {
        candle_roformer::wav::write_wav_f32(&instrumental_path, instrumental)
            .context("write instrumental")?;
    }

    println!(
        "{}",
        serde_json::json!({
            "load_s": load_s,
            "elapsed_s": elapsed_s,
            "input_s": audio.duration_secs(),
            "vocals_s": vocals.duration_secs(),
            "instrumental_s": instrumental.as_ref().map_or(0.0, |b| b.duration_secs()),
            "sample_rate": vocals.sample_rate,
            "channels": vocals.channels,
            "vocals_only": args.vocals_only,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn parses_required_and_optional_flags() {
        let args = parse_args(argv(
            "--input a.wav --config c.yaml --weights w.safetensors --out-dir o \
             --device cpu --repeat 3 --vocals-only",
        ))
        .unwrap()
        .unwrap();
        assert_eq!(args.input, PathBuf::from("a.wav"));
        assert_eq!(args.device, DeviceChoice::Cpu);
        assert_eq!(args.repeat, 3);
        assert!(args.vocals_only);
    }

    #[test]
    fn help_short_circuits() {
        assert!(parse_args(argv("--help")).unwrap().is_none());
    }

    #[test]
    fn rejects_missing_and_unknown() {
        assert!(parse_args(argv("--input a.wav")).is_err());
        assert!(parse_args(argv("--bogus x")).is_err());
        assert!(parse_args(argv("--device tpu")).is_err());
        assert!(parse_args(argv("--input")).is_err());
    }

    #[test]
    fn repeat_is_at_least_one() {
        let args = parse_args(argv(
            "--input a --config b --weights c --out-dir d --repeat 0",
        ))
        .unwrap()
        .unwrap();
        assert_eq!(args.repeat, 1);
    }
}
