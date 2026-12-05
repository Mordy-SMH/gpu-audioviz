//! gpu-audioviz: render an audio visualizer video around a circular cropped image.

mod audio;
mod render;

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(version, about = "GPU-accelerated audio visualizer video generator")]
struct Args {
    /// Cover image (png, jpg, webp, ...). Cropped to a circle in the center.
    #[arg(short, long)]
    image: PathBuf,
    /// Audio file (mp3, wav, flac, ogg, m4a, ...).
    #[arg(short, long)]
    audio: PathBuf,
    /// Output video file.
    #[arg(short, long, default_value = "output.mp4")]
    output: PathBuf,
    /// Frames per second.
    #[arg(long, default_value_t = 30)]
    fps: u32,
    #[arg(long, default_value_t = 1920)]
    width: u32,
    #[arg(long, default_value_t = 1080)]
    height: u32,
    /// Number of frequency bars (per side when mirrored).
    #[arg(long, default_value_t = 90)]
    bars: usize,
    /// Do not mirror bars left/right (bars sweep once around the circle instead).
    #[arg(long)]
    no_mirror: bool,
    /// Background colour, hex. Used when no --bg-image is given.
    #[arg(long, default_value = "#0b0b14")]
    bg: String,
    /// Background image, scaled and cropped to fill the frame.
    #[arg(long)]
    bg_image: Option<PathBuf>,
    /// Darken the background image, 0 (none) to 1 (black), so the bars stand out.
    #[arg(long, default_value_t = 0.35)]
    bg_dim: f32,
    /// Blur the background image by this many pixels (0 = sharp).
    #[arg(long, default_value_t = 0.0)]
    bg_blur: f32,
    /// Bar colour for low frequencies, hex.
    #[arg(long, default_value = "#00e5ff")]
    color_low: String,
    /// Bar colour for high frequencies, hex.
    #[arg(long, default_value = "#ff3df5")]
    color_high: String,
    /// Image circle radius as a fraction of the frame height.
    #[arg(long, default_value_t = 0.22)]
    radius: f32,
    /// Max bar length as a fraction of the frame height.
    #[arg(long, default_value_t = 0.18)]
    bar_length: f32,
    /// How much the circle pulses with the bass (0 disables).
    #[arg(long, default_value_t = 0.06)]
    pulse: f32,
    /// Glow strength around bars (0 disables).
    #[arg(long, default_value_t = 0.8)]
    glow: f32,
    /// Number of drifting white specks (0 = off). Try 150-400.
    #[arg(long, default_value_t = 0)]
    particles: u32,
    /// Particle drift speed multiplier.
    #[arg(long, default_value_t = 1.0)]
    particle_speed: f32,
    /// Particle brightness multiplier.
    #[arg(long, default_value_t = 1.0)]
    particle_brightness: f32,
    /// ffmpeg video encoder, e.g. libx264, h264_nvenc, h264_amf, h264_qsv.
    #[arg(long, default_value = "libx264")]
    encoder: String,
    /// Encoder speed preset. libx264/libx265: ultrafast, superfast, veryfast, faster, fast,
    /// medium, slow... NVENC: p1 (fastest) .. p7 (best). Defaults: veryfast (x264), p4 (NVENC).
    #[arg(long)]
    preset: Option<String>,
    /// Quality: CRF for libx264 / CQ for hardware encoders (lower = better).
    #[arg(long, default_value_t = 18)]
    quality: u32,
    /// Path to the ffmpeg binary.
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: String,
    /// Only render the first N seconds (handy for previews).
    #[arg(long)]
    duration: Option<f64>,
}

fn parse_hex(s: &str) -> Result<[f32; 4]> {
    let h = s.trim_start_matches('#');
    if h.len() != 6 {
        bail!("colour '{s}' must look like #rrggbb");
    }
    let v = u32::from_str_radix(h, 16).with_context(|| format!("bad colour '{s}'"))?;
    Ok([
        ((v >> 16) & 0xff) as f32 / 255.0,
        ((v >> 8) & 0xff) as f32 / 255.0,
        (v & 0xff) as f32 / 255.0,
        1.0,
    ])
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.width % 8 != 0 || args.height % 2 != 0 {
        bail!("width must be a multiple of 8 and height must be even (GPU YUV 4:2:0 conversion)");
    }
    if args.bars == 0 || args.fps == 0 {
        bail!("--bars and --fps must be greater than 0");
    }

    eprintln!("Decoding audio {}", args.audio.display());
    let audio = audio::decode(&args.audio)?;
    let mut duration = audio.duration_secs();
    if let Some(d) = args.duration {
        duration = duration.min(d);
    }
    let total_frames = (duration * args.fps as f64).ceil() as u64;
    eprintln!(
        "  {:.1}s at {} Hz -> {} frames at {} fps",
        duration, audio.sample_rate, total_frames, args.fps
    );

    let img = image::open(&args.image)
        .with_context(|| format!("opening image {}", args.image.display()))?;
    // Downscale huge images: the circle is at most ~500px across at 1080p.
    let max_dim = (args.height as f32 * args.radius * 2.0 * 2.0).max(256.0) as u32;
    let img = if img.width().max(img.height()) > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };
    let img = img.to_rgba8();

    let background = load_background(&args)?;
    let mut renderer =
        render::Renderer::new(args.width, args.height, args.bars, &img, &background)?;
    let info = &renderer.adapter_info;
    eprintln!("GPU: {} ({:?})", info.name, info.backend);

    let mut ffmpeg = spawn_ffmpeg(&args, duration)?;
    let mut stdin = ffmpeg.stdin.take().ok_or_else(|| anyhow!("no ffmpeg stdin"))?;

    // Writer thread: pipe writes block while ffmpeg encodes, so do them off the render
    // thread. Frame buffers are recycled through `free_rx` to avoid per-frame allocations.
    const QUEUE: usize = 4;
    let (frame_tx, frame_rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE);
    let (free_tx, free_rx) = mpsc::channel::<Vec<u8>>();
    let writer = thread::spawn(move || -> Result<()> {
        for frame in frame_rx {
            stdin.write_all(&frame).context("writing to ffmpeg (did it exit early?)")?;
            let _ = free_tx.send(frame);
        }
        Ok(()) // dropping stdin closes the pipe so ffmpeg can finish
    });

    let h = args.height as f32;
    let mut params = render::Params {
        resolution: [args.width as f32, h],
        radius: args.radius * h,
        bar_length: args.bar_length * h,
        bg_color: parse_hex(&args.bg)?,
        color_a: parse_hex(&args.color_low)?,
        color_b: parse_hex(&args.color_high)?,
        bar_count: args.bars as u32,
        mirror: (!args.no_mirror) as u32,
        bass: 0.0,
        pulse: args.pulse,
        image_aspect: img.width() as f32 / img.height() as f32,
        bar_gap: 0.012 * h,
        ring_width: 0.004 * h,
        glow: args.glow,
        time: 0.0,
        travel: 0.0,
        particle_cell: particle_cell(args.particles, args.width, args.height),
        particle_brightness: args.particle_brightness,
    };

    // 4096-point FFT at 44.1/48 kHz gives ~11 Hz resolution, enough for log bands from 35 Hz.
    let fft_size = if audio.sample_rate > 50_000 { 8192 } else { 4096 };
    let mut analyzer = audio::Analyzer::new(audio.sample_rate, args.bars, fft_size);

    let mut written = 0u64;
    let started = Instant::now();
    let mut sink = |frame: &[u8]| -> Result<()> {
        let mut buf = free_rx.try_recv().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(frame);
        if frame_tx.send(buf).is_err() {
            bail!("ffmpeg writer stopped early");
        }
        written += 1;
        if written % (args.fps as u64 * 2) == 0 || written == total_frames {
            let el = started.elapsed().as_secs_f64();
            let rate = written as f64 / el.max(1e-6);
            eprint!(
                "\r  frame {written}/{total_frames}  {:.1} fps  ({:.1}x realtime)   ",
                rate,
                rate / args.fps as f64
            );
        }
        Ok(())
    };

    for f in 0..total_frames {
        let t = f as f64 / args.fps as f64;
        let spec = analyzer.frame(&audio, t, args.fps as f32);
        params.bass = spec.bass;
        params.time = t as f32;
        // Base drift of ~30 px/s, up to 5x faster on heavy bass.
        params.travel += 30.0 * args.particle_speed * (1.0 + 4.0 * spec.bass) / args.fps as f32;
        renderer.render(&params, spec.bars, &mut sink)?;
    }
    renderer.finish(&mut sink)?;
    drop(sink);
    drop(frame_tx);
    let write_result = writer.join().map_err(|_| anyhow!("writer thread panicked"))?;
    eprintln!();

    let status = ffmpeg.wait()?;
    if !status.success() {
        bail!("ffmpeg exited with {status}");
    }
    write_result?;
    eprintln!(
        "Done: {} in {:.1}s",
        args.output.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Grid cell size that gives roughly `count` specks across the frame (3 layers, ~75% of
/// cells filled). Clamped so specks never get crowded. 0 means particles are off.
fn particle_cell(count: u32, width: u32, height: u32) -> f32 {
    if count == 0 {
        return 0.0;
    }
    let cells_per_layer = (count as f32 / (3.0 * 0.75)).max(1.0);
    ((width * height) as f32 / cells_per_layer).sqrt().max(28.0)
}

/// Builds the background texture: the --bg-image cover-fitted to the frame (then blurred
/// and dimmed), or a single pixel of the --bg colour.
fn load_background(args: &Args) -> Result<image::RgbaImage> {
    let Some(path) = &args.bg_image else {
        let c = parse_hex(&args.bg)?;
        let px = [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, 255];
        return Ok(image::RgbaImage::from_pixel(1, 1, image::Rgba(px)));
    };
    if !(0.0..=1.0).contains(&args.bg_dim) {
        bail!("--bg-dim must be between 0 and 1");
    }
    let bg = image::open(path)
        .with_context(|| format!("opening background image {}", path.display()))?;
    // Scale to cover the whole frame, then centre-crop.
    let mut bg = bg
        .resize_to_fill(args.width, args.height, image::imageops::FilterType::Lanczos3)
        .to_rgba8();
    if args.bg_blur > 0.0 {
        bg = image::imageops::fast_blur(&bg, args.bg_blur);
    }
    if args.bg_dim > 0.0 {
        let k = 1.0 - args.bg_dim;
        for p in bg.pixels_mut() {
            for c in &mut p.0[..3] {
                *c = (*c as f32 * k).round() as u8;
            }
        }
    }
    Ok(bg)
}

fn spawn_ffmpeg(args: &Args, duration: f64) -> Result<std::process::Child> {
    let mut cmd = Command::new(&args.ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"])
        // Video: raw RGBA frames from stdin.
        // Frames arrive already converted to YUV 4:2:0 (BT.709, limited range) by the GPU.
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .args(["-color_range", "tv", "-colorspace", "bt709"])
        .args(["-color_primaries", "bt709", "-color_trc", "bt709"])
        .args(["-s", &format!("{}x{}", args.width, args.height)])
        .args(["-r", &args.fps.to_string(), "-i", "-"])
        // Audio: original file.
        .arg("-i")
        .arg(&args.audio)
        .args(["-map", "0:v:0", "-map", "1:a:0"])
        .args(["-c:v", &args.encoder]);
    let q = args.quality.to_string();
    match args.encoder.as_str() {
        "libx264" | "libx265" => {
            let preset = args.preset.as_deref().unwrap_or("veryfast");
            cmd.args(["-preset", preset, "-crf", &q]);
        }
        e if e.contains("nvenc") => {
            let preset = args.preset.as_deref().unwrap_or("p4");
            cmd.args(["-preset", preset, "-rc", "vbr", "-cq", &q, "-b:v", "0"]);
        }
        e if e.contains("qsv") => {
            if let Some(p) = &args.preset {
                cmd.args(["-preset", p]);
            }
            cmd.args(["-global_quality", &q]);
        }
        e if e.contains("amf") => {
            cmd.args(["-rc", "cqp", "-qp_i", &q, "-qp_p", &q]);
        }
        _ => {}
    }
    // Tag the output so players use the same BT.709 matrix the GPU converted with.
    cmd.args(["-color_range", "tv", "-colorspace", "bt709"])
        .args(["-color_primaries", "bt709", "-color_trc", "bt709"]);
    cmd.args(["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"])
        .args(["-t", &format!("{duration:.3}")])
        .args(["-movflags", "+faststart"])
        .arg(&args.output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    cmd.spawn()
        .with_context(|| format!("could not start '{}'. Is ffmpeg installed and on PATH?", args.ffmpeg))
}
