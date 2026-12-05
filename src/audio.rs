//! Audio decoding (via symphonia) and per-frame spectrum analysis (via rustfft).

use anyhow::{Context, Result, anyhow};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Mono PCM audio.
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

/// Decode any format symphonia supports (mp3, wav, flac, ogg, aac/m4a, ...) to mono f32.
pub fn decode(path: &Path) -> Result<Audio> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .context("unsupported audio format")?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("no audio track found"))?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("unsupported audio codec")?;

    let mut samples = Vec::new();
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(44_100);
    let mut buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue, // skip corrupt packet
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        sample_rate = spec.rate;
        let channels = spec.channels.count().max(1);
        let sb = buf.get_or_insert_with(|| SampleBuffer::new(decoded.capacity() as u64, spec));
        if sb.capacity() < decoded.capacity() * channels {
            *sb = SampleBuffer::new(decoded.capacity() as u64, spec);
        }
        sb.copy_interleaved_ref(decoded);
        for frame in sb.samples().chunks_exact(channels) {
            samples.push(frame.iter().sum::<f32>() / channels as f32);
        }
    }
    if samples.is_empty() {
        return Err(anyhow!("audio file decoded to zero samples"));
    }
    Ok(Audio { samples, sample_rate })
}

/// Turns audio into one set of bar heights (0..1) per video frame.
pub struct Analyzer {
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    fft_size: usize,
    window: Vec<f32>,
    /// For each bar: the FFT bin range [lo, hi) it covers.
    bands: Vec<(usize, usize)>,
    smoothed: Vec<f32>,
    bass_smoothed: f32,
    scratch: Vec<Complex32>,
    /// Slowly adapting loudness reference, so quiet and loud tracks both fill the bars.
    peak: f32,
}

pub struct FrameSpectrum<'a> {
    pub bars: &'a [f32],
    /// 0..1 low-frequency energy, used for the pulse effect.
    pub bass: f32,
}

impl Analyzer {
    pub fn new(sample_rate: u32, bar_count: usize, fft_size: usize) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_size);
        let window = (0..fft_size)
            .map(|i| {
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()
            })
            .collect();

        // Log-spaced bands between 35 Hz and 16 kHz (capped at Nyquist).
        let nyquist = sample_rate as f32 / 2.0;
        let f_lo = 35.0f32;
        let f_hi = 16_000f32.min(nyquist * 0.95);
        let bin_hz = sample_rate as f32 / fft_size as f32;
        let mut bands = Vec::with_capacity(bar_count);
        let mut prev_hi = 1usize;
        for i in 0..bar_count {
            let a = f_lo * (f_hi / f_lo).powf(i as f32 / bar_count as f32);
            let b = f_lo * (f_hi / f_lo).powf((i + 1) as f32 / bar_count as f32);
            let lo = ((a / bin_hz).floor() as usize).max(prev_hi.min((a / bin_hz) as usize + 1)).max(1);
            let hi = ((b / bin_hz).ceil() as usize).max(lo + 1).min(fft_size / 2);
            bands.push((lo.min(hi - 1), hi));
            prev_hi = hi;
        }

        Self {
            fft,
            fft_size,
            window,
            bands,
            smoothed: vec![0.0; bar_count],
            bass_smoothed: 0.0,
            scratch: vec![Complex32::new(0.0, 0.0); fft_size],
            peak: 1e-3,
        }
    }

    /// Analyze the window of audio centered on `time_secs`. Call once per frame, in order.
    pub fn frame(&mut self, audio: &Audio, time_secs: f64, fps: f32) -> FrameSpectrum<'_> {
        let center = (time_secs * audio.sample_rate as f64) as isize;
        let start = center - self.fft_size as isize / 2;
        for (i, c) in self.scratch.iter_mut().enumerate() {
            let idx = start + i as isize;
            let s = if idx >= 0 && (idx as usize) < audio.samples.len() {
                audio.samples[idx as usize]
            } else {
                0.0
            };
            *c = Complex32::new(s * self.window[i], 0.0);
        }
        self.fft.process(&mut self.scratch);

        let half = self.fft_size / 2;
        let mags: Vec<f32> = self.scratch[..half].iter().map(|c| c.norm()).collect();

        // Raw band energies with a gentle tilt so highs aren't dwarfed by bass.
        let n = self.bands.len();
        let mut raw = Vec::with_capacity(n);
        for (i, &(lo, hi)) in self.bands.iter().enumerate() {
            let m = mags[lo..hi].iter().fold(0.0f32, |a, &b| a.max(b));
            let tilt = 1.0 + 2.5 * (i as f32 / n as f32);
            raw.push(m * tilt);
        }

        // Adaptive normalization (fast attack, slow release).
        let frame_peak = raw.iter().cloned().fold(0.0f32, f32::max);
        let release = (-1.0 / (fps * 3.0)).exp();
        self.peak = if frame_peak > self.peak {
            frame_peak
        } else {
            (self.peak * release).max(frame_peak).max(1e-3)
        };

        // Convert to a perceptual 0..1 scale (dB over a 45 dB range).
        let attack = 1.0 - (-1.0 / (fps * 0.02)).exp();
        let decay = 1.0 - (-1.0 / (fps * 0.12)).exp();
        for (s, r) in self.smoothed.iter_mut().zip(&raw) {
            let db = 20.0 * (r / self.peak).max(1e-6).log10();
            let v = ((db + 45.0) / 45.0).clamp(0.0, 1.0).powf(1.6);
            let k = if v > *s { attack } else { decay };
            *s += (v - *s) * k;
        }

        // Light spatial smoothing between neighbouring bars.
        let snapshot = self.smoothed.clone();
        for i in 0..n {
            let l = snapshot[i.saturating_sub(1)];
            let r = snapshot[(i + 1).min(n - 1)];
            self.smoothed[i] = 0.25 * l + 0.5 * snapshot[i] + 0.25 * r;
        }

        let bass_bars = (n / 10).max(1);
        let bass = self.smoothed[..bass_bars].iter().sum::<f32>() / bass_bars as f32;
        let k = if bass > self.bass_smoothed { 0.5 } else { 0.12 };
        self.bass_smoothed += (bass - self.bass_smoothed) * k;

        FrameSpectrum { bars: &self.smoothed, bass: self.bass_smoothed }
    }
}
