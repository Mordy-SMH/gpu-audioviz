# gpu-audioviz

A small Rust CLI that turns an image and an audio file into a 1920x1080 music
visualizer video. The image is cropped to a circle in the center and frequency
bars react to the audio around it.

![preview](docs/preview.png)

## How it works

1. **Audio**: decoded with [symphonia](https://github.com/pdeljanov/Symphonia)
   (mp3, wav, flac, ogg, m4a/aac) and mixed to mono.
2. **Analysis**: for each video frame, a Hann-windowed FFT ([rustfft](https://github.com/ejmahler/RustFFT))
   is taken around the frame's timestamp, grouped into log-spaced bands
   (35 Hz to 16 kHz), converted to dB, normalized adaptively, and smoothed
   (fast attack, slow decay).
3. **Rendering**: every frame is drawn on the GPU with [wgpu](https://wgpu.rs)
   (DirectX 12 / Vulkan on Windows, Metal on macOS, Vulkan on Linux) in a single
   full-screen fragment shader (`src/shader.wgsl`): background (solid colour or
   an image, cover-fitted, blurred and dimmed once up front), anti-aliased
   rounded bars with glow, circular "cover"-cropped image, and a ring outline.
   The circle pulses slightly with the bass.
4. **YUV conversion**: a compute shader (`src/yuv.wgsl`) converts each frame to
   YUV 4:2:0 (BT.709) on the GPU, so only 1.5 bytes/pixel are read back
   (3.1 MB per 1080p frame instead of 8.3 MB of RGBA) and ffmpeg doesn't have
   to convert colours on the CPU.
5. **Encoding**: frames are read back from the GPU (triple-buffered, so the GPU
   keeps rendering while frames are copied out), handed to a writer thread, and
   piped into `ffmpeg`, which encodes H.264 and muxes in the original audio.

## Requirements

- Rust (stable, 1.85+): https://rustup.rs
- `ffmpeg` on your `PATH` (or pass `--ffmpeg C:\path\to\ffmpeg.exe`)

## Usage

```sh
cargo build --release
./target/release/audioviz --image cover.jpg --audio song.mp3 --output video.mp4
```

On Windows:

```powershell
cargo build --release
.\target\release\audioviz.exe -i cover.jpg -a song.mp3 -o video.mp4
```

With a background image (dimmed and blurred so the bars stand out):

```sh
audioviz -i cover.jpg -a song.mp3 -o video.mp4 --bg-image background.jpg --bg-blur 12 --bg-dim 0.5
```

With floating particles:

```sh
audioviz -i cover.jpg -a song.mp3 -o video.mp4 --particles 250
```

Render a 10 second preview first:

```sh
audioviz -i cover.jpg -a song.mp3 -o preview.mp4 --duration 10
```

### Options

| Flag | Default | Description |
|---|---|---|
| `-i, --image` | required | Cover image, cropped to a centered circle |
| `-a, --audio` | required | Audio file |
| `-o, --output` | `output.mp4` | Output video |
| `--fps` | `30` | Frame rate |
| `--width` / `--height` | `1920` / `1080` | Resolution (width must be a multiple of 8, height even) |
| `--bars` | `90` | Bars per side (mirrored left/right) |
| `--no-mirror` | off | Bars sweep once around the circle instead of mirroring |
| `--bg` | `#0b0b14` | Solid background colour (used when there is no `--bg-image`) |
| `--bg-image` | none | Background image, scaled and cropped to fill the frame |
| `--bg-dim` | `0.35` | Darken the background image, 0 (none) to 1 (black) |
| `--bg-blur` | `0` | Blur the background image by this many pixels |
| `--color-low` / `--color-high` | `#00e5ff` / `#ff3df5` | Bar gradient, low to high frequency |
| `--radius` | `0.22` | Circle radius, fraction of frame height |
| `--bar-length` | `0.18` | Max bar length, fraction of frame height |
| `--pulse` | `0.06` | How much the circle pulses with the bass (0 = off) |
| `--glow` | `0.8` | Glow strength around bars (0 = off) |
| `--particles` | `0` (off) | Number of drifting white specks, e.g. `250`. They drift up, twinkle, and speed up and brighten with the bass |
| `--particle-speed` | `1.0` | Particle drift speed multiplier |
| `--particle-brightness` | `1.0` | Particle brightness multiplier |
| `--encoder` | `libx264` | ffmpeg encoder. Use `h264_nvenc` (NVIDIA), `h264_amf` (AMD) or `h264_qsv` (Intel) for GPU encoding |
| `--preset` | `veryfast` (x264), `p4` (NVENC) | Encoder speed preset. x264: `ultrafast` ... `medium` ... `veryslow`. NVENC: `p1` (fastest) to `p7` (best) |
| `--quality` | `18` | CRF / CQ value, lower is better quality |
| `--duration` | full track | Only render the first N seconds |

### Speed tips

On a real GPU the rendering itself takes well under a millisecond per frame;
the bottleneck is the video encoder. In rough order of impact:

1. `--encoder h264_nvenc` (NVIDIA), `h264_amf` (AMD) or `h264_qsv` (Intel)
   moves encoding to the GPU as well and is usually many times faster than x264.
2. With x264, `--preset ultrafast` is about 1.6x faster than the default
   `veryfast` (and `veryfast` is about 2x faster than `medium`), at the cost of
   larger files for the same quality.

To force a graphics backend, set `WGPU_BACKEND=dx12` (or `vulkan`, `metal`, `gl`).

## Project layout

```
src/main.rs      CLI, frame loop, ffmpeg process
src/audio.rs     decoding + FFT analysis
src/render.rs    wgpu setup, offscreen render target, GPU readback
src/shader.wgsl  the visualizer itself
src/yuv.wgsl     RGBA -> YUV 4:2:0 compute shader
```
