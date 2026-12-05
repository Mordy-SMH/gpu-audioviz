// Full-screen pass: background (image or solid colour), radial frequency bars, circular cropped image.

struct Params {
    resolution: vec2<f32>,
    // Radius of the image circle in pixels (before bass pulse).
    radius: f32,
    // Max bar length in pixels.
    bar_length: f32,
    bg_color: vec4<f32>,
    color_a: vec4<f32>,
    color_b: vec4<f32>,
    bar_count: u32,
    // 1 = bars mirrored left/right (symmetric), 0 = bars go once around.
    mirror: u32,
    bass: f32,
    pulse: f32,
    // Image aspect ratio (width / height), for "cover" cropping.
    image_aspect: f32,
    bar_gap: f32,
    ring_width: f32,
    glow: f32,
    time: f32,
    travel: f32,
    particle_cell: f32,
    particle_brightness: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bars: array<f32>;
@group(0) @binding(2) var img_tex: texture_2d<f32>;
@group(0) @binding(3) var img_samp: sampler;
@group(0) @binding(4) var bg_tex: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the screen.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

// Index into `bars` for the bar slot `slot` (0..slot_count) around the circle.
fn bar_value(slot: i32, slot_count: i32) -> f32 {
    let n = i32(params.bar_count);
    var s = ((slot % slot_count) + slot_count) % slot_count;
    if (params.mirror == 1u) {
        // Slots 0..n go down the right side from the top, n..2n mirror on the left.
        if (s >= n) { s = 2 * n - 1 - s; }
    }
    return bars[s];
}

fn bar_color(slot: i32, slot_count: i32) -> vec3<f32> {
    let n = f32(params.bar_count);
    var t = f32(((slot % slot_count) + slot_count) % slot_count);
    if (params.mirror == 1u && t >= n) { t = 2.0 * n - 1.0 - t; }
    return mix(params.color_a.rgb, params.color_b.rgb, t / max(n - 1.0, 1.0));
}

// Signed distance from `p` to a capsule from radius r0 to r1 along angle `ang`.
fn bar_sdf(p: vec2<f32>, ang: f32, r0: f32, r1: f32, half_w: f32) -> f32 {
    let dir = vec2<f32>(sin(ang), -cos(ang)); // angle 0 = straight up
    let a = dir * r0;
    let b = dir * r1;
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    return length(pa - ba * h) - half_w;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = frag.xy - params.resolution * 0.5;
    let r = length(p);
    let radius = params.radius * (1.0 + params.pulse * params.bass);

    // Background image (already scaled/cropped/dimmed on the CPU) or a 1x1 solid colour.
    var col = textureSampleLevel(bg_tex, img_samp, frag.xy / params.resolution, 0.0).rgb;

    // ---- Particles: drifting white specks behind the visualizer ----
    if (params.particle_cell > 0.0) {
        col = col + vec3<f32>(particles(frag.xy));
    }

    // ---- Radial bars ----
    var slot_count = i32(params.bar_count);
    if (params.mirror == 1u) { slot_count = slot_count * 2; }
    let slot_step = TAU / f32(slot_count);
    // Angle measured clockwise from the top.
    var ang = atan2(p.x, -p.y);
    if (ang < 0.0) { ang = ang + TAU; }
    let base = i32(floor(ang / slot_step));

    let r0 = radius + params.bar_gap;
    let half_w = max(0.5 * slot_step * r0 * 0.55, 1.0);
    var bar_alpha = 0.0;
    var glow = 0.0;
    var bcol = vec3<f32>(0.0);
    // Check the neighbouring bars too, for anti-aliasing and glow overlap.
    for (var k = -1; k <= 1; k = k + 1) {
        let slot = base + k;
        let v = bar_value(slot, slot_count);
        let a = (f32(slot) + 0.5) * slot_step;
        let len = max(v * params.bar_length, 0.0);
        let d = bar_sdf(p, a, r0 + half_w, r0 + half_w + len, half_w);
        let cov = clamp(0.5 - d, 0.0, 1.0);
        let c = bar_color(slot, slot_count);
        if (cov > bar_alpha) {
            bar_alpha = cov;
            bcol = c;
        }
        let g = exp(-max(d, 0.0) / 14.0) * params.glow * (0.35 + 0.65 * v);
        if (g > glow) {
            glow = g;
            if (bar_alpha <= 0.0) { bcol = c; }
        }
    }
    col = col + bcol * glow * 0.6;
    col = mix(col, bcol, bar_alpha);

    // ---- Ring outline + soft shadow around the image ----
    let ring_d = abs(r - radius) - params.ring_width * 0.5;
    let ring_a = clamp(0.5 - ring_d, 0.0, 1.0);
    let shadow = exp(-max(r - radius, 0.0) / 25.0) * 0.5 * step_outside(r, radius);
    col = col * (1.0 - shadow * (1.0 - bar_alpha));

    // ---- Circular cropped image ("cover" fit into the circle's bounding square) ----
    let img_a = clamp(radius - r + 0.5, 0.0, 1.0);
    if (img_a > 0.0) {
        var uv = p / (2.0 * radius); // -0.5..0.5 across the circle
        if (params.image_aspect > 1.0) {
            uv.x = uv.x / params.image_aspect;
        } else {
            uv.y = uv.y * params.image_aspect;
        }
        uv = uv + vec2<f32>(0.5);
        let texel = textureSampleLevel(img_tex, img_samp, uv, 0.0).rgb;
        col = mix(col, texel, img_a);
    }
    let ring_col = mix(params.color_a.rgb, vec3<f32>(1.0), 0.5);
    col = mix(col, ring_col, ring_a * step(0.0, params.ring_width - 0.01));

    return vec4<f32>(col, 1.0);
}

fn hash2(p: vec2<f32>) -> vec2<f32> {
    // Cheap 2D -> 2D hash (Dave Hoskins style).
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Procedural specks: three parallax layers, each a grid with at most one speck per cell.
// Specks drift upward with a gentle sway; `travel` advances faster on bass, and specks
// brighten with the bass level.
fn particles(frag: vec2<f32>) -> f32 {
    let cell = params.particle_cell;
    var total = 0.0;
    for (var l = 0; l < 3; l = l + 1) {
        let lf = f32(l);
        let speed = 0.55 + 0.45 * lf;      // far layers drift slower
        let size = 0.7 + 0.45 * lf;        // ...and are smaller
        let sway = vec2<f32>(sin(params.time * 0.23 + lf * 2.1) * 30.0, 0.0);
        let q = frag + sway + vec2<f32>(lf * 517.3, params.travel * speed + lf * 911.7);
        let id = floor(q / cell);
        let local = q - id * cell;
        let h = hash2(id + vec2<f32>(lf * 37.0, lf * 91.0));
        let h2 = hash2(id.yx + vec2<f32>(13.7 + lf, 71.3));
        if (h2.x < 0.25) { continue; } // leave some cells empty so it doesn't look like a grid
        let inset = 8.0;
        let pos = vec2<f32>(inset) + h * (cell - 2.0 * inset);
        let d = length(local - pos);
        let r = mix(0.6, 1.7, h2.y) * size;
        let core = clamp(r + 0.5 - d, 0.0, 1.0);
        let halo = exp(-d / (r * 2.2)) * 0.35;
        let twinkle = 0.55 + 0.45 * sin(params.time * (0.8 + 2.5 * h.x) + h.y * 6.283);
        let depth = 0.45 + 0.3 * lf;
        total = total + (core + halo) * twinkle * depth;
    }
    return total * params.particle_brightness * (1.0 + 1.4 * params.bass);
}

fn step_outside(r: f32, radius: f32) -> f32 {
    return select(0.0, 1.0, r > radius);
}
