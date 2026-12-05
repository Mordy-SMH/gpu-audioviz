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

fn step_outside(r: f32, radius: f32) -> f32 {
    return select(0.0, 1.0, r > radius);
}
