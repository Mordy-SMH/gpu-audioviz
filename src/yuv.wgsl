// Converts the rendered RGBA frame to planar YUV 4:2:0 (BT.709, limited range)
// so the CPU reads back 1.5 bytes/pixel instead of 4 and ffmpeg skips its own conversion.
//
// Output buffer layout (bytes): Y plane (W*H), then U (W/2 * H/2), then V (W/2 * H/2).
// Each invocation handles 4 horizontal pixels of one row and writes one packed u32 of Y.
// Invocations at even (x, y) also write 4 packed chroma samples (covering 8x2 pixels).

struct Dims {
    width: u32,
    height: u32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dims;

const KR: f32 = 0.2126;
const KB: f32 = 0.0722;
const KG: f32 = 0.7152;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(KR, KG, KB));
}

fn to_byte(v: f32) -> u32 {
    return u32(clamp(round(v), 0.0, 255.0));
}

fn pack4(a: f32, b: f32, c: f32, d: f32) -> u32 {
    return to_byte(a) | (to_byte(b) << 8u) | (to_byte(c) << 16u) | (to_byte(d) << 24u);
}

fn px(x: u32, y: u32) -> vec3<f32> {
    return textureLoad(src, vec2<i32>(i32(x), i32(y)), 0).rgb;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qx = gid.x; // group of 4 pixels
    let y = gid.y;
    let w = dims.width;
    let h = dims.height;
    if (qx * 4u >= w || y >= h) {
        return;
    }
    let x0 = qx * 4u;

    // ---- Luma ----
    var ys: array<f32, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        ys[i] = 16.0 + 219.0 * luma(px(x0 + i, y));
    }
    out[(y * w + x0) / 4u] = pack4(ys[0], ys[1], ys[2], ys[3]);

    // ---- Chroma: one u32 = 4 chroma samples = 8x2 pixels ----
    if ((qx & 1u) != 0u || (y & 1u) != 0u) {
        return;
    }
    let cw = w / 2u;
    let cy = y / 2u;
    let cx0 = x0 / 2u;
    var us: array<f32, 4>;
    var vs: array<f32, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let sx = x0 + i * 2u;
        let c = (px(sx, y) + px(sx + 1u, y) + px(sx, y + 1u) + px(sx + 1u, y + 1u)) * 0.25;
        let l = luma(c);
        us[i] = 128.0 + 224.0 * (c.b - l) / (2.0 * (1.0 - KB));
        vs[i] = 128.0 + 224.0 * (c.r - l) / (2.0 * (1.0 - KR));
    }
    let y_words = (w * h) / 4u;
    let c_words = (cw * (h / 2u)) / 4u;
    let idx = (cy * cw + cx0) / 4u;
    out[y_words + idx] = pack4(us[0], us[1], us[2], us[3]);
    out[y_words + c_words + idx] = pack4(vs[0], vs[1], vs[2], vs[3]);
}
