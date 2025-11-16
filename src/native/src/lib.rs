#![feature(more_float_constants)]
use wide::f32x4;

/// 2D simplex constants
const F2: f32 = 0.5 * (std::f32::consts::SQRT_3 - 1.0);
const G2: f32 = (3.0 - std::f32::consts::SQRT_3) / 6.0;

/// 3D simplex constants
const F3: f32 = 1.0 / 3.0;
const G3: f32 = 1.0 / 6.0;

/// Gradients
static GRAD2: &[(f32, f32)] = &[
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (1.0, -1.0),
    (-1.0, -1.0),
];

static GRAD3: &[(f32, f32, f32)] = &[
    (1.0, 1.0, 0.0),
    (-1.0, 1.0, 0.0),
    (1.0, -1.0, 0.0),
    (-1.0, -1.0, 0.0),
    (1.0, 0.0, 1.0),
    (-1.0, 0.0, 1.0),
    (1.0, 0.0, -1.0),
    (-1.0, 0.0, -1.0),
    (0.0, 1.0, 1.0),
    (0.0, -1.0, 1.0),
    (0.0, 1.0, -1.0),
    (0.0, -1.0, -1.0),
];

/// Simple, deterministic integer hash (32-bit) for coordinates.
/// Works lane-wise on scalars; we provide vector helpers that do the same
/// by working with arrays extracted from f32x4 -> [f32;4].
fn coord_hash_2d(ix: i32, iy: i32) -> i32 {
    // classic integer hash mix (non-cryptographic)
    let mut h = ix.wrapping_mul(374761393);
    h = h.wrapping_add(iy.wrapping_mul(668265263));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h
}

fn coord_hash_3d(ix: i32, iy: i32, iz: i32) -> i32 {
    let mut h = ix.wrapping_mul(374761393);
    h = h.wrapping_add(iy.wrapping_mul(668265263));
    h = h.wrapping_add(iz.wrapping_mul(1597334677));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h
}

/// Compute 2D simplex noise for 4 samples packed in `x` and `y`.
/// Returns `f32x4` with noise values in lanes 0..3.
pub fn simplex2_simd(x: f32x4, y: f32x4) -> f32x4 {
    // ----- skew to simplex grid -----
    let s = (x + y) * f32x4::splat(F2);
    let xf = (x + s).floor(); // cell origin x (float)
    let yf = (y + s).floor(); // cell origin y (float)

    // fractional within cell
    let t = (xf + yf) * f32x4::splat(G2);
    let x0 = x - (xf - t);
    let y0 = y - (yf - t);

    // determine the second corner (i1, j1) per lane using lanewise comparison -> scalar
    // we will extract floats to arrays to get integer cell coords for hashing
    let xf_arr: [f32; 4] = xf.into();
    let yf_arr: [f32; 4] = yf.into();
    let x0_arr: [f32; 4] = x0.into();
    let y0_arr: [f32; 4] = y0.into();

    // prepare per-lane values we will accumulate into a f32x4
    let mut out = [0.0f32; 4];

    for lane in 0..4 {
        // integer cell coords
        let ix = xf_arr[lane] as i32;
        let iy = yf_arr[lane] as i32;

        // determine simplex corner offsets (i1, j1)
        let (i1_scalar, j1_scalar) = if x0_arr[lane] > y0_arr[lane] {
            (1, 0)
        } else {
            (0, 1)
        };

        // offsets for corners
        let x1 = x0_arr[lane] - i1_scalar as f32 + G2;
        let y1 = y0_arr[lane] - j1_scalar as f32 + G2;
        let x2 = x0_arr[lane] - 1.0 + 2.0 * G2;
        let y2 = y0_arr[lane] - 1.0 + 2.0 * G2;

        // gradient indices by hashing
        let g0 = (coord_hash_2d(ix, iy) & 7) as usize;
        let g1 = (coord_hash_2d(ix + i1_scalar, iy + j1_scalar) & 7) as usize;
        let g2 = (coord_hash_2d(ix + 1, iy + 1) & 7) as usize;

        // dot products
        let contrib0 = {
            let t0 = 0.5 - x0_arr[lane] * x0_arr[lane] - y0_arr[lane] * y0_arr[lane];
            if t0 > 0.0 {
                let t20 = t0 * t0;
                let (gx, gy) = GRAD2[g0];
                t20 * t20 * (gx * x0_arr[lane] + gy * y0_arr[lane])
            } else {
                0.0
            }
        };

        let contrib1 = {
            let t1 = 0.5 - x1 * x1 - y1 * y1;
            if t1 > 0.0 {
                let t21 = t1 * t1;
                let (gx, gy) = GRAD2[g1];
                t21 * t21 * (gx * x1 + gy * y1)
            } else {
                0.0
            }
        };

        let contrib2 = {
            let t2 = 0.5 - x2 * x2 - y2 * y2;
            if t2 > 0.0 {
                let t22 = t2 * t2;
                let (gx, gy) = GRAD2[g2];
                t22 * t22 * (gx * x2 + gy * y2)
            } else {
                0.0
            }
        };

        out[lane] = (contrib0 + contrib1 + contrib2) * 70.0;
    }

    f32x4::from(out)
}

/// Compute 3D simplex noise for 4 samples packed in `x`,`y`,`z`.
pub fn simplex3_simd(x: f32x4, y: f32x4, z: f32x4) -> f32x4 {
    // ----- skew -----
    let s = (x + y + z) * f32x4::splat(F3);
    let xf = (x + s).floor();
    let yf = (y + s).floor();
    let zf = (z + s).floor();

    let t = (xf + yf + zf) * f32x4::splat(G3);
    let x0 = x - (xf - t);
    let y0 = y - (yf - t);
    let z0 = z - (zf - t);

    // materialize to arrays for per-lane index/hash
    let xf_arr: [f32; 4] = xf.into();
    let yf_arr: [f32; 4] = yf.into();
    let zf_arr: [f32; 4] = zf.into();

    let x0_arr: [f32; 4] = x0.into();
    let y0_arr: [f32; 4] = y0.into();
    let z0_arr: [f32; 4] = z0.into();

    let mut out = [0.0f32; 4];

    for lane in 0..4 {
        let ix = xf_arr[lane] as i32;
        let iy = yf_arr[lane] as i32;
        let iz = zf_arr[lane] as i32;

        // rank order of x0,y0,z0 to find simplex corner offsets
        let x0v = x0_arr[lane];
        let y0v = y0_arr[lane];
        let z0v = z0_arr[lane];

        // determine the simplex simplex offsets (i1,j1,k1) and (i2,j2,k2)
        // classic branch-based ranking (simple and correct)
        let (i1, j1, k1, i2, j2, k2) = if x0v >= y0v {
            if y0v >= z0v {
                // x >= y >= z
                (1, 0, 0, 1, 1, 0)
            } else if x0v >= z0v {
                // x >= z > y
                (1, 0, 0, 1, 0, 1)
            } else {
                // z > x >= y
                (0, 0, 1, 1, 0, 1)
            }
        } else {
            // x < y
            if y0v < z0v {
                // z > y > x
                (0, 0, 1, 0, 1, 1)
            } else if x0v < z0v {
                // y >= z > x
                (0, 1, 0, 0, 1, 1)
            } else {
                // y > x >= z
                (0, 1, 0, 1, 1, 0)
            }
        };

        // offsets
        let x1 = x0v - i1 as f32 + G3;
        let y1 = y0v - j1 as f32 + G3;
        let z1 = z0v - k1 as f32 + G3;

        let x2 = x0v - i2 as f32 + 2.0 * G3;
        let y2 = y0v - j2 as f32 + 2.0 * G3;
        let z2 = z0v - k2 as f32 + 2.0 * G3;

        let x3 = x0v - 1.0 + 3.0 * G3;
        let y3 = y0v - 1.0 + 3.0 * G3;
        let z3 = z0v - 1.0 + 3.0 * G3;

        // gradient indices
        let g0 = (coord_hash_3d(ix, iy, iz) & 11) as usize;
        let g1 = (coord_hash_3d(ix + i1, iy + j1, iz + k1) & 11) as usize;
        let g2 = (coord_hash_3d(ix + i2, iy + j2, iz + k2) & 11) as usize;
        let g3 = (coord_hash_3d(ix + 1, iy + 1, iz + 1) & 11) as usize;

        // contributions
        let c0 = {
            let t0 = 0.6 - x0v * x0v - y0v * y0v - z0v * z0v;
            if t0 > 0.0 {
                let t20 = t0 * t0;
                let (gx, gy, gz) = GRAD3[g0];
                t20 * t20 * (gx * x0v + gy * y0v + gz * z0v)
            } else {
                0.0
            }
        };

        let c1 = {
            let t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1;
            if t1 > 0.0 {
                let t21 = t1 * t1;
                let (gx, gy, gz) = GRAD3[g1];
                t21 * t21 * (gx * x1 + gy * y1 + gz * z1)
            } else {
                0.0
            }
        };

        let c2 = {
            let t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2;
            if t2 > 0.0 {
                let t22 = t2 * t2;
                let (gx, gy, gz) = GRAD3[g2];
                t22 * t22 * (gx * x2 + gy * y2 + gz * z2)
            } else {
                0.0
            }
        };

        let c3 = {
            let t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3;
            if t3 > 0.0 {
                let t32 = t3 * t3;
                let (gx, gy, gz) = GRAD3[g3];
                t32 * t32 * (gx * x3 + gy * y3 + gz * z3)
            } else {
                0.0
            }
        };

        out[lane] = (c0 + c1 + c2 + c3) * 32.0;
    }

    f32x4::from(out)
}

/// SAFETY: caller must provide pointers to at least 4 f32 elements.
/// This function checks for null pointers and will simply return if any pointer is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn simplex2_simd_ffi(x: *const f32, y: *const f32, out: *mut f32) {
    if x.is_null() || y.is_null() || out.is_null() {
        return;
    }

    unsafe {
        // get slices to the 4 floats (no bounds check beyond the length provided)
        let xs_slice = std::slice::from_raw_parts(x, 4);
        let ys_slice = std::slice::from_raw_parts(y, 4);

        // construct f32x4 from the slice contents
        let xs = f32x4::from([xs_slice[0], xs_slice[1], xs_slice[2], xs_slice[3]]);
        let ys = f32x4::from([ys_slice[0], ys_slice[1], ys_slice[2], ys_slice[3]]);

        // call your SIMD routine
        let res = simplex2_simd(xs, ys);

        // convert result to array and copy back to out pointer
        let arr: [f32; 4] = res.into();
        std::ptr::copy_nonoverlapping(arr.as_ptr(), out, 4);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn simplex3_simd_ffi(x: *const f32, y: *const f32, z: *const f32, out: *mut f32) {
    if x.is_null() || y.is_null() || z.is_null() || out.is_null() {
        return;
    }

    unsafe {
        let xs_slice = std::slice::from_raw_parts(x, 4);
        let ys_slice = std::slice::from_raw_parts(y, 4);
        let zs_slice = std::slice::from_raw_parts(z, 4);

        let xs = f32x4::from([xs_slice[0], xs_slice[1], xs_slice[2], xs_slice[3]]);
        let ys = f32x4::from([ys_slice[0], ys_slice[1], ys_slice[2], ys_slice[3]]);
        let zs = f32x4::from([zs_slice[0], zs_slice[1], zs_slice[2], zs_slice[3]]);

        let res = simplex3_simd(xs, ys, zs);
        let arr: [f32; 4] = res.into();
        std::ptr::copy_nonoverlapping(arr.as_ptr(), out, 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wide::f32x4;

    #[test]
    fn smoke_2d() {
        let xs = f32x4::from([0.1, 1.3, 2.7, -0.5]);
        let ys = f32x4::from([0.2, 2.3, -1.5, 0.0]);
        let n = simplex2_simd(xs, ys);
        let arr: [f32; 4] = n.into();
        // Just make sure they are finite and not NaN
        for v in arr.iter() {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn smoke_3d() {
        let xs = f32x4::from([0.1, 1.3, 2.7, -0.5]);
        let ys = f32x4::from([0.2, 2.3, -1.5, 0.0]);
        let zs = f32x4::from([0.0, 0.5, -0.7, std::f32::consts::PI]);
        let n = simplex3_simd(xs, ys, zs);
        let arr: [f32; 4] = n.into();
        for v in arr.iter() {
            assert!(v.is_finite());
        }
    }
}
