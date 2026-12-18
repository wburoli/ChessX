//! Universal multi-platform 8x8 chessboard vision, CIE Lab analyzer, HOG/template matching & anti-desync tracker.

use image::{imageops::FilterType, RgbImage};
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::{
    CastlingMode, CastlingSide, Chess, Color, EnPassantMode, File, Move, Piece, Position, Rank,
    Role, Square,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};
use tiny_skia::{
    Color as SkColor, FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::chess_ai::GameState;
use crate::win32_utils::resolve_gallery_dir;

#[derive(Clone, Debug)]
pub struct SquareAnalysis {
    pub row: usize,
    pub col: usize,
    pub occ_prob: f32,
    pub p_white: f32,
    pub p_black: f32,
    pub occupied: bool,
    pub color: u8, // 0 = empty, 1 = white piece, 2 = black piece
    pub fg_luma: f32,
    pub piece_lab: [f32; 3],
    pub bg_lab: [f32; 3],
    pub grad_patch: Vec<f32>, // 24x24 normalized
    pub highlighted: bool,
}

#[derive(Clone, Debug)]
pub struct BoardFrameAnalysis {
    pub squares: Vec<Vec<SquareAnalysis>>,
    pub grid: [[u8; 8]; 8],
    pub lumas: [[f32; 8]; 8],
    pub trim_box: (u32, u32, u32, u32), // (top, bot, left, right)
    pub army_labs: Option<([f32; 3], [f32; 3])>,
    pub valid_checkerboard: bool,
    pub bg_rgbs: [[ [i16; 3]; 8]; 8],
    pub lab_trimmed: Vec<[f32; 3]>,
    pub trimmed_w: u32,
    pub trimmed_h: u32,
}

#[derive(Clone, Debug)]
pub struct VisionResult {
    pub board: GameState,
    pub flipped: bool,
    pub synced: bool,
    pub changed: bool,
    pub status_text: String,
    pub occ_grid: [[u8; 8]; 8],
    pub moves_pushed: Vec<Move>,
    pub diverged: bool,
}

#[derive(Clone, Debug)]
pub struct TrackerDiagnostics {
    pub synced: bool,
    pub diverged: bool,
    pub diverged_frames: usize,
    pub flipped: bool,
    pub white_count: usize,
    pub black_count: usize,
    pub learned_templates: usize,
    pub gallery_templates: usize,
    pub valid_board: bool,
}

pub fn square_coords(row: usize, col: usize, flipped: bool) -> Square {
    let f = if flipped { 7 - col } else { col };
    let r = if flipped { row } else { 7 - row };
    Square::from_coords(File::new(f as u32), Rank::new(r as u32))
}

pub fn visual_row_col(sq: Square, flipped: bool) -> (usize, usize) {
    let f = usize::from(sq.file());
    let r = usize::from(sq.rank());
    if flipped {
        (r, 7 - f)
    } else {
        (7 - r, f)
    }
}

pub fn expected_screen_grid(pos: &Chess, flipped: bool) -> [[u8; 8]; 8] {
    let mut grid = [[0u8; 8]; 8];
    let board = pos.board();
    for r in 0..8 {
        for c in 0..8 {
            let sq = square_coords(r, c, flipped);
            if let Some(p) = board.piece_at(sq) {
                grid[r][c] = if p.color == Color::White { 1 } else { 2 };
            }
        }
    }
    grid
}

// ============================================================================
// Fast Color Space & Image Processing Primitives (pure Rust + rayon)
// ============================================================================

fn srgb_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0f32; 256];
        for (i, slot) in arr.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *slot = if c > 0.04045 {
                ((c + 0.055) / 1.055).powf(2.4)
            } else {
                c / 12.92
            };
        }
        arr
    })
}

#[inline]
fn rgb_to_opencv_lab(r: u8, g: u8, b: u8, lut: &[f32; 256]) -> [f32; 3] {
    let lr = lut[r as usize];
    let lg = lut[g as usize];
    let lb = lut[b as usize];

    let x = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) / 0.950456;
    let y = 0.212671 * lr + 0.715160 * lg + 0.072169 * lb;
    let z = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) / 1.088754;

    #[inline]
    fn f(t: f32) -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    }

    let fx = f(x);
    let fy = f(y);
    let fz = f(z);

    let l_star = if y > 0.008856 {
        116.0 * y.cbrt() - 16.0
    } else {
        903.3 * y
    };
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);

    [
        (l_star * 2.55).clamp(0.0, 255.0),
        (a_star + 128.0).clamp(0.0, 255.0),
        (b_star + 128.0).clamp(0.0, 255.0),
    ]
}

#[inline]
fn rgb_to_gray_u8(r: u8, g: u8, b: u8) -> u8 {
    ((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).round() as i32).clamp(0, 255) as u8
}

fn compute_gray_and_lab(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<[f32; 3]>) {
    let lut = srgb_linear_lut();
    let n = w * h;
    let mut gray = vec![0u8; n];
    let mut lab = vec![[0.0f32; 3]; n];

    gray.par_iter_mut()
        .zip(lab.par_iter_mut())
        .enumerate()
        .for_each(|(i, (g_out, lab_out))| {
            let p = &rgb[i * 3..i * 3 + 3];
            *g_out = rgb_to_gray_u8(p[0], p[1], p[2]);
            *lab_out = rgb_to_opencv_lab(p[0], p[1], p[2], lut);
        });
    (gray, lab)
}

fn sobel_3x3_xy(gray: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    if w < 2 || h < 2 {
        return (gx, gy);
    }
    let at = |y: isize, x: isize| -> f32 {
        let yy = y.clamp(0, h as isize - 1) as usize;
        let xx = x.clamp(0, w as isize - 1) as usize;
        gray[yy * w + xx]
    };
    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let tl = at(yi - 1, xi - 1);
            let tc = at(yi - 1, xi);
            let tr = at(yi - 1, xi + 1);
            let ml = at(yi, xi - 1);
            let mr = at(yi, xi + 1);
            let bl = at(yi + 1, xi - 1);
            let bc = at(yi + 1, xi);
            let br = at(yi + 1, xi + 1);

            let sx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let sy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            gx[y * w + x] = sx;
            gy[y * w + x] = sy;
        }
    }
    (gx, gy)
}

fn sobel_abs_u8(gray: &[u8], w: usize, h: usize) -> Vec<f32> {
    let gf: Vec<f32> = gray.iter().map(|&v| v as f32).collect();
    let (gx, gy) = sobel_3x3_xy(&gf, w, h);
    gx.into_iter()
        .zip(gy)
        .map(|(x, y)| x.abs() + y.abs())
        .collect()
}

fn resize_f32_area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return dst;
    }
    for dy in 0..dh {
        let y0 = (dy as f32 * sh as f32 / dh as f32).floor() as usize;
        let y1 = (((dy + 1) as f32 * sh as f32 / dh as f32).ceil() as usize)
            .max(y0 + 1)
            .min(sh);
        for dx in 0..dw {
            let x0 = (dx as f32 * sw as f32 / dw as f32).floor() as usize;
            let x1 = (((dx + 1) as f32 * sw as f32 / dw as f32).ceil() as usize)
                .max(x0 + 1)
                .min(sw);
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in y0..y1 {
                let row = y * sw;
                for x in x0..x1 {
                    sum += src[row + x];
                    cnt += 1;
                }
            }
            dst[dy * dw + dx] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
    dst
}

fn resize_u8_nearest(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return dst;
    }
    for dy in 0..dh {
        let sy = ((dy * sh) / dh).min(sh - 1);
        for dx in 0..dw {
            let sx = ((dx * sw) / dw).min(sw - 1);
            dst[dy * dw + dx] = src[sy * sw + sx];
        }
    }
    dst
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn percentile_f32(vals: &mut [f32], pct: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((pct / 100.0) * (vals.len() - 1) as f32)
        .round()
        .clamp(0.0, (vals.len() - 1) as f32) as usize;
    vals[idx]
}

fn median_vec3(items: &[[f32; 3]]) -> [f32; 3] {
    if items.is_empty() {
        return [0.0; 3];
    }
    let mut c0: Vec<f32> = items.iter().map(|v| v[0]).collect();
    let mut c1: Vec<f32> = items.iter().map(|v| v[1]).collect();
    let mut c2: Vec<f32> = items.iter().map(|v| v[2]).collect();
    [median_f32(&mut c0), median_f32(&mut c1), median_f32(&mut c2)]
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
}

pub fn mask_ncc(a: &[f32], b: &[f32]) -> f32 {
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    let mut dot = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        na += x * x;
        nb += y * y;
        dot += x * y;
    }
    let d = na.sqrt() * nb.sqrt();
    if d < 1e-6 {
        0.0
    } else {
        dot / d
    }
}

pub fn compute_hog_8x8x4(gray_32: &[f32], mask_32: &[f32]) -> Vec<f32> {
    let (gx, gy) = sobel_3x3_xy(gray_32, 32, 32);
    let mut hist = [0.0f32; 256];
    for y in 0..32 {
        let cy = y / 4;
        for x in 0..32 {
            let i = y * 32 + x;
            if mask_32[i] <= 0.1 {
                continue;
            }
            let mag = gx[i].hypot(gy[i]);
            let mut deg = gy[i].atan2(gx[i]).to_degrees() % 180.0;
            if deg < 0.0 {
                deg += 180.0;
            }
            let bin = ((deg / 45.0).floor() as usize).clamp(0, 3);
            let cx = x / 4;
            hist[(cy * 8 + cx) * 4 + bin] += mag;
        }
    }
    let norm: f32 = hist.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut hist {
            *v /= norm;
        }
    }
    hist.to_vec()
}

// ============================================================================
// Automated 8x8 Chessboard Grid Detector (`find_chessboard_in_rgb`)
// ============================================================================

fn find_grid_runs(line: &[[f32; 3]], min_step: i32, max_step: i32) -> Vec<(i32, i32, usize)> {
    if line.len() < 8 {
        return Vec::new();
    }
    let mut edges = Vec::new();
    for i in 0..line.len() - 1 {
        let d = (line[i + 1][0] - line[i][0])
            .abs()
            .max((line[i + 1][1] - line[i][1]).abs())
            .max((line[i + 1][2] - line[i][2]).abs());
        if d >= 8.0 {
            edges.push((i + 1) as i32);
        }
    }
    if edges.len() < 6 {
        return Vec::new();
    }
    let mut pts: Vec<Vec<i32>> = Vec::new();
    for e in edges {
        if pts.is_empty() || e - *pts.last().unwrap().last().unwrap() > 2 {
            pts.push(vec![e]);
        } else {
            pts.last_mut().unwrap().push(e);
        }
    }
    let centers: Vec<i32> = pts
        .iter()
        .map(|g| ((g.iter().sum::<i32>() as f32) / g.len() as f32).round() as i32)
        .collect();
    let n = centers.len();
    let mut hits = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n.min(i + 6) {
            let step = centers[j] - centers[i];
            if step < min_step || step > max_step {
                continue;
            }
            let mut k = 2usize;
            let mut cur = centers[j];
            while k < 9 {
                if let Some(&nxt) = centers.iter().find(|&&c| (c - (cur + step)).abs() <= 2) {
                    cur = nxt;
                    k += 1;
                } else {
                    break;
                }
            }
            if k >= 6 {
                let has_prev = centers.iter().any(|&c| (c - (centers[i] - step)).abs() <= 3);
                let left = if has_prev { centers[i] - step } else { centers[i] };
                hits.push((left, step, k));
            }
        }
    }
    hits
}

fn verify_checkerboard_rgb(srgb: &[[f32; 3]], sw: i32, sh: i32, x0: i32, y0: i32, st: i32) -> bool {
    let side = 8 * st;
    if x0 < 0 || y0 < 0 || x0 + side > sw + 2 || y0 + side > sh + 2 {
        return false;
    }
    let mut tiles = [[[0.0f32; 3]; 8]; 8];
    let mut evens = Vec::with_capacity(32);
    let mut odds = Vec::with_capacity(32);
    let gx_h = (st as f32 * 0.28) as i32;
    let gx_h = gx_h.max(2);
    let gx_w = ((st as f32 * 0.08) as i32).max(1);
    let tx_w = ((st as f32 * 0.36) as i32).max(2);
    let tx_h = ((st as f32 * 0.08) as i32).max(1);

    for rr in 0..8 {
        let ty_mid = (y0 + ((rr as f32 + 0.24) * st as f32) as i32).clamp(0, sh - gx_h);
        let ty_top = (y0 + ((rr as f32 + 0.04) * st as f32) as i32).clamp(0, sh - tx_h);
        for cc in 0..8 {
            let lx = (x0 + ((cc as f32 + 0.04) * st as f32) as i32).clamp(0, sw - gx_w);
            let rx = (x0 + ((cc as f32 + 0.88) * st as f32) as i32).clamp(0, sw - gx_w);
            let tx = (x0 + ((cc as f32 + 0.32) * st as f32) as i32).clamp(0, sw - tx_w);

            let mut samples = Vec::new();
            for y in ty_mid..(ty_mid + gx_h).min(sh) {
                for x in lx..(lx + gx_w).min(sw) {
                    samples.push(srgb[(y * sw + x) as usize]);
                }
                for x in rx..(rx + gx_w).min(sw) {
                    samples.push(srgb[(y * sw + x) as usize]);
                }
            }
            for y in ty_top..(ty_top + tx_h).min(sh) {
                for x in tx..(tx + tx_w).min(sw) {
                    samples.push(srgb[(y * sw + x) as usize]);
                }
            }
            let med = median_vec3(&samples);
            tiles[rr][cc] = med;
            if (rr + cc) % 2 == 0 {
                evens.push(med);
            } else {
                odds.push(med);
            }
        }
    }

    let m0 = median_vec3(&evens);
    let m1 = median_vec3(&odds);
    if dist3(m0, m1) < 18.0 {
        return false;
    }
    let e_ok = evens.iter().filter(|&&v| dist3(v, m0) <= 28.0).count() as f32 / evens.len() as f32;
    let o_ok = odds.iter().filter(|&&v| dist3(v, m1) <= 28.0).count() as f32 / odds.len() as f32;
    if e_ok < 0.72 || o_ok < 0.72 {
        return false;
    }

    let edge_ok = |coords: Vec<(usize, usize)>| -> usize {
        coords
            .into_iter()
            .filter(|&(rr, cc)| {
                let ref_c = if (rr + cc) % 2 == 0 { m0 } else { m1 };
                dist3(tiles[rr][cc], ref_c) <= 30.0
            })
            .count()
    };
    if edge_ok((0..8).map(|c| (0, c)).collect()) < 5
        || edge_ok((0..8).map(|c| (7, c)).collect()) < 5
        || edge_ok((0..8).map(|r| (r, 0)).collect()) < 5
        || edge_ok((0..8).map(|r| (r, 7)).collect()) < 5
    {
        return false;
    }

    let mut pair_diffs = Vec::new();
    for rr in 0..8 {
        for cc in 0..8 {
            if cc < 7 {
                pair_diffs.push(dist3(tiles[rr][cc], tiles[rr][cc + 1]));
            }
            if rr < 7 {
                pair_diffs.push(dist3(tiles[rr][cc], tiles[rr + 1][cc]));
            }
        }
    }
    if pair_diffs.is_empty() {
        return false;
    }
    let alt_frac =
        pair_diffs.iter().filter(|&&d| d >= 14.0).count() as f32 / pair_diffs.len() as f32;
    alt_frac >= 0.72
}

fn refine_board_box(img: &RgbImage, bx: i32, by: i32, side: i32) -> (i32, i32, i32, i32) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let raw = img.as_raw();
    let y_mid0 = (by + (side as f32 * 0.22) as i32).max(0).min(h);
    let y_mid1 = (by + (side as f32 * 0.78) as i32).max(0).min(h);
    let x_mid0 = (bx + (side as f32 * 0.22) as i32).max(0).min(w);
    let x_mid1 = (bx + (side as f32 * 0.78) as i32).max(0).min(w);

    let col_grad = if y_mid1 > y_mid0 && w >= 2 {
        let mut g = vec![0.0f32; (w - 1) as usize];
        let rows = (y_mid1 - y_mid0) as f32;
        for y in y_mid0..y_mid1 {
            let row_off = (y * w) as usize * 3;
            for x in 0..(w - 1) as usize {
                let i0 = row_off + x * 3;
                let i1 = i0 + 3;
                let d = (raw[i1] as f32 - raw[i0] as f32)
                    .abs()
                    .max((raw[i1 + 1] as f32 - raw[i0 + 1] as f32).abs())
                    .max((raw[i1 + 2] as f32 - raw[i0 + 2] as f32).abs());
                g[x] += d;
            }
        }
        for v in &mut g {
            *v /= rows;
        }
        Some(g)
    } else {
        None
    };

    let row_grad = if x_mid1 > x_mid0 && h >= 2 {
        let mut g = vec![0.0f32; (h - 1) as usize];
        let cols = (x_mid1 - x_mid0) as f32;
        for y in 0..(h - 1) as usize {
            let r0 = y * (w as usize) * 3;
            let r1 = (y + 1) * (w as usize) * 3;
            let mut acc = 0.0f32;
            for x in x_mid0 as usize..x_mid1 as usize {
                let o = x * 3;
                let d = (raw[r1 + o] as f32 - raw[r0 + o] as f32)
                    .abs()
                    .max((raw[r1 + o + 1] as f32 - raw[r0 + o + 1] as f32).abs())
                    .max((raw[r1 + o + 2] as f32 - raw[r0 + o + 2] as f32).abs());
                acc += d;
            }
            g[y] = acc / cols;
        }
        Some(g)
    } else {
        None
    };

    let fit_axis = |grad: Option<Vec<f32>>, start_est: i32, span_est: i32, limit: i32| -> (i32, i32) {
        let Some(grad) = grad else {
            return (start_est, span_est.min(limit - start_est.max(0)));
        };
        if grad.len() < 64 {
            return (start_est, span_est.min(limit - start_est.max(0)));
        }
        let mut best_pos = start_est.max(0);
        let mut best_span = span_est.min(limit - best_pos);
        let mut best_sc = -1.0f32;
        let s_lim = ((span_est as f32 * 0.025) as i32).max(14);
        let l_lim = ((span_est as f32 * 0.045) as i32).max(20);
        let step_px = if span_est >= 300 { 2 } else { 1 };
        let mut s_off = -s_lim;
        while s_off <= s_lim {
            let p = (start_est + s_off).max(0);
            let mut l_off = -s_lim;
            while l_off <= l_lim {
                let span = span_est + l_off;
                if span >= 120 && p + span <= limit {
                    let mut sc = 0.0f32;
                    for k in 1..8 {
                        let idx = ((p as f32 + k as f32 * span as f32 / 8.0).round() as i32 - 1)
                            .clamp(0, grad.len() as i32 - 1) as usize;
                        sc += grad[idx];
                    }
                    if sc > best_sc {
                        best_sc = sc;
                        best_pos = p;
                        best_span = span;
                    }
                }
                l_off += step_px;
            }
            s_off += step_px;
        }
        (best_pos, best_span)
    };

    let (mut rx, rw) = fit_axis(col_grad, bx, side, w);
    let (mut ry, rh) = fit_axis(row_grad, by, side, h);
    let ratio = rw as f32 / rh.max(1) as f32;
    if (0.96..=1.04).contains(&ratio) {
        return (rx, ry, rw, rh);
    }
    let final_side = ((rw + rh) as f32 * 0.5).round() as i32;
    rx = rx.clamp(0, (w - final_side).max(0));
    ry = ry.clamp(0, (h - final_side).max(0));
    (rx, ry, final_side.min(w - rx), final_side.min(h - ry))
}

pub fn find_chessboard_in_rgb(rgb_img: &RgbImage) -> Option<(i32, i32, i32, i32)> {
    let w = rgb_img.width() as i32;
    let h = rgb_img.height() as i32;
    if h < 180 || w < 180 {
        return None;
    }

    let target_dim = if w.max(h) >= 1600 { 960.0f32 } else { 640.0f32 };
    let scale = (target_dim / w.max(h) as f32).min(1.0);
    let sw = ((w as f32 * scale).round() as i32).max(120);
    let sh = ((h as f32 * scale).round() as i32).max(120);

    let srgb_img = if sw != w || sh != h {
        image::imageops::resize(rgb_img, sw as u32, sh as u32, FilterType::Triangle)
    } else {
        rgb_img.clone()
    };
    let srgb_f: Vec<[f32; 3]> = srgb_img
        .as_raw()
        .chunks_exact(3)
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    let min_step = (w.min(h) as f32 * scale / 48.0) as i32;
    let min_step = min_step.max(14);
    let max_step = (((sw.min(sh) as f32) / 8.0).ceil() as i32 + 1).max(min_step + 4);

    let y_step = (sh / 48).max(4);
    let mut row_hits: Vec<(i32, i32)> = Vec::new();
    let mut y = (sh as f32 * 0.06) as i32;
    let y_end = (sh as f32 * 0.94) as i32;
    while y < y_end {
        let row_slice = &srgb_f[(y * sw) as usize..((y + 1) * sw) as usize];
        for (left, step, _) in find_grid_runs(row_slice, min_step, max_step) {
            for shift in [0, -step] {
                let x0 = left + shift;
                if x0 >= 0 && x0 + 8 * step <= sw + 2 {
                    row_hits.push((x0, step));
                }
            }
        }
        y += y_step;
    }
    if row_hits.is_empty() {
        return None;
    }

    let grid_edge_score = |gx0: i32, gy0: i32, gst: i32| -> f32 {
        let xa = gx0.max(0);
        let xb = (gx0 + 8 * gst).min(sw);
        let ya = gy0.max(0);
        let yb = (gy0 + 8 * gst).min(sh);
        let cw = xb - xa;
        let ch = yb - ya;
        if cw < 32 || ch < 32 {
            return -1.0;
        }
        let mut c_prof = vec![0.0f32; (cw - 1) as usize];
        let mut r_prof = vec![0.0f32; (ch - 1) as usize];
        for yy in ya..yb {
            let row_off = (yy * sw) as usize;
            for xx in xa..(xb - 1) {
                let a = srgb_f[row_off + xx as usize];
                let b = srgb_f[row_off + xx as usize + 1];
                let d = (b[0] - a[0]).abs().max((b[1] - a[1]).abs()).max((b[2] - a[2]).abs());
                c_prof[(xx - xa) as usize] += d;
            }
        }
        for v in &mut c_prof {
            *v /= ch as f32;
        }
        for yy in ya..(yb - 1) {
            let r0 = (yy * sw) as usize;
            let r1 = ((yy + 1) * sw) as usize;
            let mut acc = 0.0f32;
            for xx in xa..xb {
                let a = srgb_f[r0 + xx as usize];
                let b = srgb_f[r1 + xx as usize];
                acc += (b[0] - a[0]).abs().max((b[1] - a[1]).abs()).max((b[2] - a[2]).abs());
            }
            r_prof[(yy - ya) as usize] = acc / cw as f32;
        }
        let mut sc = 0.0f32;
        for k in 1..8 {
            let ix = (k * gst - 1).clamp(0, c_prof.len() as i32 - 1) as usize;
            let iy = (k * gst - 1).clamp(0, r_prof.len() as i32 - 1) as usize;
            sc += c_prof[ix] + r_prof[iy];
        }
        sc
    };

    let mut buckets: HashMap<(i32, i32), usize> = HashMap::new();
    for &(x0, st) in &row_hits {
        let bx = ((x0 as f32 / 3.0).round() as i32) * 3;
        let sq = ((st as f32 / 2.0).round() as i32) * 2;
        *buckets.entry((bx, sq)).or_insert(0) += 1;
    }
    let mut sorted_buckets: Vec<((i32, i32), usize)> = buckets.into_iter().collect();
    sorted_buckets.sort_by(|a, b| b.1.cmp(&a.1));

    let mut best_cand: Option<(f32, i32, i32, i32)> = None;
    let mut first_match_cnt = 0usize;
    let mut matched_buckets = 0usize;

    for ((bx_q, sq_q), cnt) in sorted_buckets.into_iter().take(14) {
        if best_cand.is_some()
            && (matched_buckets >= 4 || (cnt as f32) < (first_match_cnt as f32) * 0.4)
        {
            break;
        }
        let mut st_order: Vec<i32> = (min_step.max(sq_q - 2)..=max_step.min(sq_q + 2)).collect();
        st_order.sort_by_key(|&s| (s - sq_q).abs());

        let mut found_in_bucket = false;
        for st_cand in st_order {
            let x_hi = (sw - 8 * st_cand + 2).min(bx_q + 3);
            let x_lo = (bx_q - 3).max(0);
            if x_lo > x_hi {
                continue;
            }
            let mut x_order: Vec<i32> = (x_lo..=x_hi).collect();
            x_order.sort_by_key(|&x| (x - bx_q).abs());
            for x0_cand in x_order {
                let mut checked_y0 = HashSet::new();
                for col_mul in [3.15f32, 2.15, 4.15, 1.15] {
                    let col_x = ((x0_cand as f32 + st_cand as f32 * col_mul) as i32)
                        .clamp(0, sw - 1) as usize;
                    let col_line: Vec<[f32; 3]> =
                        (0..sh as usize).map(|yy| srgb_f[yy * sw as usize + col_x]).collect();
                    let col_hits = find_grid_runs(
                        &col_line,
                        (st_cand - 3).max(12),
                        st_cand + 3,
                    );
                    for (top, ystep, _) in col_hits {
                        if (ystep - st_cand).abs() > 2 {
                            continue;
                        }
                        for yshift in [0, -ystep] {
                            let y0_cand = top + yshift;
                            if !checked_y0.insert(y0_cand) {
                                continue;
                            }
                            if verify_checkerboard_rgb(&srgb_f, sw, sh, x0_cand, y0_cand, st_cand) {
                                let sc = grid_edge_score(x0_cand, y0_cand, st_cand);
                                found_in_bucket = true;
                                if best_cand.map_or(true, |(bsc, _, _, _)| sc > bsc) {
                                    best_cand = Some((sc, x0_cand, y0_cand, st_cand));
                                }
                            }
                        }
                    }
                }
            }
        }
        if found_in_bucket {
            if first_match_cnt == 0 {
                first_match_cnt = cnt;
            }
            matched_buckets += 1;
        }
    }

    if let Some((_, bx0, by0, bst)) = best_cand {
        let rx = (bx0 as f32 / scale).round() as i32;
        let ry = (by0 as f32 / scale).round() as i32;
        let rs = ((8 * bst) as f32 / scale).round() as i32;
        return Some(refine_board_box(rgb_img, rx, ry, rs));
    }
    None
}

// ============================================================================
// Auto-trim borders, mask cleaning, distance transform, CIE Lab 2-means
// ============================================================================

fn auto_trim_board_bounds(img: &RgbImage) -> (u32, u32, u32, u32) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    if h < 160 || w < 160 {
        return (0, h as u32, 0, w as u32);
    }
    let raw = img.as_raw();
    let max_y = (h as f32 * 0.07) as usize;
    let max_x = (w as f32 * 0.07) as usize;
    let y_lo = (h as f32 * 0.18) as usize;
    let y_hi = (h as f32 * 0.82) as usize;
    let x_lo = (w as f32 * 0.18) as usize;
    let x_hi = (w as f32 * 0.82) as usize;

    let row_std = |y: usize| -> f32 {
        let cnt = (x_hi - x_lo).max(1) as f32;
        let mut mean = [0.0f32; 3];
        for x in x_lo..x_hi {
            let i = (y * w + x) * 3;
            mean[0] += raw[i] as f32;
            mean[1] += raw[i + 1] as f32;
            mean[2] += raw[i + 2] as f32;
        }
        mean[0] /= cnt;
        mean[1] /= cnt;
        mean[2] /= cnt;
        let mut var = [0.0f32; 3];
        for x in x_lo..x_hi {
            let i = (y * w + x) * 3;
            for c in 0..3 {
                let d = raw[i + c] as f32 - mean[c];
                var[c] += d * d;
            }
        }
        (var[0] / cnt)
            .sqrt()
            .max((var[1] / cnt).sqrt())
            .max((var[2] / cnt).sqrt())
    };

    let col_std = |x: usize| -> f32 {
        let cnt = (y_hi - y_lo).max(1) as f32;
        let mut mean = [0.0f32; 3];
        for y in y_lo..y_hi {
            let i = (y * w + x) * 3;
            mean[0] += raw[i] as f32;
            mean[1] += raw[i + 1] as f32;
            mean[2] += raw[i + 2] as f32;
        }
        mean[0] /= cnt;
        mean[1] /= cnt;
        mean[2] /= cnt;
        let mut var = [0.0f32; 3];
        for y in y_lo..y_hi {
            let i = (y * w + x) * 3;
            for c in 0..3 {
                let d = raw[i + c] as f32 - mean[c];
                var[c] += d * d;
            }
        }
        (var[0] / cnt)
            .sqrt()
            .max((var[1] / cnt).sqrt())
            .max((var[2] / cnt).sqrt())
    };

    let mut top = 0usize;
    let mut bot = h;
    let mut left = 0usize;
    let mut right = w;
    while top < max_y && row_std(top) < 12.0 {
        top += 1;
    }
    while h - bot < max_y && bot > top + 1 && row_std(bot - 1) < 12.0 {
        bot -= 1;
    }
    while left < max_x && col_std(left) < 12.0 {
        left += 1;
    }
    while w - right < max_x && right > left + 1 && col_std(right - 1) < 12.0 {
        right -= 1;
    }

    let parity_contrast = |line: &[[f32; 3]]| -> f32 {
        let n = line.len();
        if n < 64 {
            return 0.0;
        }
        let step = n as f32 / 8.0;
        let mut evens = Vec::new();
        let mut odds = Vec::new();
        for k in 0..8 {
            let a0 = (k as f32 * step + step * 0.18).round() as usize;
            let a1 = ((k + 1) as f32 * step - step * 0.18).round() as usize;
            if a1 <= a0 || a1 > n {
                continue;
            }
            let med = median_vec3(&line[a0..a1]);
            if k % 2 == 0 {
                evens.push(med);
            } else {
                odds.push(med);
            }
        }
        if evens.is_empty() || odds.is_empty() {
            return 0.0;
        }
        dist3(median_vec3(&evens), median_vec3(&odds))
    };

    let row_line = |y: usize, l: usize, r: usize| -> Vec<[f32; 3]> {
        (l..r)
            .map(|x| {
                let i = (y * w + x) * 3;
                [raw[i] as f32, raw[i + 1] as f32, raw[i + 2] as f32]
            })
            .collect()
    };
    let col_line = |x: usize, t: usize, b: usize| -> Vec<[f32; 3]> {
        (t..b)
            .map(|y| {
                let i = (y * w + x) * 3;
                [raw[i] as f32, raw[i + 1] as f32, raw[i + 2] as f32]
            })
            .collect()
    };

    let cur_h = bot - top;
    let cur_w = right - left;
    let max_coord_y = max_y.min(top + (cur_h as f32 * 0.06) as usize);
    let max_coord_x = max_x.min(left + (cur_w as f32 * 0.06) as usize);

    let has_inward_y = |anchor: isize, dir: isize, y_lo_b: usize, y_hi_b: usize, x_l: usize, x_r: usize| -> bool {
        for frac in [0.035f32, 0.055, 0.085, 0.12] {
            let yy = anchor + dir * ((cur_h as f32 * frac) as isize).max(6);
            if yy >= y_lo_b as isize && yy < y_hi_b as isize {
                if parity_contrast(&row_line(yy as usize, x_l, x_r)) >= 18.0 {
                    return true;
                }
            }
        }
        false
    };
    let has_inward_x = |anchor: isize, dir: isize, y_lo_b: usize, y_hi_b: usize, x_l: usize, x_r: usize| -> bool {
        for frac in [0.035f32, 0.055, 0.085, 0.12] {
            let xx = anchor + dir * ((cur_w as f32 * frac) as isize).max(6);
            if xx >= x_l as isize && xx < x_r as isize {
                if parity_contrast(&col_line(xx as usize, y_lo_b, y_hi_b)) >= 18.0 {
                    return true;
                }
            }
        }
        false
    };

    if has_inward_y(top as isize, 1, top, bot, left, right) {
        while top < max_coord_y && parity_contrast(&row_line(top, left, right)) < 9.0 {
            top += 1;
        }
    }
    if has_inward_y(bot as isize - 1, -1, top, bot, left, right) {
        while h - bot < max_y
            && (bot - top) > (cur_h as f32 * 0.94) as usize
            && parity_contrast(&row_line(bot - 1, left, right)) < 9.0
        {
            bot -= 1;
        }
    }
    if has_inward_x(left as isize, 1, top, bot, left, right) {
        while left < max_coord_x && parity_contrast(&col_line(left, top, bot)) < 9.0 {
            left += 1;
        }
    }
    if has_inward_x(right as isize - 1, -1, top, bot, left, right) {
        while w - right < max_x
            && (right - left) > (cur_w as f32 * 0.94) as usize
            && parity_contrast(&col_line(right - 1, top, bot)) < 9.0
        {
            right -= 1;
        }
    }

    if (top > 0 || bot < h || left > 0 || right < w) && bot - top >= 120 && right - left >= 120 {
        (top as u32, bot as u32, left as u32, right as u32)
    } else {
        (0, h as u32, 0, w as u32)
    }
}

fn clean_piece_mask(m: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut next_lbl = 1u32;
    let mut parent: Vec<u32> = vec![0];

    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }

    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] == 0 {
                continue;
            }
            let mut nbs = [0u32; 4];
            let mut cnt = 0usize;
            if x > 0 && labels[y * w + x - 1] > 0 {
                nbs[cnt] = labels[y * w + x - 1];
                cnt += 1;
            }
            if y > 0 {
                if x > 0 && labels[(y - 1) * w + x - 1] > 0 {
                    nbs[cnt] = labels[(y - 1) * w + x - 1];
                    cnt += 1;
                }
                if labels[(y - 1) * w + x] > 0 {
                    nbs[cnt] = labels[(y - 1) * w + x];
                    cnt += 1;
                }
                if x + 1 < w && labels[(y - 1) * w + x + 1] > 0 {
                    nbs[cnt] = labels[(y - 1) * w + x + 1];
                    cnt += 1;
                }
            }
            if cnt == 0 {
                labels[y * w + x] = next_lbl;
                parent.push(next_lbl);
                next_lbl += 1;
            } else {
                let mut root = find(&mut parent, nbs[0]);
                for &nb in &nbs[1..cnt] {
                    let r2 = find(&mut parent, nb);
                    if r2 < root {
                        parent[root as usize] = r2;
                        root = r2;
                    } else if r2 > root {
                        parent[r2 as usize] = root;
                    }
                }
                labels[y * w + x] = root;
            }
        }
    }

    if next_lbl <= 1 {
        return m.to_vec();
    }

    struct CompStat {
        min_x: usize,
        min_y: usize,
        max_x: usize,
        max_y: usize,
        area: usize,
        sum_x: usize,
        sum_y: usize,
    }
    let mut stats_map: HashMap<u32, CompStat> = HashMap::new();
    for y in 0..h {
        for x in 0..w {
            let l = labels[y * w + x];
            if l == 0 {
                continue;
            }
            let root = find(&mut parent, l);
            labels[y * w + x] = root;
            let st = stats_map.entry(root).or_insert(CompStat {
                min_x: x,
                min_y: y,
                max_x: x,
                max_y: y,
                area: 0,
                sum_x: 0,
                sum_y: 0,
            });
            st.min_x = st.min_x.min(x);
            st.min_y = st.min_y.min(y);
            st.max_x = st.max_x.max(x);
            st.max_y = st.max_y.max(y);
            st.area += 1;
            st.sum_x += x;
            st.sum_y += y;
        }
    }

    if stats_map.is_empty() {
        return m.to_vec();
    }

    let fw = w as f32;
    let fh = h as f32;
    let mut best_lbl = 0u32;
    let mut best_area = 0usize;
    for (&lbl, st) in &stats_map {
        if st.area < 8 {
            continue;
        }
        let overlaps_core = (st.max_x as f32 + 1.0 >= fw * 0.28)
            && (st.min_x as f32 <= fw * 0.72)
            && (st.max_y as f32 + 1.0 >= fh * 0.25)
            && (st.min_y as f32 <= fh * 0.80);
        if overlaps_core && st.area > best_area {
            best_area = st.area;
            best_lbl = lbl;
        }
    }
    if best_lbl == 0 {
        if let Some((&lbl, st)) = stats_map.iter().max_by_key(|(_, s)| s.area) {
            best_lbl = lbl;
            best_area = st.area;
        }
    }
    let Some(best_st) = stats_map.get(&best_lbl) else {
        return m.to_vec();
    };
    let bx = best_st.min_x as f32;
    let by = best_st.min_y as f32;
    let bw = (best_st.max_x - best_st.min_x + 1) as f32;
    let bh = (best_st.max_y - best_st.min_y + 1) as f32;

    let mut keep_lbls = HashSet::new();
    keep_lbls.insert(best_lbl);
    for (&lbl, st) in &stats_map {
        if lbl == best_lbl || st.area < (best_area as f32 * 0.025).round().max(4.0) as usize {
            continue;
        }
        let cx = st.sum_x as f32 / st.area as f32;
        let cy = st.sum_y as f32 / st.area as f32;
        let near_x = cx >= bx - fw * 0.06 && cx <= bx + bw + fw * 0.06;
        let near_y = cy >= by - fh * 0.22 && cy <= by + bh + fh * 0.05;
        let corner = (cx < fw * 0.22 && cy < fh * 0.24)
            || (cx > fw * 0.78 && cy < fh * 0.24)
            || (cx > fw * 0.78 && cy > fh * 0.76)
            || (cx < fw * 0.22 && cy > fh * 0.76);
        if near_x && near_y && !corner {
            keep_lbls.insert(lbl);
        }
    }

    labels
        .into_iter()
        .map(|l| if keep_lbls.contains(&l) { 1 } else { 0 })
        .collect()
}

/// Fast 2-pass Chamfer 3-4-5 approximation to Euclidean distance transform inside foreground `mask != 0`.
fn distance_transform_approx(mask: &[u8], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e6f32;
    let mut dist = vec![0.0f32; w * h];
    for i in 0..w * h {
        if mask[i] > 0 {
            dist[i] = inf;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if dist[i] == 0.0 {
                continue;
            }
            let mut d = dist[i];
            if x > 0 {
                d = d.min(dist[i - 1] + 1.0);
            }
            if y > 0 {
                d = d.min(dist[i - w] + 1.0);
                if x > 0 {
                    d = d.min(dist[i - w - 1] + 1.414);
                }
                if x + 1 < w {
                    d = d.min(dist[i - w + 1] + 1.414);
                }
            }
            dist[i] = d;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if dist[i] == 0.0 {
                continue;
            }
            let mut d = dist[i];
            if x + 1 < w {
                d = d.min(dist[i + 1] + 1.0);
            }
            if y + 1 < h {
                d = d.min(dist[i + w] + 1.0);
                if x > 0 {
                    d = d.min(dist[i + w - 1] + 1.414);
                }
                if x + 1 < w {
                    d = d.min(dist[i + w + 1] + 1.414);
                }
            }
            dist[i] = d;
        }
    }
    dist
}

fn cluster_army_labs(
    occ_items: &[(usize, usize, [f32; 3], f32)],
    army_labs: Option<([f32; 3], [f32; 3])>,
) -> Option<([f32; 3], [f32; 3])> {
    if occ_items.is_empty() {
        return army_labs;
    }
    if occ_items.len() == 1 {
        return army_labs.or(Some(([220.0, 128.0, 128.0], [50.0, 128.0, 128.0])));
    }

    let mut min_l = f32::MAX;
    let mut max_l = f32::MIN;
    let mut c_black = occ_items[0].2;
    let mut c_white = occ_items[0].2;
    for item in occ_items {
        if item.2[0] < min_l {
            min_l = item.2[0];
            c_black = item.2;
        }
        if item.2[0] > max_l {
            max_l = item.2[0];
            c_white = item.2;
        }
    }

    if let Some((aw, ab)) = army_labs {
        if aw[0] > ab[0] + 15.0 && dist3(aw, ab) >= 22.0 {
            if dist3(c_white, c_black) < 20.0 {
                return Some((aw, ab));
            }
            for k in 0..3 {
                c_white[k] = 0.35 * aw[k] + 0.65 * c_white[k];
                c_black[k] = 0.35 * ab[k] + 0.65 * c_black[k];
            }
        }
    }

    if dist3(c_white, c_black) < 16.0 {
        return army_labs.or(Some(([210.0, 128.0, 128.0], [60.0, 128.0, 128.0])));
    }

    for _ in 0..10 {
        let mut w_sum = [0.0f32; 3];
        let mut w_cnt = 0usize;
        let mut b_sum = [0.0f32; 3];
        let mut b_cnt = 0usize;
        for item in occ_items {
            if dist3(item.2, c_white) <= dist3(item.2, c_black) {
                w_sum[0] += item.2[0];
                w_sum[1] += item.2[1];
                w_sum[2] += item.2[2];
                w_cnt += 1;
            } else {
                b_sum[0] += item.2[0];
                b_sum[1] += item.2[1];
                b_sum[2] += item.2[2];
                b_cnt += 1;
            }
        }
        if w_cnt == 0 || b_cnt == 0 {
            break;
        }
        let nw = [
            w_sum[0] / w_cnt as f32,
            w_sum[1] / w_cnt as f32,
            w_sum[2] / w_cnt as f32,
        ];
        let nb = [
            b_sum[0] / b_cnt as f32,
            b_sum[1] / b_cnt as f32,
            b_sum[2] / b_cnt as f32,
        ];
        let converged = dist3(nw, c_white) < 0.25 && dist3(nb, c_black) < 0.25;
        c_white = nw;
        c_black = nb;
        if converged {
            break;
        }
    }

    if c_white[0] < c_black[0] {
        std::mem::swap(&mut c_white, &mut c_black);
    }
    if dist3(c_white, c_black) < 18.0 {
        return army_labs.or(Some(([210.0, 128.0, 128.0], [60.0, 128.0, 128.0])));
    }
    Some((c_white, c_black))
}

pub fn analyze_board_frame(
    rgb_img: &RgbImage,
    army_labs: Option<([f32; 3], [f32; 3])>,
) -> BoardFrameAnalysis {
    let (t, b, l, rt) = auto_trim_board_bounds(rgb_img);
    let tw_img = (rt - l).max(8) as usize;
    let th_img = (b - t).max(8) as usize;
    let cropped = image::imageops::crop_imm(rgb_img, l, t, tw_img as u32, th_img as u32).to_image();
    let rgb = cropped.as_raw();
    let (gray, lab) = compute_gray_and_lab(rgb, tw_img, th_img);
    let sobel_abs = sobel_abs_u8(&gray, tw_img, th_img);

    let sq_h = th_img as f32 / 8.0;
    let sq_w = tw_img as f32 / 8.0;

    let mut raw_bg_lab = [[[0.0f32; 3]; 8]; 8];
    let mut raw_bg_rgb = [[[0i16; 3]; 8]; 8];
    let mut raw_border_de85 = [[0.0f32; 8]; 8];
    let mut raw_border_rgb85 = [[0.0f32; 8]; 8];
    let mut raw_border_ee = [[0.0f32; 8]; 8];
    let mut raw_border_luma_span = [[0.0f32; 8]; 8];
    let mut bounds = [[(0usize, 0usize, 0usize, 0usize, 0usize, 0usize); 8]; 8];
    let mut parity_labs = [Vec::with_capacity(32), Vec::with_capacity(32)];

    for r in 0..8 {
        let y0 = (r as f32 * sq_h).round() as usize;
        let y1 = ((r + 1) as f32 * sq_h).round() as usize;
        let th = (y1.saturating_sub(y0)).max(1);
        for c in 0..8 {
            let x0 = (c as f32 * sq_w).round() as usize;
            let x1 = ((c + 1) as f32 * sq_w).round() as usize;
            let tw = (x1.saturating_sub(x0)).max(1);
            bounds[r][c] = (y0, y1, x0, x1, th, tw);

            let gy0 = (y0 + ((th as f32 * 0.22) as usize).max(1)).min(y1);
            let gy1 = (y0 + ((th as f32 * 0.58) as usize).max(3)).min(y1);
            let lx0 = (x0 + ((tw as f32 * 0.03) as usize).max(1)).min(x1);
            let lx1 = (x0 + ((tw as f32 * 0.11) as usize).max(2)).min(x1);
            let rx0 = x1.saturating_sub(((tw as f32 * 0.11) as usize).max(2)).max(x0);
            let rx1 = x1.saturating_sub(((tw as f32 * 0.03) as usize).max(1)).max(x0);
            let ty0 = (y0 + ((th as f32 * 0.03) as usize).max(1)).min(y1);
            let ty1 = (y0 + ((th as f32 * 0.11) as usize).max(2)).min(y1);
            let tx0 = (x0 + ((tw as f32 * 0.26) as usize).max(2)).min(x1);
            let tx1 = x1.saturating_sub(((tw as f32 * 0.26) as usize).max(2)).max(x0);

            let mut b_lab = Vec::new();
            let mut b_rgb = Vec::new();
            let mut b_gray = Vec::new();
            let mut b_sob = Vec::new();

            let mut push_rect = |ry0: usize, ry1: usize, rx_a: usize, rx_b: usize| {
                if ry1 <= ry0 || rx_b <= rx_a {
                    return;
                }
                for yy in ry0..ry1 {
                    for xx in rx_a..rx_b {
                        let idx = yy * tw_img + xx;
                        b_lab.push(lab[idx]);
                        b_rgb.push([
                            rgb[idx * 3] as f32,
                            rgb[idx * 3 + 1] as f32,
                            rgb[idx * 3 + 2] as f32,
                        ]);
                        b_gray.push(gray[idx] as f32);
                        b_sob.push(sobel_abs[idx]);
                    }
                }
            };
            push_rect(gy0, gy1, lx0, lx1);
            push_rect(gy0, gy1, rx0, rx1);
            push_rect(ty0, ty1, tx0, tx1);

            if !b_lab.is_empty() {
                let med_lab = median_vec3(&b_lab);
                let med_rgb_f = median_vec3(&b_rgb);
                let med_rgb = [
                    med_rgb_f[0].round() as i16,
                    med_rgb_f[1].round() as i16,
                    med_rgb_f[2].round() as i16,
                ];
                let mut de_v: Vec<f32> = b_lab.iter().map(|&v| dist3(v, med_lab)).collect();
                let mut rd_v: Vec<f32> = b_rgb
                    .iter()
                    .map(|&v| {
                        (v[0] - med_rgb[0] as f32)
                            .abs()
                            .max((v[1] - med_rgb[1] as f32).abs())
                            .max((v[2] - med_rgb[2] as f32).abs())
                    })
                    .collect();
                let de85 = percentile_f32(&mut de_v, 85.0);
                let rgb85 = percentile_f32(&mut rd_v, 85.0);
                let ee = b_sob.iter().sum::<f32>() / b_sob.len() as f32;
                let l_span =
                    percentile_f32(&mut b_gray, 92.0) - percentile_f32(&mut b_gray, 8.0);
                raw_bg_lab[r][c] = med_lab;
                raw_bg_rgb[r][c] = med_rgb;
                raw_border_de85[r][c] = de85;
                raw_border_rgb85[r][c] = rgb85;
                raw_border_ee[r][c] = ee;
                raw_border_luma_span[r][c] = l_span;
            } else {
                let mut all_lab = Vec::new();
                let mut all_rgb = Vec::new();
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let idx = yy * tw_img + xx;
                        all_lab.push(lab[idx]);
                        all_rgb.push([
                            rgb[idx * 3] as f32,
                            rgb[idx * 3 + 1] as f32,
                            rgb[idx * 3 + 2] as f32,
                        ]);
                    }
                }
                let med_lab = median_vec3(&all_lab);
                let mr = median_vec3(&all_rgb);
                raw_bg_lab[r][c] = med_lab;
                raw_bg_rgb[r][c] = [mr[0] as i16, mr[1] as i16, mr[2] as i16];
            }
            parity_labs[(r + c) % 2].push(raw_bg_lab[r][c]);
        }
    }

    let ref_lab = [median_vec3(&parity_labs[0]), median_vec3(&parity_labs[1])];
    let valid_checkerboard = dist3(ref_lab[0], ref_lab[1]) >= 6.0;

    // Pass 2 in parallel across all 64 squares using rayon
    struct TempSq {
        r: usize,
        c: usize,
        occ_prob: f32,
        is_occ: bool,
        fg_luma: f32,
        piece_lab: [f32; 3],
        bg_lab: [f32; 3],
        gp: Vec<f32>,
        highlighted: bool,
    }

    let temp_list: Vec<TempSq> = (0..64)
        .into_par_iter()
        .map(|idx| {
            let r = idx / 8;
            let c = idx % 8;
            let (y0, y1, x0, x1, th, tw) = bounds[r][c];
            let parity = (r + c) % 2;
            let mut bg_lab = raw_bg_lab[r][c];
            let bg_rgb = raw_bg_rgb[r][c];
            let de85 = raw_border_de85[r][c];
            let rgb85 = raw_border_rgb85[r][c];
            let border_ee = raw_border_ee[r][c];
            let l_span = raw_border_luma_span[r][c];
            let ref_c = ref_lab[parity];
            let highlighted = dist3(bg_lab, ref_c) >= 15.0;
            if !highlighted && de85 > 18.0 {
                for k in 0..3 {
                    bg_lab[k] = 0.45 * bg_lab[k] + 0.55 * ref_c[k];
                }
            }

            let iy0 = (y0 + ((th as f32 * 0.15) as usize).max(2)).min(y1);
            let iy1 = y1.saturating_sub(((th as f32 * 0.15) as usize).max(2)).max(iy0);
            let ix0 = (x0 + ((tw as f32 * 0.15) as usize).max(2)).min(x1);
            let ix1 = x1.saturating_sub(((tw as f32 * 0.15) as usize).max(2)).max(ix0);

            let pw = ix1.saturating_sub(ix0);
            let ph = iy1.saturating_sub(iy0);
            if pw * ph < 16 {
                return TempSq {
                    r,
                    c,
                    occ_prob: 0.0,
                    is_occ: false,
                    fg_luma: bg_lab[0],
                    piece_lab: bg_lab,
                    bg_lab,
                    gp: vec![0.0; 24 * 24],
                    highlighted,
                };
            }

            let mut patch_sob = Vec::with_capacity(pw * ph);
            let de_thresh = (de85 * 1.6 + 5.0).clamp(10.5, 28.0);
            let rgb_thresh = (rgb85 * 1.6 + 5.0).clamp(12.0, 32.0);
            let mut inner_fg_cnt = 0usize;
            for yy in iy0..iy1 {
                for xx in ix0..ix1 {
                    let i = yy * tw_img + xx;
                    let s = sobel_abs[i];
                    patch_sob.push(s);
                    let de = dist3(lab[i], bg_lab);
                    let rd = (rgb[i * 3] as i16 - bg_rgb[0])
                        .abs()
                        .max((rgb[i * 3 + 1] as i16 - bg_rgb[1]).abs())
                        .max((rgb[i * 3 + 2] as i16 - bg_rgb[2]).abs())
                        as f32;
                    if de >= de_thresh || rd >= rgb_thresh {
                        inner_fg_cnt += 1;
                    }
                }
            }
            let inner_fg_frac = inner_fg_cnt as f32 / (pw * ph) as f32;

            let mut gp = resize_f32_area(&patch_sob, pw, ph, 24, 24);
            let gp_norm = gp.iter().map(|v| v * v).sum::<f32>().sqrt();
            if gp_norm > 1e-5 {
                for v in &mut gp {
                    *v /= gp_norm;
                }
            }

            let bx0 = (x0 + ((tw as f32 * 0.20) as usize).max(2)).min(x1);
            let bx1 = x1.saturating_sub(((tw as f32 * 0.20) as usize).max(2)).max(bx0);
            let ty_a = (y0 + ((th as f32 * 0.15) as usize).max(1)).min(y1);
            let ty_b = (y0 + ((th as f32 * 0.34) as usize).max(3)).min(y1);
            let by_a = (y0 + ((th as f32 * 0.66) as usize).max(2)).min(y1);
            let by_b = (y0 + ((th as f32 * 0.85) as usize).max(4)).min(y1);

            let mut outer_g = Vec::new();
            let mut outer_fg = 0usize;
            let mut outer_tot = 0usize;
            let mut outer_sob_sum = 0.0f32;
            for (ya, yb) in [(ty_a, ty_b), (by_a, by_b)] {
                if yb > ya && bx1 > bx0 {
                    for yy in ya..yb {
                        for xx in bx0..bx1 {
                            let i = yy * tw_img + xx;
                            outer_g.push(gray[i] as f32);
                            outer_sob_sum += sobel_abs[i];
                            outer_tot += 1;
                            let de = dist3(lab[i], bg_lab);
                            let rd = (rgb[i * 3] as i16 - bg_rgb[0])
                                .abs()
                                .max((rgb[i * 3 + 1] as i16 - bg_rgb[1]).abs())
                                .max((rgb[i * 3 + 2] as i16 - bg_rgb[2]).abs())
                                as f32;
                            if de >= de_thresh || rd >= rgb_thresh {
                                outer_fg += 1;
                            }
                        }
                    }
                }
            }
            let outer_fg_frac = if outer_tot > 0 {
                outer_fg as f32 / outer_tot as f32
            } else {
                0.0
            };
            let outer_ee = if outer_tot > 0 {
                outer_sob_sum / outer_tot as f32
            } else {
                0.0
            };
            let inner_ee = patch_sob.iter().sum::<f32>() / patch_sob.len() as f32;
            let outer_ee_net = (outer_ee - border_ee).max(0.0);
            let inner_ee_net = (inner_ee - border_ee).max(0.0);
            let outer_contrast = if outer_g.is_empty() {
                0.0
            } else {
                percentile_f32(&mut outer_g, 95.0) - percentile_f32(&mut outer_g, 5.0)
            };

            let f_out = ((outer_fg_frac - 0.05) / 0.18).clamp(0.0, 1.0);
            let f_in = ((inner_fg_frac - 0.05) / 0.18).clamp(0.0, 1.0);
            let e_out = ((outer_ee_net - 3.5) / 14.0).clamp(0.0, 1.0);
            let e_in = ((inner_ee_net - 4.5) / 16.0).clamp(0.0, 1.0);
            let c_out = ((outer_contrast - (l_span * 1.3).max(10.0)) / 24.0).clamp(0.0, 1.0);

            let occ_prob = if outer_fg_frac < 0.06 && outer_ee_net < 6.0 {
                (0.35 * f_in + 0.25 * e_in).min(0.32)
            } else {
                (0.38 * f_out + 0.27 * f_in + 0.20 * e_out + 0.15 * e_in.max(c_out))
                    .clamp(0.0, 1.0)
            };
            let is_occ = occ_prob >= 0.48;

            let mut piece_lab = bg_lab;
            let mut fg_luma = bg_lab[0];
            if occ_prob >= 0.25 {
                let mut fg_m = vec![0u8; tw * th];
                let my0 = ((th as f32 * 0.05) as usize).clamp(1, th.saturating_sub(1));
                let my1 = ((th as f32 * 0.95) as usize).clamp(my0, th);
                let mx0 = ((tw as f32 * 0.05) as usize).clamp(1, tw.saturating_sub(1));
                let mx1 = ((tw as f32 * 0.95) as usize).clamp(mx0, tw);
                let rt_min = rgb_thresh.max(12.0);
                for yy in my0..my1 {
                    for xx in mx0..mx1 {
                        let gi = (y0 + yy) * tw_img + (x0 + xx);
                        let de = dist3(lab[gi], bg_lab);
                        let rd = (rgb[gi * 3] as i16 - bg_rgb[0])
                            .abs()
                            .max((rgb[gi * 3 + 1] as i16 - bg_rgb[1]).abs())
                            .max((rgb[gi * 3 + 2] as i16 - bg_rgb[2]).abs())
                            as f32;
                        if de >= de_thresh || rd >= rt_min {
                            fg_m[yy * tw + xx] = 1;
                        }
                    }
                }
                let fg_clean = clean_piece_mask(&fg_m, tw, th);
                let fg_count: usize = fg_clean.iter().filter(|&&v| v > 0).count();
                if fg_count >= 12 {
                    let dist_t = distance_transform_approx(&fg_clean, tw, th);
                    let d_max = dist_t.iter().cloned().fold(0.0f32, f32::max);
                    let mut use_core = false;
                    let core_thresh = (0.45 * d_max).max(1.0);
                    if d_max >= 2.0 {
                        let core_cnt = dist_t.iter().filter(|&&d| d >= core_thresh).count();
                        if core_cnt >= 10 {
                            use_core = true;
                        }
                    }
                    let mut int_labs = Vec::new();
                    let mut int_grays = Vec::new();
                    for yy in 0..th {
                        for xx in 0..tw {
                            let ti = yy * tw + xx;
                            let keep = if use_core {
                                dist_t[ti] >= core_thresh
                            } else {
                                fg_clean[ti] > 0
                            };
                            if keep {
                                let gi = (y0 + yy) * tw_img + (x0 + xx);
                                int_labs.push(lab[gi]);
                                int_grays.push(gray[gi] as f32);
                            }
                        }
                    }
                    let mut l_vals: Vec<f32> = int_labs.iter().map(|v| v[0]).collect();
                    let dark_frac = l_vals.iter().filter(|&&l| l < 125.0).count() as f32
                        / l_vals.len().max(1) as f32;
                    if l_vals.len() >= 12
                        && percentile_f32(&mut l_vals, 25.0) < 95.0
                        && dark_frac >= 0.35
                    {
                        let mut dark_labs = Vec::new();
                        let mut dark_g = Vec::new();
                        for (k, &lv) in int_labs.iter().enumerate() {
                            if lv[0] < 140.0 {
                                dark_labs.push(lv);
                                dark_g.push(int_grays[k]);
                            }
                        }
                        if !dark_labs.is_empty() {
                            piece_lab = median_vec3(&dark_labs);
                            fg_luma = median_f32(&mut dark_g);
                        } else {
                            piece_lab = median_vec3(&int_labs);
                            fg_luma = median_f32(&mut int_grays);
                        }
                    } else if !int_labs.is_empty() {
                        piece_lab = median_vec3(&int_labs);
                        fg_luma = median_f32(&mut int_grays);
                    }
                } else {
                    let cy0 = (y0 + ((th as f32 * 0.34) as usize).max(2)).min(y1);
                    let cy1 = y1.saturating_sub(((th as f32 * 0.24) as usize).max(2)).max(cy0);
                    let cx0 = (x0 + ((tw as f32 * 0.34) as usize).max(2)).min(x1);
                    let cx1 = x1.saturating_sub(((tw as f32 * 0.34) as usize).max(2)).max(cx0);
                    let mut core_labs = Vec::new();
                    let mut core_g = Vec::new();
                    for yy in cy0..cy1 {
                        for xx in cx0..cx1 {
                            let gi = yy * tw_img + xx;
                            core_labs.push(lab[gi]);
                            core_g.push(gray[gi] as f32);
                        }
                    }
                    if !core_labs.is_empty() {
                        piece_lab = median_vec3(&core_labs);
                        fg_luma = median_f32(&mut core_g);
                    }
                }
            }

            TempSq {
                r,
                c,
                occ_prob,
                is_occ,
                fg_luma,
                piece_lab,
                bg_lab,
                gp,
                highlighted,
            }
        })
        .collect();

    let occ_items: Vec<(usize, usize, [f32; 3], f32)> = temp_list
        .iter()
        .filter(|s| s.is_occ)
        .map(|s| (s.r, s.c, s.piece_lab, s.fg_luma))
        .collect();

    let clustered = cluster_army_labs(&occ_items, army_labs);
    let mut squares = vec![Vec::with_capacity(8); 8];
    let mut grid = [[0u8; 8]; 8];
    let mut lumas = [[0.0f32; 8]; 8];

    for ts in temp_list {
        lumas[ts.r][ts.c] = ts.fg_luma;
        let (p_white, p_black, col_code) = if let (Some((cw, cb)), true) = (clustered, ts.occ_prob >= 0.20) {
            let dw = dist3(ts.piece_lab, cw);
            let db = dist3(ts.piece_lab, cb);
            let diff_d = ((db - dw) / 18.0).clamp(-30.0, 30.0);
            let pw_cond = 1.0 / (1.0 + (-diff_d).exp());
            let pw = ts.occ_prob * pw_cond;
            let pb = ts.occ_prob * (1.0 - pw_cond);
            let cc = if ts.is_occ {
                if dw <= db { 1 } else { 2 }
            } else {
                0
            };
            (pw, pb, cc)
        } else {
            (0.0, 0.0, 0)
        };
        grid[ts.r][ts.c] = col_code;
        squares[ts.r].push(SquareAnalysis {
            row: ts.r,
            col: ts.c,
            occ_prob: ts.occ_prob,
            p_white,
            p_black,
            occupied: ts.is_occ,
            color: col_code,
            fg_luma: ts.fg_luma,
            piece_lab: ts.piece_lab,
            bg_lab: ts.bg_lab,
            grad_patch: ts.gp,
            highlighted: ts.highlighted,
        });
    }

    let new_army_labs = if clustered.is_some() && occ_items.len() >= 2 {
        clustered
    } else {
        army_labs
    };

    BoardFrameAnalysis {
        squares,
        grid,
        lumas,
        trim_box: (t, b, l, rt),
        army_labs: new_army_labs,
        valid_checkerboard,
        bg_rgbs: raw_bg_rgb,
        lab_trimmed: lab,
        trimmed_w: tw_img as u32,
        trimmed_h: th_img as u32,
    }
}

// ============================================================================
// Piece Archetypes, Gallery Templates, Shape Extraction, Hungarian Assignment
// ============================================================================

#[derive(Clone)]
pub struct PieceTemplate {
    pub mask_32: Vec<f32>,
    pub edge_32: Vec<f32>,
    pub hog_256: Vec<f32>,
}

type TemplateMap = HashMap<(Color, Role), Vec<PieceTemplate>>;

fn build_template_from_rgba(rgba: &[u8], w: usize, h: usize) -> Option<PieceTemplate> {
    if w < 12 || h < 12 {
        return None;
    }
    let mut has_alpha = false;
    let mut min_a = 255u8;
    let mut max_a = 0u8;
    for px in rgba.chunks_exact(4) {
        min_a = min_a.min(px[3]);
        max_a = max_a.max(px[3]);
    }
    if min_a < 40 && max_a > 180 {
        has_alpha = true;
    }

    let (m, gray_src): (Vec<u8>, Vec<u8>) = if has_alpha {
        let mut m = vec![0u8; w * h];
        let mut g = vec![0u8; w * h];
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let a = px[3];
            if a >= 40 {
                m[i] = 1;
            }
            let af = a as f32 / 255.0;
            let r = (px[0] as f32 * af + 128.0 * (1.0 - af)).round() as u8;
            let gr = (px[1] as f32 * af + 128.0 * (1.0 - af)).round() as u8;
            let b = (px[2] as f32 * af + 128.0 * (1.0 - af)).round() as u8;
            g[i] = rgb_to_gray_u8(r, gr, b);
        }
        (m, g)
    } else {
        let mut border = Vec::new();
        for x in 0..w {
            for y in [0, h - 1] {
                let i = (y * w + x) * 4;
                border.push([rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32]);
            }
        }
        for y in 0..h {
            for x in [0, w - 1] {
                let i = (y * w + x) * 4;
                border.push([rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32]);
            }
        }
        let bg = median_vec3(&border);
        let mut diff = Vec::with_capacity(w * h);
        let mut g = vec![0u8; w * h];
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let d = (px[0] as f32 - bg[0])
                .abs()
                .max((px[1] as f32 - bg[1]).abs())
                .max((px[2] as f32 - bg[2]).abs());
            diff.push(d);
            g[i] = rgb_to_gray_u8(px[0], px[1], px[2]);
        }
        let mut diff_c = diff.clone();
        let p95 = percentile_f32(&mut diff_c, 95.0);
        let thresh = (p95 * 0.24).clamp(16.0, 34.0);
        let raw_m: Vec<u8> = diff.iter().map(|&d| if d >= thresh { 1 } else { 0 }).collect();
        (clean_piece_mask(&raw_m, w, h), g)
    };

    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut cnt = 0usize;
    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] > 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                cnt += 1;
            }
        }
    }
    if cnt < 8 {
        return None;
    }
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    let mut tight_m = Vec::with_capacity(bw * bh);
    let mut tight_g = Vec::with_capacity(bw * bh);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            tight_m.push(m[y * w + x]);
            tight_g.push(gray_src[y * w + x] as f32);
        }
    }
    let crop_u8 = resize_u8_nearest(&tight_m, bw, bh, 32, 32);
    let mask_32: Vec<f32> = crop_u8.into_iter().map(|v| v as f32).collect();
    let gray_32 = resize_f32_area(&tight_g, bw, bh, 32, 32);
    let (gx, gy) = sobel_3x3_xy(&gray_32, 32, 32);
    let edge_32: Vec<f32> = gx
        .into_iter()
        .zip(gy)
        .zip(mask_32.iter())
        .map(|((x, y), &mf)| (x.abs() + y.abs()) * mf)
        .collect();
    let hog_256 = compute_hog_8x8x4(&gray_32, &mask_32);
    Some(PieceTemplate {
        mask_32,
        edge_32,
        hog_256,
    })
}

fn builtin_archetypes() -> &'static TemplateMap {
    static ARCH: OnceLock<TemplateMap> = OnceLock::new();
    ARCH.get_or_init(|| {
        let mut out: TemplateMap = HashMap::new();
        let s = 64u32;

        let render_style = |style: &str, col: Color, role: Role| -> Option<PieceTemplate> {
            let mut pm = Pixmap::new(s, s)?;
            let mut p_fill = Paint::default();
            let fc = if col == Color::White {
                SkColor::from_rgba8(242, 242, 238, 255)
            } else {
                SkColor::from_rgba8(44, 44, 48, 255)
            };
            p_fill.set_color(fc);
            p_fill.anti_alias = true;

            let mut p_out = Paint::default();
            let has_out = style != "neo";
            let oc = if col == Color::White {
                SkColor::from_rgba8(35, 35, 35, 255)
            } else {
                SkColor::from_rgba8(225, 225, 225, 255)
            };
            p_out.set_color(oc);
            p_out.anti_alias = true;
            let stroke = Stroke {
                width: if style == "staunton" { 2.0 } else { 1.0 },
                ..Stroke::default()
            };

            let fill_stroke = |pm: &mut Pixmap, pb: PathBuilder| {
                if let Some(path) = pb.finish() {
                    pm.fill_path(&path, &p_fill, FillRule::Winding, Transform::identity(), None);
                    if has_out {
                        pm.stroke_path(&path, &p_out, &stroke, Transform::identity(), None);
                    }
                }
            };
            let fill_rect = |pm: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32| {
                if let Some(rect) = tiny_skia::Rect::from_ltrb(x0, y0, x1, y1) {
                    let path = PathBuilder::from_rect(rect);
                    pm.fill_path(&path, &p_fill, FillRule::Winding, Transform::identity(), None);
                    if has_out {
                        pm.stroke_path(&path, &p_out, &stroke, Transform::identity(), None);
                    }
                }
            };
            let fill_ellipse = |pm: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32| {
                if let Some(rect) = tiny_skia::Rect::from_ltrb(x0, y0, x1, y1) {
                    let path = PathBuilder::from_oval(rect).unwrap();
                    pm.fill_path(&path, &p_fill, FillRule::Winding, Transform::identity(), None);
                    if has_out {
                        pm.stroke_path(&path, &p_out, &stroke, Transform::identity(), None);
                    }
                }
            };

            match role {
                Role::Pawn => {
                    let r_head = if style == "staunton" { 9.0 } else { 8.0 };
                    fill_ellipse(&mut pm, 32.0 - r_head, 16.0, 32.0 + r_head, 16.0 + 2.0 * r_head);
                    let mut pb = PathBuilder::new();
                    pb.move_to(18.0, 54.0);
                    pb.line_to(46.0, 54.0);
                    pb.line_to(37.0, 32.0);
                    pb.line_to(27.0, 32.0);
                    pb.close();
                    fill_stroke(&mut pm, pb);
                    if style == "staunton" {
                        fill_rect(&mut pm, 22.0, 30.0, 42.0, 34.0);
                    }
                }
                Role::Rook => {
                    for (xa, xb) in [(16.0, 23.0), (28.0, 36.0), (41.0, 48.0)] {
                        fill_rect(&mut pm, xa, 12.0, xb, 20.0);
                    }
                    fill_rect(&mut pm, 16.0, 18.0, 48.0, 25.0);
                    fill_rect(&mut pm, 20.0, 25.0, 44.0, 46.0);
                    fill_rect(&mut pm, 14.0, 46.0, 50.0, 55.0);
                }
                Role::Knight => {
                    let mut pb = PathBuilder::new();
                    for (i, &(px, py)) in [
                        (17.0, 54.0),
                        (49.0, 54.0),
                        (48.0, 32.0),
                        (43.0, 14.0),
                        (31.0, 10.0),
                        (13.0, 25.0),
                        (17.0, 34.0),
                        (29.0, 31.0),
                        (21.0, 46.0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        if i == 0 {
                            pb.move_to(px, py);
                        } else {
                            pb.line_to(px, py);
                        }
                    }
                    pb.close();
                    fill_stroke(&mut pm, pb);
                }
                Role::Bishop => {
                    fill_ellipse(&mut pm, 28.0, 8.0, 36.0, 16.0);
                    fill_ellipse(&mut pm, 21.0, 15.0, 43.0, 37.0);
                    let mut pb = PathBuilder::new();
                    pb.move_to(18.0, 54.0);
                    pb.line_to(46.0, 54.0);
                    pb.line_to(38.0, 35.0);
                    pb.line_to(26.0, 35.0);
                    pb.close();
                    fill_stroke(&mut pm, pb);
                }
                Role::Queen => {
                    let pts_x: &[f32] = if style != "neo" {
                        &[12.0, 22.0, 32.0, 42.0, 52.0]
                    } else {
                        &[14.0, 32.0, 50.0]
                    };
                    for &cx in pts_x {
                        fill_ellipse(&mut pm, cx - 3.0, 9.0, cx + 3.0, 15.0);
                    }
                    let mut pb = PathBuilder::new();
                    for (i, &(px, py)) in [
                        (12.0, 15.0),
                        (20.0, 28.0),
                        (22.0, 14.0),
                        (29.0, 26.0),
                        (32.0, 12.0),
                        (35.0, 26.0),
                        (42.0, 14.0),
                        (44.0, 28.0),
                        (52.0, 15.0),
                        (47.0, 54.0),
                        (17.0, 54.0),
                    ]
                    .iter()
                    .enumerate()
                    {
                        if i == 0 {
                            pb.move_to(px, py);
                        } else {
                            pb.line_to(px, py);
                        }
                    }
                    pb.close();
                    fill_stroke(&mut pm, pb);
                }
                Role::King => {
                    fill_rect(&mut pm, 30.0, 6.0, 34.0, 18.0);
                    fill_rect(&mut pm, 25.0, 9.0, 39.0, 13.0);
                    fill_ellipse(&mut pm, 14.0, 18.0, 50.0, 40.0);
                    let mut pb = PathBuilder::new();
                    pb.move_to(16.0, 54.0);
                    pb.line_to(48.0, 54.0);
                    pb.line_to(43.0, 36.0);
                    pb.line_to(21.0, 36.0);
                    pb.close();
                    fill_stroke(&mut pm, pb);
                }
            }

            // Unpremultiply pixmap into straight RGBA
            let mut rgba = pm.data().to_vec();
            for px in rgba.chunks_exact_mut(4) {
                let a = px[3] as u32;
                if a > 0 && a < 255 {
                    px[0] = ((px[0] as u32 * 255) / a).min(255) as u8;
                    px[1] = ((px[1] as u32 * 255) / a).min(255) as u8;
                    px[2] = ((px[2] as u32 * 255) / a).min(255) as u8;
                }
            }
            build_template_from_rgba(&rgba, s as usize, s as usize)
        };

        for style in ["staunton", "neo", "merida"] {
            for col in [Color::White, Color::Black] {
                for role in [
                    Role::King,
                    Role::Queen,
                    Role::Rook,
                    Role::Bishop,
                    Role::Knight,
                    Role::Pawn,
                ] {
                    if let Some(tpl) = render_style(style, col, role) {
                        out.entry((col, role)).or_default().push(tpl);
                    }
                }
            }
        }
        out
    })
}

fn parse_piece_filename(filename: &str) -> Option<(Color, Role)> {
    let stem = Path::new(filename)
        .file_stem()?
        .to_string_lossy()
        .trim()
        .to_ascii_lowercase();
    if stem.is_empty() {
        return None;
    }
    let b = stem.as_bytes();
    if b.len() >= 2 && (b[0] == b'w' || b[0] == b'b') {
        let col = if b[0] == b'w' { Color::White } else { Color::Black };
        let role = match b[1] {
            b'k' => Some(Role::King),
            b'q' => Some(Role::Queen),
            b'r' => Some(Role::Rook),
            b'b' => Some(Role::Bishop),
            b'n' => Some(Role::Knight),
            b'p' => Some(Role::Pawn),
            _ => None,
        };
        if let Some(r) = role {
            if b.len() == 2 || !b[2].is_ascii_alphabetic() {
                return Some((col, r));
            }
        }
    }

    let tokens: Vec<&str> = stem
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let mut col = None;
    let mut role = None;
    for tok in tokens {
        match tok {
            "w" | "white" => col = Some(Color::White),
            "b" | "black" => col = Some(Color::Black),
            "k" | "king" => role = Some(Role::King),
            "q" | "queen" => role = Some(Role::Queen),
            "r" | "rook" => role = Some(Role::Rook),
            "bishop" => role = Some(Role::Bishop),
            "n" | "knight" | "horse" => role = Some(Role::Knight),
            "p" | "pawn" => role = Some(Role::Pawn),
            _ => {}
        }
    }
    match (col, role) {
        (Some(c), Some(r)) => Some((c, r)),
        _ => None,
    }
}

pub fn load_gallery_templates(gallery_dir: Option<&Path>) -> TemplateMap {
    let resolved;
    let root = match gallery_dir {
        Some(p) => Some(p),
        None => {
            resolved = resolve_gallery_dir();
            resolved.as_deref()
        }
    };
    let mut out: TemplateMap = HashMap::new();
    let Some(root_dir) = root else {
        return out;
    };
    if !root_dir.is_dir() {
        return out;
    }

    let mut stack = vec![root_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut files = Vec::new();
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                files.push(p);
            }
        }
        files.sort();
        for path in files {
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp") {
                continue;
            }
            let Some(fname) = path.file_name().map(|n| n.to_string_lossy().to_string()) else {
                continue;
            };
            let Some(key) = parse_piece_filename(&fname) else {
                continue;
            };
            if let Ok(im) = image::open(&path) {
                let rgba = im.to_rgba8();
                if let Some(tpl) =
                    build_template_from_rgba(rgba.as_raw(), rgba.width() as usize, rgba.height() as usize)
                {
                    out.entry(key).or_default().push(tpl);
                }
            }
        }
    }
    out
}

#[derive(Clone)]
struct SquareShapeFeat {
    r: usize,
    c: usize,
    occ: u8,
    area: f32,
    height_frac: f32,
    very_top_w: f32,
    top_span: f32,
    mid_span: f32,
    top_flat: f32,
    top_peaks: usize,
    head_offset: f32,
    asym_upper: f32,
    mask: Vec<f32>,
    edge_mask: Vec<f32>,
    hog: Vec<f32>,
}

fn extract_board_shapes(
    rgb_img: &RgbImage,
    grid: &[[u8; 8]; 8],
    analysis: &BoardFrameAnalysis,
) -> (Vec<SquareShapeFeat>, Vec<u8>) {
    let (t, b, l, rt) = analysis.trim_box;
    let w = (rt - l).max(8) as usize;
    let h = (b - t).max(8) as usize;
    let sh = h as f32 / 8.0;
    let sw = w as f32 / 8.0;

    let mut hl_occ = Vec::new();
    let mut targets = Vec::new();
    for r in 0..8 {
        for c in 0..8 {
            let occ = grid[r][c];
            if analysis.squares[r][c].highlighted && occ != 0 {
                hl_occ.push(occ);
            }
            if occ != 0 {
                targets.push((r, c, occ));
            }
        }
    }

    let feats: Vec<SquareShapeFeat> = targets
        .into_par_iter()
        .filter_map(|(r, c, occ)| {
            let y0 = (r as f32 * sh).round() as usize;
            let y1 = ((r + 1) as f32 * sh).round() as usize;
            let x0 = (c as f32 * sw).round() as usize;
            let x1 = ((c + 1) as f32 * sw).round() as usize;
            let th = (y1.saturating_sub(y0)).max(8);
            let tw = (x1.saturating_sub(x0)).max(8);
            if y0 + th > h || x0 + tw > w {
                return None;
            }
            let sq_an = &analysis.squares[r][c];
            let bg_lab = sq_an.bg_lab;
            let bg_rgb = analysis.bg_rgbs[r][c];

            let iy0 = ((th as f32 * 0.04) as usize).max(1);
            let iy1 = th.saturating_sub(((th as f32 * 0.04) as usize).max(1)).max(iy0);
            let ix0 = ((tw as f32 * 0.04) as usize).max(1);
            let ix1 = tw.saturating_sub(((tw as f32 * 0.04) as usize).max(1)).max(ix0);
            if iy1 <= iy0 || ix1 <= ix0 {
                return None;
            }

            let mut diff = vec![0.0f32; tw * th];
            let mut inner_diffs = Vec::with_capacity((iy1 - iy0) * (ix1 - ix0));
            for yy in 0..th {
                for xx in 0..tw {
                    let bx = (l as usize + x0 + xx) as u32;
                    let by = (t as usize + y0 + yy) as u32;
                    let px = rgb_img.get_pixel(bx, by).0;
                    let lab_px = analysis.lab_trimmed[(y0 + yy) * analysis.trimmed_w as usize + (x0 + xx)];
                    let de = dist3(lab_px, bg_lab);
                    let rd = (px[0] as i16 - bg_rgb[0])
                        .abs()
                        .max((px[1] as i16 - bg_rgb[1]).abs())
                        .max((px[2] as i16 - bg_rgb[2]).abs()) as f32;
                    let d = de.max(rd);
                    diff[yy * tw + xx] = d;
                    if yy >= iy0 && yy < iy1 && xx >= ix0 && xx < ix1 {
                        inner_diffs.push(d);
                    }
                }
            }
            if inner_diffs.is_empty() {
                return None;
            }
            let p95 = percentile_f32(&mut inner_diffs, 95.0);
            let fg_thresh = (p95 * 0.24).clamp(14.0, 32.0);
            let mut raw_m = vec![0u8; tw * th];
            for yy in iy0..iy1 {
                for xx in ix0..ix1 {
                    if diff[yy * tw + xx] >= fg_thresh {
                        raw_m[yy * tw + xx] = 1;
                    }
                }
            }
            let m = clean_piece_mask(&raw_m, tw, th);

            let mut min_y = th;
            let mut max_y = 0usize;
            let mut min_x = tw;
            let mut max_x = 0usize;
            let mut cnt = 0usize;
            for yy in 0..th {
                for xx in 0..tw {
                    if m[yy * tw + xx] > 0 {
                        min_y = min_y.min(yy);
                        max_y = max_y.max(yy);
                        min_x = min_x.min(xx);
                        max_x = max_x.max(xx);
                        cnt += 1;
                    }
                }
            }
            if cnt < 12 {
                return None;
            }
            let bh = max_y - min_y + 1;
            let bw = max_x - min_x + 1;
            let area = cnt as f32 / (tw * th) as f32;
            let height_frac = bh as f32 / th as f32;

            let mut tight_m = Vec::with_capacity(bw * bh);
            let mut tight_g = Vec::with_capacity(bw * bh);
            for yy in min_y..=max_y {
                for xx in min_x..=max_x {
                    tight_m.push(m[yy * tw + xx]);
                    let px = rgb_img.get_pixel((l as usize + x0 + xx) as u32, (t as usize + y0 + yy) as u32).0;
                    tight_g.push(rgb_to_gray_u8(px[0], px[1], px[2]) as f32);
                }
            }
            let crop_u8 = resize_u8_nearest(&tight_m, bw, bh, 32, 32);
            let crop_f: Vec<f32> = crop_u8.iter().map(|&v| v as f32).collect();
            let sq_gray_32 = resize_f32_area(&tight_g, bw, bh, 32, 32);
            let (egx, egy) = sobel_3x3_xy(&sq_gray_32, 32, 32);
            let edge_32: Vec<f32> = egx
                .into_iter()
                .zip(egy)
                .zip(crop_f.iter())
                .map(|((x, y), &mf)| (x.abs() + y.abs()) * mf)
                .collect();
            let hog_256 = compute_hog_8x8x4(&sq_gray_32, &crop_f);

            let mut span_w = [0.0f32; 8];
            for k in 0..8 {
                let sy0 = (k as f32 * 4.0).round() as usize;
                let sy1 = (((k + 1) as f32 * 4.0).round() as usize).max(sy0 + 1).min(32);
                let mut c_min = 32usize;
                let mut c_max = 0usize;
                let mut any = false;
                for xx in 0..32 {
                    if (sy0..sy1).any(|yy| crop_u8[yy * 32 + xx] > 0) {
                        c_min = c_min.min(xx);
                        c_max = c_max.max(xx);
                        any = true;
                    }
                }
                if any {
                    span_w[k] = (c_max - c_min + 1) as f32 / 32.0;
                }
            }
            let top_span = 0.5 * (span_w[0] + span_w[1]);
            let mid_span = 0.5 * (span_w[3] + span_w[4]);
            let very_top_w = span_w[0];

            let mut col_has_top = [0u8; 32];
            for xx in 0..32 {
                if (1..6).any(|yy| crop_u8[yy * 32 + xx] > 0) {
                    col_has_top[xx] = 1;
                }
            }
            let mut top_peaks = 0usize;
            for xx in 0..32 {
                let prev = if xx == 0 { 0 } else { col_has_top[xx - 1] };
                if col_has_top[xx] == 1 && prev == 0 {
                    top_peaks += 1;
                }
            }

            let mut col_top_ys = Vec::new();
            for xx in 0..32 {
                if let Some(yy) = (0..32).find(|&yy| crop_u8[yy * 32 + xx] > 0) {
                    col_top_ys.push(yy);
                }
            }
            let top_flat = if col_top_ys.is_empty() {
                0.0
            } else {
                col_top_ys.iter().filter(|&&ty| ty <= 5).count() as f32 / col_top_ys.len() as f32
            };

            let mut base_xs = Vec::new();
            for yy in 22..32 {
                for xx in 0..32 {
                    if crop_u8[yy * 32 + xx] > 0 {
                        base_xs.push(xx as f32);
                    }
                }
            }
            let mut top_xs = Vec::new();
            for yy in 0..16 {
                for xx in 0..32 {
                    if crop_u8[yy * 32 + xx] > 0 {
                        top_xs.push(xx as f32);
                    }
                }
            }
            let cx_base = if base_xs.is_empty() {
                15.5
            } else {
                base_xs.iter().sum::<f32>() / base_xs.len() as f32
            };
            let cx_top = if top_xs.is_empty() {
                15.5
            } else {
                top_xs.iter().sum::<f32>() / top_xs.len() as f32
            };
            let head_offset = (cx_top - cx_base).abs() / 32.0;

            let mut asym_upper = 1.0f32;
            for shift in -2i32..=2 {
                let mut diff_cnt = 0usize;
                for yy in 0..22 {
                    for xx in 0..32 {
                        let orig = crop_u8[yy * 32 + xx];
                        let src_x = xx as i32 - shift;
                        let rev = if (0..32).contains(&src_x) {
                            crop_u8[yy * 32 + (31 - src_x as usize)]
                        } else {
                            0
                        };
                        if orig != rev {
                            diff_cnt += 1;
                        }
                    }
                }
                let frac = diff_cnt as f32 / (22.0 * 32.0);
                if frac < asym_upper {
                    asym_upper = frac;
                }
            }

            Some(SquareShapeFeat {
                r,
                c,
                occ,
                area,
                height_frac,
                very_top_w,
                top_span,
                mid_span,
                top_flat,
                top_peaks,
                head_offset,
                asym_upper,
                mask: crop_f,
                edge_mask: edge_32,
                hog: hog_256,
            })
        })
        .collect();

    (feats, hl_occ)
}

fn hungarian_min_cost(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let m = cost[0].len();
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    let inf = 1e18_f64;

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0usize;
            let row = &cost[i0 - 1];
            for j in 1..=m {
                if !used[j] {
                    let cur = row[j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut ans = vec![0usize; n];
    for j in 1..=m {
        if p[j] > 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

fn score_piece_types(
    f: &SquareShapeFeat,
    max_h: f32,
    max_area: f32,
    chess_col: Color,
    templates: Option<&TemplateMap>,
) -> HashMap<Role, f64> {
    let rel_h = (f.height_frac / max_h.max(0.25)) as f64;
    let rel_a = (f.area / max_area.max(0.08)) as f64;
    let asym = f.asym_upper as f64;
    let hoff = f.head_offset as f64;
    let top_flat = f.top_flat as f64;
    let top_peaks = f.top_peaks;
    let vtw = f.very_top_w as f64;
    let top_w = f.top_span as f64;
    let mid_w = f.mid_span as f64;
    let rank_edge = f.r == 0 || f.r == 7;

    let sym_bonus = (0.14 - asym).max(0.0) * 14.0 - (asym - 0.16).max(0.0) * 20.0;
    let centered_bonus = (0.08 - hoff).max(0.0) * 16.0 - (hoff - 0.10).max(0.0) * 18.0;

    let mut scores = HashMap::new();
    scores.insert(
        Role::King,
        (rel_h - 0.86) * 14.0
            + (rel_a - 0.68) * 6.0
            + (0.48 - vtw).max(0.0) * 6.0
            + (mid_w - vtw) * 3.5
            + sym_bonus * 0.7
            + centered_bonus * 0.7
            - (top_flat - 0.45).max(0.0) * 8.0,
    );
    scores.insert(
        Role::Queen,
        (rel_h - 0.82) * 10.0
            + (rel_a - 0.68) * 8.0
            + (top_w - 0.56) * 8.0
            + (vtw - 0.40) * 5.0
            + (if top_peaks >= 3 { 1.6 } else { 0.0 })
            + sym_bonus * 0.7
            + centered_bonus * 0.7
            - (0.76 - rel_h).max(0.0) * 12.0,
    );
    scores.insert(
        Role::Rook,
        (top_flat - 0.42) * 12.0
            + (top_w - 0.62) * 9.0
            + (vtw - 0.55) * 7.0
            + (top_w - mid_w) * 7.5
            + (if top_peaks >= 2 && top_flat >= 0.42 {
                1.2
            } else {
                0.0
            })
            + sym_bonus * 0.9
            + centered_bonus * 0.8
            - (asym - 0.17).max(0.0) * 14.0
            - (0.70 - rel_h).max(0.0) * 8.0,
    );
    scores.insert(
        Role::Knight,
        (asym - 0.14) * 24.0
            + (hoff - 0.05) * 22.0
            + (mid_w - 0.60) * 4.0
            - (0.12 - asym).max(0.0) * 22.0
            - (top_flat - 0.65).max(0.0) * 8.0
            - (0.70 - rel_h).max(0.0) * 8.0,
    );
    scores.insert(
        Role::Bishop,
        (rel_h - 0.80) * 8.0
            + (0.45 - vtw).max(0.0) * 7.0
            + (0.42 - top_flat).max(0.0) * 7.0
            + (mid_w - top_w * 0.95).max(0.0) * 4.0
            + sym_bonus * 0.7
            + centered_bonus * 0.7
            - (top_flat - 0.50).max(0.0) * 10.0
            - (asym - 0.19).max(0.0) * 12.0,
    );
    scores.insert(
        Role::Pawn,
        if rank_edge {
            -1e6
        } else {
            (0.84 - rel_h) * 14.0
                + (0.72 - rel_a) * 10.0
                + (0.55 - top_w).max(0.0) * 5.0
                + sym_bonus * 0.6
                + centered_bonus * 0.6
                - (rel_h - 0.88).max(0.0) * 14.0
                - (top_flat - 0.55).max(0.0) * 8.0
        },
    );

    let score_tpl_list = |list: &[PieceTemplate]| -> f64 {
        let mut best = 0.0f64;
        for tm in list {
            let s_ncc = mask_ncc(&f.mask, &tm.mask_32) as f64;
            let e_ncc = mask_ncc(&f.edge_mask, &tm.edge_32) as f64;
            let h_ncc: f64 = f
                .hog
                .iter()
                .zip(tm.hog_256.iter())
                .map(|(&a, &b)| (a * b) as f64)
                .sum();
            let comb = 0.50 * s_ncc + 0.25 * e_ncc + 0.25 * h_ncc;
            if comb > best {
                best = comb;
            }
        }
        best
    };

    if let Some(tpls) = templates {
        for role in [
            Role::King,
            Role::Queen,
            Role::Rook,
            Role::Bishop,
            Role::Knight,
            Role::Pawn,
        ] {
            if role == Role::Pawn && rank_edge {
                continue;
            }
            if let Some(list) = tpls.get(&(chess_col, role)) {
                let best_ncc = score_tpl_list(list);
                if best_ncc >= 0.60 {
                    *scores.get_mut(&role).unwrap() += (best_ncc - 0.60) * 34.0;
                }
            }
        }
    }

    let archetypes = builtin_archetypes();
    for role in [
        Role::King,
        Role::Queen,
        Role::Rook,
        Role::Bishop,
        Role::Knight,
        Role::Pawn,
    ] {
        if role == Role::Pawn && rank_edge {
            continue;
        }
        if let Some(list) = archetypes.get(&(chess_col, role)) {
            let best_arch = score_tpl_list(list);
            if best_arch >= 0.56 {
                *scores.get_mut(&role).unwrap() += (best_arch - 0.56) * 12.0;
            }
        }
    }

    scores
}

pub fn infer_board_from_rgb(
    rgb_img: &RgbImage,
    orientation_pref: &str,
    templates: Option<&TemplateMap>,
    prev_flipped: Option<bool>,
    analysis: Option<&BoardFrameAnalysis>,
) -> Option<(GameState, bool)> {
    let owned_an;
    let an = match analysis {
        Some(a) => a,
        None => {
            owned_an = analyze_board_frame(rgb_img, None);
            &owned_an
        }
    };
    if !an.valid_checkerboard {
        return None;
    }
    let grid = &an.grid;
    let lumas = &an.lumas;

    let mut w_rows = Vec::new();
    let mut b_rows = Vec::new();
    for r in 0..8 {
        for c in 0..8 {
            if grid[r][c] == 1 {
                w_rows.push(r);
            } else if grid[r][c] == 2 {
                b_rows.push(r);
            }
        }
    }
    let total = w_rows.len() + b_rows.len();
    if w_rows.is_empty() || b_rows.is_empty() || total < 2 || total > 32 {
        return None;
    }

    let (feats, hl_occ) = extract_board_shapes(rgb_img, grid, an);
    if feats.len() < 2 {
        return None;
    }

    let base_army = [
        Role::King,
        Role::Queen,
        Role::Rook,
        Role::Rook,
        Role::Bishop,
        Role::Bishop,
        Role::Knight,
        Role::Knight,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
        Role::Pawn,
    ];
    let promo_slots = [
        (Role::Queen, 3.5f64),
        (Role::Rook, 6.5),
        (Role::Bishop, 6.5),
        (Role::Knight, 6.5),
    ];

    let mut classified: Vec<(SquareShapeFeat, Color, Role)> = Vec::new();
    for (occ_code, chess_col) in [(1u8, Color::White), (2u8, Color::Black)] {
        let items: Vec<SquareShapeFeat> = feats.iter().filter(|f| f.occ == occ_code).cloned().collect();
        if items.is_empty() || items.len() > 20 {
            return None;
        }
        let max_h = items.iter().map(|f| f.height_frac).fold(0.0f32, f32::max);
        let max_area = items.iter().map(|f| f.area).fold(0.0f32, f32::max);
        let score_rows: Vec<HashMap<Role, f64>> = items
            .iter()
            .map(|f| score_piece_types(f, max_h, max_area, chess_col, templates))
            .collect();

        let mut slots = Vec::with_capacity(20);
        let mut penalties = Vec::with_capacity(20);
        for r in base_army {
            slots.push(r);
            penalties.push(0.0);
        }
        for (r, pen) in promo_slots {
            slots.push(r);
            penalties.push(pen);
        }

        let cost_matrix: Vec<Vec<f64>> = score_rows
            .iter()
            .map(|sr| {
                slots
                    .iter()
                    .zip(penalties.iter())
                    .map(|(pt, pen)| -(sr[pt] - pen))
                    .collect()
            })
            .collect();

        let assign = hungarian_min_cost(&cost_matrix);
        for (idx, f) in items.into_iter().enumerate() {
            classified.push((f, chess_col, slots[assign[idx]]));
        }
    }

    let score_orientation = |fl_cand: bool| -> f64 {
        let mut sc = 0.0f64;
        for (f, col, pt) in &classified {
            let sq = square_coords(f.r, f.c, fl_cand);
            let rk = usize::from(sq.rank());
            let fl_idx = usize::from(sq.file());
            match pt {
                Role::Pawn => {
                    if *col == Color::White {
                        if rk == 1 {
                            sc += 4.0;
                        } else if (2..=4).contains(&rk) {
                            sc += 1.4 - 0.2 * (rk - 2) as f64;
                        } else if rk == 5 {
                            sc -= 0.5;
                        } else if rk == 6 {
                            sc -= 3.5;
                        }
                    } else if rk == 6 {
                        sc += 4.0;
                    } else if (3..=5).contains(&rk) {
                        sc += 1.4 - 0.2 * (5 - rk) as f64;
                    } else if rk == 2 {
                        sc -= 0.5;
                    } else if rk == 1 {
                        sc -= 3.5;
                    }
                }
                Role::King => {
                    if *col == Color::White {
                        if rk == 0 {
                            sc += 5.5
                                + if matches!(sq, Square::E1 | Square::G1 | Square::C1) {
                                    2.0
                                } else {
                                    0.0
                                };
                        } else if rk == 7 {
                            sc -= 4.5;
                        }
                    } else if rk == 7 {
                        sc += 5.5
                            + if matches!(sq, Square::E8 | Square::G8 | Square::C8) {
                                2.0
                            } else {
                                0.0
                            };
                    } else if rk == 0 {
                        sc -= 4.5;
                    }
                }
                Role::Rook => {
                    if (*col == Color::White && rk == 0) || (*col == Color::Black && rk == 7) {
                        sc += 2.2 + if fl_idx == 0 || fl_idx == 7 { 1.0 } else { 0.0 };
                    }
                }
                _ => {
                    if *col == Color::White && rk == 0 {
                        sc += 1.2 + if *pt == Role::Queen && sq == Square::D1 { 1.0 } else { 0.0 };
                    } else if *col == Color::Black && rk == 7 {
                        sc += 1.2 + if *pt == Role::Queen && sq == Square::D8 { 1.0 } else { 0.0 };
                    }
                }
            }
        }
        let w_mean = w_rows.iter().sum::<usize>() as f64 / w_rows.len() as f64;
        let b_mean = b_rows.iter().sum::<usize>() as f64 / b_rows.len() as f64;
        let row_diff = b_mean - w_mean;
        sc += (if fl_cand { -row_diff } else { row_diff }) * 0.9;

        let top_l: Vec<f32> = (0..=1)
            .flat_map(|r| (0..8).filter_map(move |c| if grid[r][c] != 0 { Some(lumas[r][c]) } else { None }))
            .collect();
        let bot_l: Vec<f32> = (6..=7)
            .flat_map(|r| (0..8).filter_map(move |c| if grid[r][c] != 0 { Some(lumas[r][c]) } else { None }))
            .collect();
        if !top_l.is_empty() && !bot_l.is_empty() {
            let tm = top_l.iter().sum::<f32>() as f64 / top_l.len() as f64;
            let bm = bot_l.iter().sum::<f32>() as f64 / bot_l.len() as f64;
            let l_diff = (bm - tm) / 100.0;
            sc += (if fl_cand { -l_diff } else { l_diff }) * 1.5;
        }
        if prev_flipped == Some(fl_cand) {
            sc += 0.4;
        }
        sc
    };

    let orient_cands = match orientation_pref {
        "white" => vec![false],
        "black" => vec![true],
        _ => {
            if score_orientation(false) >= score_orientation(true) {
                vec![false, true]
            } else {
                vec![true, false]
            }
        }
    };

    for flipped in orient_cands {
        let mut board = shakmaty::Board::empty();
        for (f, col, pt) in &classified {
            let sq = square_coords(f.r, f.c, flipped);
            board.set_piece_at(sq, Piece { color: *col, role: *pt });
        }
        let mut castling_fen = String::new();
        if board.king_of(Color::White) == Some(Square::E1) {
            if board.piece_at(Square::H1) == Some(Piece { color: Color::White, role: Role::Rook }) {
                castling_fen.push('K');
            }
            if board.piece_at(Square::A1) == Some(Piece { color: Color::White, role: Role::Rook }) {
                castling_fen.push('Q');
            }
        }
        if board.king_of(Color::Black) == Some(Square::E8) {
            if board.piece_at(Square::H8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
                castling_fen.push('k');
            }
            if board.piece_at(Square::A8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
                castling_fen.push('q');
            }
        }
        if castling_fen.is_empty() {
            castling_fen.push('-');
        }

        let Some(wk) = board.king_of(Color::White) else {
            continue;
        };
        let Some(bk) = board.king_of(Color::Black) else {
            continue;
        };
        let w_chk = !board.attacks_to(wk, Color::Black, board.occupied()).is_empty();
        let b_chk = !board.attacks_to(bk, Color::White, board.occupied()).is_empty();
        if w_chk && b_chk {
            continue;
        }
        let turn = if w_chk {
            Color::White
        } else if b_chk {
            Color::Black
        } else if !hl_occ.is_empty() {
            let mut moved_occ: Option<u8> = None;
            let mut hl_occ_items = Vec::new();
            let mut hl_empty_labs = Vec::new();
            for r in 0..8 {
                for c in 0..8 {
                    if an.squares[r][c].highlighted {
                        if grid[r][c] != 0 {
                            hl_occ_items.push((grid[r][c], an.squares[r][c].bg_lab));
                        } else {
                            hl_empty_labs.push(an.squares[r][c].bg_lab);
                        }
                    }
                }
            }
            if !hl_occ_items.is_empty() && !hl_empty_labs.is_empty() {
                let mut best_d = f32::MAX;
                for &(oc, olab) in &hl_occ_items {
                    for &elab in &hl_empty_labs {
                        let d = dist3(olab, elab);
                        if d < best_d {
                            best_d = d;
                            moved_occ = Some(oc);
                        }
                    }
                }
            } else if !hl_occ_items.is_empty() {
                let w_hl = hl_occ_items.iter().filter(|&&(c, _)| c == 1).count();
                let b_hl = hl_occ_items.iter().filter(|&&(c, _)| c == 2).count();
                if w_hl > b_hl {
                    moved_occ = Some(1);
                } else if b_hl > w_hl {
                    moved_occ = Some(2);
                }
            }
            if let Some(m) = moved_occ {
                if m == 2 { Color::White } else { Color::Black }
            } else {
                let uniq: HashSet<u8> = hl_occ.iter().copied().collect();
                if uniq.len() == 1 {
                    if hl_occ[0] == 2 { Color::White } else { Color::Black }
                } else if flipped {
                    Color::Black
                } else {
                    Color::White
                }
            }
        } else if flipped {
            Color::Black
        } else {
            Color::White
        };

        // Construct FEN string directly and validate with shakmaty
        let mut placement = String::new();
        for rk_i in (0..8).rev() {
            let mut empty = 0;
            for fl_i in 0..8 {
                let sq = Square::from_coords(File::new(fl_i), Rank::new(rk_i));
                if let Some(p) = board.piece_at(sq) {
                    if empty > 0 {
                        placement.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let ch = match p.role {
                        Role::Pawn => 'p',
                        Role::Knight => 'n',
                        Role::Bishop => 'b',
                        Role::Rook => 'r',
                        Role::Queen => 'q',
                        Role::King => 'k',
                    };
                    placement.push(if p.color == Color::White {
                        ch.to_ascii_uppercase()
                    } else {
                        ch
                    });
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                placement.push_str(&empty.to_string());
            }
            if rk_i > 0 {
                placement.push('/');
            }
        }
        let fen_str = format!(
            "{placement} {} {castling_fen} - 0 1",
            if turn == Color::White { "w" } else { "b" }
        );
        if let Ok(gs) = GameState::from_fen(&fen_str) {
            return Some((gs, flipped));
        }
    }
    None
}

// ============================================================================
// Debounced Anti-Desync BoardTracker
// ============================================================================

struct TrackerInner {
    orientation_pref: String,
    gs: GameState,
    flipped: bool,
    synced: bool,
    last_raw_grid: Option<[[u8; 8]; 8]>,
    stable_frames: usize,
    diverged_frames: usize,
    templates: TemplateMap,
    harvested_board_fen: String,
    gallery_dir: Option<PathBuf>,
    gallery_templates: TemplateMap,
    prev_thumb: Option<Vec<u8>>,
    last_static_res: Option<VisionResult>,
    last_analysis: Option<BoardFrameAnalysis>,
    synced_analysis: Option<BoardFrameAnalysis>,
    army_labs: Option<([f32; 3], [f32; 3])>,
}

pub struct BoardTracker {
    inner: RwLock<TrackerInner>,
}

impl BoardTracker {
    pub fn new(orientation_pref: &str, gallery_dir: Option<PathBuf>) -> Self {
        let gallery_templates = load_gallery_templates(gallery_dir.as_deref());
        Self {
            inner: RwLock::new(TrackerInner {
                orientation_pref: orientation_pref.to_string(),
                gs: GameState::new(),
                flipped: orientation_pref == "black",
                synced: false,
                last_raw_grid: None,
                stable_frames: 0,
                diverged_frames: 0,
                templates: HashMap::new(),
                harvested_board_fen: String::new(),
                gallery_dir,
                gallery_templates,
                prev_thumb: None,
                last_static_res: None,
                last_analysis: None,
                synced_analysis: None,
                army_labs: None,
            }),
        }
    }

    pub fn snapshot(&self) -> (GameState, bool, bool) {
        let g = self.inner.read().unwrap();
        (g.gs.clone(), g.flipped, g.synced)
    }

    pub fn orientation_pref(&self) -> String {
        self.inner.read().unwrap().orientation_pref.clone()
    }

    pub fn get_diagnostics(&self) -> TrackerDiagnostics {
        let g = self.inner.read().unwrap();
        let b = g.gs.current.board();
        let w_cnt = b.by_color(Color::White).count();
        let b_cnt = b.by_color(Color::Black).count();
        TrackerDiagnostics {
            synced: g.synced,
            diverged: g.diverged_frames >= 3,
            diverged_frames: g.diverged_frames,
            flipped: g.flipped,
            white_count: w_cnt,
            black_count: b_cnt,
            learned_templates: g.templates.len(),
            gallery_templates: g.gallery_templates.values().map(|v| v.len()).sum(),
            valid_board: b.king_of(Color::White).is_some() && b.king_of(Color::Black).is_some(),
        }
    }

    pub fn reload_gallery(&self) -> usize {
        let gdir = self.inner.read().unwrap().gallery_dir.clone();
        let loaded = load_gallery_templates(gdir.as_deref());
        let cnt: usize = loaded.values().map(|v| v.len()).sum();
        self.inner.write().unwrap().gallery_templates = loaded;
        cnt
    }

    pub fn reset_startpos(&self, flipped: Option<bool>) {
        let mut g = self.inner.write().unwrap();
        g.gs = GameState::new();
        if let Some(fl) = flipped {
            g.flipped = fl;
        }
        g.synced = true;
        Self::invalidate_frame_cache_locked(&mut g);
        g.stable_frames = 0;
        g.diverged_frames = 0;
    }

    pub fn set_fen(&self, fen: &str, flipped: Option<bool>) -> bool {
        let Ok(gs) = GameState::from_fen(fen) else {
            return false;
        };
        let mut g = self.inner.write().unwrap();
        g.gs = gs;
        if let Some(fl) = flipped {
            g.flipped = fl;
        }
        g.synced = true;
        Self::invalidate_frame_cache_locked(&mut g);
        g.stable_frames = 0;
        g.diverged_frames = 0;
        true
    }

    pub fn set_square_piece(&self, sq: Square, piece: Option<Piece>) -> bool {
        let mut g = self.inner.write().unwrap();
        let mut b = g.gs.current.board().clone();
        match piece {
            None => b.discard_piece_at(sq),
            Some(p) => b.set_piece_at(sq, p),
        }
        let turn = g.gs.current.turn();
        let mut fen_b = String::new();
        for rk_i in (0..8).rev() {
            let mut empty = 0;
            for fl_i in 0..8 {
                let s = Square::from_coords(File::new(fl_i), Rank::new(rk_i));
                if let Some(p) = b.piece_at(s) {
                    if empty > 0 {
                        fen_b.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let ch = match p.role {
                        Role::Pawn => 'p',
                        Role::Knight => 'n',
                        Role::Bishop => 'b',
                        Role::Rook => 'r',
                        Role::Queen => 'q',
                        Role::King => 'k',
                    };
                    fen_b.push(if p.color == Color::White { ch.to_ascii_uppercase() } else { ch });
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                fen_b.push_str(&empty.to_string());
            }
            if rk_i > 0 {
                fen_b.push('/');
            }
        }
        let mut c_str = String::new();
        if b.king_of(Color::White) == Some(Square::E1) {
            if b.piece_at(Square::H1) == Some(Piece { color: Color::White, role: Role::Rook }) {
                c_str.push('K');
            }
            if b.piece_at(Square::A1) == Some(Piece { color: Color::White, role: Role::Rook }) {
                c_str.push('Q');
            }
        }
        if b.king_of(Color::Black) == Some(Square::E8) {
            if b.piece_at(Square::H8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
                c_str.push('k');
            }
            if b.piece_at(Square::A8) == Some(Piece { color: Color::Black, role: Role::Rook }) {
                c_str.push('q');
            }
        }
        if c_str.is_empty() {
            c_str.push('-');
        }
        let full_fen = format!("{fen_b} {} {c_str} - 0 1", if turn == Color::White { "w" } else { "b" });
        if let Ok(new_gs) = GameState::from_fen(&full_fen) {
            g.gs = new_gs;
            Self::invalidate_frame_cache_locked(&mut g);
            g.harvested_board_fen.clear();
            true
        } else {
            false
        }
    }

    pub fn flip_turn(&self) -> bool {
        let mut g = self.inner.write().unwrap();
        let cur_fen = g.gs.fen();
        let parts: Vec<&str> = cur_fen.split_whitespace().collect();
        if parts.len() < 4 {
            return false;
        }
        let next_turn = if parts[1] == "w" { "b" } else { "w" };
        let new_fen = format!(
            "{} {} {} - {} {}",
            parts[0],
            next_turn,
            parts[2],
            parts.get(4).copied().unwrap_or("0"),
            parts.get(5).copied().unwrap_or("1")
        );
        if let Ok(new_gs) = GameState::from_fen(&new_fen) {
            g.gs = new_gs;
            Self::invalidate_frame_cache_locked(&mut g);
            true
        } else {
            false
        }
    }

    pub fn set_flipped(&self, flipped: bool) {
        let mut g = self.inner.write().unwrap();
        g.flipped = flipped;
        Self::invalidate_frame_cache_locked(&mut g);
    }

    pub fn set_orientation_pref(&self, pref: &str) {
        if matches!(pref, "auto" | "white" | "black") {
            let mut g = self.inner.write().unwrap();
            g.orientation_pref = pref.to_string();
            if pref == "white" {
                g.flipped = false;
            } else if pref == "black" {
                g.flipped = true;
            }
            Self::invalidate_frame_cache_locked(&mut g);
        }
    }

    pub fn clear_sync(&self) {
        let mut g = self.inner.write().unwrap();
        g.gs = GameState::new();
        g.synced = false;
        Self::invalidate_frame_cache_locked(&mut g);
        g.harvested_board_fen.clear();
        g.stable_frames = 0;
        g.diverged_frames = 0;
        g.army_labs = None;
    }

    pub fn invalidate_raw_grid(&self) {
        let mut g = self.inner.write().unwrap();
        g.last_raw_grid = None;
        g.stable_frames = 0;
    }

    pub fn push_manual_move(&self, mv: Move) -> bool {
        let mut g = self.inner.write().unwrap();
        if g.gs.push(mv) {
            g.synced = true;
            Self::invalidate_frame_cache_locked(&mut g);
            true
        } else {
            false
        }
    }

    pub fn pop_manual_move(&self) -> Option<Move> {
        let mut g = self.inner.write().unwrap();
        let mv = g.gs.pop();
        if mv.is_some() {
            Self::invalidate_frame_cache_locked(&mut g);
        }
        mv
    }

    pub fn verify_move_on_screen(&self, move_uci: &str) -> (bool, String) {
        let Some((from_sq, _, _)) = crate::auto_move::parse_uci_squares(move_uci) else {
            return (true, String::new());
        };
        let g = self.inner.read().unwrap();
        if !g.synced || g.diverged_frames >= 2 {
            return (false, "board not synced".to_string());
        }
        let Some(ref an) = g.last_analysis else {
            return (true, String::new());
        };
        if !an.valid_checkerboard {
            return (true, String::new());
        }
        let (r, c) = visual_row_col(from_sq, g.flipped);
        let sq = &an.squares[r][c];
        let sq_name = from_sq.to_string();
        if sq.occ_prob < 0.28 {
            return (false, format!("out of sync ({sq_name} empty on screen)"));
        }
        if sq.occ_prob >= 0.65 {
            let expected_white = g.gs.current.turn() == Color::White;
            let wrong_prob =
                (if expected_white { sq.p_black } else { sq.p_white }) / sq.occ_prob.max(1e-4);
            if wrong_prob > 0.85 {
                return (
                    false,
                    format!("out of sync (wrong piece color on {sq_name})"),
                );
            }
        }
        (true, String::new())
    }

    pub fn force_resync(&self, rgb_img: &RgbImage) -> VisionResult {
        self.clear_sync();
        let mut g = self.inner.write().unwrap();
        let res = Self::process_frame_locked(&mut g, rgb_img, true);
        g.last_static_res = Some(res.clone());
        res
    }

    pub fn process_frame(&self, rgb_img: &RgbImage, force_settle: bool) -> VisionResult {
        let mut g = self.inner.write().unwrap();
        let res = Self::process_frame_locked(&mut g, rgb_img, force_settle);
        g.last_static_res = Some(res.clone());
        res
    }

    fn invalidate_frame_cache_locked(g: &mut TrackerInner) {
        g.last_raw_grid = None;
        g.prev_thumb = None;
        g.last_static_res = None;
        g.last_analysis = None;
        g.synced_analysis = None;
        g.harvested_board_fen.clear();
    }

    fn merged_templates(g: &TrackerInner) -> TemplateMap {
        let mut merged = g.gallery_templates.clone();
        for (k, items) in &g.templates {
            merged.entry(*k).or_default().extend(items.iter().cloned());
        }
        merged
    }

    fn maybe_reset_templates_for_new_theme(
        g: &mut TrackerInner,
        new_labs: Option<([f32; 3], [f32; 3])>,
    ) {
        if g.templates.is_empty() {
            return;
        }
        match (g.army_labs, new_labs) {
            (Some((ow, ob)), Some((nw, nb))) => {
                if dist3(nw, ow) + dist3(nb, ob) > 38.0 {
                    g.templates.clear();
                }
            }
            (None, Some(_)) => {}
            _ => g.templates.clear(),
        }
    }

    fn harvest_templates(
        g: &mut TrackerInner,
        rgb_img: &RgbImage,
        grid: &[[u8; 8]; 8],
        an: &BoardFrameAnalysis,
    ) {
        let b_fen = g.gs.board_fen();
        if b_fen == g.harvested_board_fen {
            return;
        }
        let mut present = HashSet::new();
        for (_, p) in g.gs.current.board().iter() {
            present.insert((p.color, p.role));
        }
        if !present.is_empty()
            && present
                .iter()
                .all(|k| g.templates.get(k).map_or(0, |v| v.len()) >= 3)
        {
            g.harvested_board_fen = b_fen;
            return;
        }
        let (feats, _) = extract_board_shapes(rgb_img, grid, an);
        for f in feats {
            let sq = square_coords(f.r, f.c, g.flipped);
            if let Some(p) = g.gs.current.board().piece_at(sq) {
                let lst = g.templates.entry((p.color, p.role)).or_default();
                if lst.len() < 3 {
                    let dup = lst.iter().any(|prev| {
                        let dot: f32 = f
                            .hog
                            .iter()
                            .zip(prev.hog_256.iter())
                            .map(|(&a, &b)| a * b)
                            .sum();
                        dot > 0.992
                    });
                    if !dup {
                        lst.push(PieceTemplate {
                            mask_32: f.mask,
                            edge_32: f.edge_mask,
                            hog_256: f.hog,
                        });
                    }
                }
            }
        }
        g.harvested_board_fen = b_fen;
    }

    fn grid_distance(a: &[[u8; 8]; 8], b: &[[u8; 8]; 8]) -> usize {
        let mut diff = 0usize;
        for r in 0..8 {
            for c in 0..8 {
                if a[r][c] != b[r][c] {
                    diff += 1;
                }
            }
        }
        diff
    }

    fn looks_like_startpos(grid: &[[u8; 8]; 8], lumas: &[[f32; 8]; 8]) -> Option<bool> {
        let top_occ: usize = (0..=1)
            .flat_map(|r| (0..8).map(move |c| usize::from(grid[r][c] != 0)))
            .sum();
        let bot_occ: usize = (6..=7)
            .flat_map(|r| (0..8).map(move |c| usize::from(grid[r][c] != 0)))
            .sum();
        let mid_occ: usize = (2..=5)
            .flat_map(|r| (0..8).map(move |c| usize::from(grid[r][c] != 0)))
            .sum();
        if top_occ < 14 || bot_occ < 14 || mid_occ != 0 {
            return None;
        }
        let top_w: isize = (0..=1)
            .flat_map(|r| (0..8).map(move |c| isize::from(grid[r][c] == 1)))
            .sum();
        let top_b: isize = (0..=1)
            .flat_map(|r| (0..8).map(move |c| isize::from(grid[r][c] == 2)))
            .sum();
        let bot_w: isize = (6..=7)
            .flat_map(|r| (0..8).map(move |c| isize::from(grid[r][c] == 1)))
            .sum();
        let bot_b: isize = (6..=7)
            .flat_map(|r| (0..8).map(move |c| isize::from(grid[r][c] == 2)))
            .sum();
        let votes = (top_w - top_b) + (bot_b - bot_w);
        if votes.abs() >= 6 {
            return Some(votes > 0);
        }
        let top_vals: Vec<f32> = (0..=1)
            .flat_map(|r| (0..8).filter_map(move |c| if grid[r][c] != 0 { Some(lumas[r][c]) } else { None }))
            .collect();
        let bot_vals: Vec<f32> = (6..=7)
            .flat_map(|r| (0..8).filter_map(move |c| if grid[r][c] != 0 { Some(lumas[r][c]) } else { None }))
            .collect();
        let tm = top_vals.iter().sum::<f32>() / top_vals.len().max(1) as f32;
        let bm = bot_vals.iter().sum::<f32>() / bot_vals.len().max(1) as f32;
        Some(tm > bm)
    }

    fn detect_early_opening(orientation_pref: &str, grid: &[[u8; 8]; 8]) -> Option<(bool, Vec<Move>)> {
        let tot: usize = grid.iter().flatten().filter(|&&v| v != 0).count();
        if tot != 32 {
            return None;
        }
        let orients: Vec<bool> = match orientation_pref {
            "white" => vec![false],
            "black" => vec![true],
            _ => vec![false, true],
        };
        let probe = Chess::default();
        let m1_list = probe.legal_moves();
        for mv in &m1_list {
            let mut p1 = probe.clone();
            p1.play_unchecked(mv);
            for &fl in &orients {
                if Self::grid_distance(grid, &expected_screen_grid(&p1, fl)) == 0 {
                    return Some((fl, vec![mv.clone()]));
                }
            }
        }
        for mv1 in &m1_list {
            let mut p1 = probe.clone();
            p1.play_unchecked(mv1);
            for mv2 in p1.legal_moves() {
                let mut p2 = p1.clone();
                p2.play_unchecked(&mv2);
                for &fl in &orients {
                    if Self::grid_distance(grid, &expected_screen_grid(&p2, fl)) == 0 {
                        return Some((fl, vec![mv1.clone(), mv2]));
                    }
                }
            }
        }
        None
    }

    fn resolve_flipped(orientation_pref: &str, detected: bool) -> bool {
        match orientation_pref {
            "white" => false,
            "black" => true,
            _ => detected,
        }
    }

    fn find_matching_move(pos: &Chess, flipped: bool, grid: &[[u8; 8]; 8]) -> (Option<Move>, usize) {
        let mut best_mv: Option<Move> = None;
        let mut best_dist = 999usize;
        let mut tie_count = 0usize;
        for mv in pos.legal_moves() {
            let mut p = pos.clone();
            p.play_unchecked(&mv);
            let dist = Self::grid_distance(grid, &expected_screen_grid(&p, flipped));
            if dist < best_dist {
                best_dist = dist;
                best_mv = Some(mv);
                tie_count = 1;
            } else if dist == best_dist {
                if mv.promotion() == Some(Role::Queen)
                    && best_mv.as_ref().map_or(true, |b| b.promotion() != Some(Role::Queen))
                {
                    best_mv = Some(mv);
                }
                tie_count += 1;
            }
        }
        if best_mv.is_some() && tie_count > 1 && best_dist > 0 {
            return (None, best_dist);
        }
        (best_mv, best_dist)
    }

    fn find_matching_move_prob(
        pos: &Chess,
        flipped: bool,
        an: &BoardFrameAnalysis,
        prev_an: Option<&BoardFrameAnalysis>,
    ) -> Option<Move> {
        let sq_arr = &an.squares;
        let mut struct_change = [[0.0f32; 8]; 8];
        if let Some(prev) = prev_an {
            for r in 0..8 {
                for c in 0..8 {
                    let g_sim = mask_ncc(&prev.squares[r][c].grad_patch, &sq_arr[r][c].grad_patch);
                    let occ_d = (sq_arr[r][c].occ_prob - prev.squares[r][c].occ_prob).abs();
                    struct_change[r][c] = occ_d.max(1.0 - g_sim.max(0.0));
                }
            }
        }
        let sq_cost = |sq_idx: Square, piece: Option<Piece>| -> f32 {
            let (r, c) = visual_row_col(sq_idx, flipped);
            let sa = &sq_arr[r][c];
            match piece {
                None => sa.occ_prob,
                Some(p) => {
                    if p.color == Color::White {
                        1.0 - sa.p_white
                    } else {
                        1.0 - sa.p_black
                    }
                }
            }
        };

        let mut base_costs = [0.0f32; 64];
        let mut no_move_cost = 0.0f32;
        for i in 0..64 {
            let sq = Square::new(i as u32);
            let c = sq_cost(sq, pos.board().piece_at(sq));
            base_costs[i] = c;
            no_move_cost += c;
        }

        let mut scored: Vec<(f32, Move)> = Vec::new();
        for mv in pos.legal_moves() {
            let Some(from_sq) = mv.from() else {
                continue;
            };
            let (fr_r, fr_c) = visual_row_col(from_sq, flipped);
            let (to_r, to_c) = visual_row_col(mv.to(), flipped);
            if sq_arr[fr_r][fr_c].occ_prob > 0.78 || sq_arr[to_r][to_c].occ_prob < 0.24 {
                continue;
            }
            let mut affected = vec![from_sq, mv.to()];
            if mv.is_en_passant() {
                affected.push(Square::from_coords(mv.to().file(), from_sq.rank()));
            } else if let Some(side) = mv.castling_side() {
                let rk = from_sq.rank();
                if side == CastlingSide::KingSide {
                    affected.push(Square::from_coords(File::H, rk));
                    affected.push(Square::from_coords(File::F, rk));
                } else {
                    affected.push(Square::from_coords(File::A, rk));
                    affected.push(Square::from_coords(File::D, rk));
                }
            }
            affected.sort();
            affected.dedup();

            let mut p = pos.clone();
            p.play_unchecked(&mv);
            let mut delta_cost = 0.0f32;
            let mut delta_struct = 0.0f32;
            for sq_i in affected {
                delta_cost +=
                    sq_cost(sq_i, p.board().piece_at(sq_i)) - base_costs[usize::from(sq_i)];
                let (ar, ac) = visual_row_col(sq_i, flipped);
                delta_struct += struct_change[ar][ac];
            }
            let c_post = no_move_cost + delta_cost;
            let promo_bias = if mv.promotion().map_or(false, |pr| pr != Role::Queen) {
                0.08
            } else {
                0.0
            };
            let total_score = c_post - 0.35 * delta_struct + promo_bias;
            scored.push((total_score, mv));
        }

        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let (best_cost, ref best_mv) = scored[0];
        if best_cost >= no_move_cost - 0.55 {
            return None;
        }
        if scored.len() >= 2 {
            let (sec_cost, ref sec_mv) = scored[1];
            let same_sq = sec_mv.from() == best_mv.from() && sec_mv.to() == best_mv.to();
            if !same_sq && (sec_cost - best_cost) < 0.35 {
                return None;
            }
        }
        Some(best_mv.clone())
    }

    fn resolve_promotion_piece(
        g: &TrackerInner,
        rgb_img: &RgbImage,
        an: &BoardFrameAnalysis,
        mv: Move,
    ) -> Move {
        if mv.promotion().is_none() {
            return mv;
        }
        let Some(from_sq) = mv.from() else {
            return mv;
        };
        let templates = Self::merged_templates(g);
        let col = g.gs.current.turn();
        if !templates.contains_key(&(col, Role::Queen)) {
            return mv;
        }
        if ![Role::Rook, Role::Bishop, Role::Knight]
            .iter()
            .any(|r| templates.contains_key(&(col, *r)))
        {
            return mv;
        }

        let (to_r, to_c) = visual_row_col(mv.to(), g.flipped);
        let mut one_grid = [[0u8; 8]; 8];
        one_grid[to_r][to_c] = if col == Color::White { 1 } else { 2 };
        let (feats, _) = extract_board_shapes(rgb_img, &one_grid, an);
        let Some(f) = feats.first() else {
            return mv;
        };

        let mut best_pt = mv.promotion().unwrap();
        let mut best_sc = -1.0f64;
        for pt in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
            let Some(entries) = templates.get(&(col, pt)) else {
                continue;
            };
            let mut cand_best = 0.0f64;
            for tm in entries {
                let s_ncc = mask_ncc(&f.mask, &tm.mask_32) as f64;
                let e_ncc = mask_ncc(&f.edge_mask, &tm.edge_32) as f64;
                let h_ncc: f64 = f
                    .hog
                    .iter()
                    .zip(tm.hog_256.iter())
                    .map(|(&a, &b)| (a * b) as f64)
                    .sum();
                let comb = 0.50 * s_ncc + 0.25 * e_ncc + 0.25 * h_ncc;
                if comb > cand_best {
                    cand_best = comb;
                }
            }
            if pt == Role::Queen {
                cand_best += 0.08;
            }
            let cand_mv = Move::Normal {
                role: Role::Pawn,
                from: from_sq,
                capture: mv.capture(),
                to: mv.to(),
                promotion: Some(pt),
            };
            if g.gs.current.legal_moves().contains(&cand_mv) && cand_best > best_sc {
                best_sc = cand_best;
                best_pt = pt;
            }
        }
        Move::Normal {
            role: Role::Pawn,
            from: from_sq,
            capture: mv.capture(),
            to: mv.to(),
            promotion: Some(best_pt),
        }
    }

    fn find_catchup_moves(
        pos: &Chess,
        flipped: bool,
        grid: &[[u8; 8]; 8],
        cur_dist: usize,
        an: Option<&BoardFrameAnalysis>,
    ) -> Option<Vec<Move>> {
        let deadline = Instant::now() + Duration::from_millis(40);
        let mut beam: Vec<(usize, Chess, Vec<Move>)> = vec![(cur_dist, pos.clone(), Vec::new())];
        let mut seen: HashSet<(String, Color)> = HashSet::new();
        let mut near_misses: Vec<(Vec<Move>, Chess)> = Vec::new();
        let max_plies = 6;
        let beam_w = 16;

        for depth in 1..=max_plies {
            let mut next_beam = Vec::new();
            let max_extra = if depth == 1 { 1 } else { 0 };
            for (cur_d, b_state, path) in &beam {
                if Instant::now() > deadline {
                    return None;
                }
                let b_exp = expected_screen_grid(b_state, flipped);
                let mut changed = HashSet::new();
                for r in 0..8 {
                    for c in 0..8 {
                        if b_exp[r][c] != grid[r][c] {
                            changed.insert(square_coords(r, c, flipped));
                        }
                    }
                }
                if changed.is_empty() {
                    continue;
                }
                for mv in b_state.legal_moves() {
                    let from_hit = mv.from().map_or(false, |f| changed.contains(&f));
                    let to_hit = changed.contains(&mv.to());
                    if !from_hit && !to_hit {
                        continue;
                    }
                    let mut nb = b_state.clone();
                    nb.play_unchecked(&mv);
                    let nd = Self::grid_distance(grid, &expected_screen_grid(&nb, flipped));
                    let mut npath = path.clone();
                    npath.push(mv);
                    if nd == 0 {
                        return Some(npath);
                    }
                    if nd == 1 && near_misses.len() < 24 {
                        near_misses.push((npath.clone(), nb.clone()));
                    }
                    if nd <= cur_d + max_extra {
                        let f_str = Fen::from_position(nb.clone(), EnPassantMode::Legal).to_string();
                        let bfen = f_str.split_whitespace().next().unwrap_or("").to_string();
                        if seen.insert((bfen, nb.turn())) {
                            next_beam.push((nd, nb, npath));
                        }
                    }
                }
            }
            if next_beam.is_empty() {
                break;
            }
            next_beam.sort_by_key(|item| item.0);
            next_beam.truncate(beam_w);
            beam = next_beam;
        }

        if let Some(analysis) = an {
            if !near_misses.is_empty() {
                let board_prob_cost = |b_obj: &Chess| -> f32 {
                    let mut tot = 0.0f32;
                    for i in 0..64 {
                        let sq = Square::new(i as u32);
                        let (rr, cc) = visual_row_col(sq, flipped);
                        let sa = &analysis.squares[rr][cc];
                        match b_obj.board().piece_at(sq) {
                            None => tot += sa.occ_prob,
                            Some(p) => {
                                tot += if p.color == Color::White {
                                    1.0 - sa.p_white
                                } else {
                                    1.0 - sa.p_black
                                };
                            }
                        }
                    }
                    tot
                };
                let cur_cost = board_prob_cost(pos);
                let mut best_by_fen: HashMap<String, (f32, Vec<Move>)> = HashMap::new();
                for (path_cand, b_cand) in near_misses {
                    let c_val = board_prob_cost(&b_cand);
                    let f_str = Fen::from_position(b_cand, EnPassantMode::Legal).to_string();
                    let fk = f_str.split_whitespace().next().unwrap_or("").to_string();
                    let replace = best_by_fen
                        .get(&fk)
                        .map_or(true, |(prev_c, _)| c_val < *prev_c);
                    if replace {
                        best_by_fen.insert(fk, (c_val, path_cand));
                    }
                }
                let mut ranked: Vec<(f32, Vec<Move>)> = best_by_fen.into_values().collect();
                ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                if let Some((best_cost, best_path)) = ranked.first() {
                    let margin_ok = ranked.len() == 1 || (ranked[1].0 - best_cost) >= 0.4;
                    if (cur_cost - best_cost) >= 1.2 && margin_ok {
                        return Some(best_path.clone());
                    }
                }
            }
        }
        None
    }

    fn process_frame_locked(
        g: &mut TrackerInner,
        rgb_img: &RgbImage,
        force_settle: bool,
    ) -> VisionResult {
        let thumb_img = image::imageops::resize(rgb_img, 64, 64, FilterType::Triangle);
        let thumb = thumb_img.into_raw();
        if !force_settle && g.synced && g.diverged_frames == 0 && g.stable_frames >= 2 {
            if let (Some(ref prev_t), Some(ref last_res), Some(last_grid)) =
                (&g.prev_thumb, &g.last_static_res, g.last_raw_grid)
            {
                if prev_t.len() == thumb.len() {
                    let changed_px = thumb
                        .chunks_exact(3)
                        .zip(prev_t.chunks_exact(3))
                        .any(|(a, b)| {
                            a[0].abs_diff(b[0]) >= 5
                                || a[1].abs_diff(b[1]) >= 5
                                || a[2].abs_diff(b[2]) >= 5
                        });
                    if !changed_px {
                        return VisionResult {
                            board: g.gs.clone(),
                            flipped: g.flipped,
                            synced: true,
                            changed: false,
                            status_text: last_res.status_text.clone(),
                            occ_grid: last_grid,
                            moves_pushed: Vec::new(),
                            diverged: last_res.diverged,
                        };
                    }
                }
            }
        }
        g.prev_thumb = Some(thumb);

        let analysis = analyze_board_frame(rgb_img, g.army_labs);
        let grid = analysis.grid;
        let lumas = analysis.lumas;
        g.last_analysis = Some(analysis.clone());

        if !analysis.valid_checkerboard {
            g.last_raw_grid = Some(grid);
            g.stable_frames = 1;
            g.diverged_frames += 1;
            let is_div = g.synced && g.diverged_frames >= 3;
            return VisionResult {
                board: g.gs.clone(),
                flipped: g.flipped,
                synced: g.synced,
                changed: false,
                status_text: if !g.synced {
                    "no board detected".to_string()
                } else {
                    "out of sync (no board)".to_string()
                },
                occ_grid: grid,
                moves_pushed: Vec::new(),
                diverged: is_div,
            };
        }

        if g.last_raw_grid == Some(grid) {
            g.stable_frames += 1;
        } else {
            g.last_raw_grid = Some(grid);
            g.stable_frames = 1;
        }
        if force_settle {
            g.stable_frames = g.stable_frames.max(2);
        }
        if g.stable_frames < 2 && g.synced {
            return VisionResult {
                board: g.gs.clone(),
                flipped: g.flipped,
                synced: g.synced,
                changed: false,
                status_text: "settling".to_string(),
                occ_grid: grid,
                moves_pushed: Vec::new(),
                diverged: false,
            };
        }

        if let Some(start_flip) = Self::looks_like_startpos(&grid, &lumas) {
            let resolved_flip = Self::resolve_flipped(&g.orientation_pref, start_flip);
            let already_start = g.synced && g.gs.moves.is_empty() && g.flipped == resolved_flip;
            if !already_start {
                Self::maybe_reset_templates_for_new_theme(g, analysis.army_labs);
                g.gs = GameState::new();
                g.flipped = resolved_flip;
                g.synced = true;
                g.stable_frames = 0;
                g.diverged_frames = 0;
                g.army_labs = analysis.army_labs;
                g.synced_analysis = Some(analysis.clone());
                Self::harvest_templates(g, rgb_img, &grid, &analysis);
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!(
                        "new game ({})",
                        if g.flipped { "Black" } else { "White" }
                    ),
                    occ_grid: grid,
                    moves_pushed: Vec::new(),
                    diverged: false,
                };
            }
        }

        if !g.synced {
            if g.stable_frames >= 2 {
                if let Some((fl, mvs)) = Self::detect_early_opening(&g.orientation_pref, &grid) {
                    g.gs = GameState::new();
                    g.flipped = fl;
                    g.synced = true;
                    g.diverged_frames = 0;
                    for mv in &mvs {
                        g.gs.push(mv.clone());
                    }
                    g.army_labs = analysis.army_labs;
                    g.synced_analysis = Some(analysis.clone());
                    Self::harvest_templates(g, rgb_img, &grid, &analysis);
                    let ucis: Vec<String> = mvs
                        .iter()
                        .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                        .collect();
                    return VisionResult {
                        board: g.gs.clone(),
                        flipped: g.flipped,
                        synced: true,
                        changed: true,
                        status_text: format!("synced {}", ucis.join(" ")),
                        occ_grid: grid,
                        moves_pushed: mvs,
                        diverged: false,
                    };
                }
                let merged = Self::merged_templates(g);
                if let Some((inf_gs, inf_fl)) = infer_board_from_rgb(
                    rgb_img,
                    &g.orientation_pref,
                    Some(&merged),
                    None,
                    Some(&analysis),
                ) {
                    g.gs = inf_gs;
                    g.flipped = inf_fl;
                    g.synced = true;
                    g.diverged_frames = 0;
                    g.army_labs = analysis.army_labs;
                    g.synced_analysis = Some(analysis.clone());
                    Self::harvest_templates(g, rgb_img, &grid, &analysis);
                    return VisionResult {
                        board: g.gs.clone(),
                        flipped: g.flipped,
                        synced: true,
                        changed: true,
                        status_text: "auto-synced board".to_string(),
                        occ_grid: grid,
                        moves_pushed: Vec::new(),
                        diverged: false,
                    };
                }
            }
            return VisionResult {
                board: g.gs.clone(),
                flipped: g.flipped,
                synced: false,
                changed: false,
                status_text: "awaiting board".to_string(),
                occ_grid: grid,
                moves_pushed: Vec::new(),
                diverged: false,
            };
        }

        let cur_expected = expected_screen_grid(&g.gs.current, g.flipped);
        let cur_dist = Self::grid_distance(&grid, &cur_expected);
        if cur_dist == 0 {
            g.diverged_frames = 0;
            if analysis.army_labs.is_some() {
                g.army_labs = analysis.army_labs;
            }
            g.synced_analysis = Some(analysis.clone());
            Self::harvest_templates(g, rgb_img, &grid, &analysis);
            return VisionResult {
                board: g.gs.clone(),
                flipped: g.flipped,
                synced: true,
                changed: false,
                status_text: "synced".to_string(),
                occ_grid: grid,
                moves_pushed: Vec::new(),
                diverged: false,
            };
        }

        if cur_dist >= 4 && g.stable_frames >= 2 {
            if let Some((fl, mvs)) = Self::detect_early_opening(&g.orientation_pref, &grid) {
                Self::maybe_reset_templates_for_new_theme(g, analysis.army_labs);
                g.gs = GameState::new();
                g.flipped = fl;
                g.synced = true;
                g.diverged_frames = 0;
                for mv in &mvs {
                    g.gs.push(mv.clone());
                }
                g.army_labs = analysis.army_labs;
                g.synced_analysis = Some(analysis.clone());
                Self::harvest_templates(g, rgb_img, &grid, &analysis);
                let ucis: Vec<String> = mvs
                    .iter()
                    .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                    .collect();
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!("new game {}", ucis.join(" ")),
                    occ_grid: grid,
                    moves_pushed: mvs,
                    diverged: false,
                };
            }
        }

        let (found_mv, move_dist) = Self::find_matching_move(&g.gs.current, g.flipped, &grid);
        if let Some(mut mv) = found_mv.clone() {
            if move_dist == 0 {
                if mv.promotion().is_some() {
                    mv = Self::resolve_promotion_piece(g, rgb_img, &analysis, mv);
                }
                let uci = mv.to_uci(CastlingMode::Standard).to_string();
                g.gs.push(mv.clone());
                g.diverged_frames = 0;
                if analysis.army_labs.is_some() {
                    g.army_labs = analysis.army_labs;
                }
                g.synced_analysis = Some(analysis.clone());
                Self::harvest_templates(g, rgb_img, &grid, &analysis);
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!("move {uci}"),
                    occ_grid: grid,
                    moves_pushed: vec![mv],
                    diverged: false,
                };
            }
        }

        if let Some(mut prob_mv) = Self::find_matching_move_prob(
            &g.gs.current,
            g.flipped,
            &analysis,
            g.synced_analysis.as_ref(),
        ) {
            if prob_mv.promotion().is_some() {
                prob_mv = Self::resolve_promotion_piece(g, rgb_img, &analysis, prob_mv);
            }
            let uci = prob_mv.to_uci(CastlingMode::Standard).to_string();
            g.gs.push(prob_mv.clone());
            g.diverged_frames = 0;
            if analysis.army_labs.is_some() {
                g.army_labs = analysis.army_labs;
            }
            g.synced_analysis = Some(analysis.clone());
            return VisionResult {
                board: g.gs.clone(),
                flipped: g.flipped,
                synced: true,
                changed: true,
                status_text: format!("move {uci}"),
                occ_grid: grid,
                moves_pushed: vec![prob_mv],
                diverged: false,
            };
        }

        if cur_dist >= 2 && (g.stable_frames == 2 || g.diverged_frames % 10 == 0) {
            if let Some(seq) = Self::find_catchup_moves(
                &g.gs.current,
                g.flipped,
                &grid,
                cur_dist,
                Some(&analysis),
            ) {
                for mv in &seq {
                    g.gs.push(mv.clone());
                }
                g.diverged_frames = 0;
                g.synced_analysis = Some(analysis.clone());
                Self::harvest_templates(g, rgb_img, &grid, &analysis);
                let head: Vec<String> = seq
                    .iter()
                    .take(3)
                    .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                    .collect();
                let dots = if seq.len() > 3 { "..." } else { "" };
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!("moves {}{}", head.join(" "), dots),
                    occ_grid: grid,
                    moves_pushed: seq,
                    diverged: false,
                };
            }
        }

        if let Some(mv) = found_mv {
            if move_dist < cur_dist && move_dist <= 2 {
                let uci = mv.to_uci(CastlingMode::Standard).to_string();
                g.gs.push(mv.clone());
                g.diverged_frames = 0;
                g.synced_analysis = Some(analysis);
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!("move {uci}"),
                    occ_grid: grid,
                    moves_pushed: vec![mv],
                    diverged: false,
                };
            }
        }

        if !g.gs.moves.is_empty() {
            let mut probe_undo = g.gs.clone();
            let mut popped = Vec::new();
            let max_back = g.gs.moves.len().min(3);
            let mut matched = false;
            for _ in 0..max_back {
                if let Some(pm) = probe_undo.pop() {
                    popped.push(pm);
                    if Self::grid_distance(&grid, &expected_screen_grid(&probe_undo.current, g.flipped))
                        == 0
                    {
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                for _ in 0..popped.len() {
                    g.gs.pop();
                }
                g.diverged_frames = 0;
                g.synced_analysis = Some(analysis);
                let uci = popped[0].to_uci(CastlingMode::Standard).to_string();
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: format!("undo {uci}"),
                    occ_grid: grid,
                    moves_pushed: Vec::new(),
                    diverged: false,
                };
            }
        }

        g.diverged_frames += 1;
        if cur_dist >= 2 && g.diverged_frames >= 3 && g.stable_frames >= 2 {
            let merged = Self::merged_templates(g);
            if let Some((inf_gs, inf_fl)) = infer_board_from_rgb(
                rgb_img,
                &g.orientation_pref,
                Some(&merged),
                Some(g.flipped),
                Some(&analysis),
            ) {
                Self::maybe_reset_templates_for_new_theme(g, analysis.army_labs);
                g.gs = inf_gs;
                g.flipped = inf_fl;
                g.diverged_frames = 0;
                if analysis.army_labs.is_some() {
                    g.army_labs = analysis.army_labs;
                }
                g.synced_analysis = Some(analysis.clone());
                g.harvested_board_fen.clear();
                Self::harvest_templates(g, rgb_img, &grid, &analysis);
                return VisionResult {
                    board: g.gs.clone(),
                    flipped: g.flipped,
                    synced: true,
                    changed: true,
                    status_text: "resynced board".to_string(),
                    occ_grid: grid,
                    moves_pushed: Vec::new(),
                    diverged: false,
                };
            }
        }

        let is_div = cur_dist >= 2 && g.diverged_frames >= 3;
        VisionResult {
            board: g.gs.clone(),
            flipped: g.flipped,
            synced: true,
            changed: false,
            status_text: if is_div {
                format!("out of sync (diff={cur_dist})")
            } else {
                format!("tracking (diff={cur_dist})")
            },
            occ_grid: grid,
            moves_pushed: Vec::new(),
            diverged: is_div,
        }
    }
}
