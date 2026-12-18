//! 2x supersampled tiny-skia indicator renderer, native Win32 UpdateLayeredWindow arrow overlay,
//! fullscreen 8x8 area selector overlay, and 2D chessboard sprite renderer.

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use image::RgbaImage;
use shakmaty::{Chess, Color, Move, Position, Role, Square};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::mpsc::{self, Sender};
use std::sync::OnceLock;
use std::thread::JoinHandle;
use tiny_skia::{
    Color as SkColor, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke,
    StrokeDash, Transform,
};

use windows_sys::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreatePen, CreateSolidBrush,
    DeleteDC, DeleteObject, EndPaint, FillRect, GetDC, InvalidateRect, LineTo, MoveToEx,
    Rectangle, ReleaseDC, SelectObject, SetBkMode, SetTextColor, TextOutW, AC_SRC_ALPHA,
    AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC,
    PAINTSTRUCT, PS_DOT, PS_SOLID, SRCCOPY, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, GetWindowLongW,
    LoadCursorW, PostMessageW, PostQuitMessage, RegisterClassW, SetForegroundWindow,
    SetLayeredWindowAttributes, SetWindowDisplayAffinity, SetWindowLongW, SetWindowPos, ShowWindow,
    TranslateMessage, UpdateLayeredWindow, GWL_EXSTYLE, HWND_TOPMOST, IDC_CROSS, LWA_ALPHA, MSG,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SW_HIDE, SW_SHOWNA, ULW_ALPHA,
    WDA_EXCLUDEFROMCAPTURE, WDA_NONE, WM_CLOSE, WM_DESTROY, WM_KEYDOWN, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_RBUTTONUP, WM_USER, WNDCLASSW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::auto_move::parse_uci_squares;
use crate::chess_ai::{MoveGrade, PVLine, ThreatItem};
use crate::config::{parse_hex_rgba, BoardRegion, ColorsConfig};
use crate::win32_utils::{get_virtual_screen_bounds, resolve_gallery_dir, to_wide};

fn load_ui_font() -> Option<&'static FontArc> {
    static FONT: OnceLock<Option<FontArc>> = OnceLock::new();
    FONT.get_or_init(|| {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".to_string());
        for fname in ["segoeuib.ttf", "arialbd.ttf", "segoeui.ttf", "arial.ttf"] {
            let p = Path::new(&windir).join("Fonts").join(fname);
            if let Ok(bytes) = std::fs::read(&p) {
                if let Ok(f) = FontArc::try_from_vec(bytes) {
                    return Some(f);
                }
            }
        }
        None
    })
    .as_ref()
}

pub fn square_center_xy(sq: Square, board_w: f32, board_h: f32, flipped: bool) -> (f32, f32) {
    let file_idx = i32::from(sq.file());
    let rank_idx = i32::from(sq.rank());
    let col = if flipped { 7 - file_idx } else { file_idx } as f32;
    let row = if flipped { rank_idx } else { 7 - rank_idx } as f32;
    let sq_w = board_w / 8.0;
    let sq_h = board_h / 8.0;
    ((col + 0.5) * sq_w, (row + 0.5) * sq_h)
}

fn sk_paint_rgba(rgba: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color(SkColor::from_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]));
    paint.anti_alias = true;
    paint
}

fn draw_line(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rgba: [u8; 4],
    width: f32,
    dashed: bool,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    let Some(path) = pb.finish() else {
        return;
    };
    let mut stroke = Stroke {
        width,
        line_cap: if dashed { LineCap::Butt } else { LineCap::Round },
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    if dashed {
        stroke.dash = StrokeDash::new(vec![(width * 1.8).max(8.0), (width * 1.1).max(5.0)], 0.0);
    }
    pixmap.stroke_path(&path, &sk_paint_rgba(rgba), &stroke, Transform::identity(), None);
}

fn draw_filled_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, rgba: [u8; 4]) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        pixmap.fill_path(&path, &sk_paint_rgba(rgba), FillRule::Winding, Transform::identity(), None);
    }
}

fn draw_arrow(
    pixmap: &mut Pixmap,
    mut x0: f32,
    mut y0: f32,
    mut x1: f32,
    mut y1: f32,
    rgba: [u8; 4],
    width: f32,
    dashed: bool,
    perp_offset: f32,
    start_inset: f32,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dist = dx.hypot(dy);
    if dist < 4.0 {
        return;
    }
    let ux = dx / dist;
    let uy = dy / dist;
    let px = -uy;
    let py = ux;

    if perp_offset != 0.0 {
        x0 += px * perp_offset;
        y0 += py * perp_offset;
        x1 += px * perp_offset;
        y1 += py * perp_offset;
    }
    if start_inset > 0.0 && dist > start_inset + 14.0 {
        x0 += ux * start_inset;
        y0 += uy * start_inset;
    }

    let head_len = (width * 2.5).max(12.0);
    let head_w = (width * 1.48).max(8.0);
    let sx1 = x1 - ux * (head_len * 0.72);
    let sy1 = y1 - uy * (head_len * 0.72);

    draw_line(pixmap, x0, y0, sx1, sy1, rgba, width, dashed);

    let bx = x1 - ux * head_len;
    let by = y1 - uy * head_len;
    let mut pb = PathBuilder::new();
    pb.move_to(x1, y1);
    pb.line_to(bx + px * head_w, by + py * head_w);
    pb.line_to(bx - px * head_w, by - py * head_w);
    pb.close();
    if let Some(path) = pb.finish() {
        pixmap.fill_path(&path, &sk_paint_rgba(rgba), FillRule::Winding, Transform::identity(), None);
    }
}

fn draw_knight_arrow(
    pixmap: &mut Pixmap,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    rgba: [u8; 4],
    width: f32,
    dashed: bool,
    start_inset: f32,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let (ex, ey) = if dx.abs() >= dy.abs() {
        (x1, y0)
    } else {
        (x0, y1)
    };
    let leg1_d = (ex - x0).hypot(ey - y0);
    let mut sx0 = x0;
    let mut sy0 = y0;
    if start_inset > 0.0 && leg1_d > start_inset + 6.0 {
        sx0 += ((ex - x0) / leg1_d) * start_inset;
        sy0 += ((ey - y0) / leg1_d) * start_inset;
    }
    draw_line(pixmap, sx0, sy0, ex, ey, rgba, width, dashed);
    draw_arrow(pixmap, ex, ey, x1, y1, rgba, width, dashed, 0.0, 0.0);
}

fn draw_box(
    pixmap: &mut Pixmap,
    sq: Square,
    w: f32,
    h: f32,
    flipped: bool,
    hex_color: &str,
    fill_alpha: u8,
    outline_alpha: u8,
    frac: f32,
    outline_w: f32,
) {
    let (cx, cy) = square_center_xy(sq, w, h, flipped);
    let rx = (w / 8.0) * frac;
    let ry = (h / 8.0) * frac;
    if let Some(rect) = tiny_skia::Rect::from_ltrb(cx - rx, cy - ry, cx + rx, cy + ry) {
        let path = PathBuilder::from_rect(rect);
        if fill_alpha > 0 {
            let fill_rgba = parse_hex_rgba(hex_color, fill_alpha);
            pixmap.fill_path(&path, &sk_paint_rgba(fill_rgba), FillRule::Winding, Transform::identity(), None);
        }
        let out_rgba = parse_hex_rgba(hex_color, outline_alpha);
        let stroke = Stroke {
            width: outline_w,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &sk_paint_rgba(out_rgba), &stroke, Transform::identity(), None);
    }
}

fn draw_move_indicator(
    pixmap: &mut Pixmap,
    from_sq: Square,
    to_sq: Square,
    w: f32,
    h: f32,
    flipped: bool,
    hex_color: &str,
    arrow_alpha: u8,
    line_w: f32,
    move_style: &str,
    box_frac: f32,
    fill_alpha: u8,
    dashed: bool,
    perp_offset: f32,
) {
    if move_style == "boxes" || move_style == "both" {
        let bw = line_w.clamp(2.0, 6.0);
        draw_box(
            pixmap,
            from_sq,
            w,
            h,
            flipped,
            hex_color,
            18,
            arrow_alpha.saturating_sub(55).max(120),
            box_frac,
            (bw - 1.0).max(2.0),
        );
        draw_box(
            pixmap,
            to_sq,
            w,
            h,
            flipped,
            hex_color,
            fill_alpha,
            arrow_alpha.saturating_add(20),
            box_frac,
            bw,
        );
    }
    if move_style == "arrows" || move_style == "both" {
        let (x0, y0) = square_center_xy(from_sq, w, h, flipped);
        let (x1, y1) = square_center_xy(to_sq, w, h, flipped);
        let inset = (w / 8.0) * 0.14;
        let rgba = parse_hex_rgba(hex_color, arrow_alpha);
        let df = (i32::from(from_sq.file()) - i32::from(to_sq.file())).abs();
        let dr = (i32::from(from_sq.rank()) - i32::from(to_sq.rank())).abs();
        if (df == 1 && dr == 2) || (df == 2 && dr == 1) {
            draw_knight_arrow(pixmap, x0, y0, x1, y1, rgba, line_w, dashed, inset);
        } else {
            draw_arrow(pixmap, x0, y0, x1, y1, rgba, line_w, dashed, perp_offset, inset);
        }
    }
}

fn draw_text_pixmap(
    pixmap: &mut Pixmap,
    text: &str,
    x: f32,
    y: f32,
    px_size: f32,
    rgba: [u8; 4],
) {
    let Some(font) = load_ui_font() else {
        return;
    };
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut pen_x = x;
    let baseline_y = y + scaled.ascent();
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    let mut prev_gid = None;
    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(pg) = prev_gid {
            pen_x += scaled.kern(pg, gid);
        }
        let glyph = gid.with_scale_and_position(scale, ab_glyph::point(pen_x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let px = bounds.min.x as i32 + gx as i32;
                let py = bounds.min.y as i32 + gy as i32;
                if px >= 0 && py >= 0 && px < pw && py < ph && cov > 0.01 {
                    let idx = ((py * pw + px) * 4) as usize;
                    let src_a = (rgba[3] as f32 / 255.0) * cov.clamp(0.0, 1.0);
                    // pixmap stores premultiplied RGBA
                    let sr = (rgba[0] as f32 / 255.0) * src_a;
                    let sg = (rgba[1] as f32 / 255.0) * src_a;
                    let sb = (rgba[2] as f32 / 255.0) * src_a;
                    let dr = data[idx] as f32 / 255.0;
                    let dg = data[idx + 1] as f32 / 255.0;
                    let db = data[idx + 2] as f32 / 255.0;
                    let da = data[idx + 3] as f32 / 255.0;
                    let inv = 1.0 - src_a;
                    data[idx] = ((sr + dr * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                    data[idx + 1] = ((sg + dg * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                    data[idx + 2] = ((sb + db * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                    data[idx + 3] = ((src_a + da * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            });
        }
        pen_x += scaled.h_advance(gid);
        prev_gid = Some(gid);
    }
}

fn measure_text_width(text: &str, px_size: f32) -> (f32, f32) {
    let Some(font) = load_ui_font() else {
        return (text.len() as f32 * px_size * 0.55, px_size);
    };
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let mut w = 0.0_f32;
    let mut prev = None;
    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(pg) = prev {
            w += scaled.kern(pg, gid);
        }
        w += scaled.h_advance(gid);
        prev = Some(gid);
    }
    (w, scaled.ascent() - scaled.descent())
}

fn draw_rounded_rect_fill_stroke(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    fill_rgba: [u8; 4],
    stroke_rgba: [u8; 4],
    stroke_w: f32,
) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    if let Some(path) = pb.finish() {
        pixmap.fill_path(&path, &sk_paint_rgba(fill_rgba), FillRule::Winding, Transform::identity(), None);
        let stroke = Stroke {
            width: stroke_w,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &sk_paint_rgba(stroke_rgba), &stroke, Transform::identity(), None);
    }
}

fn draw_grade_badge(pixmap: &mut Pixmap, bx: f32, by: f32, rad: f32, grade: &MoveGrade) {
    let fill = parse_hex_rgba(grade.meta.color, 242);
    draw_filled_circle(pixmap, bx, by, rad, fill);
    if let Some(path) = PathBuilder::from_circle(bx, by, rad) {
        let stroke = Stroke {
            width: (rad * 0.14).max(1.5),
            ..Stroke::default()
        };
        pixmap.stroke_path(
            &path,
            &sk_paint_rgba([255, 255, 255, 240]),
            &stroke,
            Transform::identity(),
            None,
        );
    }

    let white = [255, 255, 255, 255];
    match grade.meta.code {
        "best" => {
            let mut pb = PathBuilder::new();
            let r_out = rad * 0.62;
            let r_in = rad * 0.27;
            for i in 0..10 {
                let ang = -std::f32::consts::FRAC_PI_2 + (i as f32) * (std::f32::consts::PI / 5.0);
                let rr = if i % 2 == 0 { r_out } else { r_in };
                let px = bx + ang.cos() * rr;
                let py = by + ang.sin() * rr;
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                pixmap.fill_path(&path, &sk_paint_rgba(white), FillRule::Winding, Transform::identity(), None);
            }
        }
        "good" => {
            let mut pb = PathBuilder::new();
            pb.move_to(bx - rad * 0.42, by + rad * 0.04);
            pb.line_to(bx - rad * 0.10, by + rad * 0.36);
            pb.line_to(bx + rad * 0.46, by - rad * 0.32);
            if let Some(path) = pb.finish() {
                let stroke = Stroke {
                    width: (rad * 0.22).max(2.0),
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &sk_paint_rgba(white), &stroke, Transform::identity(), None);
            }
        }
        "excellent" => {
            let lw = (rad * 0.20).max(2.0);
            let mut pb = PathBuilder::new();
            pb.move_to(bx - rad * 0.54, by + rad * 0.06);
            pb.line_to(bx - rad * 0.26, by + rad * 0.34);
            pb.line_to(bx + rad * 0.14, by - rad * 0.28);
            if let Some(path) = pb.finish() {
                let stroke = Stroke {
                    width: lw,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &sk_paint_rgba(white), &stroke, Transform::identity(), None);
            }
            let px = bx + rad * 0.40;
            let pr = rad * 0.24;
            draw_line(pixmap, px - pr, by - rad * 0.04, px + pr, by - rad * 0.04, white, (lw - 1.0).max(1.5), false);
            draw_line(pixmap, px, by - rad * 0.04 - pr, px, by - rad * 0.04 + pr, white, (lw - 1.0).max(1.5), false);
        }
        _ => {
            let sym = grade.meta.symbol;
            let px_sz = rad * 1.15;
            let (tw, th) = measure_text_width(sym, px_sz);
            draw_text_pixmap(pixmap, sym, bx - tw * 0.5, by - th * 0.55, px_sz, white);
        }
    }
}

#[derive(Clone)]
pub struct IndicatorRenderParams {
    pub width: u32,
    pub height: u32,
    pub lines: Vec<PVLine>,
    pub flipped: bool,
    pub focus_uci: String,
    pub show_reply: bool,
    pub threats: Vec<ThreatItem>,
    pub last_grade: Option<MoveGrade>,
    pub colors: ColorsConfig,
    pub show_eval_pill: bool,
    pub selected_square: Option<Square>,
    pub primary_uci: String,
    pub pill_suffix: String,
}

/// Render anti-aliased board indicators into premultiplied RGBA bytes `(width, height)`.
pub fn render_board_indicators_premul(params: &IndicatorRenderParams) -> Option<Pixmap> {
    let w = params.width.max(80);
    let h = params.height.max(80);
    let mut pixmap = Pixmap::new(w, h)?;
    let fw = w as f32;
    let fh = h as f32;
    let sq_w = fw / 8.0;
    let sq_h = fh / 8.0;
    let cols = &params.colors;
    let move_style = cols.move_style.as_str();

    let mut ordered_lines = params.lines.clone();
    if !params.primary_uci.is_empty() && !ordered_lines.is_empty() {
        if let Some(pos) = ordered_lines.iter().position(|l| l.move_uci == params.primary_uci) {
            let primary = ordered_lines.remove(pos);
            ordered_lines.insert(0, primary);
        }
    }

    // 0) Selected square
    if let Some(sel) = params.selected_square {
        draw_box(&mut pixmap, sel, fw, fh, params.flipped, "#60A5FA", 24, 235, 0.46, 2.5);
    }

    // 1) Threatened & undefended squares
    for th in &params.threats {
        let is_th = th.kind == "threatened";
        if is_th && !cols.show_threat {
            continue;
        }
        if !is_th && !cols.show_undefended {
            continue;
        }
        let t_hex = if is_th { &cols.threat } else { &cols.undefended };
        draw_box(
            &mut pixmap,
            th.square,
            fw,
            fh,
            params.flipped,
            t_hex,
            24,
            if is_th { 210 } else { 175 },
            0.46,
            (sq_w / 26.0).max(2.0),
        );
        if is_th && (move_style == "arrows" || move_style == "both") {
            if let Some(atk_sq) = th.attacker_square {
                let (ax, ay) = square_center_xy(atk_sq, fw, fh, params.flipped);
                let (cx, cy) = square_center_xy(th.square, fw, fh, params.flipped);
                draw_arrow(
                    &mut pixmap,
                    ax,
                    ay,
                    cx,
                    cy,
                    parse_hex_rgba(t_hex, 185),
                    (fw / 120.0).max(2.0),
                    true,
                    0.0,
                    0.0,
                );
            }
        }
    }

    // 2) Expected Enemy Reply (primary line move #2)
    if params.show_reply && cols.show_reply && !ordered_lines.is_empty() && ordered_lines[0].pv_ucis.len() >= 2 {
        if let Some((r_from, r_to, _)) = parse_uci_squares(&ordered_lines[0].pv_ucis[1]) {
            let overlaps = ordered_lines.iter().take(3).any(|pv| {
                parse_uci_squares(&pv.move_uci).map_or(false, |(pf, pt, _)| {
                    (pf == r_from && pt == r_to) || (pf == r_to && pt == r_from)
                })
            });
            let rep_off = if overlaps { (sq_w * 0.11).max(4.0) } else { 0.0 };
            draw_move_indicator(
                &mut pixmap,
                r_from,
                r_to,
                fw,
                fh,
                params.flipped,
                &cols.reply,
                185,
                (fw / 96.0).max(3.0),
                move_style,
                0.39,
                28,
                true,
                rep_off,
            );
        }
    }

    // 3) MultiPV candidates (PV3 -> PV1) + Focus
    let pv_hexes = [&cols.pv1, &cols.pv2, &cols.pv3];
    let pv_enabled = [true, cols.show_pv2, cols.show_pv3];
    let pv_alphas = [225u8, 175u8, 145u8];
    let widths = [(fw / 58.0).max(5.0), (fw / 78.0).max(4.0), (fw / 98.0).max(3.0)];
    let fracs = [0.45f32, 0.41f32, 0.37f32];
    let count = ordered_lines.len().min(3);
    for idx in (0..count).rev() {
        if !pv_enabled[idx] {
            continue;
        }
        if let Some((from_sq, to_sq, _)) = parse_uci_squares(&ordered_lines[idx].move_uci) {
            draw_move_indicator(
                &mut pixmap,
                from_sq,
                to_sq,
                fw,
                fh,
                params.flipped,
                pv_hexes[idx],
                pv_alphas[idx],
                widths[idx],
                move_style,
                fracs[idx],
                if idx == 0 { 48 } else { 28 },
                false,
                0.0,
            );
        }
    }

    if cols.show_focus
        && !params.focus_uci.is_empty()
        && ordered_lines.first().map_or(true, |p| p.move_uci != params.focus_uci)
    {
        if let Some((f_from, f_to, _)) = parse_uci_squares(&params.focus_uci) {
            draw_move_indicator(
                &mut pixmap,
                f_from,
                f_to,
                fw,
                fh,
                params.flipped,
                &cols.focus,
                235,
                (fw / 54.0).max(5.0),
                move_style,
                0.47,
                42,
                false,
                0.0,
            );
        }
    }

    // 4) Last move grade badge
    if let Some(ref grade) = params.last_grade {
        let (gx, gy) = square_center_xy(grade.square, fw, fh, params.flipped);
        let rad = (sq_w * 0.21).max(10.0);
        let bx = gx + sq_w * 0.30;
        let by = gy - sq_h * 0.30;
        draw_grade_badge(&mut pixmap, bx, by, rad, grade);
    }

    // 5) Discreet top-center eval pill
    if params.show_eval_pill && !ordered_lines.is_empty() {
        let top = &ordered_lines[0];
        let badge = format!("{} ({}){}", top.move_san, top.eval_text, params.pill_suffix);
        let font_px = (sq_h * 0.22).max(11.0);
        let (tw, th) = measure_text_width(&badge, font_px);
        let pad_x = 7.0;
        let pad_y = 4.0;
        let pill_w = pad_x * 2.0 + tw;
        let pill_h = pad_y * 2.0 + th;
        let px0 = ((fw - pill_w) * 0.5).max(4.0);
        let py0 = 4.0;
        draw_rounded_rect_fill_stroke(
            &mut pixmap,
            px0,
            py0,
            pill_w,
            pill_h,
            5.0,
            [14, 14, 18, 210],
            [52, 52, 62, 200],
            1.0,
        );
        draw_text_pixmap(
            &mut pixmap,
            &badge,
            px0 + pad_x,
            py0 + pad_y,
            font_px,
            [232, 232, 238, 248],
        );
    }

    Some(pixmap)
}

/// Convert premultiplied RGBA Pixmap to straight RGBA bytes for egui::ColorImage compositing.
pub fn premul_pixmap_to_straight_rgba(pixmap: &Pixmap) -> Vec<u8> {
    let mut out = pixmap.data().to_vec();
    for px in out.chunks_exact_mut(4) {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            px[0] = ((px[0] as u32 * 255) / a).min(255) as u8;
            px[1] = ((px[1] as u32 * 255) / a).min(255) as u8;
            px[2] = ((px[2] as u32 * 255) / a).min(255) as u8;
        }
    }
    out
}

/// Convert premultiplied RGBA Pixmap to premultiplied BGRA bytes for Win32 UpdateLayeredWindow.
fn premul_rgba_to_bgra(pixmap: &Pixmap) -> Vec<u8> {
    let src = pixmap.data();
    let mut dst = Vec::with_capacity(src.len());
    for px in src.chunks_exact(4) {
        dst.push(px[2]); // B
        dst.push(px[1]); // G
        dst.push(px[0]); // R
        dst.push(px[3]); // A
    }
    dst
}

// ============================================================================
// Native Win32 Layered Transparent Click-Through Arrow Overlay
// ============================================================================

#[derive(Clone)]
pub struct OverlayUpdate {
    pub visible: bool,
    pub region: BoardRegion,
    pub opacity: f32,
    pub click_through: bool,
    pub capture_protection: bool,
    pub render: IndicatorRenderParams,
}

enum OverlayMsg {
    Update(OverlayUpdate),
    Quit,
}

const WM_OV_WAKE: u32 = WM_USER + 31;

struct LayeredSurface {
    w: i32,
    h: i32,
    hdc_mem: HDC,
    hbmp: HBITMAP,
    old_bmp: windows_sys::Win32::Graphics::Gdi::HGDIOBJ,
    bits: *mut u8,
}

impl LayeredSurface {
    unsafe fn release(&mut self) {
        if !self.hdc_mem.is_null() {
            if !self.old_bmp.is_null() {
                SelectObject(self.hdc_mem, self.old_bmp);
                self.old_bmp = null_mut();
            }
            if !self.hbmp.is_null() {
                DeleteObject(self.hbmp);
                self.hbmp = null_mut();
            }
            DeleteDC(self.hdc_mem);
            self.hdc_mem = null_mut();
        }
        self.bits = null_mut();
        self.w = 0;
        self.h = 0;
    }

    unsafe fn draw_pixmap(
        &mut self,
        hwnd: HWND,
        pixmap: &Pixmap,
        x: i32,
        y: i32,
        global_opacity: f32,
    ) {
        let w = pixmap.width() as i32;
        let h = pixmap.height() as i32;
        if w <= 0 || h <= 0 {
            return;
        }
        let hdc_screen = GetDC(null_mut());
        if hdc_screen.is_null() {
            return;
        }
        if self.hdc_mem.is_null() || self.w != w || self.h != h {
            self.release();
            let hdc_mem = CreateCompatibleDC(hdc_screen);
            let mut bmi: BITMAPINFO = std::mem::zeroed();
            bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
            bmi.bmiHeader.biWidth = w;
            bmi.bmiHeader.biHeight = -h;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            let mut bits: *mut std::ffi::c_void = null_mut();
            let hbmp = windows_sys::Win32::Graphics::Gdi::CreateDIBSection(
                hdc_mem,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits,
                null_mut(),
                0,
            );
            if hbmp.is_null() || bits.is_null() {
                if !hbmp.is_null() {
                    DeleteObject(hbmp);
                }
                if !hdc_mem.is_null() {
                    DeleteDC(hdc_mem);
                }
                ReleaseDC(null_mut(), hdc_screen);
                return;
            }
            let old = SelectObject(hdc_mem, hbmp);
            self.w = w;
            self.h = h;
            self.hdc_mem = hdc_mem;
            self.hbmp = hbmp;
            self.old_bmp = old;
            self.bits = bits as *mut u8;
        }

        let bgra = premul_rgba_to_bgra(pixmap);
        std::ptr::copy_nonoverlapping(bgra.as_ptr(), self.bits, bgra.len());

        let pt_dst = POINT { x, y };
        let sz = SIZE { cx: w, cy: h };
        let pt_src = POINT { x: 0, y: 0 };
        let alpha_byte = (global_opacity * 255.0).round().clamp(8.0, 255.0) as u8;
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: alpha_byte,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        UpdateLayeredWindow(
            hwnd,
            hdc_screen,
            &pt_dst,
            &sz,
            self.hdc_mem,
            &pt_src,
            0,
            &blend,
            ULW_ALPHA,
        );
        ReleaseDC(null_mut(), hdc_screen);
    }
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub struct BoardArrowOverlayHandle {
    tx: Sender<OverlayMsg>,
    hwnd_val: std::sync::Arc<std::sync::atomic::AtomicIsize>,
    thread: Option<JoinHandle<()>>,
}

impl BoardArrowOverlayHandle {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<OverlayMsg>();
        let hwnd_val = std::sync::Arc::new(std::sync::atomic::AtomicIsize::new(0));
        let hwnd_c = hwnd_val.clone();

        let thread = std::thread::spawn(move || unsafe {
            let hinst: HINSTANCE = GetModuleHandleW(null());
            let cls = to_wide(&format!("ChessXOverlay_{}", std::process::id()));
            let wc = WNDCLASSW {
                style: 0,
                lpfnWndProc: Some(overlay_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: cls.as_ptr(),
            };
            RegisterClassW(&wc);
            let ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            let hwnd = CreateWindowExW(
                ex,
                cls.as_ptr(),
                cls.as_ptr(),
                WS_POPUP,
                0,
                0,
                100,
                100,
                null_mut(),
                null_mut(),
                hinst,
                null(),
            );
            if hwnd.is_null() {
                return;
            }
            SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            hwnd_c.store(hwnd as isize, std::sync::atomic::Ordering::SeqCst);

            let mut surface = LayeredSurface {
                w: 0,
                h: 0,
                hdc_mem: null_mut(),
                hbmp: null_mut(),
                old_bmp: null_mut(),
                bits: null_mut(),
            };
            let mut cur_ct = true;
            let mut cur_prot = true;
            let mut cur_visible = false;

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                if msg.message == WM_OV_WAKE {
                    let mut latest: Option<OverlayUpdate> = None;
                    let mut quit = false;
                    while let Ok(m) = rx.try_recv() {
                        match m {
                            OverlayMsg::Update(u) => latest = Some(u),
                            OverlayMsg::Quit => quit = true,
                        }
                    }
                    if quit {
                        break;
                    }
                    if let Some(upd) = latest {
                        if upd.capture_protection != cur_prot {
                            cur_prot = upd.capture_protection;
                            SetWindowDisplayAffinity(
                                hwnd,
                                if cur_prot { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE },
                            );
                        }
                        if upd.click_through != cur_ct {
                            cur_ct = upd.click_through;
                            let st = GetWindowLongW(hwnd, GWL_EXSTYLE);
                            let new_st = if cur_ct {
                                st | WS_EX_TRANSPARENT as i32
                            } else {
                                st & !(WS_EX_TRANSPARENT as i32)
                            };
                            SetWindowLongW(hwnd, GWL_EXSTYLE, new_st);
                        }
                        if !upd.visible {
                            if cur_visible {
                                ShowWindow(hwnd, SW_HIDE);
                                cur_visible = false;
                            }
                        } else {
                            if let Some(pm) = render_board_indicators_premul(&upd.render) {
                                surface.draw_pixmap(
                                    hwnd,
                                    &pm,
                                    upd.region.left,
                                    upd.region.top,
                                    upd.opacity,
                                );
                            }
                            if !cur_visible {
                                ShowWindow(hwnd, SW_SHOWNA);
                                SetWindowPos(
                                    hwnd,
                                    HWND_TOPMOST,
                                    0,
                                    0,
                                    0,
                                    0,
                                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                                );
                                cur_visible = true;
                            }
                        }
                    }
                } else {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            surface.release();
            DestroyWindow(hwnd);
        });

        Self {
            tx,
            hwnd_val,
            thread: Some(thread),
        }
    }

    pub fn update(&self, upd: OverlayUpdate) {
        let _ = self.tx.send(OverlayMsg::Update(upd));
        let h = self.hwnd_val.load(std::sync::atomic::Ordering::Relaxed);
        if h != 0 {
            unsafe {
                PostMessageW(h as HWND, WM_OV_WAKE, 0, 0);
            }
        }
    }

    pub fn shutdown(&mut self) {
        let _ = self.tx.send(OverlayMsg::Quit);
        let h = self.hwnd_val.load(std::sync::atomic::Ordering::Relaxed);
        if h != 0 {
            unsafe {
                PostMessageW(h as HWND, WM_OV_WAKE, 0, 0);
            }
        }
        if let Some(th) = self.thread.take() {
            let _ = th.join();
        }
    }
}

impl Drop for BoardArrowOverlayHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// Native Win32 Fullscreen 8x8 Area Selector Overlay
// ============================================================================

struct SelectorState {
    vx: i32,
    vy: i32,
    vw: i32,
    vh: i32,
    start: Option<(i32, i32)>,
    current: Option<(i32, i32)>,
    done: bool,
    tx: Sender<Option<BoardRegion>>,
}

unsafe fn screen_pt(hwnd: HWND, lparam: LPARAM) -> (i32, i32) {
    let lx = (lparam & 0xFFFF) as i16 as i32;
    let ly = ((lparam >> 16) & 0xFFFF) as i16 as i32;
    let mut pt = POINT { x: lx, y: ly };
    windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut pt);
    (pt.x, pt.y)
}

unsafe extern "system" fn selector_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = windows_sys::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(
        hwnd,
        windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
    ) as *mut SelectorState;

    match msg {
        WM_LBUTTONDOWN => {
            if !ptr.is_null() {
                let pt = screen_pt(hwnd, lparam);
                (*ptr).start = Some(pt);
                (*ptr).current = Some(pt);
                SetCapture(hwnd);
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_MOUSEMOVE => {
            if !ptr.is_null() && (*ptr).start.is_some() {
                (*ptr).current = Some(screen_pt(hwnd, lparam));
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_LBUTTONUP => {
            if !ptr.is_null() && !(*ptr).done {
                ReleaseCapture();
                let pt = screen_pt(hwnd, lparam);
                if let Some((sx, sy)) = (*ptr).start {
                    let left = sx.min(pt.0);
                    let top = sy.min(pt.1);
                    let width = (pt.0 - sx).abs();
                    let height = (pt.1 - sy).abs();
                    (*ptr).done = true;
                    let res = if width > 60 && height > 60 {
                        Some(BoardRegion {
                            left,
                            top,
                            width,
                            height,
                        })
                    } else {
                        None
                    };
                    let _ = (*ptr).tx.send(res);
                } else {
                    (*ptr).done = true;
                    let _ = (*ptr).tx.send(None);
                }
                DestroyWindow(hwnd);
            }
            0
        }
        WM_RBUTTONUP => {
            if !ptr.is_null() && !(*ptr).done {
                ReleaseCapture();
                (*ptr).done = true;
                let _ = (*ptr).tx.send(None);
                DestroyWindow(hwnd);
            }
            0
        }
        WM_KEYDOWN => {
            if wparam == 0x1B && !ptr.is_null() && !(*ptr).done {
                ReleaseCapture();
                (*ptr).done = true;
                let _ = (*ptr).tx.send(None);
                DestroyWindow(hwnd);
            }
            0
        }
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            if !ptr.is_null() {
                let st = &*ptr;
                let mem_dc = CreateCompatibleDC(hdc);
                let mem_bmp = CreateCompatibleBitmap(hdc, st.vw, st.vh);
                let old_bmp = SelectObject(mem_dc, mem_bmp);

                let bg_brush = CreateSolidBrush(0x000000);
                let full_rect = RECT {
                    left: 0,
                    top: 0,
                    right: st.vw,
                    bottom: st.vh,
                };
                FillRect(mem_dc, &full_rect, bg_brush);
                DeleteObject(bg_brush);

                // Top instruction banner
                let bx0 = st.vw / 2 - 220;
                let bx1 = st.vw / 2 + 220;
                let banner_brush = CreateSolidBrush(0x141111);
                let banner_rect = RECT {
                    left: bx0,
                    top: 16,
                    right: bx1,
                    bottom: 48,
                };
                FillRect(mem_dc, &banner_rect, banner_brush);
                DeleteObject(banner_brush);
                SetBkMode(mem_dc, TRANSPARENT as i32);
                SetTextColor(mem_dc, 0xD8D4D4 as COLORREF);
                let hint = to_wide("DRAG OVER 8x8 CHESSBOARD  ·  ESC OR RIGHT-CLICK CANCEL");
                TextOutW(mem_dc, bx0 + 22, 24, hint.as_ptr(), (hint.len() - 1) as i32);

                if let (Some((sx, sy)), Some((cx, cy))) = (st.start, st.current) {
                    let x0 = sx.min(cx) - st.vx;
                    let y0 = sy.min(cy) - st.vy;
                    let x1 = sx.max(cx) - st.vx;
                    let y1 = sy.max(cy) - st.vy;
                    let w = x1 - x0;
                    let h = y1 - y0;

                    let sel_brush = CreateSolidBrush(0x5B5252);
                    let sel_rect = RECT {
                        left: x0,
                        top: y0,
                        right: x1,
                        bottom: y1,
                    };
                    FillRect(mem_dc, &sel_rect, sel_brush);
                    DeleteObject(sel_brush);

                    if w > 40 && h > 40 {
                        let grid_pen = CreatePen(PS_DOT as i32, 1, 0x7A7171);
                        let old_p = SelectObject(mem_dc, grid_pen);
                        for k in 1..8 {
                            let gx = x0 + ((w * k) as f32 / 8.0).round() as i32;
                            let gy = y0 + ((h * k) as f32 / 8.0).round() as i32;
                            MoveToEx(mem_dc, gx, y0, null_mut());
                            LineTo(mem_dc, gx, y1);
                            MoveToEx(mem_dc, x0, gy, null_mut());
                            LineTo(mem_dc, x1, gy);
                        }
                        SelectObject(mem_dc, old_p);
                        DeleteObject(grid_pen);
                    }

                    let border_pen = CreatePen(PS_SOLID as i32, 2, 0xD8D4D4);
                    let old_bp = SelectObject(mem_dc, border_pen);
                    let null_br = windows_sys::Win32::Graphics::Gdi::GetStockObject(
                        windows_sys::Win32::Graphics::Gdi::NULL_BRUSH as i32,
                    );
                    let old_br = SelectObject(mem_dc, null_br);
                    Rectangle(mem_dc, x0, y0, x1, y1);
                    SelectObject(mem_dc, old_br);
                    SelectObject(mem_dc, old_bp);
                    DeleteObject(border_pen);

                    let dim = to_wide(&format!("{w} × {h}"));
                    SetTextColor(mem_dc, 0xF5F4F4 as COLORREF);
                    let ly = if y0 > 24 { y0 - 18 } else { y0 + 8 };
                    TextOutW(mem_dc, x0 + 6, ly, dim.as_ptr(), (dim.len() - 1) as i32);
                }

                BitBlt(hdc, 0, 0, st.vw, st.vh, mem_dc, 0, 0, SRCCOPY);
                SelectObject(mem_dc, old_bmp);
                DeleteObject(mem_bmp);
                DeleteDC(mem_dc);
            }
            EndPaint(hwnd, &ps);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub fn spawn_area_selector(capture_protection: bool) -> mpsc::Receiver<Option<BoardRegion>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || unsafe {
        let (vx, vy, vw, vh) = get_virtual_screen_bounds();
        let hinst: HINSTANCE = GetModuleHandleW(null());
        let cls = to_wide(&format!("ChessXAreaSel_{}", std::process::id()));
        let cursor = LoadCursorW(null_mut(), IDC_CROSS);
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(selector_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: null_mut(),
            hCursor: cursor,
            hbrBackground: null_mut(),
            lpszMenuName: null(),
            lpszClassName: cls.as_ptr(),
        };
        RegisterClassW(&wc);

        let hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            cls.as_ptr(),
            cls.as_ptr(),
            WS_POPUP,
            vx,
            vy,
            vw,
            vh,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        );
        if hwnd.is_null() {
            let _ = tx.send(None);
            return;
        }
        SetLayeredWindowAttributes(hwnd, 0, 68, LWA_ALPHA);
        SetWindowDisplayAffinity(
            hwnd,
            if capture_protection {
                WDA_EXCLUDEFROMCAPTURE
            } else {
                WDA_NONE
            },
        );

        let state = Box::new(SelectorState {
            vx,
            vy,
            vw,
            vh,
            start: None,
            current: None,
            done: false,
            tx,
        });
        let ptr = Box::into_raw(state);
        windows_sys::Win32::UI::WindowsAndMessaging::SetWindowLongPtrW(
            hwnd,
            windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
            ptr as isize,
        );
        ShowWindow(hwnd, SW_SHOWNA);
        SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            vx,
            vy,
            vw,
            vh,
            SWP_NOZORDER & 0,
        );
        SetForegroundWindow(hwnd);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        drop(Box::from_raw(ptr));
    });
    rx
}

// ============================================================================
// 2D Chessboard Renderer (gallery/chesscom_neo PNG sprites + fallback)
// ============================================================================

fn sprite_filename(color: Color, role: Role) -> &'static str {
    match (color, role) {
        (Color::White, Role::King) => "wk.png",
        (Color::White, Role::Queen) => "wq.png",
        (Color::White, Role::Rook) => "wr.png",
        (Color::White, Role::Bishop) => "wb.png",
        (Color::White, Role::Knight) => "wn.png",
        (Color::White, Role::Pawn) => "wp.png",
        (Color::Black, Role::King) => "bk.png",
        (Color::Black, Role::Queen) => "bq.png",
        (Color::Black, Role::Rook) => "br.png",
        (Color::Black, Role::Bishop) => "bb.png",
        (Color::Black, Role::Knight) => "bn.png",
        (Color::Black, Role::Pawn) => "bp.png",
    }
}

fn raw_gallery_sprites() -> &'static HashMap<(Color, Role), RgbaImage> {
    static CACHE: OnceLock<HashMap<(Color, Role), RgbaImage>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = HashMap::new();
        let Some(gdir) = resolve_gallery_dir() else {
            return out;
        };
        let candidates: Vec<PathBuf> = vec![gdir.join("chesscom_neo"), gdir];
        for color in [Color::White, Color::Black] {
            for role in [
                Role::King,
                Role::Queen,
                Role::Rook,
                Role::Bishop,
                Role::Knight,
                Role::Pawn,
            ] {
                let fname = sprite_filename(color, role);
                for dir in &candidates {
                    let p = dir.join(fname);
                    if p.is_file() {
                        if let Ok(im) = image::open(&p) {
                            out.insert((color, role), im.to_rgba8());
                            break;
                        }
                    }
                }
            }
        }
        out
    })
}

fn blend_rgba_onto_rgb(dst: &mut [u8], dw: u32, dh: u32, src: &RgbaImage, ox: i32, oy: i32) {
    let sw = src.width() as i32;
    let sh = src.height() as i32;
    let dw_i = dw as i32;
    let dh_i = dh as i32;
    for sy in 0..sh {
        let dy = oy + sy;
        if dy < 0 || dy >= dh_i {
            continue;
        }
        for sx in 0..sw {
            let dx = ox + sx;
            if dx < 0 || dx >= dw_i {
                continue;
            }
            let sp = src.get_pixel(sx as u32, sy as u32).0;
            let a = sp[3] as u32;
            if a == 0 {
                continue;
            }
            let idx = ((dy * dw_i + dx) * 3) as usize;
            if a == 255 {
                dst[idx] = sp[0];
                dst[idx + 1] = sp[1];
                dst[idx + 2] = sp[2];
            } else {
                let inv = 255 - a;
                dst[idx] = ((sp[0] as u32 * a + dst[idx] as u32 * inv) / 255) as u8;
                dst[idx + 1] = ((sp[1] as u32 * a + dst[idx + 1] as u32 * inv) / 255) as u8;
                dst[idx + 2] = ((sp[2] as u32 * a + dst[idx + 2] as u32 * inv) / 255) as u8;
            }
        }
    }
}

pub fn render_2d_board_rgb(
    pos: &Chess,
    last_mv: Option<&Move>,
    flipped: bool,
    size: u32,
) -> image::RgbImage {
    let s = size.max(80);
    let mut pixmap = Pixmap::new(s, s).unwrap();
    pixmap.fill(SkColor::from_rgba8(18, 20, 26, 255));
    let sq_px = s as f32 / 8.0;
    let checked_king = if pos.is_check() {
        pos.board().king_of(pos.turn())
    } else {
        None
    };

    let light_col = [232, 232, 212, 255];
    let dark_col = [116, 146, 92, 255];
    let hl_light = [244, 242, 130, 255];
    let hl_dark = [182, 198, 66, 255];

    for r in 0..8 {
        for c in 0..8 {
            let file_idx = if flipped { 7 - c } else { c };
            let rank_idx = if flipped { r } else { 7 - r };
            let sq = Square::from_coords(
                shakmaty::File::new(file_idx as u32),
                shakmaty::Rank::new(rank_idx as u32),
            );
            let is_light = (file_idx + rank_idx) % 2 == 1;
            let is_hl = last_mv.map_or(false, |m| {
                m.to() == sq || m.from() == Some(sq)
            });
            let fill = match (is_hl, is_light) {
                (true, true) => hl_light,
                (true, false) => hl_dark,
                (false, true) => light_col,
                (false, false) => dark_col,
            };
            let x0 = (c as f32 * sq_px).round();
            let y0 = (r as f32 * sq_px).round();
            let x1 = ((c + 1) as f32 * sq_px).round();
            let y1 = ((r + 1) as f32 * sq_px).round();
            if let Some(rect) = tiny_skia::Rect::from_ltrb(x0, y0, x1, y1) {
                pixmap.fill_path(
                    &PathBuilder::from_rect(rect),
                    &sk_paint_rgba(fill),
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if checked_king == Some(sq) {
                let pad = (sq_px * 0.04).max(1.0);
                if let Some(rect) =
                    tiny_skia::Rect::from_ltrb(x0 + pad, y0 + pad, x1 - pad, y1 - pad)
                {
                    pixmap.fill_path(
                        &PathBuilder::from_rect(rect),
                        &sk_paint_rgba([215, 58, 54, 130]),
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
            let coord_col = if is_light { dark_col } else { light_col };
            let c_sz = (sq_px * 0.22).max(9.0);
            if c == 0 {
                let rk_txt = format!("{}", rank_idx + 1);
                draw_text_pixmap(&mut pixmap, &rk_txt, x0 + 2.0, y0 + 1.0, c_sz, coord_col);
            }
            if r == 7 {
                let fl_txt = format!("{}", (b'a' + file_idx as u8) as char);
                draw_text_pixmap(&mut pixmap, &fl_txt, x1 - c_sz * 0.75, y1 - c_sz * 1.15, c_sz, coord_col);
            }
        }
    }

    // Convert pixmap premul RGBA -> RGB buffer for fast sprite alpha compositing
    let mut rgb_buf = vec![0u8; (s * s * 3) as usize];
    for (i, px) in pixmap.data().chunks_exact(4).enumerate() {
        rgb_buf[i * 3] = px[0];
        rgb_buf[i * 3 + 1] = px[1];
        rgb_buf[i * 3 + 2] = px[2];
    }

    let sprites = raw_gallery_sprites();
    let piece_px = ((sq_px * 0.88).round() as u32).max(14);
    for (sq, piece) in pos.board().iter() {
        let f = i32::from(sq.file());
        let rk = i32::from(sq.rank());
        let col = if flipped { 7 - f } else { f };
        let row = if flipped { rk } else { 7 - rk };
        let x0 = (col as f32 * sq_px).round() as i32;
        let y0 = (row as f32 * sq_px).round() as i32;
        let x1 = ((col + 1) as f32 * sq_px).round() as i32;
        let y1 = ((row + 1) as f32 * sq_px).round() as i32;

        if let Some(raw_sp) = sprites.get(&(piece.color, piece.role)) {
            let resized = if raw_sp.width() != piece_px || raw_sp.height() != piece_px {
                image::imageops::resize(
                    raw_sp,
                    piece_px,
                    piece_px,
                    image::imageops::FilterType::Lanczos3,
                )
            } else {
                raw_sp.clone()
            };
            let px = x0 + (x1 - x0 - resized.width() as i32) / 2;
            let py = y0 + (y1 - y0 - resized.height() as i32) / 2;
            blend_rgba_onto_rgb(&mut rgb_buf, s, s, &resized, px, py);
        } else {
            // Minimal fallback letter disc if gallery/ is unavailable
            let cx = (x0 + x1) as f32 * 0.5;
            let cy = (y0 + y1) as f32 * 0.5;
            let mut tmp = Pixmap::new(s, s).unwrap();
            let rad = sq_px * 0.34;
            let fill = if piece.color == Color::White {
                [245, 245, 240, 255]
            } else {
                [35, 35, 42, 255]
            };
            let txt_col = if piece.color == Color::White {
                [25, 25, 30, 255]
            } else {
                [240, 240, 245, 255]
            };
            draw_filled_circle(&mut tmp, cx, cy, rad, fill);
            let letter = match piece.role {
                Role::King => "K",
                Role::Queen => "Q",
                Role::Rook => "R",
                Role::Bishop => "B",
                Role::Knight => "N",
                Role::Pawn => "P",
            };
            let psz = sq_px * 0.45;
            let (tw, th) = measure_text_width(letter, psz);
            draw_text_pixmap(&mut tmp, letter, cx - tw * 0.5, cy - th * 0.55, psz, txt_col);
            for (i, px) in tmp.data().chunks_exact(4).enumerate() {
                let a = px[3] as u32;
                if a > 0 {
                    let inv = 255 - a;
                    rgb_buf[i * 3] = ((px[0] as u32 * 255 + rgb_buf[i * 3] as u32 * inv) / 255).min(255) as u8;
                    rgb_buf[i * 3 + 1] = ((px[1] as u32 * 255 + rgb_buf[i * 3 + 1] as u32 * inv) / 255).min(255) as u8;
                    rgb_buf[i * 3 + 2] = ((px[2] as u32 * 255 + rgb_buf[i * 3 + 2] as u32 * inv) / 255).min(255) as u8;
                }
            }
        }
    }

    image::RgbImage::from_raw(s, s, rgb_buf).unwrap()
}

/// Composite premultiplied indicator pixmap onto an RgbImage in-place.
pub fn composite_indicators_onto_rgb(base: &mut image::RgbImage, ind: &Pixmap) {
    if base.width() != ind.width() || base.height() != ind.height() {
        return;
    }
    let dst = base.as_mut();
    for (i, px) in ind.data().chunks_exact(4).enumerate() {
        let a = px[3] as u32;
        if a == 0 {
            continue;
        }
        let inv = 255 - a;
        // ind is premultiplied RGB: out = src_premul + dst * (1 - a)
        dst[i * 3] = (px[0] as u32 + (dst[i * 3] as u32 * inv) / 255).min(255) as u8;
        dst[i * 3 + 1] = (px[1] as u32 + (dst[i * 3 + 1] as u32 * inv) / 255).min(255) as u8;
        dst[i * 3 + 2] = (px[2] as u32 + (dst[i * 3 + 2] as u32 * inv) / 255).min(255) as u8;
    }
}
