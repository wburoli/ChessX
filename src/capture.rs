//! High-speed Win32 screen region & target window capture (PrintWindow + BitBlt fallback) returning image::RgbImage.

use image::RgbImage;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
    GetDIBits, GetWindowDC, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
    CAPTUREBLT, DIB_RGB_COLORS, SRCCOPY,
};
use windows_sys::Win32::Storage::Xps::PrintWindow;

use crate::win32_utils::{get_window_rect, is_rect_occluded_above_hwnd};

const PW_RENDERFULLCONTENT: u32 = 2;

unsafe fn extract_bgra_to_rgb_image(
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    hbmp: windows_sys::Win32::Graphics::Gdi::HBITMAP,
    w: i32,
    h: i32,
) -> Option<RgbImage> {
    let mut bmi: BITMAPINFO = std::mem::zeroed();
    bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h; // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    let byte_len = (w as usize) * (h as usize) * 4;
    let mut bgra = vec![0u8; byte_len];
    let lines = GetDIBits(
        hdc,
        hbmp,
        0,
        h as u32,
        bgra.as_mut_ptr() as *mut _,
        &mut bmi,
        DIB_RGB_COLORS,
    );
    if lines == 0 {
        return None;
    }

    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for px in bgra.chunks_exact(4) {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    RgbImage::from_raw(w as u32, h as u32, rgb)
}

pub fn capture_board_rgb(left: i32, top: i32, width: i32, height: i32) -> Option<RgbImage> {
    let w = width.max(80);
    let h = height.max(80);
    unsafe {
        let hdc_screen = GetDC(null_mut());
        if hdc_screen.is_null() {
            return None;
        }
        let hdc_mem = CreateCompatibleDC(hdc_screen);
        let hbmp = CreateCompatibleBitmap(hdc_screen, w, h);
        if hdc_mem.is_null() || hbmp.is_null() {
            if !hbmp.is_null() {
                DeleteObject(hbmp);
            }
            if !hdc_mem.is_null() {
                DeleteDC(hdc_mem);
            }
            ReleaseDC(null_mut(), hdc_screen);
            return None;
        }
        let old = SelectObject(hdc_mem, hbmp);
        let ok = BitBlt(
            hdc_mem,
            0,
            0,
            w,
            h,
            hdc_screen,
            left,
            top,
            SRCCOPY | CAPTUREBLT,
        );
        let img = if ok != 0 {
            extract_bgra_to_rgb_image(hdc_mem, hbmp, w, h)
        } else {
            None
        };
        SelectObject(hdc_mem, old);
        DeleteObject(hbmp);
        DeleteDC(hdc_mem);
        ReleaseDC(null_mut(), hdc_screen);
        img
    }
}

fn image_has_signal(img: &RgbImage) -> bool {
    img.as_raw().iter().any(|&b| b > 0)
}

pub fn capture_window_rgb(hwnd: isize, exclude_hwnds: &[isize]) -> Option<RgbImage> {
    if hwnd == 0 {
        return None;
    }
    let (wl, wt, w, h) = get_window_rect(hwnd)?;
    if w < 80 || h < 80 {
        return None;
    }

    let mut rgb: Option<RgbImage> = unsafe {
        let hwnd_dc = GetWindowDC(hwnd as HWND);
        if hwnd_dc.is_null() {
            None
        } else {
            let save_dc = CreateCompatibleDC(hwnd_dc);
            let hbmp = CreateCompatibleBitmap(hwnd_dc, w, h);
            let res = if !save_dc.is_null() && !hbmp.is_null() {
                let old = SelectObject(save_dc, hbmp);
                let mut ok = PrintWindow(hwnd as HWND, save_dc, PW_RENDERFULLCONTENT);
                if ok == 0 {
                    ok = PrintWindow(hwnd as HWND, save_dc, 0);
                }
                let out = if ok != 0 {
                    extract_bgra_to_rgb_image(save_dc, hbmp, w, h)
                } else {
                    None
                };
                SelectObject(save_dc, old);
                out
            } else {
                None
            };
            if !hbmp.is_null() {
                DeleteObject(hbmp);
            }
            if !save_dc.is_null() {
                DeleteDC(save_dc);
            }
            ReleaseDC(hwnd as HWND, hwnd_dc);
            res
        }
    };

    if let Some(ref im) = rgb {
        if image_has_signal(im) {
            return rgb;
        }
    }
    if !is_rect_occluded_above_hwnd(hwnd, (wl, wt, w, h), exclude_hwnds) {
        if let Some(fb) = capture_board_rgb(wl, wt, w, h) {
            if image_has_signal(&fb) {
                return Some(fb);
            }
        }
    }
    rgb.take()
}

pub fn capture_board_from_window(
    hwnd: isize,
    rel_left: i32,
    rel_top: i32,
    width: i32,
    height: i32,
    exclude_hwnds: &[isize],
) -> Option<RgbImage> {
    let (wl, wt, ww, wh) = get_window_rect(hwnd)?;
    let x0 = rel_left.clamp(0, ww - 1);
    let y0 = rel_top.clamp(0, wh - 1);
    let x1 = (x0 + width.max(80)).clamp(x0 + 1, ww);
    let y1 = (y0 + height.max(80)).clamp(y0 + 1, wh);
    if x1 - x0 < 80 || y1 - y0 < 80 {
        return None;
    }

    if let Some(win_rgb) = capture_window_rgb(hwnd, exclude_hwnds) {
        let ww_img = win_rgb.width() as i32;
        let wh_img = win_rgb.height() as i32;
        let cx0 = x0.clamp(0, ww_img - 1);
        let cy0 = y0.clamp(0, wh_img - 1);
        let cx1 = x1.clamp(cx0 + 1, ww_img);
        let cy1 = y1.clamp(cy0 + 1, wh_img);
        let cw = (cx1 - cx0) as u32;
        let ch = (cy1 - cy0) as u32;
        if cw >= 80 && ch >= 80 {
            let crop = image::imageops::crop_imm(&win_rgb, cx0 as u32, cy0 as u32, cw, ch).to_image();
            if image_has_signal(&crop) {
                return Some(crop);
            }
        }
    }

    let sub_rect = (wl + x0, wt + y0, x1 - x0, y1 - y0);
    if !is_rect_occluded_above_hwnd(hwnd, sub_rect, exclude_hwnds) {
        return capture_board_rgb(sub_rect.0, sub_rect.1, sub_rect.2, sub_rect.3);
    }
    None
}
