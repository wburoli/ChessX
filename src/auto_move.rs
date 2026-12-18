//! Smooth Windows SendInput click-and-drag auto-mover and coordinate mapping for ChessX.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use shakmaty::{Rank, Role, Square};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::POINT;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT,
};
use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;

use crate::config::BoardRegion;
use crate::win32_utils::get_virtual_screen_bounds;

pub fn square_screen_xy(
    sq: Square,
    region: &BoardRegion,
    flipped: bool,
    jitter_frac: f64,
    rng: Option<&mut StdRng>,
) -> (i32, i32) {
    let left = region.left as f64;
    let top = region.top as f64;
    let width = (region.width as f64).max(80.0);
    let height = (region.height as f64).max(80.0);

    let file_idx = i32::from(sq.file());
    let rank_idx = i32::from(sq.rank());
    let col = if flipped { 7 - file_idx } else { file_idx } as f64;
    let row = if flipped { rank_idx } else { 7 - rank_idx } as f64;

    let sq_w = width / 8.0;
    let sq_h = height / 8.0;

    let mut fx = 0.5;
    let mut fy = 0.5;
    let jf = jitter_frac.clamp(0.0, 0.24);
    if jf > 0.0 {
        if let Some(r) = rng {
            fx = (0.5 + r.gen_range(-jf..=jf)).clamp(0.25, 0.75);
            fy = (0.5 + r.gen_range(-jf..=jf)).clamp(0.25, 0.75);
        }
    }

    let x = (left + (col + fx) * sq_w).round() as i32;
    let y = (top + (row + fy) * sq_h).round() as i32;
    (x, y)
}

pub fn build_smooth_drag_path(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    duration_ms: i32,
    curved: bool,
    rng: Option<&mut StdRng>,
) -> Vec<(i32, i32, f64)> {
    let dur_s = (duration_ms as f64 / 1000.0).max(0.06);
    let steps = ((duration_ms as f64 / 12.0).round() as usize).clamp(12, 120);
    let step_dt = dur_s / (steps as f64);

    let dx = (x1 - x0) as f64;
    let dy = (y1 - y0) as f64;
    let dist = dx.hypot(dy);

    let mut cx = 0.5 * (x0 + x1) as f64;
    let mut cy = 0.5 * (y0 + y1) as f64;
    if curved && dist >= 24.0 {
        if let Some(r) = rng {
            let ux = dx / dist;
            let uy = dy / dist;
            let px = -uy;
            let py = ux;
            let sign = if r.gen::<f64>() < 0.5 { 1.0 } else { -1.0 };
            let arc_mag = (dist * r.gen_range(0.05..=0.14)).min(36.0) * sign;
            cx += px * arc_mag;
            cy += py * arc_mag;
        }
    }

    let mut pts = Vec::with_capacity(steps);
    for idx in 1..=steps {
        let u = (idx as f64) / (steps as f64);
        let (px_i, py_i) = if idx == steps {
            (x1, y1)
        } else {
            let t = u * u * (3.0 - 2.0 * u);
            let omt = 1.0 - t;
            let bx = (omt * omt) * (x0 as f64) + 2.0 * omt * t * cx + (t * t) * (x1 as f64);
            let by = (omt * omt) * (y0 as f64) + 2.0 * omt * t * cy + (t * t) * (y1 as f64);
            (bx.round() as i32, by.round() as i32)
        };
        pts.push((px_i, py_i, step_dt));
    }
    pts
}

fn get_cursor_pos() -> Option<(i32, i32)> {
    let mut pt = POINT { x: 0, y: 0 };
    unsafe {
        if GetCursorPos(&mut pt) != 0 {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
}

fn send_mouse_input(dx: i32, dy: i32, flags: u32) {
    let inp = INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    unsafe {
        SendInput(1, &inp, std::mem::size_of::<INPUT>() as i32);
    }
}

fn move_cursor_abs(x: i32, y: i32) {
    let (vx, vy, vw, vh) = get_virtual_screen_bounds();
    let nx = (((x - vx) as f64 * 65535.0) / ((vw - 1).max(1) as f64))
        .round()
        .clamp(0.0, 65535.0) as i32;
    let ny = (((y - vy) as f64 * 65535.0) / ((vh - 1).max(1) as f64))
        .round()
        .clamp(0.0, 65535.0) as i32;
    send_mouse_input(
        nx,
        ny,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    );
}

fn mouse_left_down() {
    send_mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN);
}

fn mouse_left_up() {
    send_mouse_input(0, 0, MOUSEEVENTF_LEFTUP);
}

pub fn parse_uci_squares(uci: &str) -> Option<(Square, Square, Option<Role>)> {
    let b = uci.trim().as_bytes();
    if b.len() < 4 {
        return None;
    }
    let from = Square::from_ascii(&b[0..2]).ok()?;
    let to = Square::from_ascii(&b[2..4]).ok()?;
    let promo = if b.len() >= 5 {
        match b[4] as char {
            'q' | 'Q' => Some(Role::Queen),
            'n' | 'N' => Some(Role::Knight),
            'r' | 'R' => Some(Role::Rook),
            'b' | 'B' => Some(Role::Bishop),
            _ => None,
        }
    } else {
        None
    };
    Some((from, to, promo))
}

pub struct AutoMover {
    busy: Arc<Mutex<bool>>,
    abort_flag: Arc<AtomicBool>,
}

impl Default for AutoMover {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoMover {
    pub fn new() -> Self {
        Self {
            busy: Arc::new(Mutex::new(false)),
            abort_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_busy(&self) -> bool {
        *self.busy.lock().unwrap()
    }

    pub fn abort(&self) {
        self.abort_flag.store(true, Ordering::SeqCst);
    }

    fn sleep_abortable(abort_flag: &AtomicBool, seconds: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(seconds.max(0.0));
        while !abort_flag.load(Ordering::Relaxed) {
            let now = Instant::now();
            if now >= deadline {
                return true;
            }
            let rem = deadline - now;
            std::thread::sleep(rem.min(Duration::from_millis(15)));
        }
        false
    }

    fn glide_to(
        abort_flag: &AtomicBool,
        start_xy: (i32, i32),
        end_xy: (i32, i32),
        duration_ms: i32,
        curved: bool,
        abort_on_mouse_move: bool,
        rng: &mut StdRng,
    ) -> bool {
        let path = build_smooth_drag_path(
            start_xy.0,
            start_xy.1,
            end_xy.0,
            end_xy.1,
            duration_ms,
            curved,
            Some(rng),
        );
        let mut prev_expected = start_xy;
        for (px, py, dt) in path {
            if abort_flag.load(Ordering::Relaxed) {
                return false;
            }
            if abort_on_mouse_move {
                if let Some(cur) = get_cursor_pos() {
                    let dist = ((cur.0 - prev_expected.0) as f64)
                        .hypot((cur.1 - prev_expected.1) as f64);
                    if dist > 45.0 {
                        return false;
                    }
                }
            }
            move_cursor_abs(px, py);
            prev_expected = (px, py);
            if !Self::sleep_abortable(abort_flag, dt) {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn drag_move_async<F>(
        &self,
        move_uci: &str,
        region: BoardRegion,
        flipped: bool,
        drag_duration_ms: i32,
        human_jitter: bool,
        abort_on_mouse_move: bool,
        on_done: F,
    ) -> bool
    where
        F: FnOnce(bool, String) + Send + 'static,
    {
        let Some((from_sq, to_sq, promo)) = parse_uci_squares(move_uci) else {
            on_done(false, "invalid move".to_string());
            return false;
        };

        {
            let mut b = self.busy.lock().unwrap();
            if *b {
                return false;
            }
            *b = true;
        }
        self.abort_flag.store(false, Ordering::SeqCst);

        let busy_arc = self.busy.clone();
        let abort_arc = self.abort_flag.clone();
        let move_str = move_uci.to_string();

        std::thread::spawn(move || {
            let mut pressed = false;
            let mut ok = false;
            let mut status_msg = "aborted".to_string();

            let mut run = || {
                let mut rng = StdRng::from_entropy();
                let jitter = if human_jitter { 0.14 } else { 0.0 };
                let (x0, y0) = square_screen_xy(from_sq, &region, flipped, jitter, Some(&mut rng));
                let (x1, y1) = square_screen_xy(to_sq, &region, flipped, jitter, Some(&mut rng));

                let cur0 = get_cursor_pos().unwrap_or((x0, y0));
                if ((cur0.0 - x0) as f64).hypot((cur0.1 - y0) as f64) > 4.0 {
                    let approach_ms = if human_jitter {
                        rng.gen_range(100..=160)
                    } else {
                        110
                    };
                    if !Self::glide_to(
                        &abort_arc,
                        cur0,
                        (x0, y0),
                        approach_ms,
                        human_jitter,
                        abort_on_mouse_move,
                        &mut rng,
                    ) {
                        status_msg = "aborted (cursor moved)".to_string();
                        return;
                    }
                } else {
                    move_cursor_abs(x0, y0);
                }

                if !Self::sleep_abortable(&abort_arc, 0.035) {
                    return;
                }

                mouse_left_down();
                pressed = true;
                if !Self::sleep_abortable(&abort_arc, 0.045) {
                    return;
                }

                if !Self::glide_to(
                    &abort_arc,
                    (x0, y0),
                    (x1, y1),
                    drag_duration_ms,
                    human_jitter,
                    abort_on_mouse_move,
                    &mut rng,
                ) {
                    status_msg = "aborted (mouse interfered)".to_string();
                    return;
                }

                if !Self::sleep_abortable(&abort_arc, 0.040) {
                    return;
                }
                mouse_left_up();
                pressed = false;

                if let Some(pr) = promo {
                    if !abort_arc.load(Ordering::Relaxed) && Self::sleep_abortable(&abort_arc, 0.19) {
                        let idx = match pr {
                            Role::Queen => 0,
                            Role::Knight => 1,
                            Role::Rook => 2,
                            Role::Bishop => 3,
                            _ => 0,
                        } as f64;
                        let sq_h = (region.height as f64).max(80.0) / 8.0;
                        let to_rank = to_sq.rank();
                        let visual_top = (to_rank == Rank::Eighth && !flipped)
                            || (to_rank == Rank::First && flipped);
                        let py = (y1 as f64) + if visual_top { idx * sq_h } else { -idx * sq_h };
                        move_cursor_abs(x1, py.round() as i32);
                        if Self::sleep_abortable(&abort_arc, 0.04) {
                            mouse_left_down();
                            pressed = true;
                            Self::sleep_abortable(&abort_arc, 0.03);
                            mouse_left_up();
                            pressed = false;
                        }
                    }
                }

                ok = true;
                status_msg = format!("auto-moved {move_str}");
            };

            run();

            if pressed {
                mouse_left_up();
            }
            *busy_arc.lock().unwrap() = false;
            on_done(ok, status_msg);
        });

        true
    }
}
