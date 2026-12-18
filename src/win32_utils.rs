//! Windows DWM styling, WDA capture exclusion, window enumeration, DPI/timer, mutex, clipboard, and tray icon.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT,
    POINT, RECT, WPARAM,
};
use windows_sys::Win32::Graphics::Dwm::{
    DwmGetWindowAttribute, DwmSetWindowAttribute, DWMWA_CLOAKED,
    DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows_sys::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
use windows_sys::Win32::System::Threading::{
    CreateMutexW, OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows_sys::Win32::UI::Shell::{
    SHGetFolderPathW, Shell_NotifyIconW, CSIDL_PERSONAL, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD,
    NIM_DELETE, NOTIFYICONDATAW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu,
    DispatchMessageW, GetAncestor, GetCursorPos, GetForegroundWindow, GetMessageW,
    GetSystemMetrics, GetTopWindow, GetWindow, GetWindowLongW, GetWindowRect, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, LoadIconW, LoadImageW,
    PostMessageW, PostQuitMessage, RegisterClassW, SetForegroundWindow, SetProcessDPIAware,
    SetWindowDisplayAffinity, SetWindowLongW, SetWindowPos, SetWindowTextW, ShowWindow,
    TrackPopupMenu, TranslateMessage, GA_ROOT, GWL_EXSTYLE, GW_HWNDNEXT, GW_HWNDPREV,
    IDI_APPLICATION, IMAGE_ICON, LR_LOADFROMFILE, MF_SEPARATOR, MF_STRING, MSG, SM_CXSCREEN,
    SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    SWP_NOACTIVATE, SWP_NOZORDER, SW_HIDE, SW_SHOW, TPM_LEFTALIGN, WDA_EXCLUDEFROMCAPTURE,
    WDA_MONITOR, WDA_NONE, WM_CLOSE, WM_COMMAND, WM_DESTROY, WM_LBUTTONDBLCLK, WM_NULL,
    WM_RBUTTONUP, WM_USER, WNDCLASSW, WS_EX_LAYERED, WS_EX_TRANSPARENT,
};

use crate::config::get_app_dirs;
use crate::constants::APP_MUTEX_NAME;

pub fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub fn init_windows_environment() {
    unsafe {
        let ok = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        if ok == 0 {
            SetProcessDPIAware();
        }
        timeBeginPeriod(1);
    }
}

pub fn end_windows_environment() {
    unsafe {
        timeEndPeriod(1);
    }
}

pub struct InstanceMutex {
    handle: HANDLE,
}

unsafe impl Send for InstanceMutex {}
unsafe impl Sync for InstanceMutex {}

impl Drop for InstanceMutex {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

pub fn acquire_single_instance_mutex() -> (Option<InstanceMutex>, bool) {
    let name = to_wide(APP_MUTEX_NAME);
    unsafe {
        let h = CreateMutexW(null(), 0, name.as_ptr());
        let already = GetLastError() == ERROR_ALREADY_EXISTS;
        if h.is_null() {
            (None, false)
        } else {
            (Some(InstanceMutex { handle: h }), already)
        }
    }
}

pub fn get_documents_dir_win32() -> Option<PathBuf> {
    let mut buf = [0u16; 260];
    unsafe {
        if SHGetFolderPathW(null_mut(), CSIDL_PERSONAL as i32, null_mut(), 0, buf.as_mut_ptr()) == 0
        {
            let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let s = String::from_utf16_lossy(&buf[..len]);
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }
    None
}

pub fn get_root_hwnd(hwnd: isize) -> isize {
    if hwnd == 0 {
        return 0;
    }
    unsafe {
        let root = GetAncestor(hwnd as HWND, GA_ROOT);
        if root.is_null() {
            hwnd
        } else {
            root as isize
        }
    }
}

pub fn get_foreground_hwnd() -> isize {
    unsafe { GetForegroundWindow() as isize }
}

pub fn apply_capture_protection(hwnd: isize, enabled: bool) -> bool {
    if hwnd == 0 {
        return false;
    }
    let root = get_root_hwnd(hwnd) as HWND;
    unsafe {
        if !enabled {
            return SetWindowDisplayAffinity(root, WDA_NONE) != 0;
        }
        if SetWindowDisplayAffinity(root, WDA_EXCLUDEFROMCAPTURE) == 0 {
            return SetWindowDisplayAffinity(root, WDA_MONITOR) != 0;
        }
        true
    }
}

pub fn apply_dark_titlebar(hwnd: isize) {
    if hwnd == 0 {
        return;
    }
    let root = get_root_hwnd(hwnd) as HWND;
    unsafe {
        let dark: i32 = 1;
        let hr = DwmSetWindowAttribute(
            root,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            &dark as *const i32 as *const _,
            std::mem::size_of::<i32>() as u32,
        );
        if hr != 0 {
            DwmSetWindowAttribute(
                root,
                19, // DWMWA_USE_IMMERSIVE_DARK_MODE_OLD
                &dark as *const i32 as *const _,
                std::mem::size_of::<i32>() as u32,
            );
        }
        let corner: i32 = DWMWCP_ROUND;
        DwmSetWindowAttribute(
            root,
            DWMWA_WINDOW_CORNER_PREFERENCE as u32,
            &corner as *const i32 as *const _,
            std::mem::size_of::<i32>() as u32,
        );
    }
}

pub fn set_window_opacity(hwnd: isize, opacity: f32) {
    if hwnd == 0 {
        return;
    }
    let root = get_root_hwnd(hwnd) as HWND;
    let alpha = (opacity.clamp(0.35, 1.0) * 255.0).round() as u8;
    unsafe {
        let style = GetWindowLongW(root, GWL_EXSTYLE);
        if alpha < 255 {
            if (style & WS_EX_LAYERED as i32) == 0 {
                SetWindowLongW(root, GWL_EXSTYLE, style | WS_EX_LAYERED as i32);
            }
            windows_sys::Win32::UI::WindowsAndMessaging::SetLayeredWindowAttributes(
                root,
                0,
                alpha,
                windows_sys::Win32::UI::WindowsAndMessaging::LWA_ALPHA,
            );
        } else if (style & WS_EX_LAYERED as i32) != 0 {
            SetWindowLongW(root, GWL_EXSTYLE, style & !(WS_EX_LAYERED as i32));
        }
    }
}

pub fn set_window_title_win32(hwnd: isize, title: &str) {
    if hwnd == 0 {
        return;
    }
    let w = to_wide(title);
    unsafe {
        SetWindowTextW(get_root_hwnd(hwnd) as HWND, w.as_ptr());
    }
}

pub fn show_hide_window_win32(hwnd: isize, show: bool) {
    if hwnd == 0 {
        return;
    }
    let root = get_root_hwnd(hwnd) as HWND;
    unsafe {
        ShowWindow(root, if show { SW_SHOW } else { SW_HIDE });
        if show {
            SetForegroundWindow(root);
        }
    }
}

pub fn position_window_rect(hwnd: isize, x: i32, y: i32, w: i32, h: i32) -> bool {
    if hwnd == 0 {
        return false;
    }
    unsafe {
        SetWindowPos(
            hwnd as HWND,
            null_mut(),
            x,
            y,
            w.max(1),
            h.max(1),
            SWP_NOZORDER | SWP_NOACTIVATE,
        ) != 0
    }
}

pub fn get_virtual_screen_bounds() -> (i32, i32, i32, i32) {
    unsafe {
        let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        (vx, vy, vw.max(1), vh.max(1))
    }
}

pub fn get_primary_screen_size() -> (i32, i32) {
    unsafe {
        (
            GetSystemMetrics(SM_CXSCREEN).max(1),
            GetSystemMetrics(SM_CYSCREEN).max(1),
        )
    }
}

pub fn set_clipboard_text(text: &str) -> bool {
    let w = to_wide(text);
    let byte_len = w.len() * std::mem::size_of::<u16>();
    unsafe {
        if OpenClipboard(null_mut()) == 0 {
            return false;
        }
        EmptyClipboard();
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            CloseClipboard();
            return false;
        }
        let ptr = GlobalLock(hmem) as *mut u16;
        if !ptr.is_null() {
            std::ptr::copy_nonoverlapping(w.as_ptr(), ptr, w.len());
            GlobalUnlock(hmem);
            SetClipboardData(13 /* CF_UNICODETEXT */, hmem as HANDLE);
        }
        CloseClipboard();
        true
    }
}

pub fn clear_clipboard() {
    unsafe {
        if OpenClipboard(null_mut()) != 0 {
            EmptyClipboard();
            CloseClipboard();
        }
    }
}

pub fn open_folder_explorer(folder: &Path) {
    let mut path_str = folder.to_string_lossy().to_string();
    if path_str.is_empty() {
        path_str = ".".to_string();
    }
    let _ = std::process::Command::new("explorer.exe")
        .arg(&path_str)
        .spawn();
}

pub fn is_window_usable(hwnd: isize) -> bool {
    if hwnd == 0 {
        return false;
    }
    let h = hwnd as HWND;
    unsafe {
        if IsWindow(h) == 0 || IsWindowVisible(h) == 0 || IsIconic(h) != 0 {
            return false;
        }
        let mut cloaked: i32 = 0;
        let _ = DwmGetWindowAttribute(
            h,
            DWMWA_CLOAKED as u32,
            &mut cloaked as *mut i32 as *mut _,
            std::mem::size_of::<i32>() as u32,
        );
        cloaked == 0
    }
}

pub fn get_window_rect(hwnd: isize) -> Option<(i32, i32, i32, i32)> {
    if !is_window_usable(hwnd) {
        return None;
    }
    let mut r = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    unsafe {
        if GetWindowRect(hwnd as HWND, &mut r) == 0 {
            return None;
        }
    }
    let w = r.right - r.left;
    let h = r.bottom - r.top;
    if w < 120 || h < 120 {
        return None;
    }
    Some((r.left, r.top, w, h))
}

pub fn get_hwnd_process_name(hwnd: isize) -> String {
    if hwnd == 0 {
        return String::new();
    }
    unsafe {
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd as HWND, &mut pid);
        if pid == 0 {
            return String::new();
        }
        let h_proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h_proc.is_null() {
            return String::new();
        }
        let mut buf = [0u16; 512];
        let mut sz: u32 = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h_proc, 0, buf.as_mut_ptr(), &mut sz);
        CloseHandle(h_proc);
        if ok != 0 && sz > 0 {
            let full = String::from_utf16_lossy(&buf[..sz as usize]);
            return Path::new(&full)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
        }
    }
    String::new()
}

pub fn get_window_text_string(hwnd: isize) -> String {
    if hwnd == 0 {
        return String::new();
    }
    let mut buf = [0u16; 512];
    unsafe {
        let len = GetWindowTextW(hwnd as HWND, buf.as_mut_ptr(), buf.len() as i32);
        if len > 0 {
            String::from_utf16_lossy(&buf[..len as usize])
                .trim()
                .to_string()
        } else {
            String::new()
        }
    }
}

pub fn is_rect_occluded_above_hwnd(
    hwnd: isize,
    rect: (i32, i32, i32, i32),
    exclude_hwnds: &[isize],
) -> bool {
    if hwnd == 0 {
        return false;
    }
    let (rl, rt, rw, rh) = rect;
    if rw <= 0 || rh <= 0 {
        return false;
    }
    let rr = rl + rw;
    let rb = rt + rh;
    let total_area = (rw as f64) * (rh as f64);
    let my_pid = std::process::id();

    unsafe {
        let mut cur = GetWindow(hwnd as HWND, GW_HWNDPREV);
        while !cur.is_null() {
            let cur_id = cur as isize;
            if cur_id != hwnd && !exclude_hwnds.contains(&cur_id) && is_window_usable(cur_id) {
                let mut pid: u32 = 0;
                GetWindowThreadProcessId(cur, &mut pid);
                let ex_style = GetWindowLongW(cur, GWL_EXSTYLE) as u32;
                if pid != my_pid && (ex_style & WS_EX_TRANSPARENT) == 0 {
                    if let Some((wl, wt, ww, wh)) = get_window_rect(cur_id) {
                        let ix0 = rl.max(wl);
                        let iy0 = rt.max(wt);
                        let ix1 = rr.min(wl + ww);
                        let iy1 = rb.min(wt + wh);
                        if ix1 > ix0 && iy1 > iy0 {
                            let area = ((ix1 - ix0) as f64) * ((iy1 - iy0) as f64);
                            if area / total_area >= 0.35 {
                                return true;
                            }
                        }
                    }
                }
            }
            cur = GetWindow(cur, GW_HWNDPREV);
        }
    }
    false
}

#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub exe: String,
    pub title: String,
    pub rect: (i32, i32, i32, i32),
    pub label: String,
}

pub fn list_visible_windows(exclude_hwnd: isize) -> Vec<WindowInfo> {
    let mut out = Vec::new();
    let skip_titles = [
        "Program Manager",
        "Windows Input Experience",
        "Settings",
        "Microsoft Text Input Application",
    ];
    unsafe {
        let mut hwnd = GetTopWindow(null_mut());
        while !hwnd.is_null() {
            let hid = hwnd as isize;
            if hid != exclude_hwnd && is_window_usable(hid) {
                let title = get_window_text_string(hid);
                if !title.is_empty() && !skip_titles.contains(&title.as_str()) {
                    if let Some(rect) = get_window_rect(hid) {
                        if rect.2 >= 220 && rect.3 >= 220 {
                            let exe = get_hwnd_process_name(hid);
                            let short_t = if title.chars().count() <= 44 {
                                title.clone()
                            } else {
                                let p: String = title.chars().take(41).collect();
                                format!("{p}...")
                            };
                            let label = if exe.is_empty() {
                                short_t
                            } else {
                                format!("[{exe}] {short_t}")
                            };
                            out.push(WindowInfo {
                                hwnd: hid,
                                exe,
                                title,
                                rect,
                                label,
                            });
                        }
                    }
                }
            }
            hwnd = GetWindow(hwnd, GW_HWNDNEXT);
        }
    }
    out
}

const PLATFORM_ANCHORS: &[&str] = &[
    "chess.com",
    "lichess",
    "chess24",
    "chesstempo",
    "chesskid",
    "chessable",
    "aimchess",
    "playchess",
    "chessbase",
    "arena",
    "lucas chess",
    "pychess",
    "en croissant",
    "nibbler",
    "cutechess",
    "scid",
    "fritz",
    "shredder",
    "chessmaster",
    "nextchessmove",
    "playok",
    "icc",
    "chessclub",
    "hiarcs",
    "tarrasch",
    "winboard",
    "xboard",
    "worldchess",
    "immortal.game",
    "chess.gg",
    "sparkchess",
    "gameknot",
    "redhotpawn",
    "chess.org",
    "ficgs",
    "freechess",
    "babaschess",
];

pub fn window_matches(win_exe: &str, win_title: &str, target_exe: &str, target_title: &str) -> bool {
    let te = target_exe.trim().to_ascii_lowercase();
    let we = win_exe.trim().to_ascii_lowercase();
    if !te.is_empty() && we != te {
        return false;
    }
    let tt = target_title.trim().to_ascii_lowercase();
    let wt = win_title.trim().to_ascii_lowercase();
    if tt.is_empty() {
        return !te.is_empty() && we == te;
    }
    if wt == tt || (tt.len() >= 6 && wt.contains(&tt)) || (wt.len() >= 6 && tt.contains(&wt)) {
        return true;
    }
    for anchor in PLATFORM_ANCHORS {
        if tt.contains(anchor) && wt.contains(anchor) {
            return true;
        }
    }
    false
}

pub fn resolve_allowed_window(
    enabled: bool,
    target_exe: &str,
    target_title: &str,
    cached_hwnd: isize,
    exclude_hwnd: isize,
) -> Option<WindowInfo> {
    if !enabled {
        return None;
    }
    if target_exe.trim().is_empty() && target_title.trim().is_empty() {
        return None;
    }
    if cached_hwnd != 0 && cached_hwnd != exclude_hwnd && is_window_usable(cached_hwnd) {
        let title = get_window_text_string(cached_hwnd);
        let exe = get_hwnd_process_name(cached_hwnd);
        if let Some(rect) = get_window_rect(cached_hwnd) {
            if !title.is_empty() && window_matches(&exe, &title, target_exe, target_title) {
                return Some(WindowInfo {
                    hwnd: cached_hwnd,
                    exe,
                    title,
                    rect,
                    label: String::new(),
                });
            }
        }
    }
    for win in list_visible_windows(exclude_hwnd) {
        if window_matches(&win.exe, &win.title, target_exe, target_title) {
            return Some(win);
        }
    }
    None
}

pub fn resolve_resource_path(relative_parts: &[&str]) -> Option<PathBuf> {
    for dir in get_app_dirs() {
        let mut p = dir;
        for part in relative_parts {
            p.push(part);
        }
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn resolve_app_icon_path() -> Option<PathBuf> {
    resolve_resource_path(&["assets", "chessx.ico"])
}

pub fn resolve_stockfish_path(override_path: &str) -> Option<PathBuf> {
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = "stockfish-windows-x86-64-universal.exe";
    let candidates = [
        vec![exe_name],
        vec!["engines", "stockfish", exe_name],
        vec!["stockfish", exe_name],
    ];
    for dir in get_app_dirs() {
        for rel in &candidates {
            let mut p = dir.clone();
            for part in rel {
                p.push(part);
            }
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for abs in [] as [&str; 0] {
        let p = PathBuf::from(abs);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn resolve_gallery_dir() -> Option<PathBuf> {
    for dir in get_app_dirs() {
        let g = dir.join("gallery");
        if g.is_dir() {
            return Some(g);
        }
    }
    None
}

#[derive(Clone, Copy, Debug)]
pub enum TrayCommand {
    ToggleWindow,
    ToggleOverlay,
    HideAll,
    PanicExit,
    Quit,
}

const WM_TRAY: u32 = WM_USER + 20;
const CMD_SHOW: usize = 1001;
const CMD_OVERLAY: usize = 1002;
const CMD_HIDE_ALL: usize = 1003;
const CMD_PANIC: usize = 1004;
const CMD_QUIT: usize = 1005;

struct TrayContext {
    tx: Sender<TrayCommand>,
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = windows_sys::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(
        hwnd,
        windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
    ) as *const TrayContext;

    match msg {
        WM_TRAY => {
            let ev = lparam as u32;
            if ev == WM_LBUTTONDBLCLK {
                if !ptr.is_null() {
                    let _ = (*ptr).tx.send(TrayCommand::ToggleWindow);
                }
            } else if ev == WM_RBUTTONUP {
                let menu = CreatePopupMenu();
                if !menu.is_null() {
                    let s1 = to_wide("Show / Hide Window");
                    let s2 = to_wide("Toggle Board Overlay");
                    let s3 = to_wide("Hide All");
                    let s4 = to_wide("Panic Exit (F8)");
                    let s5 = to_wide("Quit");
                    AppendMenuW(menu, MF_STRING, CMD_SHOW, s1.as_ptr());
                    AppendMenuW(menu, MF_STRING, CMD_OVERLAY, s2.as_ptr());
                    AppendMenuW(menu, MF_STRING, CMD_HIDE_ALL, s3.as_ptr());
                    AppendMenuW(menu, MF_STRING, CMD_PANIC, s4.as_ptr());
                    AppendMenuW(menu, MF_SEPARATOR, 0, null());
                    AppendMenuW(menu, MF_STRING, CMD_QUIT, s5.as_ptr());
                    let mut pt = POINT { x: 0, y: 0 };
                    GetCursorPos(&mut pt);
                    SetForegroundWindow(hwnd);
                    TrackPopupMenu(menu, TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd, null());
                    PostMessageW(hwnd, WM_NULL, 0, 0);
                    DestroyMenu(menu);
                }
            }
            0
        }
        WM_COMMAND => {
            let cmd = wparam & 0xFFFF;
            if !ptr.is_null() {
                match cmd {
                    CMD_SHOW => {
                        let _ = (*ptr).tx.send(TrayCommand::ToggleWindow);
                    }
                    CMD_OVERLAY => {
                        let _ = (*ptr).tx.send(TrayCommand::ToggleOverlay);
                    }
                    CMD_HIDE_ALL => {
                        let _ = (*ptr).tx.send(TrayCommand::HideAll);
                    }
                    CMD_PANIC => {
                        let _ = (*ptr).tx.send(TrayCommand::PanicExit);
                    }
                    CMD_QUIT => {
                        let _ = (*ptr).tx.send(TrayCommand::Quit);
                    }
                    _ => {}
                }
            }
            0
        }
        WM_CLOSE => {
            windows_sys::Win32::UI::WindowsAndMessaging::DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub struct TrayIcon {
    hwnd: Arc<Mutex<isize>>,
    stopped: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TrayIcon {
    pub fn start(tooltip: &str, tx: Sender<TrayCommand>) -> Self {
        let hwnd_arc = Arc::new(Mutex::new(0isize));
        let stopped = Arc::new(AtomicBool::new(false));
        let hwnd_c = hwnd_arc.clone();
        let stopped_c = stopped.clone();
        let tip = tooltip.to_string();
        let icon_path = resolve_app_icon_path();

        let thread = std::thread::spawn(move || unsafe {
            let hinst: HINSTANCE = GetModuleHandleW(null());
            let cls_name = to_wide(&format!("ChessXTray_{}", std::process::id()));
            let wc = WNDCLASSW {
                style: 0,
                lpfnWndProc: Some(tray_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: cls_name.as_ptr(),
            };
            let atom = RegisterClassW(&wc);
            if atom == 0 || stopped_c.load(Ordering::Relaxed) {
                return;
            }
            let hwnd = CreateWindowExW(
                0,
                cls_name.as_ptr(),
                cls_name.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                null_mut(),
                null_mut(),
                hinst,
                null(),
            );
            if hwnd.is_null() {
                return;
            }
            let ctx = Box::new(TrayContext { tx });
            let ctx_ptr = Box::into_raw(ctx);
            windows_sys::Win32::UI::WindowsAndMessaging::SetWindowLongPtrW(
                hwnd,
                windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
                ctx_ptr as isize,
            );

            let mut loaded_file_icon = false;
            let mut hicon = null_mut();
            if let Some(ref ipath) = icon_path {
                let wpath = to_wide(&ipath.to_string_lossy());
                hicon = LoadImageW(
                    null_mut(),
                    wpath.as_ptr(),
                    IMAGE_ICON,
                    16,
                    16,
                    LR_LOADFROMFILE,
                );
                if !hicon.is_null() {
                    loaded_file_icon = true;
                }
            }
            if hicon.is_null() {
                hicon = LoadIconW(null_mut(), IDI_APPLICATION);
            }

            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = 0;
            nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
            nid.uCallbackMessage = WM_TRAY;
            nid.hIcon = hicon;
            let tip_w: Vec<u16> = tip.encode_utf16().take(127).collect();
            for (i, ch) in tip_w.iter().enumerate() {
                nid.szTip[i] = *ch;
            }
            Shell_NotifyIconW(NIM_ADD, &nid);
            *hwnd_c.lock().unwrap() = hwnd as isize;

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            Shell_NotifyIconW(NIM_DELETE, &nid);
            if loaded_file_icon && !hicon.is_null() {
                DestroyIcon(hicon);
            }
            drop(Box::from_raw(ctx_ptr));
        });

        Self {
            hwnd: hwnd_arc,
            stopped,
            thread: Some(thread),
        }
    }

    pub fn stop(&mut self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        let hwnd = *self.hwnd.lock().unwrap();
        if hwnd != 0 {
            unsafe {
                let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
                nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
                nid.hWnd = hwnd as HWND;
                nid.uID = 0;
                Shell_NotifyIconW(NIM_DELETE, &nid);
                PostMessageW(hwnd as HWND, WM_CLOSE, 0, 0);
            }
        }
        if let Some(th) = self.thread.take() {
            let _ = th.join();
        }
    }
}

impl Drop for TrayIcon {
    fn drop(&mut self) {
        self.stop();
    }
}
