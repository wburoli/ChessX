//! 6-tab monochrome dark studio UI (eframe/egui) and application coordinator for ChessX.

use eframe::egui;
use image::RgbImage;
use rand::Rng;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Move, Piece, Position, Role, Square};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::auto_move::AutoMover;
use crate::capture::{capture_board_from_window, capture_board_rgb, capture_window_rgb};
use crate::chess_ai::{
    analyze_threats, classify_move_grade, detect_move_motifs, detect_opening_name,
    eval_to_win_pct, pick_focus_move, pick_humanized_move, AnalysisResult, GameState,
    HumanMoveChoice, MoveGrade, PVLine, ThreatItem, FOCUS_MODES, HUMANIZE_MODES,
};
use crate::config::{normalize_hex_color, parse_hex_rgba, BoardRegion, ConfigStore};
use crate::constants::{
    theme, COLOR_FIELDS, COLOR_PRESETS, DISCREET_TITLES, RANDOM_TITLE_POOL,
};
use crate::engine::{EngineEvent, EngineOpts, StockfishEngine};
use crate::hotkeys::{HotkeyAction, HotkeyPoller};
use crate::overlay::{
    composite_indicators_onto_rgb, render_2d_board_rgb, render_board_indicators_premul,
    spawn_area_selector, BoardArrowOverlayHandle, IndicatorRenderParams, OverlayUpdate,
};
use crate::vision::{find_chessboard_in_rgb, BoardTracker, VisionResult};
use crate::win32_utils::{
    apply_capture_protection, apply_dark_titlebar, clear_clipboard, get_foreground_hwnd,
    is_rect_occluded_above_hwnd, list_visible_windows, open_folder_explorer,
    resolve_allowed_window, set_clipboard_text, set_window_opacity, set_window_title_win32,
    show_hide_window_win32, InstanceMutex, TrayCommand, TrayIcon, WindowInfo,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum TabId {
    Preview,
    Board,
    Overlay,
    Engine,
    Detectable,
    System,
}

#[derive(Clone)]
struct PendingEvalPayload {
    fen: String,
    best_txt: String,
    focus_txt: Option<String>,
    eval_txt: String,
    disp_pv: PVLine,
    turn: Color,
    wdl_txt: String,
    lines: Vec<PVLine>,
    automove_uci: String,
    automove_san: String,
}

struct SharedCaptureState {
    latest_rgb: Option<RgbImage>,
    latest_preview_rgb: Option<RgbImage>,
    latest_vision: Option<VisionResult>,
    target_hwnd: isize,
    target_status: String,
    target_overlay_visible: bool,
    measured_fps: f32,
    last_seen_state: (String, bool),
    was_synced: bool,
    was_diverged: bool,
    board_dirty: bool,
    frame_dirty: bool,
}

enum CaptureEvent {
    BoardChanged {
        gs: GameState,
        reason: String,
        transitions: Vec<(GameState, GameState, Move)>,
    },
    BoardDiverged(String),
    AutoFindRequested,
    Log(String, String),
}

struct ToastItem {
    text: String,
    accent: egui::Color32,
    expires_at: Instant,
}

pub struct ChessXApp {
    config_store: ConfigStore,
    _instance_mutex: Option<InstanceMutex>,
    root_hwnd: isize,
    egui_ctx: egui::Context,

    active_tab: TabId,
    watch_active: Arc<AtomicBool>,
    is_hidden: Arc<AtomicBool>,
    exiting: Arc<AtomicBool>,
    preview_mode_board: Arc<AtomicBool>,
    focused_in_input: Arc<AtomicBool>,

    tracker: Arc<BoardTracker>,
    engine: Arc<StockfishEngine>,
    auto_mover: Arc<AutoMover>,
    board_overlay: BoardArrowOverlayHandle,
    tray: TrayIcon,

    shared_cap: Arc<Mutex<SharedCaptureState>>,
    cap_rx: Receiver<CaptureEvent>,
    cap_tx: Sender<CaptureEvent>,
    engine_rx: Receiver<EngineEvent>,
    engine_tx: Sender<EngineEvent>,
    tray_rx: Receiver<TrayCommand>,
    hotkey_rx: Receiver<HotkeyMsg>,
    area_sel_rx: Option<Receiver<Option<BoardRegion>>>,

    // UI working copies of text inputs
    fen_input: String,
    movetime_input: String,
    depth_input: String,
    overhead_input: String,
    tolerance_input: String,
    sf_path_input: String,
    color_hex_inputs: HashMap<String, String>,
    color_preset_name: String,
    runtime_title: String,

    // Interactive board & analysis state
    latest_analysis: Option<AnalysisResult>,
    analysis_cache: HashMap<String, AnalysisResult>,
    cache_sig: (i32, i32, bool, i32),
    arrows_visible: bool,
    arrow_hide_deadline: Option<Instant>,
    human_delay_deadline: Option<(Instant, String, u32)>,
    pending_human_payload: Option<PendingEvalPayload>,
    human_choice: Option<HumanMoveChoice>,
    focus_uci: String,
    focus_note: String,
    preview_pv_uci: String,
    threats: Vec<ThreatItem>,
    last_grade: Option<MoveGrade>,
    you_accs: Vec<f64>,
    opp_accs: Vec<f64>,
    opp_blundered_prev: bool,
    pending_move_eval: Option<(GameState, GameState, Move)>,
    selected_square: Option<Square>,
    promotion_prompt: Option<(Square, Square, GameState)>,
    edit_square_prompt: Option<Square>,
    session_salt: u64,
    analysis_started_at: Option<Instant>,

    // Auto-move scheduling
    automove_deadline: Option<(Instant, String, String, String)>,
    last_automove_fen: String,
    automove_status: String,
    automove_status_col: egui::Color32,

    // Readout strings
    best_move_txt: String,
    eval_info_txt: String,
    focus_line_txt: String,
    wdl_info_txt: String,
    top_pv_for_wdl: Option<PVLine>,
    pv_lines_display: Vec<PVLine>,
    status_text: String,
    status_color: egui::Color32,

    // Window list & rebinding
    visible_windows: Vec<WindowInfo>,
    capturing_key_for: Arc<Mutex<Option<String>>>,

    // Board preview texture
    preview_texture: Option<egui::TextureHandle>,
    last_rendered_key: String,

    // Logs & toasts
    debug_logs: Vec<String>,
    toasts: Vec<ToastItem>,
    last_autofind_try: Instant,
}

enum HotkeyMsg {
    Action(HotkeyAction),
    Rebound(String, String),
    RebindCancelled(String),
}

const BOARD_PX: u32 = 360;

impl ChessXApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        config_store: ConfigStore,
        instance_mutex: Option<InstanceMutex>,
    ) -> Self {
        let cfg = config_store.snapshot();
        let mut root_hwnd = 0isize;
        if let Ok(wh) = cc.window_handle() {
            if let RawWindowHandle::Win32(h) = wh.as_raw() {
                root_hwnd = h.hwnd.get();
            }
        }
        if root_hwnd == 0 {
            root_hwnd = get_foreground_hwnd();
        }

        let runtime_title = pick_runtime_title(&cfg.stealth.window_title);
        if root_hwnd != 0 {
            apply_dark_titlebar(root_hwnd);
            apply_capture_protection(root_hwnd, cfg.stealth.capture_protection);
            set_window_opacity(root_hwnd, cfg.stealth.window_opacity);
            set_window_title_win32(root_hwnd, &runtime_title);
        }

        Self::apply_egui_theme(&cc.egui_ctx);

        let watch_active = Arc::new(AtomicBool::new(cfg.auto_watch));
        let is_hidden = Arc::new(AtomicBool::new(false));
        let exiting = Arc::new(AtomicBool::new(false));
        let preview_mode_board = Arc::new(AtomicBool::new(cfg.preview_mode == "board"));
        let focused_in_input = Arc::new(AtomicBool::new(false));

        let tracker = Arc::new(BoardTracker::new(&cfg.orientation, None));
        let engine = Arc::new(StockfishEngine::new(&cfg.engine.stockfish_path));
        let eff_mpv = if cfg.engine.humanize_mode != "off" {
            cfg.engine.multipv.clamp(4, 5)
        } else {
            cfg.engine.multipv
        };
        engine.configure(
            EngineOpts {
                threads: cfg.engine.threads,
                hash_mb: cfg.engine.hash_mb,
                multipv: eff_mpv,
                skill_level: cfg.engine.skill_level,
                move_overhead: cfg.engine.move_overhead,
                limit_strength: cfg.engine.limit_strength,
                uci_elo: cfg.engine.uci_elo,
            },
            &cfg.engine.stockfish_path,
        );

        let auto_mover = Arc::new(AutoMover::new());
        let board_overlay = BoardArrowOverlayHandle::spawn();

        let (tray_tx, tray_rx) = mpsc::channel();
        let tray = TrayIcon::start(&runtime_title, tray_tx);

        let (cap_tx, cap_rx) = mpsc::channel();
        let (engine_tx, engine_rx) = mpsc::channel();
        let (hotkey_tx, hotkey_rx) = mpsc::channel();

        let shared_cap = Arc::new(Mutex::new(SharedCaptureState {
            latest_rgb: None,
            latest_preview_rgb: None,
            latest_vision: None,
            target_hwnd: 0,
            target_status: String::new(),
            target_overlay_visible: true,
            measured_fps: 0.0,
            last_seen_state: (String::new(), false),
            was_synced: false,
            was_diverged: false,
            board_dirty: true,
            frame_dirty: true,
        }));

        let capturing_key_for = Arc::new(Mutex::new(None::<String>));

        // Spawn capture worker thread
        Self::spawn_capture_worker(
            config_store.clone(),
            tracker.clone(),
            shared_cap.clone(),
            cap_tx.clone(),
            watch_active.clone(),
            is_hidden.clone(),
            exiting.clone(),
            root_hwnd,
            cc.egui_ctx.clone(),
        );

        // Spawn global GetAsyncKeyState hotkey poller thread
        Self::spawn_hotkey_worker(
            config_store.clone(),
            capturing_key_for.clone(),
            hotkey_tx,
            exiting.clone(),
            is_hidden.clone(),
            focused_in_input.clone(),
            root_hwnd,
            cc.egui_ctx.clone(),
        );

        let mut color_hex_inputs = HashMap::new();
        color_hex_inputs.insert("pv1".into(), cfg.colors.pv1.clone());
        color_hex_inputs.insert("pv2".into(), cfg.colors.pv2.clone());
        color_hex_inputs.insert("pv3".into(), cfg.colors.pv3.clone());
        color_hex_inputs.insert("focus".into(), cfg.colors.focus.clone());
        color_hex_inputs.insert("reply".into(), cfg.colors.reply.clone());
        color_hex_inputs.insert("threat".into(), cfg.colors.threat.clone());
        color_hex_inputs.insert("undefended".into(), cfg.colors.undefended.clone());

        let (gs, _, _) = tracker.snapshot();
        let fen_input = gs.fen();
        let visible_windows = list_visible_windows(root_hwnd);

        let mut app = Self {
            config_store: config_store.clone(),
            _instance_mutex: instance_mutex,
            root_hwnd,
            egui_ctx: cc.egui_ctx.clone(),
            active_tab: TabId::Preview,
            watch_active,
            is_hidden,
            exiting,
            preview_mode_board,
            focused_in_input,
            tracker,
            engine,
            auto_mover,
            board_overlay,
            tray,
            shared_cap,
            cap_rx,
            cap_tx,
            engine_rx,
            engine_tx,
            tray_rx,
            hotkey_rx,
            area_sel_rx: None,
            fen_input,
            movetime_input: cfg.engine.movetime_ms.to_string(),
            depth_input: cfg.engine.depth_limit.to_string(),
            overhead_input: cfg.engine.move_overhead.to_string(),
            tolerance_input: cfg.engine.focus_tolerance_cp.to_string(),
            sf_path_input: cfg.engine.stockfish_path.clone(),
            color_hex_inputs,
            color_preset_name: "Default".to_string(),
            runtime_title,
            latest_analysis: None,
            analysis_cache: HashMap::new(),
            cache_sig: (
                eff_mpv,
                cfg.engine.skill_level,
                cfg.engine.limit_strength,
                cfg.engine.uci_elo,
            ),
            arrows_visible: false,
            arrow_hide_deadline: None,
            human_delay_deadline: None,
            pending_human_payload: None,
            human_choice: None,
            focus_uci: String::new(),
            focus_note: String::new(),
            preview_pv_uci: String::new(),
            threats: Vec::new(),
            last_grade: None,
            you_accs: Vec::new(),
            opp_accs: Vec::new(),
            opp_blundered_prev: false,
            pending_move_eval: None,
            selected_square: None,
            promotion_prompt: None,
            edit_square_prompt: None,
            session_salt: rand::thread_rng().gen_range(1..1_000_000),
            analysis_started_at: None,
            automove_deadline: None,
            last_automove_fen: String::new(),
            automove_status: if cfg.detectable.auto_move {
                "waiting for your turn".to_string()
            } else {
                "off".to_string()
            },
            automove_status_col: theme::TEXT_DIM,
            best_move_txt: "Best: —".to_string(),
            eval_info_txt: "Eval: 0.00  ·  d0".to_string(),
            focus_line_txt: "Focus: Balanced".to_string(),
            wdl_info_txt: "Click squares to move · right-click undoes · Shift+Click edits".to_string(),
            top_pv_for_wdl: None,
            pv_lines_display: Vec::new(),
            status_text: "ready".to_string(),
            status_color: theme::TEXT_MUTED,
            visible_windows,
            capturing_key_for,
            preview_texture: None,
            last_rendered_key: String::new(),
            debug_logs: Vec::new(),
            toasts: Vec::new(),
            last_autofind_try: Instant::now() - Duration::from_secs(5),
        };
        app.log_debug("INIT", &format!("Config: {}", config_store.path.display()));
        if let Some(sf) = app.engine.executable_path() {
            app.log_debug("INIT", &format!("Stockfish: {}", sf.display()));
        } else {
            app.log_debug("WARN", "Stockfish binary not found — set path in Engine tab.");
        }
        app.sync_board_overlay();
        app
    }

    fn apply_egui_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = theme::BG_ROOT;
        visuals.panel_fill = theme::BG_ROOT;
        visuals.extreme_bg_color = theme::BG_INPUT;
        visuals.faint_bg_color = theme::BG_CARD;
        visuals.widgets.noninteractive.bg_fill = theme::BG_CARD;
        visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
        visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
        visuals.widgets.inactive.bg_fill = theme::BTN;
        visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
        visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
        visuals.widgets.hovered.bg_fill = theme::BTN_HOVER;
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, theme::BORDER);
        visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
        visuals.widgets.active.bg_fill = theme::BTN_ACTIVE;
        visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, theme::TEXT_PRIMARY);
        visuals.selection.bg_fill = theme::BTN_ACTIVE;
        visuals.selection.stroke = egui::Stroke::new(1.0_f32, theme::OK_MUTED);
        ctx.set_visuals(visuals);
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_capture_worker(
        config_store: ConfigStore,
        tracker: Arc<BoardTracker>,
        shared_cap: Arc<Mutex<SharedCaptureState>>,
        cap_tx: Sender<CaptureEvent>,
        watch_active: Arc<AtomicBool>,
        is_hidden: Arc<AtomicBool>,
        exiting: Arc<AtomicBool>,
        root_hwnd: isize,
        ctx: egui::Context,
    ) {
        std::thread::spawn(move || {
            let mut fps_ticks = 0u32;
            let mut fps_t0 = Instant::now();
            let mut next_tick = fps_t0;
            let mut last_autofind = Instant::now() - Duration::from_secs(5);

            while !exiting.load(Ordering::Relaxed) {
                let cfg = config_store.snapshot();
                let fps = cfg.preview_fps.clamp(5, 60) as f64;
                let interval = Duration::from_secs_f64(1.0 / fps);
                let watching = watch_active.load(Ordering::Relaxed);
                let hidden = is_hidden.load(Ordering::Relaxed);

                if watching || !hidden {
                    let mut rgb_opt: Option<RgbImage> = None;
                    let tw = &cfg.target_window;
                    if tw.enabled {
                        let cached_hwnd = shared_cap.lock().unwrap().target_hwnd;
                        let win = resolve_allowed_window(
                            true,
                            &tw.exe,
                            &tw.title,
                            cached_hwnd,
                            root_hwnd,
                        );
                        if let Some(win) = win {
                            let reopened = {
                                let mut sc = shared_cap.lock().unwrap();
                                let r = win.hwnd != sc.target_hwnd;
                                sc.target_hwnd = win.hwnd;
                                sc.target_status = "locked".to_string();
                                r
                            };
                            if reopened && tw.allow_auto_find && tw.auto_find_on_launch {
                                if last_autofind.elapsed() >= Duration::from_secs_f32(1.5) {
                                    last_autofind = Instant::now();
                                    let _ = cap_tx.send(CaptureEvent::AutoFindRequested);
                                }
                            }
                            let (wl, wt, _, _) = win.rect;
                            let rl = tw.rel_left;
                            let rt = tw.rel_top;
                            let rw = tw.rel_width;
                            let rh = tw.rel_height;
                            let occl = is_rect_occluded_above_hwnd(
                                win.hwnd,
                                (wl + rl, wt + rt, rw, rh),
                                &[root_hwnd],
                            );
                            let new_vis = !occl;
                            {
                                let mut sc = shared_cap.lock().unwrap();
                                if new_vis != sc.target_overlay_visible {
                                    sc.target_overlay_visible = new_vis;
                                    sc.board_dirty = true;
                                }
                            }
                            rgb_opt = capture_board_from_window(
                                win.hwnd,
                                rl,
                                rt,
                                rw,
                                rh,
                                &[root_hwnd],
                            );
                            if cfg.board_region.left != wl + rl
                                || cfg.board_region.top != wt + rt
                                || cfg.board_region.width != rw
                                || cfg.board_region.height != rh
                            {
                                config_store.update(
                                    |c| {
                                        c.board_region = BoardRegion {
                                            left: wl + rl,
                                            top: wt + rt,
                                            width: rw,
                                            height: rh,
                                        };
                                    },
                                    false,
                                );
                            }
                        } else {
                            let mut sc = shared_cap.lock().unwrap();
                            sc.target_hwnd = 0;
                            sc.target_status = "awaiting allowed window".to_string();
                            sc.target_overlay_visible = false;
                            if sc.latest_rgb.is_some() {
                                sc.latest_rgb = None;
                                sc.latest_preview_rgb = None;
                                sc.frame_dirty = true;
                            }
                        }
                    } else {
                        {
                            let mut sc = shared_cap.lock().unwrap();
                            sc.target_hwnd = 0;
                            sc.target_status.clear();
                            sc.target_overlay_visible = true;
                        }
                        rgb_opt = capture_board_rgb(
                            cfg.board_region.left,
                            cfg.board_region.top,
                            cfg.board_region.width,
                            cfg.board_region.height,
                        );
                    }

                    if let Some(rgb) = rgb_opt {
                        let vres = if watching {
                            Some(tracker.process_frame(&rgb, false))
                        } else {
                            None
                        };
                        let need_prev = !hidden
                            && (vres.as_ref().map_or(true, |v| v.changed || !v.synced)
                                || fps_ticks % 3 == 0);
                        let preview_rgb = if need_prev {
                            Some(image::imageops::resize(
                                &rgb,
                                BOARD_PX,
                                BOARD_PX,
                                image::imageops::FilterType::Triangle,
                            ))
                        } else {
                            None
                        };

                        let mut post_changed = None;
                        let mut post_diverged = None;

                        {
                            let mut sc = shared_cap.lock().unwrap();
                            sc.latest_rgb = Some(rgb);
                            if let Some(pr) = preview_rgb {
                                sc.latest_preview_rgb = Some(pr);
                            }
                            if let Some(v) = vres {
                                let fen = v.board.fen();
                                let cur_state = (fen.clone(), v.flipped);
                                let just_synced = v.synced && !sc.was_synced;
                                sc.was_synced = v.synced;
                                if v.changed || just_synced {
                                    sc.board_dirty = true;
                                    sc.frame_dirty = true;
                                    sc.was_diverged = false;
                                } else if v.diverged && !sc.was_diverged {
                                    sc.was_diverged = true;
                                    sc.frame_dirty = true;
                                    post_diverged = Some(v.status_text.clone());
                                } else if !v.diverged {
                                    sc.was_diverged = false;
                                    if !v.synced || fps_ticks % 5 == 0 {
                                        sc.frame_dirty = true;
                                    }
                                }
                                if (v.changed || just_synced) && cur_state != sc.last_seen_state {
                                    sc.last_seen_state = cur_state;
                                    let transitions =
                                        build_transitions(&v.board, &v.moves_pushed);
                                    let reason = if v.changed {
                                        v.status_text.clone()
                                    } else {
                                        "board synced".to_string()
                                    };
                                    post_changed = Some((v.board.clone(), reason, transitions));
                                }
                                sc.latest_vision = Some(v);
                            } else {
                                sc.frame_dirty = true;
                            }
                        }

                        if let Some(s) = post_diverged {
                            let _ = cap_tx.send(CaptureEvent::BoardDiverged(s));
                            ctx.request_repaint();
                        }
                        if let Some((gs, reason, transitions)) = post_changed {
                            let _ = cap_tx.send(CaptureEvent::BoardChanged {
                                gs,
                                reason,
                                transitions,
                            });
                            ctx.request_repaint();
                        }

                        fps_ticks += 1;
                        let elapsed = fps_t0.elapsed().as_secs_f32();
                        if elapsed >= 0.8 {
                            shared_cap.lock().unwrap().measured_fps = fps_ticks as f32 / elapsed;
                            fps_ticks = 0;
                            fps_t0 = Instant::now();
                        }
                    }
                }

                next_tick += interval;
                let now = Instant::now();
                if now > next_tick + interval * 2 {
                    next_tick = now + interval;
                }
                if next_tick > now {
                    std::thread::sleep(next_tick - now);
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_hotkey_worker(
        config_store: ConfigStore,
        capturing_key_for: Arc<Mutex<Option<String>>>,
        hotkey_tx: Sender<HotkeyMsg>,
        exiting: Arc<AtomicBool>,
        is_hidden: Arc<AtomicBool>,
        focused_in_input: Arc<AtomicBool>,
        root_hwnd: isize,
        ctx: egui::Context,
    ) {
        std::thread::spawn(move || {
            let mut poller = HotkeyPoller::new();
            while !exiting.load(Ordering::Relaxed) {
                let presses = poller.poll_new_presses();
                for (mods, key_name, combo) in presses {
                    let cap_field = capturing_key_for.lock().unwrap().take();
                    if let Some(field) = cap_field {
                        if key_name == "esc" && mods.is_empty() {
                            let _ = hotkey_tx.send(HotkeyMsg::RebindCancelled(field));
                        } else {
                            config_store.update(
                                |c| match field.as_str() {
                                    "analyze_key" => c.keybinds.analyze_key = combo.clone(),
                                    "toggle_watch_key" => c.keybinds.toggle_watch_key = combo.clone(),
                                    "overlay_key" => c.keybinds.overlay_key = combo.clone(),
                                    "flip_key" => c.keybinds.flip_key = combo.clone(),
                                    "sync_start_key" => c.keybinds.sync_start_key = combo.clone(),
                                    "toggle_settings_key" => c.keybinds.toggle_settings_key = combo.clone(),
                                    "hide_all_key" => c.keybinds.hide_all_key = combo.clone(),
                                    "panic_key" => c.keybinds.panic_key = combo.clone(),
                                    _ => {}
                                },
                                true,
                            );
                            let _ = hotkey_tx.send(HotkeyMsg::Rebound(field, combo));
                        }
                        ctx.request_repaint();
                        continue;
                    }

                    let kb = config_store.snapshot().keybinds;
                    let typing = !is_hidden.load(Ordering::Relaxed)
                        && focused_in_input.load(Ordering::Relaxed)
                        && get_foreground_hwnd() == root_hwnd;
                    if let Some(act) = HotkeyPoller::match_action(&mods, &key_name, &kb, typing) {
                        // Execute Window Show/Hide & Panic immediately even if window is hidden from OS pump
                        if act == HotkeyAction::Panic {
                            if config_store.snapshot().stealth.clear_clipboard_on_panic {
                                clear_clipboard();
                            }
                            let _ = hotkey_tx.send(HotkeyMsg::Action(HotkeyAction::Panic));
                            ctx.request_repaint();
                        } else if act == HotkeyAction::ToggleWindow {
                            let cur_hidden = is_hidden.load(Ordering::Relaxed);
                            if cur_hidden {
                                is_hidden.store(false, Ordering::SeqCst);
                                show_hide_window_win32(root_hwnd, true);
                                let cfg = config_store.snapshot();
                                apply_dark_titlebar(root_hwnd);
                                apply_capture_protection(root_hwnd, cfg.stealth.capture_protection);
                            }
                            let _ = hotkey_tx.send(HotkeyMsg::Action(HotkeyAction::ToggleWindow));
                            ctx.request_repaint();
                        } else {
                            let _ = hotkey_tx.send(HotkeyMsg::Action(act));
                            ctx.request_repaint();
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(16));
            }
        });
    }

    fn log_debug(&mut self, tag: &str, msg: &str) {
        self.debug_logs.push(format!("[{tag}] {msg}"));
        if self.debug_logs.len() > 140 {
            let excess = self.debug_logs.len() - 140;
            self.debug_logs.drain(0..excess);
        }
    }

    fn notify(&mut self, text: &str, accent: egui::Color32) {
        let mode = self.config_store.snapshot().stealth.notifications_mode;
        if mode == "off" {
            return;
        }
        let dur = if mode == "quiet" {
            Duration::from_millis(1400)
        } else {
            Duration::from_millis(2200)
        };
        self.toasts.push(ToastItem {
            text: text.to_string(),
            accent,
            expires_at: Instant::now() + dur,
        });
        if self.toasts.len() > 3 {
            self.toasts.remove(0);
        }
    }

    fn set_status(&mut self, text: &str, col: egui::Color32) {
        self.status_text = text.to_string();
        self.status_color = col;
    }

    fn side_should_analyze(&self, pos: &Chess) -> bool {
        match self.config_store.snapshot().analyze_sides.as_str() {
            "white" => pos.turn() == Color::White,
            "black" => pos.turn() == Color::Black,
            _ => true,
        }
    }

    fn recompute_threats(&mut self) {
        let mode = self.config_store.snapshot().threats_mode;
        let (gs, flipped, _) = self.tracker.snapshot();
        let player_color = if flipped { Color::Black } else { Color::White };
        self.threats = analyze_threats(&gs.current, &mode, player_color);
    }

    fn cache_analysis(&mut self, res: &AnalysisResult) {
        if res.lines.is_empty() {
            return;
        }
        let key: String = res.fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
        let replace = self.analysis_cache.get(&key).map_or(true, |prev| {
            (res.done && !prev.done) || res.depth >= prev.depth
        });
        if replace {
            self.analysis_cache.insert(key, res.clone());
            if self.analysis_cache.len() > 120 {
                if let Some(first_k) = self.analysis_cache.keys().next().cloned() {
                    self.analysis_cache.remove(&first_k);
                }
            }
        }
    }

    fn update_focus_choice(&mut self, lines: &[PVLine]) {
        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let (gs, _, _) = self.tracker.snapshot();
        let (f_uci, f_note) = pick_focus_move(
            &gs,
            lines,
            &eng.focus,
            eng.focus_tolerance_cp,
            eng.focus_attack,
            eng.focus_safety,
            eng.focus_simplify,
        );
        self.focus_uci = f_uci;
        self.focus_note = f_note;

        let lbl = FOCUS_MODES
            .iter()
            .find(|(k, _)| *k == eng.focus)
            .map(|(_, l)| *l)
            .unwrap_or("Balanced");
        let opening = detect_opening_name(&gs);
        if !self.focus_uci.is_empty() {
            let san = self
                .focus_uci
                .parse::<UciMove>()
                .ok()
                .and_then(|u| u.to_move(&gs.current).ok())
                .map_or_else(|| self.focus_uci.clone(), |m| gs.san_of(&m));
            let extra = if !self.focus_note.is_empty() {
                format!(" · {}", self.focus_note)
            } else if !opening.is_empty() {
                format!(" · {opening}")
            } else {
                String::new()
            };
            self.focus_line_txt = format!("Focus ({lbl}): {san}{extra}");
        } else if !opening.is_empty() {
            self.focus_line_txt = opening.to_string();
        } else {
            self.focus_line_txt = format!("Focus: {lbl}");
        }
    }

    fn accuracy_summary_text(&self) -> String {
        let cfg = self.config_store.snapshot();
        let you_s = if self.you_accs.is_empty() {
            "—%".to_string()
        } else {
            format!("{:.0}%", self.you_accs.iter().sum::<f64>() / self.you_accs.len() as f64)
        };
        let opp_s = if self.opp_accs.is_empty() {
            "—%".to_string()
        } else {
            format!("{:.0}%", self.opp_accs.iter().sum::<f64>() / self.opp_accs.len() as f64)
        };
        let last_s = match &self.last_grade {
            Some(g) if cfg.show_move_grades => format!("{} {} ({})", g.meta.symbol, g.san, g.who),
            _ => "—".to_string(),
        };
        format!("Last: {last_s}  ·  Y {you_s} O {opp_s}")
    }

    fn evaluate_pending_move(&mut self, res: &AnalysisResult) {
        if !res.done {
            return;
        }
        let Some((prev_gs, curr_gs, mv)) = self.pending_move_eval.clone() else {
            return;
        };
        let res_key: String = res.fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
        if res_key != curr_gs.fen_key() {
            return;
        }
        self.pending_move_eval = None;

        let Some(before_res) = self.analysis_cache.get(&prev_gs.fen_key()).cloned() else {
            return;
        };
        if before_res.lines.is_empty()
            || (res.lines.is_empty() && !curr_gs.current.is_game_over())
        {
            return;
        }

        let mover_side = prev_gs.current.turn();
        let (_, flipped, _) = self.tracker.snapshot();
        let player_color = if flipped { Color::Black } else { Color::White };
        let who = if mover_side == player_color { "You" } else { "Opp" };

        let pv1_b = &before_res.lines[0];
        let before_win = eval_to_win_pct(pv1_b.white_pov_cp, pv1_b.mate_in, mover_side);
        let mut before_gap12 = 0.0;
        if before_res.lines.len() >= 2 {
            let pv2_b = &before_res.lines[1];
            let win2 = eval_to_win_pct(pv2_b.white_pov_cp, pv2_b.mate_in, mover_side);
            before_gap12 = (before_win - win2).max(0.0);
        }

        let after_win = if curr_gs.current.is_checkmate() {
            100.0
        } else if curr_gs.current.is_stalemate() || curr_gs.current.is_insufficient_material() {
            50.0
        } else {
            let pv1_a = &res.lines[0];
            eval_to_win_pct(pv1_a.white_pov_cp, pv1_a.mate_in, mover_side)
        };

        let is_book = !detect_opening_name(&curr_gs).is_empty() && curr_gs.moves.len() <= 10;
        let grade_info = classify_move_grade(
            &prev_gs,
            &curr_gs,
            &mv,
            &pv1_b.move_uci,
            before_win,
            after_win,
            before_gap12,
            self.opp_blundered_prev,
            is_book,
        );
        self.opp_blundered_prev = grade_info.was_blunder;
        self.last_grade = Some(MoveGrade {
            who,
            side: mover_side,
            square: mv.to(),
            uci: mv.to_uci(CastlingMode::Standard).to_string(),
            san: prev_gs.san_of(&mv),
            meta: grade_info.meta,
            win_loss: grade_info.win_loss,
            accuracy: grade_info.accuracy,
        });
        if who == "You" {
            self.you_accs.push(grade_info.accuracy);
        } else {
            self.opp_accs.push(grade_info.accuracy);
        }
    }

    fn cancel_automove(&mut self, reason: &str, abort_drag: bool) {
        self.automove_deadline = None;
        if abort_drag {
            self.auto_mover.abort();
        }
        let enabled = self.config_store.snapshot().detectable.auto_move;
        if !enabled {
            self.automove_status = "off".to_string();
            self.automove_status_col = theme::TEXT_DIM;
        } else if !reason.is_empty() {
            self.automove_status = reason.to_string();
            self.automove_status_col = theme::TEXT_DIM;
        }
    }

    fn maybe_schedule_automove(&mut self, expected_fen: &str, move_uci: &str, move_san: &str) {
        if self.exiting.load(Ordering::Relaxed)
            || !self.watch_active.load(Ordering::Relaxed)
            || move_uci.is_empty()
        {
            return;
        }
        let cfg = self.config_store.snapshot();
        let det = &cfg.detectable;
        if !det.auto_move {
            return;
        }
        let (gs, flipped, synced) = self.tracker.snapshot();
        if !synced || gs.fen() != expected_fen || gs.current.is_game_over() {
            return;
        }
        let player_color = if flipped { Color::Black } else { Color::White };
        if gs.current.turn() != player_color {
            self.automove_status = "opponent's turn".to_string();
            self.automove_status_col = theme::TEXT_DIM;
            return;
        }
        if expected_fen == self.last_automove_fen {
            return;
        }
        let (ok_scr, _) = self.tracker.verify_move_on_screen(move_uci);
        if !ok_scr {
            return;
        }

        self.cancel_automove("", false);
        let min_ms = det.min_delay_ms;
        let max_ms = det.max_delay_ms.max(min_ms);
        let delay_ms = if max_ms > min_ms {
            rand::thread_rng().gen_range(min_ms..=max_ms)
        } else {
            min_ms
        };
        let lbl = if move_san.is_empty() { move_uci } else { move_san };
        self.automove_status = format!("{lbl} in {delay_ms}ms");
        self.automove_status_col = theme::OK_MUTED;

        if delay_ms <= 10 {
            self.execute_scheduled_automove(expected_fen, move_uci, move_san);
        } else {
            self.automove_deadline = Some((
                Instant::now() + Duration::from_millis(delay_ms as u64),
                expected_fen.to_string(),
                move_uci.to_string(),
                move_san.to_string(),
            ));
        }
    }

    fn execute_scheduled_automove(&mut self, expected_fen: &str, move_uci: &str, move_san: &str) {
        self.automove_deadline = None;
        if self.exiting.load(Ordering::Relaxed) || !self.watch_active.load(Ordering::Relaxed) {
            return;
        }
        let cfg = self.config_store.snapshot();
        if !cfg.detectable.auto_move {
            return;
        }
        let (gs, flipped, synced) = self.tracker.snapshot();
        let player_color = if flipped { Color::Black } else { Color::White };
        if !synced || gs.fen() != expected_fen || gs.current.turn() != player_color || gs.current.is_game_over() {
            return;
        }

        let (target_hwnd, target_vis) = {
            let sc = self.shared_cap.lock().unwrap();
            (sc.target_hwnd, sc.target_overlay_visible)
        };
        if cfg.detectable.only_when_focused && cfg.target_window.enabled && (target_hwnd == 0 || !target_vis) {
            self.automove_status = "paused (board hidden)".to_string();
            self.automove_status_col = theme::WARN_MUTED;
            return;
        }
        let (ok_scr, why) = self.tracker.verify_move_on_screen(move_uci);
        if !ok_scr {
            self.log_debug("AUTO_MOVE", &format!("Skipped {move_uci}: {why}"));
            return;
        }
        if self.auto_mover.is_busy() {
            return;
        }

        self.last_automove_fen = expected_fen.to_string();
        let lbl = if move_san.is_empty() { move_uci } else { move_san };
        self.automove_status = format!("dragging {lbl}...");
        self.automove_status_col = theme::OK_MUTED;

        let cap_tx = self.cap_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.auto_mover.drag_move_async(
            move_uci,
            cfg.board_region,
            flipped,
            cfg.detectable.drag_duration_ms,
            cfg.detectable.human_jitter,
            cfg.detectable.abort_on_mouse_move,
            move |_ok, msg| {
                let _ = cap_tx.send(CaptureEvent::Log("AUTO_MOVE".to_string(), msg));
                ctx.request_repaint();
            },
        );
    }

    fn reset_game_session_state(&mut self, call_ucinewgame: bool) {
        self.you_accs.clear();
        self.opp_accs.clear();
        self.last_grade = None;
        self.opp_blundered_prev = false;
        self.pending_move_eval = None;
        self.focus_uci.clear();
        self.focus_note.clear();
        self.preview_pv_uci.clear();
        self.pending_human_payload = None;
        self.human_delay_deadline = None;
        self.last_automove_fen.clear();
        self.cancel_automove("new game", true);
        self.session_salt = rand::thread_rng().gen_range(1..1_000_000);
        if call_ucinewgame {
            self.engine.new_game();
        }
    }

    fn on_board_diverged(&mut self, reason: &str) {
        self.arrow_hide_deadline = None;
        self.human_delay_deadline = None;
        self.cancel_automove("out of sync", true);
        self.arrows_visible = false;
        self.focus_uci.clear();
        self.focus_note.clear();
        self.human_choice = None;
        self.latest_analysis = None;
        self.best_move_txt = "Best: out of sync".to_string();
        self.eval_info_txt = if reason.is_empty() {
            "out of sync".to_string()
        } else {
            reason.to_string()
        };
        self.pv_lines_display.clear();
        self.set_status("out of sync", theme::WARN_MUTED);
        self.mark_board_dirty();
        self.sync_board_overlay();
    }

    fn on_board_changed(
        &mut self,
        gs: GameState,
        reason: &str,
        transitions: Vec<(GameState, GameState, Move)>,
    ) {
        self.cancel_automove("", true);
        self.selected_square = None;
        self.preview_pv_uci.clear();
        if reason.starts_with("new game") || reason == "resynced board" {
            self.reset_game_session_state(true);
        }
        self.fen_input = gs.fen();
        self.recompute_threats();
        if let Some(last_tr) = transitions.into_iter().last() {
            self.pending_move_eval = Some(last_tr);
        }
        if self.side_should_analyze(&gs.current) {
            self.trigger_analysis(Some(gs.fen()), reason);
        } else {
            self.mark_board_dirty();
            self.update_focus_choice(&[]);
            self.sync_board_overlay();
        }
    }

    fn trigger_analysis(&mut self, fen_opt: Option<String>, reason: &str) {
        let (gs, flipped, _) = self.tracker.snapshot();
        let target_fen = fen_opt.unwrap_or_else(|| gs.fen());
        {
            let mut sc = self.shared_cap.lock().unwrap();
            sc.last_seen_state = (target_fen.clone(), flipped);
        }
        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let eff_mpv = if eng.humanize_mode != "off" {
            eng.multipv.clamp(4, 5)
        } else {
            eng.multipv
        };
        let sig = (eff_mpv, eng.skill_level, eng.limit_strength, eng.uci_elo);
        if self.cache_sig != sig {
            self.analysis_cache.clear();
            self.cache_sig = sig;
        }

        let bypass = matches!(
            reason,
            "manual analyze" | "engine updated" | "custom FEN" | "sync startpos" | "flip turn"
        );
        if !bypass {
            if let Some(cached) = self.analysis_cache.get(&gs.fen_key()).cloned() {
                let min_d = eng.depth_limit.min(12) as u32;
                if cached.done && !cached.lines.is_empty() && cached.depth >= min_d && cached.fen == target_fen {
                    self.analysis_started_at = Some(Instant::now());
                    self.on_analysis_update(cached);
                    self.log_debug("ANALYZE_CACHE", &format!("{reason}: d{}", gs.fen()));
                    return;
                }
            }
        }

        self.arrow_hide_deadline = None;
        self.human_delay_deadline = None;
        self.arrows_visible = false;
        self.focus_uci.clear();
        self.focus_note.clear();
        self.preview_pv_uci.clear();
        self.pending_human_payload = None;
        self.human_choice = None;
        self.latest_analysis = None;
        self.mark_board_dirty();

        self.best_move_txt = "Best: thinking...".to_string();
        self.eval_info_txt = "Searching...".to_string();
        self.pv_lines_display.clear();
        self.recompute_threats();
        self.update_focus_choice(&[]);
        self.sync_board_overlay();
        self.set_status("analyzing...", theme::WARN_MUTED);
        self.analysis_started_at = Some(Instant::now());

        let pos_cmd = gs.build_uci_position_cmd();
        self.engine.analyze_async(
            target_fen.clone(),
            pos_cmd,
            eng.movetime_ms,
            eng.depth_limit,
            self.engine_tx.clone(),
            Some(self.egui_ctx.clone()),
        );
        self.log_debug("ANALYZE", &format!("{reason}: {}", target_fen.split_whitespace().next().unwrap_or("")));
    }

    fn apply_display_payload(&mut self, p: PendingEvalPayload) {
        self.best_move_txt = p.best_txt;
        if let Some(ft) = p.focus_txt {
            self.focus_line_txt = ft;
        }
        self.eval_info_txt = p.eval_txt;
        self.top_pv_for_wdl = Some(p.disp_pv);
        self.wdl_info_txt = p.wdl_txt;
        self.pv_lines_display = p.lines;
    }

    fn schedule_arrow_hide(&mut self) {
        let cols = self.config_store.snapshot().colors;
        if cols.auto_hide_arrows {
            let secs = cols.arrow_duration_s.clamp(1, 5) as u64;
            self.arrow_hide_deadline = Some(Instant::now() + Duration::from_secs(secs));
        } else {
            self.arrow_hide_deadline = None;
        }
    }

    fn on_analysis_update(&mut self, res: AnalysisResult) {
        if self.exiting.load(Ordering::Relaxed) {
            return;
        }
        self.cache_analysis(&res);
        if res.done {
            self.evaluate_pending_move(&res);
        }

        let (gs, _, _) = self.tracker.snapshot();
        if res.fen != gs.fen() {
            return;
        }
        if !res.done {
            if let Some(top) = res.lines.first() {
                self.eval_info_txt = format!("Eval: {}  ·  d{}...", top.eval_text, res.depth);
            }
            return;
        }

        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let choice = if !res.lines.is_empty() {
            pick_humanized_move(
                &gs,
                &res.lines,
                &eng.humanize_mode,
                eng.human_variety,
                self.session_salt,
                &eng.focus,
                eng.focus_attack,
                eng.focus_safety,
                eng.focus_simplify,
            )
        } else {
            None
        };
        self.human_choice = choice.clone();

        let primary_uci = choice
            .as_ref()
            .map(|c| c.move_uci.clone())
            .or_else(|| res.lines.first().map(|p| p.move_uci.clone()))
            .unwrap_or_default();

        if self.watch_active.load(Ordering::Relaxed) && !res.lines.is_empty() && !primary_uci.is_empty() {
            let (ok, why) = self.tracker.verify_move_on_screen(&primary_uci);
            if !ok {
                self.log_debug("SYNC_GUARD", &format!("Blocked stale recommendation {primary_uci}: {why}"));
                self.on_board_diverged(&why);
                return;
            }
        }

        self.latest_analysis = Some(res.clone());
        self.mark_board_dirty();
        self.recompute_threats();
        self.update_focus_choice(&res.lines);

        let mut payload_opt = None;
        if let Some(top) = res.lines.first() {
            let disp_pv = res
                .lines
                .iter()
                .find(|p| p.move_uci == primary_uci)
                .cloned()
                .unwrap_or_else(|| top.clone());
            let motifs = detect_move_motifs(&gs.current, &disp_pv.move_uci);
            let motif_s = if motifs.is_empty() {
                String::new()
            } else {
                format!(" · {}", motifs.join(" / "))
            };
            let (best_txt, focus_txt) = if eng.humanize_mode != "off" {
                if let Some(ref c) = choice {
                    let hum_tag = if eng.humanize_mode == "gm" {
                        "GM".to_string()
                    } else {
                        capitalize(&eng.humanize_mode)
                    };
                    (
                        format!("Best: {} ({}) · {hum_tag}", c.move_san, c.move_uci),
                        if c.reason.is_empty() { None } else { Some(c.reason.clone()) },
                    )
                } else {
                    (format!("Best: {} ({}){motif_s}", top.move_san, top.move_uci), None)
                }
            } else {
                let ft = choice.as_ref().and_then(|c| {
                    if !c.reason.is_empty() && self.focus_note.is_empty() && detect_opening_name(&gs).is_empty() {
                        Some(c.reason.clone())
                    } else {
                        None
                    }
                });
                (format!("Best: {} ({}){motif_s}", top.move_san, top.move_uci), ft)
            };

            let eval_txt = format!("Eval: {}  ·  d{}", disp_pv.eval_text, res.depth);
            let side = if gs.current.turn() == Color::White { "White" } else { "Black" };
            let mut wdl_parts = vec![format!("{side} to move")];
            if !disp_pv.wdl.is_empty() {
                wdl_parts.push(disp_pv.wdl.clone());
            }
            if res.nps > 0 {
                wdl_parts.push(format!("{}k nps", res.nps / 1000));
            }
            let wdl_txt = wdl_parts.join(" · ");

            let am_uci = if eng.humanize_mode != "off" {
                choice
                    .as_ref()
                    .map(|c| c.move_uci.clone())
                    .unwrap_or_else(|| disp_pv.move_uci.clone())
            } else if !self.focus_uci.is_empty() {
                self.focus_uci.clone()
            } else {
                disp_pv.move_uci.clone()
            };
            let am_san = res
                .lines
                .iter()
                .find(|p| p.move_uci == am_uci)
                .map(|p| p.move_san.clone())
                .unwrap_or_else(|| disp_pv.move_san.clone());

            payload_opt = Some(PendingEvalPayload {
                fen: res.fen.clone(),
                best_txt,
                focus_txt,
                eval_txt,
                disp_pv,
                turn: gs.current.turn(),
                wdl_txt,
                lines: res.lines.clone(),
                automove_uci: am_uci,
                automove_san: am_san,
            });
        } else {
            self.top_pv_for_wdl = None;
            self.best_move_txt = "Best: (game over)".to_string();
        }

        self.arrow_hide_deadline = None;
        let elapsed_ms = self
            .analysis_started_at
            .map_or(0, |t| t.elapsed().as_millis() as i64);
        let wait_ms = choice
            .as_ref()
            .map_or(0, |c| (c.think_ms as i64 - elapsed_ms).max(0));
        if eng.humanize_mode != "off" && eng.human_pacing && wait_ms > 80 && payload_opt.is_some() {
            self.arrows_visible = false;
            self.pending_human_payload = payload_opt;
            self.best_move_txt = "Best: thinking...".to_string();
            self.eval_info_txt = format!("Pacing ({wait_ms}ms)...");
            self.set_status(&format!("pacing ({wait_ms}ms)..."), theme::WARN_MUTED);
            self.sync_board_overlay();
            self.human_delay_deadline = Some((
                Instant::now() + Duration::from_millis(wait_ms as u64),
                res.fen,
                res.depth,
            ));
        } else {
            if let Some(p) = payload_opt {
                let am_uci = p.automove_uci.clone();
                let am_san = p.automove_san.clone();
                self.apply_display_payload(p);
                self.arrows_visible = true;
                self.set_status(&format!("ready · d{}", res.depth), theme::OK_MUTED);
                self.sync_board_overlay();
                self.schedule_arrow_hide();
                if !am_uci.is_empty() {
                    self.maybe_schedule_automove(&res.fen, &am_uci, &am_san);
                }
            } else {
                self.arrows_visible = true;
                self.set_status(&format!("ready · d{}", res.depth), theme::OK_MUTED);
                self.sync_board_overlay();
                self.schedule_arrow_hide();
            }
        }
    }

    fn resolve_display_focus_uci(
        &self,
        show_ind: bool,
        lines: &[PVLine],
        hum_active: bool,
        prim_uci: &str,
    ) -> String {
        if !show_ind {
            return String::new();
        }
        if !self.preview_pv_uci.is_empty() {
            return self.preview_pv_uci.clone();
        }
        if hum_active {
            if !prim_uci.is_empty() && !lines.iter().any(|p| p.move_uci == prim_uci) {
                return prim_uci.to_string();
            }
            return String::new();
        }
        self.focus_uci.clone()
    }

    fn sync_board_overlay(&self) {
        let cfg = self.config_store.snapshot();
        let target_vis = self.shared_cap.lock().unwrap().target_overlay_visible;
        let show = cfg.stealth.show_board_overlay
            && !self.exiting.load(Ordering::Relaxed)
            && !(cfg.target_window.enabled && !target_vis);

        let show_ind = self.arrows_visible
            && self.latest_analysis.as_ref().map_or(false, |a| a.done);
        let lines = if show_ind {
            self.latest_analysis
                .as_ref()
                .map_or_else(Vec::new, |a| a.lines.clone())
        } else {
            Vec::new()
        };
        let (_, flipped, _) = self.tracker.snapshot();
        let hum_active =
            show_ind && self.human_choice.as_ref().map_or(false, |c| c.mode != "off");
        let mut prim_uci = String::new();
        let mut pill_sfx = String::new();
        if hum_active {
            if let Some(ref c) = self.human_choice {
                prim_uci = c.move_uci.clone();
                let m_lbl = if c.mode == "gm" {
                    "GM".to_string()
                } else {
                    capitalize(&c.mode)
                };
                pill_sfx = format!(" · {m_lbl}");
            }
        }
        let focus_uci = self.resolve_display_focus_uci(show_ind, &lines, hum_active, &prim_uci);

        self.board_overlay.update(OverlayUpdate {
            visible: show,
            region: cfg.board_region.clone(),
            opacity: cfg.stealth.overlay_opacity,
            click_through: cfg.stealth.overlay_click_through,
            capture_protection: cfg.stealth.capture_protection,
            render: IndicatorRenderParams {
                width: cfg.board_region.width.max(80) as u32,
                height: cfg.board_region.height.max(80) as u32,
                lines,
                flipped,
                focus_uci,
                show_reply: show_ind && cfg.show_pv_reply,
                threats: if show_ind { self.threats.clone() } else { Vec::new() },
                last_grade: if show_ind && cfg.show_move_grades {
                    self.last_grade.clone()
                } else {
                    None
                },
                colors: cfg.colors,
                show_eval_pill: true,
                selected_square: None,
                primary_uci: prim_uci,
                pill_suffix: pill_sfx,
            },
        });
    }

    fn mark_board_dirty(&self) {
        self.shared_cap.lock().unwrap().board_dirty = true;
    }

    fn commit_manual_move(&mut self, prev_gs: GameState, mv: Move) {
        if self.tracker.push_manual_move(mv.clone()) {
            let (curr_gs, _, _) = self.tracker.snapshot();
            self.fen_input = curr_gs.fen();
            self.pending_move_eval = Some((prev_gs, curr_gs.clone(), mv.clone()));
            self.recompute_threats();
            let uci = mv.to_uci(CastlingMode::Standard).to_string();
            self.trigger_analysis(Some(curr_gs.fen()), &format!("manual {uci}"));
        }
        self.mark_board_dirty();
    }

    fn undo_move(&mut self) {
        if let Some(mv) = self.tracker.pop_manual_move() {
            self.cancel_automove("undone", true);
            let (gs, _, _) = self.tracker.snapshot();
            self.selected_square = None;
            self.pending_move_eval = None;
            self.fen_input = gs.fen();
            self.recompute_threats();
            let uci = mv.to_uci(CastlingMode::Standard).to_string();
            self.trigger_analysis(Some(gs.fen()), &format!("undo {uci}"));
            self.mark_board_dirty();
        }
    }

    fn sync_startpos(&mut self) {
        self.tracker.reset_startpos(None);
        let (gs, _, _) = self.tracker.snapshot();
        self.selected_square = None;
        self.reset_game_session_state(true);
        self.fen_input = gs.fen();
        self.recompute_threats();
        self.trigger_analysis(Some(gs.fen()), "sync startpos");
        self.mark_board_dirty();
        self.notify("Synced starting board", theme::OK_MUTED);
    }

    fn flip_board(&mut self) {
        self.cancel_automove("", true);
        let (_, cur_fl, _) = self.tracker.snapshot();
        let new_fl = !cur_fl;
        let pref = if new_fl { "black" } else { "white" };
        self.tracker.set_orientation_pref(pref);
        self.tracker.set_flipped(new_fl);
        self.config_store.update(|c| c.orientation = pref.to_string(), true);
        self.recompute_threats();
        self.mark_board_dirty();
        self.sync_board_overlay();
        self.notify(
            if new_fl { "Black bottom" } else { "White bottom" },
            theme::TEXT_MUTED,
        );
    }

    fn flip_turn(&mut self) {
        self.cancel_automove("", true);
        self.tracker.flip_turn();
        let (gs, _, _) = self.tracker.snapshot();
        self.pending_move_eval = None;
        self.fen_input = gs.fen();
        self.recompute_threats();
        self.trigger_analysis(Some(gs.fen()), "flip turn");
        self.mark_board_dirty();
        self.notify(
            if gs.current.turn() == Color::White {
                "Turn: White"
            } else {
                "Turn: Black"
            },
            theme::TEXT_MUTED,
        );
    }

    fn capture_current_board_rgb(&self) -> (Option<RgbImage>, bool) {
        let cfg = self.config_store.snapshot();
        if cfg.target_window.enabled {
            let cached_hwnd = self.shared_cap.lock().unwrap().target_hwnd;
            let Some(win) = resolve_allowed_window(
                true,
                &cfg.target_window.exe,
                &cfg.target_window.title,
                cached_hwnd,
                self.root_hwnd,
            ) else {
                return (None, true);
            };
            let rgb = capture_board_from_window(
                win.hwnd,
                cfg.target_window.rel_left,
                cfg.target_window.rel_top,
                cfg.target_window.rel_width,
                cfg.target_window.rel_height,
                &[self.root_hwnd],
            );
            return (rgb, false);
        }
        let reg = &cfg.board_region;
        (capture_board_rgb(reg.left, reg.top, reg.width, reg.height), false)
    }

    fn resync_now(&mut self) {
        let (mut rgb_opt, win_closed) = self.capture_current_board_rgb();
        if win_closed {
            self.notify("Allowed window is closed", theme::WARN_MUTED);
            return;
        }
        if rgb_opt.is_none() {
            rgb_opt = self.shared_cap.lock().unwrap().latest_rgb.clone();
        }
        let Some(rgb) = rgb_opt else {
            self.notify("No board frame available — select Area or Find", theme::WARN_MUTED);
            return;
        };
        let vres = self.tracker.force_resync(&rgb);
        {
            let mut sc = self.shared_cap.lock().unwrap();
            sc.latest_rgb = Some(rgb);
            sc.latest_preview_rgb = None;
            sc.was_synced = vres.synced;
            sc.latest_vision = Some(vres.clone());
            sc.frame_dirty = true;
            sc.board_dirty = true;
        }
        if !vres.synced {
            self.on_board_diverged("no chessboard detected");
            self.notify("Could not detect board — adjust Area or Find", theme::WARN_MUTED);
            return;
        }
        let (gs, fl, _) = self.tracker.snapshot();
        {
            self.shared_cap.lock().unwrap().last_seen_state = (gs.fen(), fl);
        }
        self.reset_game_session_state(true);
        self.fen_input = gs.fen();
        self.recompute_threats();
        self.trigger_analysis(Some(gs.fen()), "resync");
        self.notify("Board resynced", theme::OK_MUTED);
    }

    fn analyze_once(&mut self) {
        let (rgb_opt, win_closed) = self.capture_current_board_rgb();
        if win_closed {
            self.notify("Allowed window is closed", theme::WARN_MUTED);
            return;
        }
        if let Some(rgb) = rgb_opt {
            let mut vres = self.tracker.process_frame(&rgb, true);
            if !vres.synced || vres.diverged {
                vres = self.tracker.force_resync(&rgb);
            }
            {
                let mut sc = self.shared_cap.lock().unwrap();
                sc.latest_rgb = Some(rgb);
                sc.latest_preview_rgb = None;
                sc.was_synced = vres.synced;
                sc.latest_vision = Some(vres.clone());
                sc.frame_dirty = true;
                sc.board_dirty = true;
            }
            if !vres.synced {
                self.arrow_hide_deadline = None;
                self.arrows_visible = false;
                self.latest_analysis = None;
                self.best_move_txt = "Best: no board".to_string();
                self.eval_info_txt = "No board synced".to_string();
                self.set_status("no board synced", theme::WARN_MUTED);
                self.sync_board_overlay();
                self.notify("No chessboard detected — adjust Area or Find", theme::WARN_MUTED);
                return;
            }
            if vres.changed {
                self.fen_input = vres.board.fen();
                self.recompute_threats();
            }
        }
        let (gs, _, _) = self.tracker.snapshot();
        self.trigger_analysis(Some(gs.fen()), "manual analyze");
    }

    fn auto_find_board(&mut self, silent: bool) -> bool {
        let cfg = self.config_store.snapshot();
        let tw = &cfg.target_window;
        if !tw.enabled || !tw.allow_auto_find {
            if !silent {
                self.notify("Enable Window Lock & Allow Auto-Find in Board tab", theme::WARN_MUTED);
            }
            self.log_debug("WINDOW", "Auto-Find blocked: target window or Auto-Find not allowed.");
            return false;
        }
        let cached = self.shared_cap.lock().unwrap().target_hwnd;
        let Some(win) = resolve_allowed_window(true, &tw.exe, &tw.title, cached, self.root_hwnd) else {
            self.shared_cap.lock().unwrap().target_hwnd = 0;
            if !silent {
                self.notify("Allowed window is closed or missing", theme::WARN_MUTED);
            }
            return false;
        };
        self.shared_cap.lock().unwrap().target_hwnd = win.hwnd;
        let Some(win_rgb) = capture_window_rgb(win.hwnd, &[self.root_hwnd]) else {
            if !silent {
                self.notify("Could not capture target window", theme::WARN_MUTED);
            }
            return false;
        };
        let Some((rl, rt, bw, bh)) = find_chessboard_in_rgb(&win_rgb) else {
            if !silent {
                self.notify("No 8x8 board found in target window", theme::WARN_MUTED);
            }
            self.log_debug("WINDOW", "Auto-Find scanned allowed window: no 8x8 board found.");
            return false;
        };
        let (wl, wt, _, _) = win.rect;
        let abs_l = wl + rl;
        let abs_t = wt + rt;
        self.config_store.update(
            |c| {
                c.board_region = BoardRegion {
                    left: abs_l,
                    top: abs_t,
                    width: bw,
                    height: bh,
                };
                c.target_window.rel_left = rl;
                c.target_window.rel_top = rt;
                c.target_window.rel_width = bw;
                c.target_window.rel_height = bh;
            },
            true,
        );

        self.tracker.clear_sync();
        self.arrow_hide_deadline = None;
        self.arrows_visible = false;
        {
            let mut sc = self.shared_cap.lock().unwrap();
            sc.was_synced = false;
            sc.last_seen_state = (String::new(), self.tracker.snapshot().1);
        }

        if let Some(crop) = capture_board_from_window(win.hwnd, rl, rt, bw, bh, &[self.root_hwnd]) {
            let _ = self.tracker.process_frame(&crop, false);
            let vres = self.tracker.process_frame(&crop, false);
            {
                let mut sc = self.shared_cap.lock().unwrap();
                sc.latest_rgb = Some(crop);
                sc.latest_preview_rgb = None;
                sc.was_synced = vres.synced;
                sc.latest_vision = Some(vres.clone());
                sc.frame_dirty = true;
                sc.board_dirty = true;
            }
            if vres.synced {
                let transitions = build_transitions(&vres.board, &vres.moves_pushed);
                self.shared_cap.lock().unwrap().last_seen_state = (vres.board.fen(), vres.flipped);
                self.on_board_changed(vres.board, "auto-found board", transitions);
            }
        }
        self.sync_board_overlay();
        self.mark_board_dirty();
        if !silent {
            self.notify(&format!("Found board: {bw}×{bh}"), theme::OK_MUTED);
        }
        self.log_debug("WINDOW", &format!("Auto-found board: {rl},{rt} {bw}x{bh}"));
        true
    }

    fn start_area_pick(&mut self) {
        if self.area_sel_rx.is_some() {
            return;
        }
        let prot = self.config_store.snapshot().stealth.capture_protection;
        self.is_hidden.store(true, Ordering::SeqCst);
        show_hide_window_win32(self.root_hwnd, false);
        self.area_sel_rx = Some(spawn_area_selector(prot));
    }

    fn apply_engine_settings(&mut self) {
        let movetime = self.movetime_input.trim().parse::<i32>().unwrap_or(650);
        let depth = self.depth_input.trim().parse::<i32>().unwrap_or(18);
        let overhead = self.overhead_input.trim().parse::<i32>().unwrap_or(50);
        let tol = self.tolerance_input.trim().parse::<i32>().unwrap_or(35);
        let sf_path = self.sf_path_input.trim().to_string();

        self.config_store.update(
            |c| {
                c.engine.movetime_ms = movetime;
                c.engine.depth_limit = depth;
                c.engine.move_overhead = overhead;
                c.engine.focus_tolerance_cp = tol;
                c.engine.stockfish_path = sf_path;
            },
            true,
        );
        self.analysis_cache.clear();
        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let eff_mpv = if eng.humanize_mode != "off" {
            eng.multipv.clamp(4, 5)
        } else {
            eng.multipv
        };
        self.engine.configure(
            EngineOpts {
                threads: eng.threads,
                hash_mb: eng.hash_mb,
                multipv: eff_mpv,
                skill_level: eng.skill_level,
                move_overhead: eng.move_overhead,
                limit_strength: eng.limit_strength,
                uci_elo: eng.uci_elo,
            },
            &eng.stockfish_path,
        );
        let (gs, _, _) = self.tracker.snapshot();
        self.trigger_analysis(Some(gs.fen()), "engine updated");
        self.notify("Stockfish updated", theme::OK_MUTED);
    }

    fn toggle_watch(&mut self) {
        let new_val = !self.watch_active.load(Ordering::Relaxed);
        self.watch_active.store(new_val, Ordering::SeqCst);
        self.config_store.update(|c| c.auto_watch = new_val, true);
        if !new_val {
            self.cancel_automove("watch paused", true);
        } else {
            self.tracker.invalidate_raw_grid();
            let (_, fl, _) = self.tracker.snapshot();
            self.shared_cap.lock().unwrap().last_seen_state = (String::new(), fl);
            self.mark_board_dirty();
        }
        self.set_status(
            if new_val { "auto watching" } else { "paused" },
            theme::TEXT_MUTED,
        );
    }

    fn toggle_overlay(&mut self) {
        let mut enabled = false;
        self.config_store.update(
            |c| {
                c.stealth.show_board_overlay = !c.stealth.show_board_overlay;
                enabled = c.stealth.show_board_overlay;
            },
            true,
        );
        self.sync_board_overlay();
        self.notify(
            if enabled { "Board overlay ON" } else { "Board overlay OFF" },
            theme::TEXT_MUTED,
        );
    }

    fn hide_to_tray(&mut self) {
        self.is_hidden.store(true, Ordering::SeqCst);
        show_hide_window_win32(self.root_hwnd, false);
    }

    fn hide_everything(&mut self) {
        self.hide_to_tray();
        self.config_store
            .update(|c| c.stealth.show_board_overlay = false, false);
        self.sync_board_overlay();
    }

    fn toggle_window(&mut self) {
        let hidden = self.is_hidden.load(Ordering::Relaxed);
        if hidden {
            self.is_hidden.store(false, Ordering::SeqCst);
            show_hide_window_win32(self.root_hwnd, true);
            let cfg = self.config_store.snapshot();
            apply_dark_titlebar(self.root_hwnd);
            apply_capture_protection(self.root_hwnd, cfg.stealth.capture_protection);
            self.mark_board_dirty();
        } else {
            self.hide_to_tray();
        }
    }

    fn panic_exit(&mut self, ctx: &egui::Context) {
        if self.exiting.swap(true, Ordering::SeqCst) {
            return;
        }
        self.arrow_hide_deadline = None;
        self.cancel_automove("", true);
        if self.config_store.snapshot().stealth.clear_clipboard_on_panic {
            clear_clipboard();
        }
        self.board_overlay.shutdown();
        self.engine.stop_process();
        self.tray.stop();
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        std::process::exit(0);
    }

    fn quit_app(&mut self, ctx: &egui::Context) {
        if self.exiting.swap(true, Ordering::SeqCst) {
            return;
        }
        self.arrow_hide_deadline = None;
        self.cancel_automove("", true);
        self.board_overlay.shutdown();
        self.engine.stop_process();
        self.tray.stop();
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    fn process_background_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.cap_rx.try_recv() {
            match ev {
                CaptureEvent::BoardChanged {
                    gs,
                    reason,
                    transitions,
                } => {
                    self.on_board_changed(gs, &reason, transitions);
                }
                CaptureEvent::BoardDiverged(reason) => {
                    self.on_board_diverged(&reason);
                }
                CaptureEvent::AutoFindRequested => {
                    if self.last_autofind_try.elapsed() >= Duration::from_secs_f32(1.5) {
                        self.last_autofind_try = Instant::now();
                        self.auto_find_board(true);
                    }
                }
                CaptureEvent::Log(tag, msg) => {
                    if tag == "AUTO_MOVE" {
                        let am_on = self.config_store.snapshot().detectable.auto_move;
                        self.automove_status = if am_on { msg.clone() } else { "off".to_string() };
                        self.automove_status_col = if msg.starts_with("auto-moved") {
                            theme::OK_MUTED
                        } else {
                            theme::WARN_MUTED
                        };
                    }
                    self.log_debug(&tag, &msg);
                }
            }
        }

        while let Ok(ev) = self.engine_rx.try_recv() {
            match ev {
                EngineEvent::Result(res) => self.on_analysis_update(res),
                EngineEvent::Error(err) => {
                    self.set_status("engine error", theme::ERR_MUTED);
                    self.log_debug("ERROR", &err);
                    self.notify(&err, theme::ERR_MUTED);
                }
            }
        }

        while let Ok(cmd) = self.tray_rx.try_recv() {
            match cmd {
                TrayCommand::ToggleWindow => self.toggle_window(),
                TrayCommand::ToggleOverlay => self.toggle_overlay(),
                TrayCommand::HideAll => self.hide_everything(),
                TrayCommand::PanicExit => self.panic_exit(ctx),
                TrayCommand::Quit => self.quit_app(ctx),
            }
        }

        while let Ok(msg) = self.hotkey_rx.try_recv() {
            match msg {
                HotkeyMsg::Rebound(field, combo) => {
                    self.notify(
                        &format!("Bound {}: {combo}", field.replace("_key", "")),
                        theme::OK_MUTED,
                    );
                }
                HotkeyMsg::RebindCancelled(_) => {}
                HotkeyMsg::Action(act) => match act {
                    HotkeyAction::Analyze => self.analyze_once(),
                    HotkeyAction::ToggleWatch => self.toggle_watch(),
                    HotkeyAction::ToggleOverlay => self.toggle_overlay(),
                    HotkeyAction::FlipBoard => self.flip_board(),
                    HotkeyAction::SyncStart => self.sync_startpos(),
                    HotkeyAction::ToggleWindow => self.toggle_window(),
                    HotkeyAction::HideAll => self.hide_everything(),
                    HotkeyAction::Panic => self.panic_exit(ctx),
                },
            }
        }

        if let Some(ref rx) = self.area_sel_rx {
            if let Ok(res) = rx.try_recv() {
                self.area_sel_rx = None;
                if let Some(reg) = res {
                    let target_hwnd = self.shared_cap.lock().unwrap().target_hwnd;
                    let wrect = if target_hwnd != 0 {
                        crate::win32_utils::get_window_rect(target_hwnd)
                    } else {
                        None
                    };
                    self.config_store.update(
                        |c| {
                            c.board_region = reg.clone();
                            if c.target_window.enabled {
                                if let Some((wl, wt, _, _)) = wrect {
                                    c.target_window.rel_left = (reg.left - wl).max(0);
                                    c.target_window.rel_top = (reg.top - wt).max(0);
                                    c.target_window.rel_width = reg.width;
                                    c.target_window.rel_height = reg.height;
                                }
                            }
                        },
                        true,
                    );
                    self.tracker.clear_sync();
                    {
                        let mut sc = self.shared_cap.lock().unwrap();
                        sc.was_synced = false;
                        sc.last_seen_state = (String::new(), self.tracker.snapshot().1);
                    }
                    self.arrow_hide_deadline = None;
                    self.arrows_visible = false;
                    self.latest_analysis = None;
                    self.sync_board_overlay();
                    self.mark_board_dirty();
                    self.notify(&format!("Board area: {}×{}", reg.width, reg.height), theme::OK_MUTED);
                }
                self.is_hidden.store(false, Ordering::SeqCst);
                show_hide_window_win32(self.root_hwnd, true);
                apply_dark_titlebar(self.root_hwnd);
                let prot = self.config_store.snapshot().stealth.capture_protection;
                apply_capture_protection(self.root_hwnd, prot);
            }
        }

        // Timers: human pacing reveal, arrow auto-hide, auto-move
        let now = Instant::now();
        if let Some((deadline, exp_fen, depth)) = self.human_delay_deadline.clone() {
            if now >= deadline {
                self.human_delay_deadline = None;
                let (gs, _, _) = self.tracker.snapshot();
                if gs.fen() == exp_fen {
                    if let Some(p) = self.pending_human_payload.take() {
                        if p.fen == exp_fen {
                            let am_uci = p.automove_uci.clone();
                            let am_san = p.automove_san.clone();
                            self.apply_display_payload(p);
                            self.arrows_visible = true;
                            self.mark_board_dirty();
                            self.set_status(&format!("ready · d{depth}"), theme::OK_MUTED);
                            self.sync_board_overlay();
                            self.schedule_arrow_hide();
                            if !am_uci.is_empty() {
                                self.maybe_schedule_automove(&exp_fen, &am_uci, &am_san);
                            }
                        }
                    }
                } else {
                    self.pending_human_payload = None;
                }
            }
        }

        if let Some(deadline) = self.arrow_hide_deadline {
            if now >= deadline {
                self.arrow_hide_deadline = None;
                self.arrows_visible = false;
                self.mark_board_dirty();
                self.sync_board_overlay();
            }
        }

        if let Some((deadline, exp_fen, uci, san)) = self.automove_deadline.clone() {
            if now >= deadline {
                self.execute_scheduled_automove(&exp_fen, &uci, &san);
            }
        }

        self.toasts.retain(|t| now < t.expires_at);
    }

    fn refresh_preview_texture(&mut self, ctx: &egui::Context) {
        let cfg = self.config_store.snapshot();
        let use_2d = self.preview_mode_board.load(Ordering::Relaxed);
        let (gs, flipped, _) = self.tracker.snapshot();
        let (rgb_cap, dirty) = {
            let mut sc = self.shared_cap.lock().unwrap();
            let d = sc.frame_dirty || sc.board_dirty;
            sc.frame_dirty = false;
            sc.board_dirty = false;
            let img = sc.latest_preview_rgb.clone().or_else(|| sc.latest_rgb.clone());
            (img, d)
        };

        let key = format!(
            "{}|{}|{}|{}|{}|{:?}|{}",
            use_2d,
            gs.fen(),
            flipped,
            self.arrows_visible,
            self.preview_pv_uci,
            self.selected_square,
            self.latest_analysis.as_ref().map_or(0, |a| a.depth)
        );
        if !dirty && self.preview_texture.is_some() && self.last_rendered_key == key {
            return;
        }
        self.last_rendered_key = key;

        let base_opt: Option<RgbImage> = if use_2d {
            Some(render_2d_board_rgb(
                &gs.current,
                gs.moves.last(),
                flipped,
                BOARD_PX,
            ))
        } else {
            rgb_cap.map(|im| {
                if im.width() == BOARD_PX && im.height() == BOARD_PX {
                    im
                } else {
                    image::imageops::resize(
                        &im,
                        BOARD_PX,
                        BOARD_PX,
                        image::imageops::FilterType::Triangle,
                    )
                }
            })
        };

        let Some(mut base) = base_opt else {
            self.preview_texture = None;
            return;
        };

        let show_ind = self.arrows_visible
            && self.latest_analysis.as_ref().map_or(false, |a| a.done);
        let lines = if show_ind {
            self.latest_analysis
                .as_ref()
                .map_or_else(Vec::new, |a| a.lines.clone())
        } else {
            Vec::new()
        };
        let hum_active =
            show_ind && self.human_choice.as_ref().map_or(false, |c| c.mode != "off");
        let prim_uci = if hum_active {
            self.human_choice
                .as_ref()
                .map_or(String::new(), |c| c.move_uci.clone())
        } else {
            String::new()
        };
        let eff_focus = self.resolve_display_focus_uci(show_ind, &lines, hum_active, &prim_uci);

        if let Some(ind) = render_board_indicators_premul(&IndicatorRenderParams {
            width: BOARD_PX,
            height: BOARD_PX,
            lines,
            flipped,
            focus_uci: eff_focus,
            show_reply: show_ind && cfg.show_pv_reply,
            threats: if show_ind { self.threats.clone() } else { Vec::new() },
            last_grade: if show_ind && cfg.show_move_grades {
                self.last_grade.clone()
            } else {
                None
            },
            colors: cfg.colors,
            show_eval_pill: false,
            selected_square: self.selected_square,
            primary_uci: prim_uci,
            pill_suffix: String::new(),
        }) {
            composite_indicators_onto_rgb(&mut base, &ind);
        }

        let color_img = egui::ColorImage::from_rgb(
            [BOARD_PX as usize, BOARD_PX as usize],
            base.as_raw(),
        );
        self.preview_texture = Some(ctx.load_texture(
            "chessx_preview_board",
            color_img,
            egui::TextureOptions::LINEAR,
        ));
    }

    fn card_frame() -> egui::Frame {
        egui::Frame::none()
            .fill(theme::BG_CARD)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER))
            .rounding(egui::Rounding::same(6.0))
            .inner_margin(egui::Margin::symmetric(8.0, 6.0))
    }

    fn render_preview_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut cfg = self.config_store.snapshot();

        // Top control card
        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                let mut watch = self.watch_active.load(Ordering::Relaxed);
                if ui.checkbox(&mut watch, egui::RichText::new("Watch").strong().size(11.0)).changed() {
                    self.toggle_watch();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Area").clicked() {
                        self.start_area_pick();
                    }
                    if ui.button("Find").clicked() {
                        self.auto_find_board(false);
                    }
                    if ui.button("Flip").clicked() {
                        self.flip_board();
                    }
                    if ui.button("Resync").clicked() {
                        self.resync_now();
                    }
                    if ui.button("Sync").clicked() {
                        self.sync_startpos();
                    }
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Analyze").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.analyze_once();
                    }
                });
            });

            ui.add_space(2.0);
            ui.horizontal(|ui| {
                let is_2d = self.preview_mode_board.load(Ordering::Relaxed);
                if ui.selectable_label(!is_2d, "Live").clicked() && is_2d {
                    self.preview_mode_board.store(false, Ordering::SeqCst);
                    self.config_store.update(|c| c.preview_mode = "live".to_string(), true);
                    self.mark_board_dirty();
                }
                if ui.selectable_label(is_2d, "2D").clicked() && !is_2d {
                    self.preview_mode_board.store(true, Ordering::SeqCst);
                    self.config_store.update(|c| c.preview_mode = "board".to_string(), true);
                    self.mark_board_dirty();
                }

                let diag = self.tracker.get_diagnostics();
                let (fps, t_stat, v_stat) = {
                    let sc = self.shared_cap.lock().unwrap();
                    (
                        sc.measured_fps,
                        sc.target_status.clone(),
                        sc.latest_vision.as_ref().map(|v| v.status_text.clone()),
                    )
                };
                let status_s = if cfg.target_window.enabled && !t_stat.is_empty() && t_stat != "locked" {
                    t_stat
                } else {
                    v_stat.unwrap_or_else(|| {
                        if diag.synced { "synced".to_string() } else { "awaiting board".to_string() }
                    })
                };
                let st_col = if diag.diverged || status_s.contains("out of sync") || status_s.contains("no board") {
                    theme::ERR_MUTED
                } else if diag.synced {
                    theme::OK_MUTED
                } else {
                    theme::TEXT_DIM
                };

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut ov_on = cfg.stealth.show_board_overlay;
                    if ui.checkbox(&mut ov_on, "Overlay").changed() {
                        self.toggle_overlay();
                    }
                    ui.label(
                        egui::RichText::new(format!("● {fps:.1} fps · {status_s}"))
                            .size(10.0)
                            .color(st_col),
                    );
                });
            });

            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Analyze:").size(10.0).color(theme::TEXT_DIM));
                let cur_side = match cfg.analyze_sides.as_str() {
                    "white" => "White",
                    "black" => "Black",
                    _ => "Both",
                };
                egui::ComboBox::from_id_salt("cb_analyze_sides")
                    .selected_text(cur_side)
                    .width(56.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in [("both", "Both"), ("white", "White"), ("black", "Black")] {
                            if ui.selectable_label(cfg.analyze_sides == val, lbl).clicked() {
                                self.config_store.update(|c| c.analyze_sides = val.to_string(), true);
                            }
                        }
                    });

                ui.label(egui::RichText::new("Threats:").size(10.0).color(theme::TEXT_DIM));
                let cur_th = match cfg.threats_mode.as_str() {
                    "off" => "Off",
                    "you" => "You",
                    "opp" => "Opp",
                    _ => "Both",
                };
                egui::ComboBox::from_id_salt("cb_threats_mode")
                    .selected_text(cur_th)
                    .width(50.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in [("off", "Off"), ("you", "You"), ("opp", "Opp"), ("both", "Both")] {
                            if ui.selectable_label(cfg.threats_mode == val, lbl).clicked() {
                                self.config_store.update(|c| c.threats_mode = val.to_string(), true);
                                self.recompute_threats();
                                self.mark_board_dirty();
                                self.sync_board_overlay();
                            }
                        }
                    });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut rep = cfg.show_pv_reply;
                    if ui.checkbox(&mut rep, "Reply").changed() {
                        self.config_store.update(
                            |c| {
                                c.show_pv_reply = rep;
                                c.colors.show_reply = rep;
                            },
                            true,
                        );
                        self.mark_board_dirty();
                        self.sync_board_overlay();
                    }
                    let mut grd = cfg.show_move_grades;
                    if ui.checkbox(&mut grd, "Grades").changed() {
                        self.config_store.update(|c| c.show_move_grades = grd, true);
                        self.mark_board_dirty();
                        self.sync_board_overlay();
                    }
                });
            });

            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Bottom:").size(10.0).color(theme::TEXT_DIM));
                let ori_lbl = match cfg.orientation.as_str() {
                    "white" => "White Bottom",
                    "black" => "Black Bottom",
                    _ => "Auto",
                };
                egui::ComboBox::from_id_salt("cb_orientation_prev")
                    .selected_text(ori_lbl)
                    .width(86.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in [("auto", "Auto"), ("white", "White Bottom"), ("black", "Black Bottom")] {
                            if ui.selectable_label(cfg.orientation == val, lbl).clicked() {
                                self.tracker.set_orientation_pref(val);
                                self.config_store.update(|c| c.orientation = val.to_string(), true);
                                if val == "auto" {
                                    if let Some(rgb) = self.shared_cap.lock().unwrap().latest_rgb.clone() {
                                        self.tracker.clear_sync();
                                        let _ = self.tracker.process_frame(&rgb, false);
                                        let _ = self.tracker.process_frame(&rgb, false);
                                    }
                                }
                                self.recompute_threats();
                                self.mark_board_dirty();
                                self.sync_board_overlay();
                            }
                        }
                    });

                ui.label(egui::RichText::new("Human:").size(10.0).color(theme::TEXT_DIM));
                let hum_lbl = match cfg.engine.humanize_mode.as_str() {
                    "gm" => "GM",
                    "master" => "Master",
                    "club" => "Club",
                    "casual" => "Casual",
                    _ => "Off",
                };
                egui::ComboBox::from_id_salt("cb_human_quick")
                    .selected_text(hum_lbl)
                    .width(60.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in [
                            ("off", "Off"),
                            ("gm", "GM"),
                            ("master", "Master"),
                            ("club", "Club"),
                            ("casual", "Casual"),
                        ] {
                            if ui.selectable_label(cfg.engine.humanize_mode == val, lbl).clicked() {
                                self.apply_humanize_change(val);
                            }
                        }
                    });

                let (gs, flipped, _) = self.tracker.snapshot();
                let side_s = if flipped { "B↓" } else { "W↓" };
                let turn_s = if gs.current.turn() == Color::White { "W" } else { "B" };
                let mode_s = if self.tracker.orientation_pref() == "auto" {
                    "Auto"
                } else {
                    "Lock"
                };

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{side_s}·{turn_s} ({mode_s})"))
                            .strong()
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                    if ui.button("W↔B").clicked() {
                        self.flip_turn();
                    }
                });
            });
        });

        ui.add_space(4.0);
        self.refresh_preview_texture(ctx);

        // Center stage: Eval bar + 360x360 Board
        Self::card_frame().show(ui, |ui| {
            let (gs, flipped, _) = self.tracker.snapshot();
            let lines: Vec<PVLine> = self
                .latest_analysis
                .as_ref()
                .filter(|a| a.done)
                .map_or_else(Vec::new, |a| a.lines.clone());

            ui.horizontal(|ui| {
                // Eval bar (20x360)
                let (eval_rect, _) =
                    ui.allocate_exact_size(egui::vec2(20.0, BOARD_PX as f32), egui::Sense::hover());
                let painter = ui.painter_at(eval_rect);
                let top_cp = lines.first().map_or(0.0, |l| l.white_pov_cp);
                let white_frac = (0.5 + 0.5 * (top_cp / 400.0).tanh()).clamp(0.03, 0.97) as f32;
                let s = BOARD_PX as f32;
                if !flipped {
                    let split_y = eval_rect.top() + s * (1.0 - white_frac);
                    painter.rect_filled(
                        egui::Rect::from_min_max(eval_rect.min, egui::pos2(eval_rect.right(), split_y)),
                        0.0,
                        egui::Color32::from_rgb(0x1E, 0x20, 0x28),
                    );
                    painter.rect_filled(
                        egui::Rect::from_min_max(egui::pos2(eval_rect.left(), split_y), eval_rect.max),
                        0.0,
                        egui::Color32::from_rgb(0xE4, 0xE4, 0xE7),
                    );
                } else {
                    let split_y = eval_rect.top() + s * white_frac;
                    painter.rect_filled(
                        egui::Rect::from_min_max(eval_rect.min, egui::pos2(eval_rect.right(), split_y)),
                        0.0,
                        egui::Color32::from_rgb(0xE4, 0xE4, 0xE7),
                    );
                    painter.rect_filled(
                        egui::Rect::from_min_max(egui::pos2(eval_rect.left(), split_y), eval_rect.max),
                        0.0,
                        egui::Color32::from_rgb(0x1E, 0x20, 0x28),
                    );
                }
                if let Some(top_pv) = lines.first() {
                    let score_s = match top_pv.mate_in {
                        Some(m) if m != 0 => format!("M{}", m.abs()),
                        _ => {
                            let v = top_pv.white_pov_cp.abs() / 100.0;
                            if v < 10.0 { format!("{v:.1}") } else { format!("{v:.0}") }
                        }
                    };
                    let white_win = top_cp >= 0.0;
                    let text_col = if white_win {
                        egui::Color32::from_rgb(0x18, 0x18, 0x1D)
                    } else {
                        egui::Color32::from_rgb(0xE4, 0xE4, 0xE7)
                    };
                    let ty = if (white_win && !flipped) || (!white_win && flipped) {
                        eval_rect.bottom() - 10.0
                    } else {
                        eval_rect.top() + 10.0
                    };
                    painter.text(
                        egui::pos2(eval_rect.center().x, ty),
                        egui::Align2::CENTER_CENTER,
                        score_s,
                        egui::FontId::proportional(9.0),
                        text_col,
                    );
                }

                // 360x360 board canvas
                let (board_rect, resp) = ui.allocate_exact_size(
                    egui::vec2(BOARD_PX as f32, BOARD_PX as f32),
                    egui::Sense::click(),
                );
                let bpainter = ui.painter_at(board_rect);
                if let Some(ref tex) = self.preview_texture {
                    bpainter.image(
                        tex.id(),
                        board_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                } else {
                    bpainter.rect_filled(board_rect, 0.0, egui::Color32::from_rgb(14, 14, 18));
                    bpainter.text(
                        board_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Awaiting live screen capture...",
                        egui::FontId::proportional(13.0),
                        theme::TEXT_DIM,
                    );
                }

                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let sq_px = BOARD_PX as f32 / 8.0;
                        let col = ((pos.x - board_rect.left()) / sq_px).floor().clamp(0.0, 7.0) as usize;
                        let row = ((pos.y - board_rect.top()) / sq_px).floor().clamp(0.0, 7.0) as usize;
                        let sq = crate::vision::square_coords(row, col, flipped);
                        let shift = ctx.input(|i| i.modifiers.shift);
                        if shift {
                            self.edit_square_prompt = Some(sq);
                        } else {
                            self.handle_board_left_click(sq, &gs);
                        }
                    }
                }
                if resp.secondary_clicked() {
                    self.undo_move();
                }
            });
        });

        // Promotion & Shift+Click Square Editor popups
        if let Some((from_sq, to_sq, prev_gs)) = self.promotion_prompt.clone() {
            egui::Window::new("Promote Pawn")
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        for (role, lbl) in [
                            (Role::Queen, "Queen"),
                            (Role::Knight, "Knight"),
                            (Role::Rook, "Rook"),
                            (Role::Bishop, "Bishop"),
                        ] {
                            if ui.button(lbl).clicked() {
                                let mv = Move::Normal {
                                    role: Role::Pawn,
                                    from: from_sq,
                                    capture: prev_gs.current.board().piece_at(to_sq).map(|p| p.role),
                                    to: to_sq,
                                    promotion: Some(role),
                                };
                                self.promotion_prompt = None;
                                self.commit_manual_move(prev_gs.clone(), mv);
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.promotion_prompt = None;
                        }
                    });
                });
        }

        if let Some(sq) = self.edit_square_prompt {
            let sq_name = sq.to_string();
            egui::Window::new(format!("Edit Square {sq_name}"))
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    if ui.button("Clear Square").clicked() {
                        self.tracker.set_square_piece(sq, None);
                        self.edit_square_prompt = None;
                        let (nb, _, _) = self.tracker.snapshot();
                        self.fen_input = nb.fen();
                        self.recompute_threats();
                        self.trigger_analysis(Some(nb.fen()), &format!("edit {sq_name}"));
                        self.mark_board_dirty();
                    }
                    for (col_c, cname) in [(Color::White, "W"), (Color::Black, "B")] {
                        ui.horizontal(|ui| {
                            for (role, rname) in [
                                (Role::Queen, "Q"),
                                (Role::Rook, "R"),
                                (Role::Bishop, "B"),
                                (Role::Knight, "N"),
                                (Role::Pawn, "P"),
                                (Role::King, "K"),
                            ] {
                                if ui.button(format!("{cname}{rname}")).clicked() {
                                    self.tracker.set_square_piece(
                                        sq,
                                        Some(Piece {
                                            color: col_c,
                                            role,
                                        }),
                                    );
                                    self.edit_square_prompt = None;
                                    let (nb, _, _) = self.tracker.snapshot();
                                    self.fen_input = nb.fen();
                                    self.recompute_threats();
                                    self.trigger_analysis(Some(nb.fen()), &format!("edit {sq_name}"));
                                    self.mark_board_dirty();
                                }
                            }
                        });
                    }
                    if ui.button("Close").clicked() {
                        self.edit_square_prompt = None;
                    }
                });
        }

        ui.add_space(4.0);

        // Stockfish Readout Card
        Self::card_frame().show(ui, |ui| {
            let pv1_col = parse_hex_rgba(&cfg.colors.pv1, 255);
            let focus_col = parse_hex_rgba(&cfg.colors.focus, 255);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&self.best_move_txt)
                        .strong()
                        .size(14.0)
                        .color(egui::Color32::from_rgb(pv1_col[0], pv1_col[1], pv1_col[2])),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(&self.eval_info_txt)
                            .strong()
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                    );
                });
            });

            let acc_txt = self.accuracy_summary_text();
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&self.focus_line_txt)
                        .size(10.5)
                        .color(egui::Color32::from_rgb(focus_col[0], focus_col[1], focus_col[2])),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(acc_txt).size(10.0).color(theme::TEXT_MUTED));
                });
            });

            // WDL bar
            let (wdl_rect, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width().max(120.0), 5.0),
                egui::Sense::hover(),
            );
            let (wp, dp, bp) = Self::compute_wdl_fractions(self.top_pv_for_wdl.as_ref());
            let wpainter = ui.painter_at(wdl_rect);
            let w_tot = wdl_rect.width();
            let x_w = wdl_rect.left() + w_tot * wp;
            let x_d = wdl_rect.left() + w_tot * (wp + dp);
            let _ = bp;
            wpainter.rect_filled(
                egui::Rect::from_min_max(wdl_rect.min, egui::pos2(x_w, wdl_rect.bottom())),
                0.0,
                theme::WDL_W,
            );
            wpainter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x_w, wdl_rect.top()), egui::pos2(x_d, wdl_rect.bottom())),
                0.0,
                theme::WDL_D,
            );
            wpainter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x_d, wdl_rect.top()), wdl_rect.max),
                0.0,
                theme::WDL_B,
            );

            ui.label(egui::RichText::new(&self.wdl_info_txt).size(10.0).color(theme::TEXT_DIM));

            egui::Frame::none()
                .fill(theme::BG_INPUT)
                .stroke(egui::Stroke::new(1.0_f32, theme::BORDER))
                .rounding(4.0)
                .inner_margin(egui::Margin::symmetric(6.0, 4.0))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    if self.pv_lines_display.is_empty() {
                        ui.label(
                            egui::RichText::new("#1  Waiting for board position...")
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        for pv in &self.pv_lines_display.clone() {
                            let is_sel = self.preview_pv_uci == pv.move_uci;
                            let line_s = format!("#{}  {:>6}  {}", pv.rank, pv.eval_text, pv.pv_sans);
                            if ui
                                .selectable_label(
                                    is_sel,
                                    egui::RichText::new(line_s).monospace().size(10.0),
                                )
                                .clicked()
                            {
                                self.preview_pv_uci = if is_sel {
                                    String::new()
                                } else {
                                    pv.move_uci.clone()
                                };
                                if !self.preview_pv_uci.is_empty() {
                                    self.arrows_visible = true;
                                }
                                self.mark_board_dirty();
                                self.sync_board_overlay();
                            }
                        }
                    }
                });
        });

        let _ = &mut cfg;
    }

    fn compute_wdl_fractions(top_pv: Option<&PVLine>) -> (f32, f32, f32) {
        let Some(pv) = top_pv else {
            return (0.34, 0.32, 0.34);
        };
        if !pv.wdl.is_empty() {
            // Format: Wxx% Dyy% Bzz%
            let mut vals = [34.0f32, 32.0, 34.0];
            let mut idx = 0;
            for tok in pv.wdl.split_whitespace() {
                let num_s: String = tok.chars().filter(|c| c.is_ascii_digit()).collect();
                if let Ok(v) = num_s.parse::<f32>() {
                    if idx < 3 {
                        vals[idx] = v;
                        idx += 1;
                    }
                }
            }
            let tot = (vals[0] + vals[1] + vals[2]).max(1.0);
            return (vals[0] / tot, vals[1] / tot, vals[2] / tot);
        }
        let w_pct = eval_to_win_pct(pv.white_pov_cp, pv.mate_in, Color::White) as f32;
        let d_pct = (24.0 - (w_pct - 50.0).abs() * 0.45).max(0.0);
        let wp = (w_pct - d_pct * 0.5).max(0.0);
        let bp = (100.0 - w_pct - d_pct * 0.5).max(0.0);
        let tot = (wp + d_pct + bp).max(1.0);
        (wp / tot, d_pct / tot, bp / tot)
    }

    fn handle_board_left_click(&mut self, sq: Square, gs: &GameState) {
        if self.selected_square.is_none() {
            if let Some(p) = gs.current.board().piece_at(sq) {
                if p.color == gs.current.turn() {
                    self.selected_square = Some(sq);
                    self.mark_board_dirty();
                }
            }
            return;
        }
        let from_sq = self.selected_square.unwrap();
        self.selected_square = None;
        if sq == from_sq {
            self.mark_board_dirty();
            return;
        }
        // Check legal moves matching (from_sq, sq)
        let matching: Vec<Move> = gs
            .current
            .legal_moves()
            .into_iter()
            .filter(|m| m.from() == Some(from_sq) && m.to() == sq)
            .collect();
        if matching.is_empty() {
            self.mark_board_dirty();
            return;
        }
        if matching.len() > 1 && matching.iter().any(|m| m.promotion().is_some()) {
            self.promotion_prompt = Some((from_sq, sq, gs.clone()));
            self.mark_board_dirty();
            return;
        }
        self.commit_manual_move(gs.clone(), matching[0].clone());
    }

    fn apply_humanize_change(&mut self, code: &str) {
        self.config_store.update(|c| c.engine.humanize_mode = code.to_string(), true);
        self.analysis_cache.clear();
        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let eff_mpv = if eng.humanize_mode != "off" {
            eng.multipv.clamp(4, 5)
        } else {
            eng.multipv
        };
        self.engine.configure(
            EngineOpts {
                threads: eng.threads,
                hash_mb: eng.hash_mb,
                multipv: eff_mpv,
                skill_level: eng.skill_level,
                move_overhead: eng.move_overhead,
                limit_strength: eng.limit_strength,
                uci_elo: eng.uci_elo,
            },
            &eng.stockfish_path,
        );
        if let Some(res) = self.latest_analysis.clone() {
            if res.done && res.lines.len() >= 4 {
                self.on_analysis_update(res);
                return;
            }
        }
        let (gs, _, _) = self.tracker.snapshot();
        self.trigger_analysis(Some(gs.fen()), "humanize updated");
    }

    fn render_board_tab(&mut self, ui: &mut egui::Ui) {
        let cfg = self.config_store.snapshot();
        let tw = &cfg.target_window;

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Target Window:").strong().size(10.5));
                let cur_win = if !tw.title.is_empty() || !tw.exe.is_empty() {
                    if tw.exe.is_empty() {
                        tw.title.clone()
                    } else {
                        format!("[{}] {}", tw.exe, tw.title)
                    }
                } else {
                    "(none selected)".to_string()
                };
                let mut selected_win: Option<WindowInfo> = None;
                egui::ComboBox::from_id_salt("cb_target_win")
                    .selected_text(cur_win)
                    .width(210.0)
                    .show_ui(ui, |ui| {
                        for w in &self.visible_windows {
                            if ui.selectable_label(false, &w.label).clicked() {
                                selected_win = Some(w.clone());
                            }
                        }
                    });
                if let Some(w) = selected_win {
                    self.shared_cap.lock().unwrap().target_hwnd = w.hwnd;
                    self.config_store.update(
                        |c| {
                            c.target_window.exe = w.exe.clone();
                            c.target_window.title = w.title.clone();
                            c.target_window.enabled = true;
                        },
                        true,
                    );
                    let lbl = if w.exe.is_empty() { w.title } else { w.exe };
                    self.notify(&format!("Locked to {lbl}"), theme::OK_MUTED);
                }
                if ui.button("↻").clicked() {
                    self.visible_windows = list_visible_windows(self.root_hwnd);
                }
            });

            ui.horizontal(|ui| {
                let mut lock_on = tw.enabled;
                if ui.checkbox(&mut lock_on, "Window Lock").changed() {
                    self.config_store.update(|c| c.target_window.enabled = lock_on, true);
                    if !lock_on {
                        let mut sc = self.shared_cap.lock().unwrap();
                        sc.target_hwnd = 0;
                        sc.target_status.clear();
                    }
                    self.sync_board_overlay();
                }
                let mut auto_f = tw.allow_auto_find;
                if ui.checkbox(&mut auto_f, "Allow Auto-Find").changed() {
                    self.config_store
                        .update(|c| c.target_window.allow_auto_find = auto_f, true);
                }
                let mut on_launch = tw.auto_find_on_launch;
                if ui.checkbox(&mut on_launch, "On Launch").changed() {
                    self.config_store
                        .update(|c| c.target_window.auto_find_on_launch = on_launch, true);
                }
            });

            ui.horizontal(|ui| {
                let th = self.shared_cap.lock().unwrap().target_hwnd;
                let msg = if !tw.enabled {
                    "Strict lock off (uses desktop Area)".to_string()
                } else if th != 0 {
                    format!(
                        "Locked: {}",
                        if tw.exe.is_empty() { &tw.title } else { &tw.exe }
                    )
                } else {
                    format!(
                        "Waiting for: {}",
                        if !tw.exe.is_empty() {
                            &tw.exe
                        } else if !tw.title.is_empty() {
                            &tw.title
                        } else {
                            "window"
                        }
                    )
                };
                ui.label(egui::RichText::new(msg).size(10.0).color(theme::TEXT_DIM));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Auto-Find Board").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.auto_find_board(false);
                    }
                });
            });
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            let reg = &cfg.board_region;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Area: {},{} ({}×{})",
                        reg.left, reg.top, reg.width, reg.height
                    ))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Select Board Area").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.start_area_pick();
                    }
                });
            });

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Perspective:").size(11.0).color(theme::TEXT_MUTED));
                let ori_lbl = match cfg.orientation.as_str() {
                    "white" => "White Bottom",
                    "black" => "Black Bottom",
                    _ => "Auto",
                };
                egui::ComboBox::from_id_salt("cb_orientation_board")
                    .selected_text(ori_lbl)
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for (val, lbl) in [("auto", "Auto"), ("white", "White Bottom"), ("black", "Black Bottom")] {
                            if ui.selectable_label(cfg.orientation == val, lbl).clicked() {
                                self.tracker.set_orientation_pref(val);
                                self.config_store.update(|c| c.orientation = val.to_string(), true);
                                self.recompute_threats();
                                self.mark_board_dirty();
                                self.sync_board_overlay();
                            }
                        }
                    });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Undo").clicked() {
                        self.undo_move();
                    }
                    if ui.button("Sync Start").clicked() {
                        self.sync_startpos();
                    }
                });
            });

            let diag = self.tracker.get_diagnostics();
            let st_s = if diag.diverged {
                "desync"
            } else if diag.synced {
                "synced"
            } else {
                "wait"
            };
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{st_s} · W{}/B{} · {}/12 · g{}",
                        diag.white_count,
                        diag.black_count,
                        diag.learned_templates,
                        diag.gallery_templates
                    ))
                    .size(10.0)
                    .color(theme::TEXT_DIM),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Gallery").clicked() {
                        let cnt = self.tracker.reload_gallery();
                        self.notify(&format!("Reloaded {cnt} piece templates"), theme::OK_MUTED);
                    }
                    if ui.button("Turn").clicked() {
                        self.flip_turn();
                    }
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Resync").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.resync_now();
                    }
                });
            });
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Position FEN").strong().size(11.0).color(theme::TEXT_MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Set FEN").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        if self.tracker.set_fen(&self.fen_input, None) {
                            let (gs, _, _) = self.tracker.snapshot();
                            self.selected_square = None;
                            self.reset_game_session_state(true);
                            self.recompute_threats();
                            self.trigger_analysis(Some(gs.fen()), "custom FEN");
                            self.mark_board_dirty();
                            self.notify("FEN loaded", theme::OK_MUTED);
                        } else {
                            self.notify("Invalid FEN", theme::ERR_MUTED);
                        }
                    }
                    if ui.button("Copy PGN").clicked() {
                        let (gs, _, _) = self.tracker.snapshot();
                        set_clipboard_text(&gs.to_pgn());
                        self.notify("PGN copied", theme::OK_MUTED);
                    }
                    if ui.button("Copy FEN").clicked() {
                        let (gs, _, _) = self.tracker.snapshot();
                        set_clipboard_text(&gs.fen());
                        self.notify("FEN copied", theme::OK_MUTED);
                    }
                });
            });
            let resp = ui.add(
                egui::TextEdit::singleline(&mut self.fen_input)
                    .desired_width(f32::INFINITY)
                    .font(egui::TextStyle::Monospace),
            );
            if resp.has_focus() {
                self.focused_in_input.store(true, Ordering::Relaxed);
            }
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.label(egui::RichText::new("Move History").strong().size(11.0).color(theme::TEXT_MUTED));
            let (gs, _, _) = self.tracker.snapshot();
            let hist = gs.move_history_text();
            egui::ScrollArea::vertical()
                .max_height(180.0)
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(egui::RichText::new(hist).monospace().size(10.5));
                });
        });
    }

    fn render_overlay_tab(&mut self, ui: &mut egui::Ui) {
        let cfg = self.config_store.snapshot();
        let cols = &cfg.colors;

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Move Indicator:").strong().size(11.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    for (val, lbl) in [("both", "Arrows + Boxes"), ("boxes", "Boxes"), ("arrows", "Arrows")] {
                        if ui.selectable_label(cols.move_style == val, lbl).clicked() {
                            self.config_store.update(|c| c.colors.move_style = val.to_string(), true);
                            self.mark_board_dirty();
                            self.sync_board_overlay();
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                let mut ah = cols.auto_hide_arrows;
                if ui.checkbox(&mut ah, "Auto-Hide Arrows").changed() {
                    self.config_store.update(|c| c.colors.auto_hide_arrows = ah, true);
                    if !ah {
                        self.arrow_hide_deadline = None;
                        if self.latest_analysis.as_ref().map_or(false, |a| a.done) {
                            self.arrows_visible = true;
                        }
                    } else if self.arrows_visible {
                        self.schedule_arrow_hide();
                    }
                    self.mark_board_dirty();
                    self.sync_board_overlay();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    for s in (1..=5).rev() {
                        if ui.selectable_label(cols.arrow_duration_s == s, format!("{s}s")).clicked() {
                            self.config_store.update(|c| c.colors.arrow_duration_s = s, true);
                            if self.arrows_visible {
                                self.schedule_arrow_hide();
                            }
                        }
                    }
                    ui.label(egui::RichText::new("Hide after:").size(10.0).color(theme::TEXT_DIM));
                });
            });
            ui.label(
                egui::RichText::new("Shows indicators once Stockfish finishes, then clears them after 1s–5s")
                    .size(10.0)
                    .color(theme::TEXT_DIM),
            );
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Indicators & Colors").strong().size(11.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut chosen_preset = None;
                    egui::ComboBox::from_id_salt("cb_color_preset")
                        .selected_text(&self.color_preset_name)
                        .width(102.0)
                        .show_ui(ui, |ui| {
                            for p in COLOR_PRESETS {
                                if ui.selectable_label(self.color_preset_name == p.name, p.name).clicked() {
                                    chosen_preset = Some(*p);
                                }
                            }
                        });
                    if let Some(p) = chosen_preset {
                        self.color_preset_name = p.name.to_string();
                        self.color_hex_inputs.insert("pv1".into(), p.pv1.into());
                        self.color_hex_inputs.insert("pv2".into(), p.pv2.into());
                        self.color_hex_inputs.insert("pv3".into(), p.pv3.into());
                        self.color_hex_inputs.insert("focus".into(), p.focus.into());
                        self.color_hex_inputs.insert("reply".into(), p.reply.into());
                        self.color_hex_inputs.insert("threat".into(), p.threat.into());
                        self.color_hex_inputs.insert("undefended".into(), p.undefended.into());
                        self.config_store.update(
                            |c| {
                                c.colors.pv1 = p.pv1.into();
                                c.colors.pv2 = p.pv2.into();
                                c.colors.pv3 = p.pv3.into();
                                c.colors.focus = p.focus.into();
                                c.colors.reply = p.reply.into();
                                c.colors.threat = p.threat.into();
                                c.colors.undefended = p.undefended.into();
                            },
                            true,
                        );
                        self.mark_board_dirty();
                        self.sync_board_overlay();
                        self.notify(&format!("{} colors applied", p.name), theme::OK_MUTED);
                    }
                    ui.label(egui::RichText::new("Preset:").size(10.0).color(theme::TEXT_DIM));
                });
            });

            for (key, label) in COLOR_FIELDS {
                let is_locked = *key == "pv1";
                ui.horizontal(|ui| {
                    let mut enabled = match *key {
                        "pv1" => true,
                        "pv2" => cols.show_pv2,
                        "pv3" => cols.show_pv3,
                        "focus" => cols.show_focus,
                        "reply" => cols.show_reply,
                        "threat" => cols.show_threat,
                        "undefended" => cols.show_undefended,
                        _ => true,
                    };
                    if is_locked {
                        ui.add_enabled(false, egui::Checkbox::new(&mut enabled, *label));
                        ui.label(egui::RichText::new("always on").size(9.0).color(theme::TEXT_DIM));
                    } else if ui.checkbox(&mut enabled, *label).changed() {
                        self.config_store.update(
                            |c| match *key {
                                "pv2" => c.colors.show_pv2 = enabled,
                                "pv3" => c.colors.show_pv3 = enabled,
                                "focus" => c.colors.show_focus = enabled,
                                "reply" => {
                                    c.colors.show_reply = enabled;
                                    c.show_pv_reply = enabled;
                                }
                                "threat" => c.colors.show_threat = enabled,
                                "undefended" => c.colors.show_undefended = enabled,
                                _ => {}
                            },
                            true,
                        );
                        self.mark_board_dirty();
                        self.sync_board_overlay();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let hex_str = self
                            .color_hex_inputs
                            .entry((*key).to_string())
                            .or_insert_with(|| "#4ADE80".to_string());
                        let resp = ui.add(
                            egui::TextEdit::singleline(hex_str)
                                .desired_width(72.0)
                                .font(egui::TextStyle::Monospace),
                        );
                        if resp.has_focus() {
                            self.focused_in_input.store(true, Ordering::Relaxed);
                        }
                        let rgba = parse_hex_rgba(hex_str, 255);
                        let mut c32 = egui::Color32::from_rgb(rgba[0], rgba[1], rgba[2]);
                        if ui.color_edit_button_srgba(&mut c32).changed() {
                            let new_hex = format!("#{:02X}{:02X}{:02X}", c32.r(), c32.g(), c32.b());
                            *hex_str = new_hex.clone();
                            self.set_color_field(key, &new_hex);
                        }
                    });
                });
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Apply Colors").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.apply_all_color_inputs();
                        self.notify("Colors applied", theme::OK_MUTED);
                    }
                    if ui.button("Reset Defaults").clicked() {
                        let def = COLOR_PRESETS[0];
                        self.color_preset_name = "Default".to_string();
                        self.color_hex_inputs.insert("pv1".into(), def.pv1.into());
                        self.color_hex_inputs.insert("pv2".into(), def.pv2.into());
                        self.color_hex_inputs.insert("pv3".into(), def.pv3.into());
                        self.color_hex_inputs.insert("focus".into(), def.focus.into());
                        self.color_hex_inputs.insert("reply".into(), def.reply.into());
                        self.color_hex_inputs.insert("threat".into(), def.threat.into());
                        self.color_hex_inputs.insert("undefended".into(), def.undefended.into());
                        self.config_store.update(
                            |c| c.colors = crate::config::ColorsConfig::default(),
                            true,
                        );
                        self.mark_board_dirty();
                        self.sync_board_overlay();
                        self.notify("Default colors restored", theme::TEXT_MUTED);
                    }
                });
            });
        });
    }

    fn set_color_field(&mut self, key: &str, hex: &str) {
        let norm = normalize_hex_color(hex, "#4ADE80");
        self.config_store.update(
            |c| match key {
                "pv1" => c.colors.pv1 = norm.clone(),
                "pv2" => c.colors.pv2 = norm.clone(),
                "pv3" => c.colors.pv3 = norm.clone(),
                "focus" => c.colors.focus = norm.clone(),
                "reply" => c.colors.reply = norm.clone(),
                "threat" => c.colors.threat = norm.clone(),
                "undefended" => c.colors.undefended = norm.clone(),
                _ => {}
            },
            true,
        );
        self.mark_board_dirty();
        self.sync_board_overlay();
    }

    fn apply_all_color_inputs(&mut self) {
        let map = self.color_hex_inputs.clone();
        self.config_store.update(
            |c| {
                if let Some(v) = map.get("pv1") {
                    c.colors.pv1 = normalize_hex_color(v, &c.colors.pv1);
                }
                if let Some(v) = map.get("pv2") {
                    c.colors.pv2 = normalize_hex_color(v, &c.colors.pv2);
                }
                if let Some(v) = map.get("pv3") {
                    c.colors.pv3 = normalize_hex_color(v, &c.colors.pv3);
                }
                if let Some(v) = map.get("focus") {
                    c.colors.focus = normalize_hex_color(v, &c.colors.focus);
                }
                if let Some(v) = map.get("reply") {
                    c.colors.reply = normalize_hex_color(v, &c.colors.reply);
                }
                if let Some(v) = map.get("threat") {
                    c.colors.threat = normalize_hex_color(v, &c.colors.threat);
                }
                if let Some(v) = map.get("undefended") {
                    c.colors.undefended = normalize_hex_color(v, &c.colors.undefended);
                }
            },
            true,
        );
        self.mark_board_dirty();
        self.sync_board_overlay();
    }

    fn render_engine_tab(&mut self, ui: &mut egui::Ui) {
        let cfg = self.config_store.snapshot();
        let eng = &cfg.engine;
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(16)
            .clamp(16, 32);

        Self::card_frame().show(ui, |ui| {
            ui.label(egui::RichText::new("Stockfish 19 Search & Strength").strong().size(11.0));
            let mut th = eng.threads;
            if ui.add(egui::Slider::new(&mut th, 1..=max_threads).text("CPU Threads")).changed() {
                self.config_store.update(|c| c.engine.threads = th, false);
            }
            let mut sk = eng.skill_level;
            if ui.add(egui::Slider::new(&mut sk, 0..=20).text("Skill Level")).changed() {
                self.config_store.update(|c| c.engine.skill_level = sk, false);
            }
            ui.horizontal(|ui| {
                let mut lim = eng.limit_strength;
                if ui.checkbox(&mut lim, "Limit ELO").changed() {
                    self.config_store.update(|c| c.engine.limit_strength = lim, false);
                }
                let mut elo = eng.uci_elo;
                if ui.add(egui::Slider::new(&mut elo, 1320..=3190).text("UCI ELO")).changed() {
                    self.config_store.update(|c| c.engine.uci_elo = elo, false);
                }
            });
            let mut fps = cfg.preview_fps;
            if ui.add(egui::Slider::new(&mut fps, 5..=60).text("Preview FPS")).changed() {
                self.config_store.update(|c| c.preview_fps = fps, false);
            }

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("MultiPV:").size(10.0).color(theme::TEXT_DIM));
                let mut mpv = eng.multipv;
                egui::ComboBox::from_id_salt("cb_multipv")
                    .selected_text(format!("{mpv}"))
                    .width(44.0)
                    .show_ui(ui, |ui| {
                        for n in 1..=5 {
                            if ui.selectable_label(mpv == n, format!("{n}")).clicked() {
                                mpv = n;
                                self.config_store.update(|c| c.engine.multipv = mpv, false);
                            }
                        }
                    });

                ui.label(egui::RichText::new("Hash:").size(10.0).color(theme::TEXT_DIM));
                let hash_mb = eng.hash_mb;
                egui::ComboBox::from_id_salt("cb_hash")
                    .selected_text(format!("{hash_mb} MB"))
                    .width(72.0)
                    .show_ui(ui, |ui| {
                        for h in [32, 64, 128, 256, 512] {
                            if ui.selectable_label(hash_mb == h, format!("{h} MB")).clicked() {
                                self.config_store.update(|c| c.engine.hash_mb = h, false);
                            }
                        }
                    });

                ui.label(egui::RichText::new("Time(ms):").size(10.0).color(theme::TEXT_DIM));
                let r1 = ui.add(egui::TextEdit::singleline(&mut self.movetime_input).desired_width(48.0));
                if r1.has_focus() {
                    self.focused_in_input.store(true, Ordering::Relaxed);
                }
            });

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Max Depth:").size(10.0).color(theme::TEXT_DIM));
                let r2 = ui.add(egui::TextEdit::singleline(&mut self.depth_input).desired_width(42.0));
                if r2.has_focus() {
                    self.focused_in_input.store(true, Ordering::Relaxed);
                }
                ui.label(egui::RichText::new("Move Overhead(ms):").size(10.0).color(theme::TEXT_DIM));
                let r3 = ui.add(egui::TextEdit::singleline(&mut self.overhead_input).desired_width(46.0));
                if r3.has_focus() {
                    self.focused_in_input.store(true, Ordering::Relaxed);
                }
            });

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Speed:").size(10.0).color(theme::TEXT_DIM));
                for (lbl, ms, dp) in [("Bullet", 250, 14), ("Blitz", 550, 18), ("Rapid", 1100, 20), ("Deep", 2200, 24)] {
                    if ui.button(format!("{lbl} {ms}ms")).clicked() {
                        self.movetime_input = ms.to_string();
                        self.depth_input = dp.to_string();
                        self.apply_engine_settings();
                    }
                }
            });
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Focus:").strong().size(10.5).color(theme::TEXT_MUTED));
                let cur_focus = FOCUS_MODES
                    .iter()
                    .find(|(k, _)| *k == eng.focus)
                    .map(|(_, l)| *l)
                    .unwrap_or("Balanced");
                egui::ComboBox::from_id_salt("cb_focus")
                    .selected_text(cur_focus)
                    .width(110.0)
                    .show_ui(ui, |ui| {
                        for (k, lbl) in FOCUS_MODES {
                            if ui.selectable_label(eng.focus == *k, *lbl).clicked() {
                                self.config_store.update(|c| c.engine.focus = (*k).to_string(), true);
                                let lines = self.latest_analysis.as_ref().map_or(&[][..], |a| a.lines.as_slice()).to_vec();
                                self.update_focus_choice(&lines);
                                self.mark_board_dirty();
                                self.sync_board_overlay();
                            }
                        }
                    });
                ui.label(egui::RichText::new("Tol(cp):").size(10.0).color(theme::TEXT_DIM));
                let rt = ui.add(egui::TextEdit::singleline(&mut self.tolerance_input).desired_width(42.0));
                if rt.has_focus() {
                    self.focused_in_input.store(true, Ordering::Relaxed);
                }
            });

            let mut atk = eng.focus_attack;
            let mut saf = eng.focus_safety;
            let mut sim = eng.focus_simplify;
            let mut changed = false;
            changed |= ui.add(egui::Slider::new(&mut atk, 0..=100).text("Atk")).changed();
            changed |= ui.add(egui::Slider::new(&mut saf, 0..=100).text("Saf")).changed();
            changed |= ui.add(egui::Slider::new(&mut sim, 0..=100).text("Sim")).changed();
            if changed {
                self.config_store.update(
                    |c| {
                        c.engine.focus_attack = atk;
                        c.engine.focus_safety = saf;
                        c.engine.focus_simplify = sim;
                    },
                    true,
                );
                let lines = self.latest_analysis.as_ref().map_or(&[][..], |a| a.lines.as_slice()).to_vec();
                self.update_focus_choice(&lines);
                self.mark_board_dirty();
                self.sync_board_overlay();
            }
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Humanize:").strong().size(10.5).color(theme::TEXT_MUTED));
                let cur_hum = HUMANIZE_MODES
                    .iter()
                    .find(|(k, _)| *k == eng.humanize_mode)
                    .map(|(_, l)| *l)
                    .unwrap_or("Off (Pure SF)");
                egui::ComboBox::from_id_salt("cb_humanize_eng")
                    .selected_text(cur_hum)
                    .width(126.0)
                    .show_ui(ui, |ui| {
                        for (k, lbl) in HUMANIZE_MODES {
                            if ui.selectable_label(eng.humanize_mode == *k, *lbl).clicked() {
                                self.apply_humanize_change(k);
                            }
                        }
                    });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut pace = eng.human_pacing;
                    if ui.checkbox(&mut pace, "Pacing").changed() {
                        self.config_store.update(|c| c.engine.human_pacing = pace, true);
                    }
                });
            });
            let mut var = eng.human_variety;
            if ui.add(egui::Slider::new(&mut var, 0..=100).suffix("%").text("Variety")).changed() {
                self.config_store.update(|c| c.engine.human_variety = var, true);
            }
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Stockfish Binary (leave blank for bundled Stockfish 19)")
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(egui::RichText::new("Apply & Restart").strong()).fill(theme::BTN_ACTIVE))
                        .clicked()
                    {
                        self.apply_engine_settings();
                    }
                });
            });
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.sf_path_input)
                    .hint_text("Auto-resolved bundled Stockfish 19 exe")
                    .desired_width(f32::INFINITY),
            );
            if r.has_focus() {
                self.focused_in_input.store(true, Ordering::Relaxed);
            }
        });
    }

    fn render_detectable_tab(&mut self, ui: &mut egui::Ui) {
        let cfg = self.config_store.snapshot();
        let det = &cfg.detectable;

        Self::card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Detectable Auto-Move")
                        .strong()
                        .size(11.5)
                        .color(theme::WARN_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("Stop").strong().color(theme::DANGER_TEXT),
                            )
                            .fill(theme::BTN_SUBTLE_DANGER),
                        )
                        .clicked()
                    {
                        self.cancel_automove("stopped", true);
                    }
                });
            });
            ui.label(
                egui::RichText::new(
                    "Moves pieces on your turn by clicking and slowly dragging across the screen. Input automation is detectable on online platforms.",
                )
                .size(10.0)
                .color(theme::TEXT_DIM),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let mut am = det.auto_move;
                if ui
                    .checkbox(&mut am, egui::RichText::new("Enable Auto-Move").strong())
                    .changed()
                {
                    self.config_store.update(|c| c.detectable.auto_move = am, true);
                    if !am {
                        self.cancel_automove("off", true);
                    } else {
                        self.last_automove_fen.clear();
                        self.automove_status = "waiting for your turn".to_string();
                        self.automove_status_col = theme::TEXT_DIM;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(&self.automove_status)
                            .size(10.0)
                            .color(self.automove_status_col),
                    );
                });
            });
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            let mut min_ms = det.min_delay_ms;
            let mut max_ms = det.max_delay_ms.max(min_ms);
            ui.label(
                egui::RichText::new(format!(
                    "Auto-Move Delay: {min_ms} – {max_ms} ms ({:.2}s – {:.2}s)",
                    min_ms as f32 / 1000.0,
                    max_ms as f32 / 1000.0
                ))
                .strong()
                .size(10.5),
            );
            let c1 = ui
                .add(egui::Slider::new(&mut min_ms, 0..=5000).step_by(50.0).text("Min (ms)"))
                .changed();
            let c2 = ui
                .add(egui::Slider::new(&mut max_ms, 0..=5000).step_by(50.0).text("Max (ms)"))
                .changed();
            if c1 || c2 {
                if max_ms < min_ms {
                    max_ms = min_ms;
                }
                self.config_store.update(
                    |c| {
                        c.detectable.min_delay_ms = min_ms;
                        c.detectable.max_delay_ms = max_ms;
                    },
                    true,
                );
            }
        });

        ui.add_space(5.0);

        Self::card_frame().show(ui, |ui| {
            let mut drag_ms = det.drag_duration_ms;
            if ui
                .add(
                    egui::Slider::new(&mut drag_ms, 120..=1500)
                        .step_by(20.0)
                        .text("Slow Drag Duration (ms)"),
                )
                .changed()
            {
                self.config_store
                    .update(|c| c.detectable.drag_duration_ms = drag_ms, true);
            }
            ui.horizontal(|ui| {
                let mut jit = det.human_jitter;
                if ui.checkbox(&mut jit, "Natural Curve & Offset").changed() {
                    self.config_store.update(|c| c.detectable.human_jitter = jit, true);
                }
                let mut ab = det.abort_on_mouse_move;
                if ui.checkbox(&mut ab, "Abort if Mouse Moves").changed() {
                    self.config_store
                        .update(|c| c.detectable.abort_on_mouse_move = ab, true);
                }
            });
            let mut foc = det.only_when_focused;
            if ui.checkbox(&mut foc, "Only When Target Board Visible").changed() {
                self.config_store
                    .update(|c| c.detectable.only_when_focused = foc, true);
            }
        });
    }

    fn render_system_tab(&mut self, ui: &mut egui::Ui) {
        let cfg = self.config_store.snapshot();
        let st = &cfg.stealth;

        egui::ScrollArea::vertical().show(ui, |ui| {
            Self::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let mut prot = st.capture_protection;
                    if ui.checkbox(&mut prot, "Capture Guard").changed() {
                        self.config_store
                            .update(|c| c.stealth.capture_protection = prot, true);
                        apply_capture_protection(self.root_hwnd, prot);
                        self.sync_board_overlay();
                        self.notify(
                            if prot { "Capture guard ON" } else { "Capture guard OFF" },
                            theme::TEXT_MUTED,
                        );
                    }
                    let mut ct = st.overlay_click_through;
                    if ui.checkbox(&mut ct, "Overlay Pass-Through").changed() {
                        self.config_store
                            .update(|c| c.stealth.overlay_click_through = ct, true);
                        self.sync_board_overlay();
                    }
                });

                let mut w_op = (st.window_opacity * 100.0).round() as i32;
                if ui
                    .add(egui::Slider::new(&mut w_op, 35..=100).suffix("%").text("Window Opacity"))
                    .changed()
                {
                    let val = (w_op as f32 / 100.0).clamp(0.35, 1.0);
                    self.config_store
                        .update(|c| c.stealth.window_opacity = val, true);
                    set_window_opacity(self.root_hwnd, val);
                }

                let mut o_op = (st.overlay_opacity * 100.0).round() as i32;
                if ui
                    .add(egui::Slider::new(&mut o_op, 15..=100).suffix("%").text("Overlay Opacity"))
                    .changed()
                {
                    let val = (o_op as f32 / 100.0).clamp(0.15, 1.0);
                    self.config_store
                        .update(|c| c.stealth.overlay_opacity = val, true);
                    self.sync_board_overlay();
                }

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Title:").size(10.0).color(theme::TEXT_MUTED));
                    egui::ComboBox::from_id_salt("cb_win_title")
                        .selected_text(&st.window_title)
                        .width(125.0)
                        .show_ui(ui, |ui| {
                            for t in DISCREET_TITLES {
                                if ui.selectable_label(st.window_title == *t, *t).clicked() {
                                    self.runtime_title = pick_runtime_title(t);
                                    set_window_title_win32(self.root_hwnd, &self.runtime_title);
                                    self.config_store
                                        .update(|c| c.stealth.window_title = (*t).to_string(), true);
                                }
                            }
                        });

                    let notif_lbl = match st.notifications_mode.as_str() {
                        "standard" => "Standard",
                        "off" => "Off",
                        _ => "Quiet",
                    };
                    egui::ComboBox::from_id_salt("cb_notif_mode")
                        .selected_text(notif_lbl)
                        .width(72.0)
                        .show_ui(ui, |ui| {
                            for (val, lbl) in [("quiet", "Quiet"), ("standard", "Standard"), ("off", "Off")] {
                                if ui.selectable_label(st.notifications_mode == val, lbl).clicked() {
                                    self.config_store
                                        .update(|c| c.stealth.notifications_mode = val.to_string(), true);
                                }
                            }
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Config Folder").clicked() {
                            if let Some(dir) = self.config_store.path.parent() {
                                open_folder_explorer(dir);
                            }
                        }
                    });
                });
            });

            ui.add_space(5.0);

            // Keybinds grid
            Self::card_frame().show(ui, |ui| {
                ui.label(
                    egui::RichText::new("Hotkeys (click to rebind, Esc cancels)")
                        .size(10.0)
                        .color(theme::TEXT_DIM),
                );
                let kb = &cfg.keybinds;
                let cap_now = self.capturing_key_for.lock().unwrap().clone();
                let fields: [(&str, &str, &str, bool); 8] = [
                    ("analyze_key", "Analyze", &kb.analyze_key, false),
                    ("toggle_watch_key", "Watch", &kb.toggle_watch_key, false),
                    ("overlay_key", "Overlay", &kb.overlay_key, false),
                    ("flip_key", "Flip", &kb.flip_key, false),
                    ("sync_start_key", "Sync Start", &kb.sync_start_key, false),
                    ("toggle_settings_key", "Show/Hide", &kb.toggle_settings_key, false),
                    ("hide_all_key", "Hide All", &kb.hide_all_key, false),
                    ("panic_key", "Panic Exit", &kb.panic_key, true),
                ];

                egui::Grid::new("kb_grid").num_columns(4).spacing([8.0, 4.0]).show(ui, |ui| {
                    for (idx, (field, label, val, is_panic)) in fields.iter().enumerate() {
                        ui.vertical(|ui| {
                            let lbl_col = if *is_panic { theme::DANGER_TEXT } else { theme::TEXT_DIM };
                            ui.label(egui::RichText::new(*label).size(9.5).color(lbl_col));
                            let btn_txt = if cap_now.as_deref() == Some(*field) {
                                "Press key..."
                            } else {
                                *val
                            };
                            let btn = if *is_panic {
                                egui::Button::new(
                                    egui::RichText::new(btn_txt).strong().color(theme::DANGER_TEXT),
                                )
                                .fill(theme::BTN_SUBTLE_DANGER)
                            } else {
                                egui::Button::new(egui::RichText::new(btn_txt).strong())
                            };
                            if ui.add_sized([82.0, 22.0], btn).clicked() {
                                *self.capturing_key_for.lock().unwrap() = Some((*field).to_string());
                            }
                        });
                        if idx % 4 == 3 {
                            ui.end_row();
                        }
                    }
                });

                ui.add_space(4.0);
                let mut clip_p = st.clear_clipboard_on_panic;
                if ui.checkbox(&mut clip_p, "Clear clipboard on Panic").changed() {
                    self.config_store
                        .update(|c| c.stealth.clear_clipboard_on_panic = clip_p, true);
                }
            });

            ui.add_space(5.0);

            // Diagnostic Log
            Self::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Log").strong().size(10.5).color(theme::TEXT_MUTED));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Clear").clicked() {
                            self.debug_logs.clear();
                        }
                    });
                });
                egui::Frame::none()
                    .fill(theme::BG_INPUT)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER))
                    .rounding(4.0)
                    .inner_margin(6.0)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        egui::ScrollArea::vertical().max_height(120.0).show(ui, |ui| {
                            if self.debug_logs.is_empty() {
                                ui.label(egui::RichText::new("(empty)").size(9.5).color(theme::TEXT_DIM));
                            } else {
                                for line in &self.debug_logs {
                                    ui.label(
                                        egui::RichText::new(line)
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                    );
                                }
                            }
                        });
                    });
            });
        });
    }
}

impl eframe::App for ChessXApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.focused_in_input.store(false, Ordering::Relaxed);
        self.process_background_events(ctx);

        // Request periodic repaint when visible for live preview / timers
        if !self.is_hidden.load(Ordering::Relaxed) {
            let fps = self.config_store.snapshot().preview_fps.clamp(5, 60) as f64;
            ctx.request_repaint_after(Duration::from_secs_f64(1.0 / fps));
        }

        // Top nav bar
        egui::TopBottomPanel::top("chessx_nav")
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_NAV)
                    .inner_margin(egui::Margin::symmetric(6.0, 4.0)),
            )
            .show(ctx, |ui| {
                ui.columns(6, |cols| {
                    let tabs = [
                        (TabId::Preview, "Preview"),
                        (TabId::Board, "Board"),
                        (TabId::Overlay, "Overlay"),
                        (TabId::Engine, "Engine"),
                        (TabId::Detectable, "Detectable"),
                        (TabId::System, "System"),
                    ];
                    for (i, (tid, lbl)) in tabs.iter().enumerate() {
                        let active = self.active_tab == *tid;
                        let btn = egui::Button::new(
                            egui::RichText::new(*lbl)
                                .size(10.5)
                                .color(if active { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED }),
                        )
                        .fill(if active { theme::BTN_ACTIVE } else { theme::BG_NAV })
                        .stroke(egui::Stroke::NONE);
                        if cols[i].add_sized([cols[i].available_width(), 22.0], btn).clicked() {
                            self.active_tab = *tid;
                            if *tid == TabId::Preview {
                                self.mark_board_dirty();
                            }
                        }
                    }
                });
            });

        // Bottom footer
        egui::TopBottomPanel::bottom("chessx_footer")
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_NAV)
                    .inner_margin(egui::Margin::symmetric(8.0, 5.0)),
            )
            .show(ctx, |ui| {
                let prot = self.config_store.snapshot().stealth.capture_protection;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(&self.status_text)
                            .size(10.5)
                            .color(self.status_color),
                    );
                    ui.label(
                        egui::RichText::new(if prot { "· shielded" } else { "· exposed" })
                            .size(9.5)
                            .color(theme::TEXT_DIM),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("Panic").strong().size(10.0).color(theme::DANGER_TEXT),
                                )
                                .fill(theme::BTN_SUBTLE_DANGER),
                            )
                            .clicked()
                        {
                            self.panic_exit(ctx);
                        }
                        if ui
                            .add(
                                egui::Button::new(egui::RichText::new("Save").strong().size(10.0))
                                    .fill(theme::BTN_ACTIVE),
                            )
                            .clicked()
                        {
                            self.apply_all_color_inputs();
                            self.apply_engine_settings();
                            self.set_status("saved", theme::OK_MUTED);
                            self.notify("Settings saved", theme::OK_MUTED);
                        }
                        if ui.button(egui::RichText::new("Hide").size(10.0)).clicked() {
                            self.hide_to_tray();
                        }
                    });
                });
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_ROOT)
                    .inner_margin(egui::Margin::symmetric(8.0, 6.0)),
            )
            .show(ctx, |ui| match self.active_tab {
                TabId::Preview => self.render_preview_tab(ui, ctx),
                TabId::Board => self.render_board_tab(ui),
                TabId::Overlay => self.render_overlay_tab(ui),
                TabId::Engine => self.render_engine_tab(ui),
                TabId::Detectable => self.render_detectable_tab(ui),
                TabId::System => self.render_system_tab(ui),
            });

        // Quiet floating toast notifications in bottom-right of app
        if !self.toasts.is_empty() {
            egui::Area::new(egui::Id::new("chessx_toasts"))
                .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-10.0, -38.0))
                .interactable(false)
                .show(ctx, |ui| {
                    for toast in &self.toasts {
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgba_unmultiplied(12, 12, 15, 220))
                            .stroke(egui::Stroke::new(1.0_f32, toast.accent))
                            .rounding(4.0)
                            .inner_margin(egui::Margin::symmetric(8.0, 4.0))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&toast.text)
                                        .size(10.0)
                                        .color(theme::TEXT_PRIMARY),
                                );
                            });
                        ui.add_space(3.0);
                    }
                });
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.exiting.store(true, Ordering::SeqCst);
        self.board_overlay.shutdown();
        self.engine.stop_process();
        self.tray.stop();
    }
}

fn build_transitions(curr: &GameState, moves_pushed: &[Move]) -> Vec<(GameState, GameState, Move)> {
    if moves_pushed.is_empty() || curr.moves.len() < moves_pushed.len() {
        return Vec::new();
    }
    let mut pre = curr.clone();
    for _ in moves_pushed {
        pre.pop();
    }
    let mut step = pre;
    let mut out = Vec::new();
    for mv in moves_pushed {
        let before = step.clone();
        step.push(mv.clone());
        out.push((before, step.clone(), mv.clone()));
    }
    out
}

fn pick_runtime_title(setting: &str) -> String {
    let val = setting.trim();
    if val.is_empty() || val == "Auto (Random)" {
        let idx = rand::thread_rng().gen_range(0..RANDOM_TITLE_POOL.len());
        RANDOM_TITLE_POOL[idx].to_string()
    } else {
        val.to_string()
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => format!("{}{}", f.to_uppercase(), c.as_str()),
    }
}
