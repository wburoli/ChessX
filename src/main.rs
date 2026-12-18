#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod auto_move;
mod capture;
mod chess_ai;
mod config;
mod constants;
mod engine;
mod hotkeys;
mod overlay;
mod vision;
mod win32_utils;

use app::ChessXApp;
use config::ConfigStore;
use constants::{APP_DISPLAY_NAME, APP_VERSION};
use win32_utils::{
    acquire_single_instance_mutex, end_windows_environment, init_windows_environment,
    resolve_gallery_dir, resolve_stockfish_path,
};

#[cfg(target_os = "windows")]
fn attach_parent_console_if_available() {
    extern "system" {
        fn AttachConsole(dwProcessId: u32) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn print_help() {
    println!(
        "{APP_DISPLAY_NAME} v{APP_VERSION} — Standalone Pure-Rust Chess Analysis Studio\n\
         Usage:\n\
         \x20 ChessX.exe           Launch desktop studio GUI\n\
         \x20 ChessX.exe --smoke   Run non-interactive self-checks (rules, FEN, vision, config, Stockfish) and exit\n\
         \x20 ChessX.exe --help    Print this help message and exit"
    );
}

fn make_synthetic_checkerboard(size: u32) -> image::RgbImage {
    let mut img = image::RgbImage::new(size, size);
    let sq = size as f32 / 8.0;
    for y in 0..size {
        let r = ((y as f32) / sq).floor().min(7.0) as u32;
        for x in 0..size {
            let c = ((x as f32) / sq).floor().min(7.0) as u32;
            let light = (r + c) % 2 == 0;
            let px = if light {
                image::Rgb([238, 238, 210])
            } else {
                image::Rgb([118, 150, 86])
            };
            img.put_pixel(x, y, px);
        }
    }
    img
}

fn run_smoke_check() -> Result<(), String> {
    use chess_ai::GameState;
    use shakmaty::uci::UciMove;
    use shakmaty::Position;

    // 1) shakmaty rules & FEN parsing
    let mut gs = GameState::new();
    let e2e4: UciMove = "e2e4".parse().map_err(|e| format!("UCI parse: {e}"))?;
    let mv = e2e4
        .to_move(&gs.current)
        .map_err(|e| format!("Illegal e2e4: {e}"))?;
    if !gs.push(mv) {
        return Err("Failed to push e2e4".into());
    }
    let fen = gs.fen();
    if !fen.contains("4P3") {
        return Err(format!("Unexpected FEN after e2e4: {fen}"));
    }
    let parsed = GameState::from_fen(&fen)?;
    if parsed.current.legal_moves().len() != 20 {
        return Err("Expected 20 legal replies after 1. e4".into());
    }
    println!("[smoke] shakmaty rules & FEN ok ({fen})");

    // 2) Vision grid, frame analyzer, HOG, and gallery discovery
    let mut canvas = image::RgbImage::from_pixel(480, 480, image::Rgb([24, 24, 28]));
    let board_img = make_synthetic_checkerboard(320);
    image::imageops::overlay(&mut canvas, &board_img, 80, 80);
    let found = vision::find_chessboard_in_rgb(&canvas)
        .ok_or_else(|| "find_chessboard_in_rgb failed on synthetic checkerboard".to_string())?;
    let an = vision::analyze_board_frame(&board_img, None);
    if !an.valid_checkerboard {
        return Err("analyze_board_frame did not validate synthetic checkerboard".into());
    }
    let hog = vision::compute_hog_8x8x4(&vec![128.0; 32 * 32], &vec![1.0; 32 * 32]);
    if hog.len() != 256 {
        return Err(format!("Unexpected HOG length: {}", hog.len()));
    }
    let gdir = resolve_gallery_dir();
    let g_tpls = vision::load_gallery_templates(gdir.as_deref());
    let g_cnt: usize = g_tpls.values().map(|v| v.len()).sum();
    println!(
        "[smoke] vision ok (box={found:?}, gallery_dir={}, templates={g_cnt})",
        gdir.as_ref().map_or("<none>".into(), |p| p.display().to_string())
    );

    // 3) Config load & Stockfish discovery
    let tmp_cfg = std::env::temp_dir().join(format!("chessx_smoke_{}.json", std::process::id()));
    let store = ConfigStore::new(Some(tmp_cfg.clone()));
    let snap = store.snapshot();
    let _ = std::fs::remove_file(&tmp_cfg);
    println!("[smoke] config ok (fps={}, multipv={})", snap.preview_fps, snap.engine.multipv);

    if let Some(sf_path) = resolve_stockfish_path(&snap.engine.stockfish_path) {
        println!("[smoke] stockfish found: {}", sf_path.display());
        let eng = engine::StockfishEngine::new(&sf_path.to_string_lossy());
        let (tx, rx) = std::sync::mpsc::channel();
        eng.analyze_async(
            gs.fen(),
            gs.build_uci_position_cmd(),
            300,
            6,
            tx,
            None,
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut got_done = false;
        while std::time::Instant::now() < deadline {
            if let Ok(ev) = rx.recv_timeout(std::time::Duration::from_millis(200)) {
                match ev {
                    engine::EngineEvent::Result(res) if res.done => {
                        println!(
                            "[smoke] stockfish uci ok (depth={}, bestmove={})",
                            res.depth, res.bestmove
                        );
                        got_done = !res.bestmove.is_empty();
                        break;
                    }
                    engine::EngineEvent::Error(e) => return Err(format!("Stockfish error: {e}")),
                    _ => {}
                }
            }
        }
        eng.stop_process();
        if !got_done {
            return Err("Stockfish timed out during --smoke search".into());
        }
    } else {
        println!("[smoke] stockfish not found in search paths (non-fatal in --smoke)");
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        #[cfg(target_os = "windows")]
        attach_parent_console_if_available();
        print_help();
        return;
    }
    if args.iter().any(|a| a == "--smoke") {
        #[cfg(target_os = "windows")]
        attach_parent_console_if_available();
        match run_smoke_check() {
            Ok(()) => {
                println!("[smoke] ALL PASSED");
                std::process::exit(0);
            }
            Err(err) => {
                eprintln!("[smoke] FAILED: {err}");
                std::process::exit(1);
            }
        }
    }

    init_windows_environment();
    let (mutex, already_running) = acquire_single_instance_mutex();
    if already_running {
        drop(mutex);
        end_windows_environment();
        return;
    }

    let config_store = ConfigStore::new(None);
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([404.0, 680.0])
            .with_min_inner_size([392.0, 620.0])
            .with_always_on_top()
            .with_title(APP_DISPLAY_NAME),
        ..Default::default()
    };

    let _ = eframe::run_native(
        APP_DISPLAY_NAME,
        native_options,
        Box::new(move |cc| Ok(Box::new(ChessXApp::new(cc, config_store, mutex)))),
    );

    end_windows_environment();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_move::{build_smooth_drag_path, square_screen_xy};
    use crate::chess_ai::{
        accuracy_from_win_loss, analyze_threats, classify_move_grade, detect_move_motifs,
        detect_opening_name, eval_to_win_pct, pick_focus_move, pick_humanized_move, see_capture,
        GameState, PVLine,
    };
    use crate::config::{normalize_hex_color, BoardRegion, ConfigStore};
    use crate::hotkeys::{parse_combo, HotkeyAction, HotkeyPoller};
    use crate::overlay::render_2d_board_rgb;
    use shakmaty::uci::UciMove;
    use shakmaty::{Color, Position, Role, Square};
    use std::collections::BTreeSet;

    #[test]
    fn test_shakmaty_rules_castling_ep_promo_pgn() {
        let mut gs = GameState::new();
        for u in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1"] {
            let uci: UciMove = u.parse().unwrap();
            let mv = uci.to_move(&gs.current).unwrap();
            assert!(gs.push(mv), "Failed move {u}");
        }
        assert_eq!(detect_opening_name(&gs), "Two Knights Defense");
        let pgn = gs.to_pgn();
        assert!(pgn.contains("1. e4 e5"));
        assert!(pgn.contains("4. O-O"));

        // En passant
        let mut ep_gs =
            GameState::from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
                .unwrap();
        let ep_mv = "e5d6".parse::<UciMove>().unwrap().to_move(&ep_gs.current).unwrap();
        assert!(ep_mv.is_en_passant());
        assert!(ep_gs.push(ep_mv));

        // Promotion
        let mut pr_gs = GameState::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let pr_mv = "a7a8q".parse::<UciMove>().unwrap().to_move(&pr_gs.current).unwrap();
        assert_eq!(pr_mv.promotion(), Some(Role::Queen));
        assert!(pr_gs.push(pr_mv));
        assert!(pr_gs.current.is_check());
    }

    #[test]
    fn test_see_threats_motifs_and_grading() {
        // White knight on f3 attacked by black pawn on e4 (undefended vs defended)
        let gs = GameState::from_fen("4k3/8/8/8/4p3/5N2/8/4K3 w - - 0 1").unwrap();
        let gain = see_capture(&gs.current, Square::F3, Color::Black);
        assert_eq!(gain, 3);
        let threats = analyze_threats(&gs.current, "both", Color::White);
        assert!(threats.iter().any(|t| t.square == Square::F3 && t.kind == "threatened"));

        // Fork motif: Knight c7 forks King e8 & Rook a8
        let fork_gs = GameState::from_fen("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1").unwrap();
        let motifs = detect_move_motifs(&fork_gs.current, "b5c7");
        assert!(motifs.contains(&"Check"));
        assert!(motifs.contains(&"Fork"));

        // Move grading & accuracy
        let prev = GameState::new();
        let mut curr = prev.clone();
        let mv = "e2e4".parse::<UciMove>().unwrap().to_move(&prev.current).unwrap();
        curr.push(mv.clone());
        let grade = classify_move_grade(
            &prev,
            &curr,
            &mv,
            "e2e4",
            52.0,
            52.0,
            2.0,
            false,
            true,
        );
        assert_eq!(grade.meta.code, "book");
        assert!(accuracy_from_win_loss(0.0) >= 99.0);
        assert!(eval_to_win_pct(0.0, None, Color::White) > 49.9);
    }

    #[test]
    fn test_focus_and_humanized_move_selection() {
        let gs = GameState::new();
        let pvs = vec![
            PVLine {
                rank: 1,
                move_uci: "e2e4".into(),
                move_san: "e4".into(),
                eval_text: "+0.30".into(),
                white_pov_cp: 30.0,
                mate_in: None,
                wdl: "W35% D55% B10%".into(),
                pv_sans: "e4 e5".into(),
                pv_ucis: vec!["e2e4".into(), "e7e5".into()],
            },
            PVLine {
                rank: 2,
                move_uci: "d2d4".into(),
                move_san: "d4".into(),
                eval_text: "+0.25".into(),
                white_pov_cp: 25.0,
                mate_in: None,
                wdl: "W34% D56% B10%".into(),
                pv_sans: "d4 d5".into(),
                pv_ucis: vec!["d2d4".into(), "d7d5".into()],
            },
        ];
        let (f_uci, _) = pick_focus_move(&gs, &pvs, "balanced", 35, 50, 50, 50);
        assert_eq!(f_uci, "e2e4");

        let hum = pick_humanized_move(&gs, &pvs, "master", 35, 42, "balanced", 50, 50, 50).unwrap();
        assert!(hum.move_uci == "e2e4" || hum.move_uci == "d2d4");
        assert!(hum.think_ms >= 200);
    }

    #[test]
    fn test_vision_grid_detector_2d_roundtrip_and_hog() {
        let gs = GameState::new();
        let board_img = render_2d_board_rgb(&gs.current, None, false, 320);
        let mut canvas = image::RgbImage::from_pixel(480, 480, image::Rgb([18, 18, 24]));
        image::imageops::overlay(&mut canvas, &board_img, 80, 80);

        let found = vision::find_chessboard_in_rgb(&canvas);
        assert!(found.is_some(), "Expected find_chessboard_in_rgb to locate 2D board");
        let (bx, by, bw, bh) = found.unwrap();
        assert!((bx - 80).abs() <= 12 && (by - 80).abs() <= 12);
        assert!((bw - 320).abs() <= 16 && (bh - 320).abs() <= 16);

        let an = vision::analyze_board_frame(&board_img, None);
        assert!(an.valid_checkerboard);
        // Check startpos occupancy: top 2 rows Black (2), bottom 2 rows White (1), middle empty (0)
        for c in 0..8 {
            assert_eq!(an.grid[0][c], 2);
            assert_eq!(an.grid[1][c], 2);
            assert_eq!(an.grid[3][c], 0);
            assert_eq!(an.grid[4][c], 0);
            assert_eq!(an.grid[6][c], 1);
            assert_eq!(an.grid[7][c], 1);
        }

        let hog = vision::compute_hog_8x8x4(&vec![100.0; 32 * 32], &vec![1.0; 32 * 32]);
        assert_eq!(hog.len(), 256);

        // Tracker detects startpos & 1. e4
        let tracker = vision::BoardTracker::new("auto", resolve_gallery_dir());
        let r1 = tracker.process_frame(&board_img, false);
        assert!(r1.synced);
        assert!(!r1.flipped);

        let mut gs2 = GameState::new();
        let mv = "e2e4".parse::<UciMove>().unwrap().to_move(&gs2.current).unwrap();
        gs2.push(mv);
        let board_img2 = render_2d_board_rgb(&gs2.current, gs2.moves.last(), false, 320);
        let _ = tracker.process_frame(&board_img2, false);
        let r2 = tracker.process_frame(&board_img2, false);
        assert!(r2.changed);
        assert_eq!(r2.board.moves.len(), 1);
    }

    #[test]
    fn test_config_persistence_hotkeys_and_automove_math() {
        let tmp = std::env::temp_dir().join(format!("chessx_test_cfg_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let store = ConfigStore::new(Some(tmp.clone()));
        store.update(
            |c| {
                c.preview_fps = 999; // clamped to 60
                c.engine.uci_elo = 9000; // clamped to 3190
                c.colors.pv1 = "abcdef".into(); // normalized to #ABCDEF
            },
            true,
        );
        let reloaded = ConfigStore::new(Some(tmp.clone()));
        let snap = reloaded.snapshot();
        assert_eq!(snap.preview_fps, 60);
        assert_eq!(snap.engine.uci_elo, 3190);
        assert_eq!(snap.colors.pv1, "#ABCDEF");
        assert_eq!(normalize_hex_color("bad", "#4ADE80"), "#4ADE80");
        let _ = std::fs::remove_file(&tmp);

        let (mods, k) = parse_combo("Ctrl+Shift+F9");
        assert!(mods.contains("ctrl") && mods.contains("shift") && k == "f9");
        let kb = crate::config::KeybindsConfig::default();
        assert_eq!(
            HotkeyPoller::match_action(&BTreeSet::new(), "f8", &kb, false),
            Some(HotkeyAction::Panic)
        );
        assert_eq!(
            HotkeyPoller::match_action(&BTreeSet::new(), "insert", &kb, false),
            Some(HotkeyAction::Analyze)
        );

        let reg = BoardRegion {
            left: 100,
            top: 200,
            width: 640,
            height: 640,
        };
        let (x, y) = square_screen_xy(Square::E2, &reg, false, 0.0, None);
        assert_eq!(x, 100 + 4 * 80 + 40);
        assert_eq!(y, 200 + 6 * 80 + 40);
        let path = build_smooth_drag_path(100, 100, 400, 300, 420, true, None);
        assert!(path.len() >= 12);
        assert_eq!(path.last().unwrap().0, 400);
        assert_eq!(path.last().unwrap().1, 300);
    }
}
