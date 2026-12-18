//! Thread-safe JSON configuration persistence, path resolution, and sanitization.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BoardRegion {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

impl Default for BoardRegion {
    fn default() -> Self {
        Self {
            left: 250,
            top: 150,
            width: 640,
            height: 640,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TargetWindowConfig {
    pub enabled: bool,
    pub exe: String,
    pub title: String,
    pub allow_auto_find: bool,
    pub auto_find_on_launch: bool,
    pub rel_left: i32,
    pub rel_top: i32,
    pub rel_width: i32,
    pub rel_height: i32,
}

impl Default for TargetWindowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            exe: String::new(),
            title: String::new(),
            allow_auto_find: false,
            auto_find_on_launch: true,
            rel_left: 0,
            rel_top: 0,
            rel_width: 640,
            rel_height: 640,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EngineConfig {
    pub threads: i32,
    pub hash_mb: i32,
    pub multipv: i32,
    pub movetime_ms: i32,
    pub depth_limit: i32,
    pub skill_level: i32,
    pub limit_strength: bool,
    pub uci_elo: i32,
    pub move_overhead: i32,
    pub focus: String,
    pub focus_tolerance_cp: i32,
    pub focus_attack: i32,
    pub focus_safety: i32,
    pub focus_simplify: i32,
    pub humanize_mode: String,
    pub human_variety: i32,
    pub human_pacing: bool,
    pub stockfish_path: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            threads: 4,
            hash_mb: 128,
            multipv: 3,
            movetime_ms: 650,
            depth_limit: 18,
            skill_level: 20,
            limit_strength: false,
            uci_elo: 2800,
            move_overhead: 50,
            focus: "balanced".to_string(),
            focus_tolerance_cp: 35,
            focus_attack: 50,
            focus_safety: 50,
            focus_simplify: 50,
            humanize_mode: "off".to_string(),
            human_variety: 35,
            human_pacing: false,
            stockfish_path: String::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct KeybindsConfig {
    pub analyze_key: String,
    pub toggle_watch_key: String,
    pub overlay_key: String,
    pub flip_key: String,
    pub sync_start_key: String,
    pub toggle_settings_key: String,
    pub hide_all_key: String,
    pub panic_key: String,
}

impl Default for KeybindsConfig {
    fn default() -> Self {
        Self {
            analyze_key: "insert".to_string(),
            toggle_watch_key: "f4".to_string(),
            overlay_key: "f2".to_string(),
            flip_key: "f6".to_string(),
            sync_start_key: "f7".to_string(),
            toggle_settings_key: "f9".to_string(),
            hide_all_key: "f10".to_string(),
            panic_key: "f8".to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StealthConfig {
    pub window_opacity: f32,
    pub capture_protection: bool,
    pub show_board_overlay: bool,
    pub overlay_opacity: f32,
    pub overlay_click_through: bool,
    pub notifications_mode: String,
    pub window_title: String,
    pub clear_clipboard_on_panic: bool,
}

impl Default for StealthConfig {
    fn default() -> Self {
        Self {
            window_opacity: 0.94,
            capture_protection: true,
            show_board_overlay: false,
            overlay_opacity: 0.78,
            overlay_click_through: true,
            notifications_mode: "quiet".to_string(),
            window_title: "Auto (Random)".to_string(),
            clear_clipboard_on_panic: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DetectableConfig {
    pub auto_move: bool,
    pub min_delay_ms: i32,
    pub max_delay_ms: i32,
    pub drag_duration_ms: i32,
    pub human_jitter: bool,
    pub abort_on_mouse_move: bool,
    pub only_when_focused: bool,
}

impl Default for DetectableConfig {
    fn default() -> Self {
        Self {
            auto_move: false,
            min_delay_ms: 400,
            max_delay_ms: 1400,
            drag_duration_ms: 420,
            human_jitter: true,
            abort_on_mouse_move: true,
            only_when_focused: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ColorsConfig {
    pub move_style: String,
    pub auto_hide_arrows: bool,
    pub arrow_duration_s: i32,
    pub show_pv1: bool,
    pub show_pv2: bool,
    pub show_pv3: bool,
    pub show_focus: bool,
    pub show_reply: bool,
    pub show_threat: bool,
    pub show_undefended: bool,
    pub pv1: String,
    pub pv2: String,
    pub pv3: String,
    pub focus: String,
    pub reply: String,
    pub threat: String,
    pub undefended: String,
}

impl Default for ColorsConfig {
    fn default() -> Self {
        Self {
            move_style: "arrows".to_string(),
            auto_hide_arrows: true,
            arrow_duration_s: 2,
            show_pv1: true,
            show_pv2: true,
            show_pv3: true,
            show_focus: true,
            show_reply: true,
            show_threat: true,
            show_undefended: true,
            pv1: "#4ADE80".to_string(),
            pv2: "#60A5FA".to_string(),
            pv3: "#A1A1AA".to_string(),
            focus: "#22D3EE".to_string(),
            reply: "#FB923C".to_string(),
            threat: "#F85149".to_string(),
            undefended: "#F7C631".to_string(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ChessXConfig {
    pub board_region: BoardRegion,
    pub target_window: TargetWindowConfig,
    pub orientation: String,
    pub analyze_sides: String,
    pub preview_fps: i32,
    pub preview_mode: String,
    pub auto_watch: bool,
    pub show_move_grades: bool,
    pub show_pv_reply: bool,
    pub threats_mode: String,
    pub engine: EngineConfig,
    pub keybinds: KeybindsConfig,
    pub stealth: StealthConfig,
    pub detectable: DetectableConfig,
    pub colors: ColorsConfig,
}

impl Default for ChessXConfig {
    fn default() -> Self {
        Self {
            board_region: BoardRegion::default(),
            target_window: TargetWindowConfig::default(),
            orientation: "auto".to_string(),
            analyze_sides: "both".to_string(),
            preview_fps: 15,
            preview_mode: "live".to_string(),
            auto_watch: true,
            show_move_grades: true,
            show_pv_reply: true,
            threats_mode: "both".to_string(),
            engine: EngineConfig::default(),
            keybinds: KeybindsConfig::default(),
            stealth: StealthConfig::default(),
            detectable: DetectableConfig::default(),
            colors: ColorsConfig::default(),
        }
    }
}

pub fn normalize_hex_color(value: &str, fallback: &str) -> String {
    let mut s = value.trim().to_string();
    if !s.starts_with('#') {
        s.insert(0, '#');
    }
    if s.len() == 7 && s[1..].bytes().all(|b| b.is_ascii_hexdigit()) {
        s.to_ascii_uppercase()
    } else {
        fallback.to_ascii_uppercase()
    }
}

pub fn parse_hex_rgba(hex: &str, alpha: u8) -> [u8; 4] {
    let norm = normalize_hex_color(hex, "#4ADE80");
    let r = u8::from_str_radix(&norm[1..3], 16).unwrap_or(74);
    let g = u8::from_str_radix(&norm[3..5], 16).unwrap_or(222);
    let b = u8::from_str_radix(&norm[5..7], 16).unwrap_or(128);
    [r, g, b, alpha]
}

impl ChessXConfig {
    pub fn sanitize(&mut self) {
        if !matches!(self.orientation.as_str(), "auto" | "white" | "black") {
            self.orientation = "auto".to_string();
        }
        if !matches!(self.analyze_sides.as_str(), "both" | "white" | "black") {
            self.analyze_sides = "both".to_string();
        }
        if !matches!(self.preview_mode.as_str(), "live" | "board") {
            self.preview_mode = "live".to_string();
        }
        if !matches!(self.threats_mode.as_str(), "off" | "you" | "opp" | "both") {
            self.threats_mode = "both".to_string();
        }
        self.preview_fps = self.preview_fps.clamp(5, 60);

        self.board_region.left = self.board_region.left.clamp(-10000, 20000);
        self.board_region.top = self.board_region.top.clamp(-10000, 20000);
        self.board_region.width = self.board_region.width.clamp(80, 10000);
        self.board_region.height = self.board_region.height.clamp(80, 10000);

        self.target_window.exe = self.target_window.exe.trim().to_string();
        self.target_window.title = self.target_window.title.trim().to_string();
        self.target_window.rel_left = self.target_window.rel_left.clamp(0, 10000);
        self.target_window.rel_top = self.target_window.rel_top.clamp(0, 10000);
        self.target_window.rel_width = self.target_window.rel_width.clamp(80, 10000);
        self.target_window.rel_height = self.target_window.rel_height.clamp(80, 10000);

        self.engine.threads = self.engine.threads.clamp(1, 32);
        self.engine.hash_mb = self.engine.hash_mb.clamp(16, 2048);
        self.engine.multipv = self.engine.multipv.clamp(1, 5);
        self.engine.movetime_ms = self.engine.movetime_ms.clamp(100, 15000);
        self.engine.depth_limit = self.engine.depth_limit.clamp(6, 30);
        self.engine.skill_level = self.engine.skill_level.clamp(0, 20);
        self.engine.uci_elo = self.engine.uci_elo.clamp(1320, 3190);
        self.engine.move_overhead = self.engine.move_overhead.clamp(0, 500);
        if !matches!(
            self.engine.focus.as_str(),
            "balanced" | "aggressive" | "gambit" | "traps" | "safety" | "conversion" | "custom"
        ) {
            self.engine.focus = "balanced".to_string();
        }
        self.engine.focus_tolerance_cp = self.engine.focus_tolerance_cp.clamp(10, 120);
        self.engine.focus_attack = self.engine.focus_attack.clamp(0, 100);
        self.engine.focus_safety = self.engine.focus_safety.clamp(0, 100);
        self.engine.focus_simplify = self.engine.focus_simplify.clamp(0, 100);
        if !matches!(
            self.engine.humanize_mode.as_str(),
            "off" | "gm" | "master" | "club" | "casual"
        ) {
            self.engine.humanize_mode = "off".to_string();
        }
        self.engine.human_variety = self.engine.human_variety.clamp(0, 100);

        let def_kb = KeybindsConfig::default();
        let sanitize_kb = |val: &mut String, fb: &str| {
            let trimmed = val.trim().to_ascii_lowercase();
            *val = if trimmed.is_empty() {
                fb.to_string()
            } else {
                trimmed
            };
        };
        sanitize_kb(&mut self.keybinds.analyze_key, &def_kb.analyze_key);
        sanitize_kb(&mut self.keybinds.toggle_watch_key, &def_kb.toggle_watch_key);
        sanitize_kb(&mut self.keybinds.overlay_key, &def_kb.overlay_key);
        sanitize_kb(&mut self.keybinds.flip_key, &def_kb.flip_key);
        sanitize_kb(&mut self.keybinds.sync_start_key, &def_kb.sync_start_key);
        sanitize_kb(&mut self.keybinds.toggle_settings_key, &def_kb.toggle_settings_key);
        sanitize_kb(&mut self.keybinds.hide_all_key, &def_kb.hide_all_key);
        sanitize_kb(&mut self.keybinds.panic_key, &def_kb.panic_key);

        self.stealth.window_opacity = self.stealth.window_opacity.clamp(0.35, 1.0);
        self.stealth.overlay_opacity = self.stealth.overlay_opacity.clamp(0.15, 1.0);
        if !matches!(self.stealth.notifications_mode.as_str(), "quiet" | "standard" | "off") {
            self.stealth.notifications_mode = "quiet".to_string();
        }
        if self.stealth.window_title.trim().is_empty() {
            self.stealth.window_title = "Auto (Random)".to_string();
        }

        self.detectable.min_delay_ms = self.detectable.min_delay_ms.clamp(0, 10000);
        self.detectable.max_delay_ms = self.detectable.max_delay_ms.clamp(0, 10000);
        if self.detectable.max_delay_ms < self.detectable.min_delay_ms {
            self.detectable.max_delay_ms = self.detectable.min_delay_ms;
        }
        self.detectable.drag_duration_ms = self.detectable.drag_duration_ms.clamp(120, 1500);

        if !matches!(self.colors.move_style.as_str(), "arrows" | "boxes" | "both") {
            self.colors.move_style = "arrows".to_string();
        }
        self.colors.arrow_duration_s = self.colors.arrow_duration_s.clamp(1, 5);
        self.colors.show_pv1 = true;

        let def_c = ColorsConfig::default();
        self.colors.pv1 = normalize_hex_color(&self.colors.pv1, &def_c.pv1);
        self.colors.pv2 = normalize_hex_color(&self.colors.pv2, &def_c.pv2);
        self.colors.pv3 = normalize_hex_color(&self.colors.pv3, &def_c.pv3);
        self.colors.focus = normalize_hex_color(&self.colors.focus, &def_c.focus);
        self.colors.reply = normalize_hex_color(&self.colors.reply, &def_c.reply);
        self.colors.threat = normalize_hex_color(&self.colors.threat, &def_c.threat);
        self.colors.undefended = normalize_hex_color(&self.colors.undefended, &def_c.undefended);
    }
}

pub fn get_app_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf());
            if let Some(p2) = p.parent() {
                dirs.push(p2.to_path_buf());
                if let Some(p3) = p2.parent() {
                    dirs.push(p3.to_path_buf());
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    let mut seen = Vec::new();
    for d in dirs {
        if !seen.contains(&d) {
            seen.push(d);
        }
    }
    seen
}

fn is_dir_writable(path: &Path) -> bool {
    if fs::create_dir_all(path).is_err() {
        return false;
    }
    let probe = path.join(format!(".chessx_write_test_{}", std::process::id()));
    match fs::write(&probe, b"1") {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

pub fn get_documents_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(doc) = crate::win32_utils::get_documents_dir_win32() {
            return doc;
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        return PathBuf::from(profile).join("Documents");
    }
    PathBuf::from(".")
}

pub fn resolve_default_config_path() -> PathBuf {
    // Portable beside exe first if chessx_config.json already exists there and is writable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let portable = exe_dir.join("chessx_config.json");
            if portable.exists() && is_dir_writable(exe_dir) {
                return portable;
            }
        }
    }

    let docs = get_documents_dir();
    let target_dir = if is_dir_writable(&docs) {
        docs
    } else if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("ChessX");
        let _ = fs::create_dir_all(&p);
        p
    } else {
        PathBuf::from(".")
    };

    let cfg_path = target_dir.join("chessx_config.json");
    if !cfg_path.exists() {
        for dir in get_app_dirs() {
            let seed = dir.join("chessx_config.json");
            if seed.is_file() {
                if let Ok(content) = fs::read_to_string(&seed) {
                    if fs::write(&cfg_path, content).is_ok() {
                        break;
                    }
                }
            }
        }
    }
    cfg_path
}

#[derive(Clone)]
pub struct ConfigStore {
    pub path: PathBuf,
    inner: Arc<RwLock<ChessXConfig>>,
}

impl ConfigStore {
    pub fn new(path: Option<PathBuf>) -> Self {
        let resolved = path.unwrap_or_else(resolve_default_config_path);
        let cfg = Self::load_from(&resolved);
        Self {
            path: resolved,
            inner: Arc::new(RwLock::new(cfg)),
        }
    }

    fn load_from(path: &Path) -> ChessXConfig {
        if !path.exists() {
            let cfg = ChessXConfig::default();
            let _ = Self::write_to(path, &cfg);
            return cfg;
        }
        match fs::read_to_string(path) {
            Ok(raw) => match serde_json::from_str::<ChessXConfig>(&raw) {
                Ok(mut cfg) => {
                    cfg.sanitize();
                    cfg
                }
                Err(_) => ChessXConfig::default(),
            },
            Err(_) => ChessXConfig::default(),
        }
    }

    fn write_to(path: &Path, cfg: &ChessXConfig) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(cfg)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        fs::write(&tmp, json)?;
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn snapshot(&self) -> ChessXConfig {
        self.inner.read().unwrap().clone()
    }

    pub fn update<F>(&self, f: F, save: bool)
    where
        F: FnOnce(&mut ChessXConfig),
    {
        let mut guard = self.inner.write().unwrap();
        f(&mut guard);
        guard.sanitize();
        if save {
            let _ = Self::write_to(&self.path, &guard);
        }
    }
}
