//! Shared constants, monochrome dark studio palette, color presets, and defaults.

pub const APP_DISPLAY_NAME: &str = "ChessX";
pub const APP_VERSION: &str = "1.0.0";
pub const APP_MUTEX_NAME: &str = "Global\\ChessX_SingleInstance_Mutex_v1";

pub mod theme {
    use egui::Color32;

    pub const BG_ROOT: Color32 = Color32::from_rgb(0x09, 0x0A, 0x0D);
    pub const BG_NAV: Color32 = Color32::from_rgb(0x0E, 0x10, 0x15);
    pub const BG_CARD: Color32 = Color32::from_rgb(0x13, 0x15, 0x1C);
    pub const BG_INPUT: Color32 = Color32::from_rgb(0x0B, 0x0C, 0x10);
    pub const BORDER: Color32 = Color32::from_rgb(0x22, 0x26, 0x33);
    pub const BTN: Color32 = Color32::from_rgb(0x1B, 0x1E, 0x28);
    pub const BTN_HOVER: Color32 = Color32::from_rgb(0x26, 0x2B, 0x38);
    pub const BTN_ACTIVE: Color32 = Color32::from_rgb(0x2B, 0x32, 0x42);
    pub const BTN_SUBTLE_DANGER: Color32 = Color32::from_rgb(0x29, 0x16, 0x19);
    pub const BTN_SUBTLE_DANGER_HOVER: Color32 = Color32::from_rgb(0x3E, 0x1F, 0x24);
    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE4, 0xE4, 0xE7);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x9C, 0xA3, 0xAF);
    pub const TEXT_DIM: Color32 = Color32::from_rgb(0x6B, 0x72, 0x80);
    pub const OK_MUTED: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);
    pub const WARN_MUTED: Color32 = Color32::from_rgb(0xFB, 0xBF, 0x24);
    pub const ERR_MUTED: Color32 = Color32::from_rgb(0xF8, 0x71, 0x71);
    pub const DANGER_TEXT: Color32 = Color32::from_rgb(0xFC, 0xA5, 0xA5);
    pub const WDL_W: Color32 = Color32::from_rgb(0xE4, 0xE4, 0xE7);
    pub const WDL_D: Color32 = Color32::from_rgb(0x52, 0x58, 0x66);
    pub const WDL_B: Color32 = Color32::from_rgb(0x24, 0x28, 0x34);
}

pub const RANDOM_TITLE_POOL: &[&str] = &[
    "Windows Input Experience",
    "Windows Shell Experience",
    "Desktop Window Helper",
    "Display Color Calibration",
];

pub const DISCREET_TITLES: &[&str] = &[
    "Auto (Random)",
    "Windows Input Experience",
    "Windows Shell Experience",
    "Desktop Window Helper",
    "Display Color Calibration",
];

#[derive(Clone, Copy, Debug)]
pub struct ColorPreset {
    pub name: &'static str,
    pub pv1: &'static str,
    pub pv2: &'static str,
    pub pv3: &'static str,
    pub focus: &'static str,
    pub reply: &'static str,
    pub threat: &'static str,
    pub undefended: &'static str,
}

pub const COLOR_PRESETS: &[ColorPreset] = &[
    ColorPreset {
        name: "Default",
        pv1: "#4ADE80",
        pv2: "#60A5FA",
        pv3: "#A1A1AA",
        focus: "#22D3EE",
        reply: "#FB923C",
        threat: "#F85149",
        undefended: "#F7C631",
    },
    ColorPreset {
        name: "Chess.com",
        pv1: "#81B64C",
        pv2: "#5CA0E8",
        pv3: "#9696A0",
        focus: "#26C2A3",
        reply: "#E6912C",
        threat: "#CA3431",
        undefended: "#F7C631",
    },
    ColorPreset {
        name: "Lichess",
        pv1: "#15781B",
        pv2: "#003088",
        pv3: "#882020",
        focus: "#0EA5E9",
        reply: "#E69F00",
        threat: "#DC2626",
        undefended: "#F59E0B",
    },
    ColorPreset {
        name: "Neon",
        pv1: "#00FF87",
        pv2: "#38BDF8",
        pv3: "#C084FC",
        focus: "#F472B6",
        reply: "#FACC15",
        threat: "#FF3B5C",
        undefended: "#FB923C",
    },
    ColorPreset {
        name: "Monochrome",
        pv1: "#F4F4F5",
        pv2: "#A1A1AA",
        pv3: "#71717A",
        focus: "#D4D4D8",
        reply: "#E4E4E7",
        threat: "#EF4444",
        undefended: "#D4D4D8",
    },
];

pub const COLOR_FIELDS: &[(&str, &str)] = &[
    ("pv1", "Best Move (#1)"),
    ("pv2", "2nd Best (#2)"),
    ("pv3", "3rd Best (#3)"),
    ("focus", "Focus / Traps"),
    ("reply", "Enemy Reply"),
    ("threat", "Threat / Hanging"),
    ("undefended", "Undefended"),
];
