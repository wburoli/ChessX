//! Global Win32 GetAsyncKeyState hotkey poller supporting modifier combos and interactive rebinding.

use std::collections::BTreeSet;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

use crate::config::KeybindsConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    Analyze,
    ToggleWatch,
    ToggleOverlay,
    FlipBoard,
    SyncStart,
    ToggleWindow,
    HideAll,
    Panic,
}

fn mod_order() -> &'static [&'static str] {
    &["ctrl", "alt", "shift", "win"]
}

fn normalize_mod_token(s: &str) -> Option<&'static str> {
    match s {
        "ctrl" | "control" | "ctrl_l" | "ctrl_r" => Some("ctrl"),
        "alt" | "menu" | "alt_l" | "alt_r" | "alt_gr" => Some("alt"),
        "shift" | "shift_l" | "shift_r" => Some("shift"),
        "win" | "cmd" | "cmd_l" | "cmd_r" | "super" => Some("win"),
        _ => None,
    }
}

pub fn vk_to_name(vk: i32) -> Option<String> {
    if (65..=90).contains(&vk) {
        return Some(((vk as u8) as char).to_ascii_lowercase().to_string());
    }
    if (48..=57).contains(&vk) {
        return Some(((vk as u8) as char).to_string());
    }
    if (112..=135).contains(&vk) {
        return Some(format!("f{}", vk - 111));
    }
    let s = match vk {
        0x08 => "backspace",
        0x09 => "tab",
        0x0D => "enter",
        0x13 => "pause",
        0x14 => "caps_lock",
        0x1B => "esc",
        0x20 => "space",
        0x21 => "page_up",
        0x22 => "page_down",
        0x23 => "end",
        0x24 => "home",
        0x25 => "left",
        0x26 => "up",
        0x27 => "right",
        0x28 => "down",
        0x2C => "print_screen",
        0x2D => "insert",
        0x2E => "delete",
        0x60 => "num0",
        0x61 => "num1",
        0x62 => "num2",
        0x63 => "num3",
        0x64 => "num4",
        0x65 => "num5",
        0x66 => "num6",
        0x67 => "num7",
        0x68 => "num8",
        0x69 => "num9",
        0x6A => "num_mul",
        0x6B => "num_add",
        0x6D => "num_sub",
        0x6E => "num_dec",
        0x6F => "num_div",
        0xBA => ";",
        0xBB => "=",
        0xBC => ",",
        0xBD => "-",
        0xBE => ".",
        0xBF => "/",
        0xC0 => "`",
        0xDB => "[",
        0xDC => "\\",
        0xDD => "]",
        0xDE => "'",
        _ => return None,
    };
    Some(s.to_string())
}

pub fn name_to_vk(name: &str) -> Option<i32> {
    let n = name.trim().to_ascii_lowercase();
    if n.len() == 1 {
        let ch = n.chars().next().unwrap();
        if ch.is_ascii_lowercase() {
            return Some((ch.to_ascii_uppercase() as u8) as i32);
        }
        if ch.is_ascii_digit() {
            return Some((ch as u8) as i32);
        }
    }
    if let Some(rest) = n.strip_prefix('f') {
        if let Ok(num) = rest.parse::<i32>() {
            if (1..=24).contains(&num) {
                return Some(111 + num);
            }
        }
    }
    let vk = match n.as_str() {
        "backspace" => 0x08,
        "tab" => 0x09,
        "enter" | "return" => 0x0D,
        "pause" => 0x13,
        "caps_lock" => 0x14,
        "esc" | "escape" => 0x1B,
        "space" => 0x20,
        "page_up" => 0x21,
        "page_down" => 0x22,
        "end" => 0x23,
        "home" => 0x24,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "print_screen" => 0x2C,
        "insert" | "ins" => 0x2D,
        "delete" | "del" => 0x2E,
        "num0" => 0x60,
        "num1" => 0x61,
        "num2" => 0x62,
        "num3" => 0x63,
        "num4" => 0x64,
        "num5" => 0x65,
        "num6" => 0x66,
        "num7" => 0x67,
        "num8" => 0x68,
        "num9" => 0x69,
        "num_mul" => 0x6A,
        "num_add" => 0x6B,
        "num_sub" => 0x6D,
        "num_dec" => 0x6E,
        "num_div" => 0x6F,
        ";" => 0xBA,
        "=" => 0xBB,
        "," => 0xBC,
        "-" => 0xBD,
        "." => 0xBE,
        "/" => 0xBF,
        "`" => 0xC0,
        "[" => 0xDB,
        "\\" => 0xDC,
        "]" => 0xDD,
        "'" => 0xDE,
        _ => return None,
    };
    Some(vk)
}

pub fn parse_combo(combo: &str) -> (BTreeSet<&'static str>, String) {
    let raw = combo.trim().to_ascii_lowercase();
    let mut mods = BTreeSet::new();
    let mut base = String::new();
    let parts: Vec<&str> = raw.split('+').map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
    for (idx, part) in parts.iter().enumerate() {
        if let Some(m) = normalize_mod_token(part) {
            if parts.len() > 1 && idx + 1 < parts.len() {
                mods.insert(m);
            } else {
                base = m.to_string();
            }
        } else {
            base = (*part).to_string();
        }
    }
    (mods, base)
}

pub fn format_combo(mods: &BTreeSet<&'static str>, key_name: &str) -> String {
    let mut parts: Vec<String> = mod_order()
        .iter()
        .filter(|m| mods.contains(*m))
        .map(|m| (*m).to_string())
        .collect();
    if normalize_mod_token(key_name).is_none() {
        parts.push(key_name.to_string());
    }
    if parts.is_empty() {
        key_name.to_string()
    } else {
        parts.join("+")
    }
}

fn is_vk_down(vk: i32) -> bool {
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

fn current_os_mods() -> BTreeSet<&'static str> {
    let mut m = BTreeSet::new();
    if is_vk_down(0x11) || is_vk_down(0xA2) || is_vk_down(0xA3) {
        m.insert("ctrl");
    }
    if is_vk_down(0x12) || is_vk_down(0xA4) || is_vk_down(0xA5) {
        m.insert("alt");
    }
    if is_vk_down(0x10) || is_vk_down(0xA0) || is_vk_down(0xA1) {
        m.insert("shift");
    }
    if is_vk_down(0x5B) || is_vk_down(0x5C) {
        m.insert("win");
    }
    m
}

pub struct HotkeyPoller {
    prev_down: [bool; 256],
}

impl Default for HotkeyPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl HotkeyPoller {
    pub fn new() -> Self {
        let mut prev_down = [false; 256];
        for vk in 1..255 {
            prev_down[vk] = is_vk_down(vk as i32);
        }
        Self { prev_down }
    }

    /// Poll for newly pressed non-modifier keys (edge-triggered) returning `(mods, key_name, combo_str)`.
    pub fn poll_new_presses(&mut self) -> Vec<(BTreeSet<&'static str>, String, String)> {
        let mods = current_os_mods();
        let mut out = Vec::new();
        for vk in 0x08..=0xDF {
            // Skip modifier keys themselves
            if matches!(
                vk,
                0x10 | 0x11 | 0x12 | 0x5B | 0x5C | 0xA0..=0xA5
            ) {
                continue;
            }
            let down = is_vk_down(vk);
            let was = self.prev_down[vk as usize];
            self.prev_down[vk as usize] = down;
            if down && !was {
                if let Some(name) = vk_to_name(vk) {
                    let combo = format_combo(&mods, &name);
                    out.push((mods.clone(), name, combo));
                }
            }
        }
        out
    }

    pub fn match_action(
        mods: &BTreeSet<&'static str>,
        key_name: &str,
        kb: &KeybindsConfig,
        typing_in_self: bool,
    ) -> Option<HotkeyAction> {
        let matches = |binding: &str| -> bool {
            let (bmods, bkey) = parse_combo(binding);
            !bkey.is_empty() && bkey == key_name && *mods == bmods
        };

        if matches(&kb.panic_key) {
            let (bmods, bkey) = parse_combo(&kb.panic_key);
            if !(typing_in_self && bmods.is_empty() && bkey.len() == 1) {
                return Some(HotkeyAction::Panic);
            }
        }
        if key_name.len() == 1 && mods.is_empty() && typing_in_self {
            return None;
        }
        if matches(&kb.analyze_key) {
            return Some(HotkeyAction::Analyze);
        }
        if matches(&kb.toggle_watch_key) {
            return Some(HotkeyAction::ToggleWatch);
        }
        if matches(&kb.overlay_key) {
            return Some(HotkeyAction::ToggleOverlay);
        }
        if matches(&kb.flip_key) {
            return Some(HotkeyAction::FlipBoard);
        }
        if matches(&kb.sync_start_key) {
            return Some(HotkeyAction::SyncStart);
        }
        if matches(&kb.toggle_settings_key) {
            return Some(HotkeyAction::ToggleWindow);
        }
        if matches(&kb.hide_all_key) {
            return Some(HotkeyAction::HideAll);
        }
        None
    }
}
