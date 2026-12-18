//! Pure-Rust chess state, move grading, accuracy math, SEE threat detector, openings, motifs, and engine focus/humanization.

use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use shakmaty::fen::Fen;
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::{
    Bitboard, Board, CastlingMode, Chess, Color, EnPassantMode, Move, Piece, Position, Rank, Role,
    Square,
};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct PVLine {
    pub rank: usize,
    pub move_uci: String,
    pub move_san: String,
    pub eval_text: String,
    pub white_pov_cp: f64,
    pub mate_in: Option<i32>,
    pub wdl: String,
    pub pv_sans: String,
    pub pv_ucis: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct AnalysisResult {
    pub fen: String,
    pub request_id: u64,
    pub depth: u32,
    pub nps: u64,
    pub bestmove: String,
    pub lines: Vec<PVLine>,
    pub done: bool,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub root_fen: String,
    pub root: Chess,
    pub moves: Vec<Move>,
    pub history: Vec<Chess>,
    pub current: Chess,
}

impl Default for GameState {
    fn default() -> Self {
        Self::new()
    }
}

impl GameState {
    pub fn new() -> Self {
        let root = Chess::default();
        let root_fen = Fen::from_position(root.clone(), EnPassantMode::Legal).to_string();
        Self {
            root_fen,
            root: root.clone(),
            moves: Vec::new(),
            history: Vec::new(),
            current: root,
        }
    }

    pub fn from_fen(fen_str: &str) -> Result<Self, String> {
        let parsed: Fen = fen_str
            .trim()
            .parse()
            .map_err(|e| format!("Invalid FEN: {e}"))?;
        let pos: Chess = parsed
            .into_position(CastlingMode::Standard)
            .map_err(|e| format!("Illegal position: {e}"))?;
        let canonical = Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string();
        Ok(Self {
            root_fen: canonical,
            root: pos.clone(),
            moves: Vec::new(),
            history: Vec::new(),
            current: pos,
        })
    }

    pub fn fen(&self) -> String {
        Fen::from_position(self.current.clone(), EnPassantMode::Legal).to_string()
    }

    pub fn epd_key(&self) -> String {
        let f = self.fen();
        f.split_whitespace().take(3).collect::<Vec<_>>().join(" ")
    }

    pub fn fen_key(&self) -> String {
        let f = self.fen();
        f.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
    }

    pub fn board_fen(&self) -> String {
        self.fen()
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string()
    }

    pub fn push(&mut self, mv: Move) -> bool {
        if !self.current.legal_moves().contains(&mv) {
            return false;
        }
        let mut next = self.current.clone();
        next.play_unchecked(&mv);
        self.history.push(self.current.clone());
        self.moves.push(mv);
        self.current = next;
        true
    }

    pub fn pop(&mut self) -> Option<Move> {
        let mv = self.moves.pop()?;
        if let Some(prev) = self.history.pop() {
            self.current = prev;
        }
        Some(mv)
    }

    pub fn is_repetition_2(&self) -> bool {
        let cur_key = self.fen_key();
        let mut count = 1usize;
        for h in &self.history {
            let hf = Fen::from_position(h.clone(), EnPassantMode::Legal).to_string();
            let hk = hf.split_whitespace().take(4).collect::<Vec<_>>().join(" ");
            if hk == cur_key {
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
        }
        false
    }

    pub fn san_of(&self, mv: &Move) -> String {
        SanPlus::from_move(self.current.clone(), mv).to_string()
    }

    pub fn build_uci_position_cmd(&self) -> String {
        if self.moves.is_empty() {
            format!("position fen {}", self.fen())
        } else {
            let mvs: Vec<String> = self
                .moves
                .iter()
                .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                .collect();
            let start_fen = Fen::from_position(Chess::default(), EnPassantMode::Legal).to_string();
            if self.root_fen == start_fen {
                format!("position startpos moves {}", mvs.join(" "))
            } else {
                format!("position fen {} moves {}", self.root_fen, mvs.join(" "))
            }
        }
    }

    pub fn move_history_text(&self) -> String {
        if self.moves.is_empty() {
            return "(start position)".to_string();
        }
        let mut tmp = self.root.clone();
        let mut chunks = Vec::new();
        for mv in &self.moves {
            let san = SanPlus::from_move(tmp.clone(), mv).to_string();
            let fullmove = u32::from(tmp.fullmoves());
            if tmp.turn() == Color::White {
                chunks.push(format!("{fullmove}. {san}"));
            } else if chunks.is_empty() {
                chunks.push(format!("{fullmove}... {san}"));
            } else {
                chunks.push(san);
            }
            tmp.play_unchecked(mv);
        }
        chunks.join(" ")
    }

    pub fn to_pgn(&self) -> String {
        let mut headers = String::new();
        let start_fen = Fen::from_position(Chess::default(), EnPassantMode::Legal).to_string();
        headers.push_str("[Event \"ChessX Analysis\"]\n");
        headers.push_str("[Site \"ChessX\"]\n");
        if self.root_fen != start_fen {
            headers.push_str("[SetUp \"1\"]\n");
            headers.push_str(&format!("[FEN \"{}\"]\n", self.root_fen));
        }
        let result = if self.current.is_checkmate() {
            if self.current.turn() == Color::White {
                "0-1"
            } else {
                "1-0"
            }
        } else if self.current.is_stalemate() || self.current.is_insufficient_material() {
            "1/2-1/2"
        } else {
            "*"
        };
        headers.push_str(&format!("[Result \"{result}\"]\n\n"));
        let body = if self.moves.is_empty() {
            result.to_string()
        } else {
            format!("{} {result}", self.move_history_text())
        };
        format!("{headers}{body}")
    }
}

pub fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

#[derive(Clone, Debug)]
pub struct GradeMeta {
    pub code: &'static str,
    pub label: &'static str,
    pub symbol: &'static str,
    pub color: &'static str,
}

pub fn grade_meta(code: &str) -> GradeMeta {
    match code {
        "brilliant" => GradeMeta {
            code: "brilliant",
            label: "Brilliant",
            symbol: "!!",
            color: "#26c2a3",
        },
        "great" => GradeMeta {
            code: "great",
            label: "Great",
            symbol: "!",
            color: "#749bbf",
        },
        "best" => GradeMeta {
            code: "best",
            label: "Best",
            symbol: "★",
            color: "#81b64c",
        },
        "excellent" => GradeMeta {
            code: "excellent",
            label: "Excellent",
            symbol: "✓+",
            color: "#96bc4b",
        },
        "good" => GradeMeta {
            code: "good",
            label: "Good",
            symbol: "✓",
            color: "#95b776",
        },
        "book" => GradeMeta {
            code: "book",
            label: "Book",
            symbol: "B",
            color: "#a88865",
        },
        "inaccuracy" => GradeMeta {
            code: "inaccuracy",
            label: "Inaccuracy",
            symbol: "?!",
            color: "#f7c631",
        },
        "miss" => GradeMeta {
            code: "miss",
            label: "Miss",
            symbol: "×",
            color: "#ff7769",
        },
        "mistake" => GradeMeta {
            code: "mistake",
            label: "Mistake",
            symbol: "?",
            color: "#e6912c",
        },
        _ => GradeMeta {
            code: "blunder",
            label: "Blunder",
            symbol: "??",
            color: "#ca3431",
        },
    }
}

pub const FOCUS_MODES: &[(&str, &str)] = &[
    ("balanced", "Balanced"),
    ("aggressive", "Aggressive"),
    ("gambit", "Gambit"),
    ("traps", "Traps"),
    ("safety", "Safety"),
    ("conversion", "Conversion"),
    ("custom", "Custom"),
];

pub const HUMANIZE_MODES: &[(&str, &str)] = &[
    ("off", "Off (Pure SF)"),
    ("gm", "GM (~2500)"),
    ("master", "Master (~2100)"),
    ("club", "Club (~1650)"),
    ("casual", "Casual (~1250)"),
];

#[derive(Clone, Copy, Debug)]
struct HumanizeProfile {
    max_cp_drop: f64,
    sharpness_guard_cp: f64,
    sharpness_guard_win: f64,
    temp: f64,
    eval_weight: f64,
    frag_penalty: f64,
}

fn humanize_profile(mode: &str) -> Option<HumanizeProfile> {
    match mode {
        "gm" => Some(HumanizeProfile {
            max_cp_drop: 28.0,
            sharpness_guard_cp: 85.0,
            sharpness_guard_win: 10.0,
            temp: 0.18,
            eval_weight: 0.75,
            frag_penalty: 6.0,
        }),
        "master" => Some(HumanizeProfile {
            max_cp_drop: 60.0,
            sharpness_guard_cp: 115.0,
            sharpness_guard_win: 15.0,
            temp: 0.35,
            eval_weight: 0.52,
            frag_penalty: 12.0,
        }),
        "club" => Some(HumanizeProfile {
            max_cp_drop: 110.0,
            sharpness_guard_cp: 155.0,
            sharpness_guard_win: 22.0,
            temp: 0.58,
            eval_weight: 0.36,
            frag_penalty: 20.0,
        }),
        "casual" => Some(HumanizeProfile {
            max_cp_drop: 180.0,
            sharpness_guard_cp: 210.0,
            sharpness_guard_win: 30.0,
            temp: 0.88,
            eval_weight: 0.25,
            frag_penalty: 26.0,
        }),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct HumanMoveChoice {
    pub move_uci: String,
    pub move_san: String,
    pub pv_rank: usize,
    pub cp_loss: f64,
    pub human_score: f64,
    pub mode: String,
    pub reason: String,
    pub think_ms: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreatItem {
    pub square: Square,
    pub attacker_square: Option<Square>,
    pub kind: &'static str, // "threatened" or "undefended"
}

#[derive(Clone, Debug)]
pub struct MoveGrade {
    pub who: &'static str,
    pub side: Color,
    pub square: Square,
    pub uci: String,
    pub san: String,
    pub meta: GradeMeta,
    pub win_loss: f64,
    pub accuracy: f64,
}

const OPENING_TRAP_BOOK: &[(&str, (&str, &str))] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq", ("e2e4", "Scholar's / Trap Open")),
    ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq", ("d1h5", "Scholar's Mate Setup")),
    ("r1bqkbnr/pppp1ppp/2n5/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR w KQkq", ("f1c4", "Scholar's Threat")),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq", ("h5f7", "Scholar's Mate!")),
    ("r1bqkbnr/pppp1p1p/2n3p1/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq", ("h5f3", "Scholar's Qf3")),
    ("rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq", ("d2d4", "Smith-Morra Gambit")),
    ("rnbqkbnr/pp1ppppp/8/8/3pP3/8/PPP2PPP/RNBQKBNR w KQkq", ("c2c3", "Smith-Morra Gambit")),
    ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq", ("g1f3", "Tennison Gambit")),
    ("rnbqkbnr/ppp1pppp/8/8/4p3/5N2/PPPP1PPP/RNBQKB1R w KQkq", ("f3g5", "Tennison Trap")),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq", ("f3g5", "Fried Liver Attack")),
    ("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq", ("e7e5", "Englund Gambit")),
    ("rnbqkbnr/pppp1ppp/8/4P3/8/8/PPP1PPPP/RNBQKBNR b KQkq", ("b8c6", "Englund Gambit")),
    ("r1bqkbnr/pppp1ppp/2n5/4P3/8/5N2/PPP1PPPP/RNBQKB1R b KQkq", ("d8e7", "Englund Trap")),
    ("r1bqkb1r/pppp1ppp/2N2n2/4p3/4P3/8/PPPP1PPP/RNBQKB1R b KQkq", ("d7c6", "Stafford Gambit")),
    ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq", ("c6d4", "Blackburne Shilling")),
];

const OPENING_BOOK: &[(&[&str], &str)] = &[
    (&["e2e4"], "King's Pawn Game"),
    (&["e2e4", "e7e5"], "Open Game"),
    (&["e2e4", "e7e5", "g1f3", "b8c6"], "King's Knight Opening"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"], "Italian Game"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"], "Giuoco Piano"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3"], "Giuoco Piano: Main Line"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4"], "Evans Gambit"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"], "Two Knights Defense"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5"], "Fried Liver / Knight Attack"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "c6d4"], "Blackburne Shilling Gambit"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"], "Ruy Lopez"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"], "Ruy Lopez: Morphy Defense"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"], "Ruy Lopez: Berlin Defense"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "d2d4"], "Scotch Game"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4"], "Scotch Game: Main Line"),
    (&["e2e4", "e7e5", "g1f3", "b8c6", "c2c3"], "Ponziani Opening"),
    (&["e2e4", "e7e5", "g1f3", "g8f6"], "Petrov's Defense"),
    (&["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6"], "Stafford Gambit"),
    (&["e2e4", "e7e5", "g1f3", "d7d6"], "Philidor Defense"),
    (&["e2e4", "e7e5", "b1c3"], "Vienna Game"),
    (&["e2e4", "e7e5", "f2f4"], "King's Gambit"),
    (&["e2e4", "e7e5", "f1c4"], "Bishop's Opening"),
    (&["e2e4", "e7e5", "d1h5"], "Wayward Queen / Scholar's"),
    (&["e2e4", "c7c5"], "Sicilian Defense"),
    (&["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"], "Sicilian: Najdorf"),
    (&["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6"], "Sicilian: Dragon"),
    (&["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"], "Sicilian: Open"),
    (&["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4"], "Sicilian: Taimanov / Paulsen"),
    (&["e2e4", "c7c5", "c2c3"], "Sicilian: Alapin"),
    (&["e2e4", "c7c5", "b1c3"], "Sicilian: Closed"),
    (&["e2e4", "c7c5", "d2d4"], "Smith-Morra Gambit"),
    (&["e2e4", "e7e6"], "French Defense"),
    (&["e2e4", "e7e6", "d2d4", "d7d5"], "French Defense"),
    (&["e2e4", "e7e6", "d2d4", "d7d5", "b1c3"], "French: Classical / Winawer"),
    (&["e2e4", "e7e6", "d2d4", "d7d5", "b1d2"], "French: Tarrasch"),
    (&["e2e4", "e7e6", "d2d4", "d7d5", "e4e5"], "French: Advance"),
    (&["e2e4", "e7e6", "d2d4", "d7d5", "e4d5"], "French: Exchange"),
    (&["e2e4", "c7c6"], "Caro-Kann Defense"),
    (&["e2e4", "c7c6", "d2d4", "d7d5", "b1c3"], "Caro-Kann: Classical"),
    (&["e2e4", "c7c6", "d2d4", "d7d5", "e4e5"], "Caro-Kann: Advance"),
    (&["e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5", "c2c4"], "Caro-Kann: Panov Attack"),
    (&["e2e4", "d7d5"], "Scandinavian Defense"),
    (&["e2e4", "d7d5", "e4d5", "d8d5"], "Scandinavian: Main Line"),
    (&["e2e4", "d7d5", "e4d5", "g8f6"], "Scandinavian: Modern"),
    (&["e2e4", "d7d6"], "Pirc Defense"),
    (&["e2e4", "g7g6"], "Modern Defense"),
    (&["e2e4", "g8f6"], "Alekhine's Defense"),
    (&["d2d4"], "Queen's Pawn Game"),
    (&["d2d4", "d7d5"], "Closed Game"),
    (&["d2d4", "d7d5", "c2c4"], "Queen's Gambit"),
    (&["d2d4", "d7d5", "c2c4", "e7e6"], "Queen's Gambit Declined"),
    (&["d2d4", "d7d5", "c2c4", "c7c6"], "Slav Defense"),
    (&["d2d4", "d7d5", "c2c4", "d5c4"], "Queen's Gambit Accepted"),
    (&["d2d4", "d7d5", "c2c4", "e7e5"], "Albin Countergambit"),
    (&["d2d4", "d7d5", "c1f4"], "London System"),
    (&["d2d4", "g8f6", "c1f4"], "London System"),
    (&["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"], "London System"),
    (&["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"], "King's Indian Defense"),
    (&["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"], "Grünfeld Defense"),
    (&["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"], "Nimzo-Indian Defense"),
    (&["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"], "Queen's Indian Defense"),
    (&["d2d4", "g8f6", "c2c4", "e7e6", "g2g3"], "Catalan Opening"),
    (&["d2d4", "g8f6", "c2c4", "c7c5", "d4d5"], "Benoni Defense"),
    (&["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b7b5"], "Benko Gambit"),
    (&["d2d4", "f7f5"], "Dutch Defense"),
    (&["d2d4", "e7e5"], "Englund Gambit"),
    (&["d2d4", "g8f6", "c1g5"], "Trompowsky Attack"),
    (&["c2c4"], "English Opening"),
    (&["c2c4", "e7e5"], "English: Reversed Sicilian"),
    (&["c2c4", "c7c5"], "English: Symmetrical"),
    (&["g1f3"], "Réti Opening"),
    (&["g1f3", "d7d5", "c2c4"], "Réti Gambit"),
    (&["f2f4"], "Bird's Opening"),
    (&["b2b3"], "Nimzo-Larsen Attack"),
];

fn opening_epd_map() -> &'static HashMap<String, &'static str> {
    static MAP: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut sorted: Vec<(&[&str], &'static str)> = OPENING_BOOK.to_vec();
        sorted.sort_by_key(|(seq, _)| seq.len());
        let mut map = HashMap::new();
        for (seq, name) in sorted {
            let mut pos = Chess::default();
            let mut ok = true;
            for uci_s in seq {
                if let Ok(uci) = uci_s.parse::<UciMove>() {
                    if let Ok(mv) = uci.to_move(&pos) {
                        pos.play_unchecked(&mv);
                        continue;
                    }
                }
                ok = false;
                break;
            }
            if ok {
                let f = Fen::from_position(pos, EnPassantMode::Legal).to_string();
                let key = f.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
                map.insert(key, name);
            }
        }
        map
    })
}

pub fn detect_opening_name(gs: &GameState) -> &'static str {
    let epd = gs.epd_key();
    if let Some(&name) = opening_epd_map().get(&epd) {
        return name;
    }
    if !gs.moves.is_empty() {
        let ucis: Vec<String> = gs
            .moves
            .iter()
            .take(14)
            .map(|m| m.to_uci(CastlingMode::Standard).to_string())
            .collect();
        for len in (1..=ucis.len()).rev() {
            let slice = &ucis[..len];
            for (seq, name) in OPENING_BOOK {
                if seq.len() == slice.len()
                    && seq.iter().zip(slice.iter()).all(|(a, b)| *a == b.as_str())
                {
                    return name;
                }
            }
        }
    }
    ""
}

pub fn lookup_opening_trap(pos: &Chess) -> Option<(String, &'static str)> {
    let f = Fen::from_position(pos.clone(), EnPassantMode::Legal).to_string();
    let key = f.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
    for (k, (uci_s, label)) in OPENING_TRAP_BOOK {
        if *k == key {
            if let Ok(uci) = uci_s.parse::<UciMove>() {
                if uci.to_move(pos).is_ok() {
                    return Some(((*uci_s).to_string(), *label));
                }
            }
        }
    }
    None
}

pub fn capture_value(_pos: &Chess, mv: &Move) -> i32 {
    if mv.is_en_passant() {
        return piece_value(Role::Pawn);
    }
    mv.capture().map(piece_value).unwrap_or(0)
}

pub fn eval_to_win_pct(white_pov_cp: f64, mate_in: Option<i32>, side: Color) -> f64 {
    let w_win = match mate_in {
        Some(m) if m != 0 => {
            if m > 0 {
                99.9
            } else {
                0.1
            }
        }
        _ => 50.0 + 50.0 * (2.0 / (1.0 + (-0.00368208 * white_pov_cp).exp()) - 1.0),
    };
    if side == Color::White {
        w_win
    } else {
        100.0 - w_win
    }
}

pub fn accuracy_from_win_loss(win_loss: f64) -> f64 {
    let eff = win_loss.max(0.0);
    (103.1668 * (-0.04354 * eff).exp() - 3.1669).clamp(0.0, 100.0)
}

/// Check if moving a piece from `atk_sq` to `target_sq` is illegal due to an absolute pin to `side`'s king.
fn is_pinned_off_ray(board: &Board, side: Color, atk_sq: Square, target_sq: Square) -> bool {
    let Some(king_sq) = board.king_of(side) else {
        return false;
    };
    if atk_sq == king_sq {
        return false;
    }
    let occ_without = board.occupied() & !Bitboard::from_square(atk_sq);
    let rook_sliders = board.rooks() | board.queens();
    let bishop_sliders = board.bishops() | board.queens();
    let enemy = board.by_color(!side);
    let enemy_rooks = enemy & rook_sliders;
    let enemy_bishops = enemy & bishop_sliders;

    let ortho_attackers = shakmaty::attacks::rook_attacks(king_sq, occ_without) & enemy_rooks;
    let diag_attackers = shakmaty::attacks::bishop_attacks(king_sq, occ_without) & enemy_bishops;
    let pinners = ortho_attackers | diag_attackers;
    if pinners.is_empty() {
        return false;
    }
    // Check if atk_sq actually sat between king_sq and a pinner, and target_sq is NOT along that ray
    for pinner_sq in pinners {
        let ray = shakmaty::attacks::between(king_sq, pinner_sq);
        if ray.contains(atk_sq) {
            let full_line = ray | Bitboard::from_square(pinner_sq);
            if !full_line.contains(target_sq) {
                return true;
            }
        }
    }
    false
}

pub fn least_valuable_attacker(pos: &Chess, sq: Square, attacker_color: Color) -> Option<Square> {
    let board = pos.board();
    let attackers = board.attacks_to(sq, attacker_color, board.occupied());
    let mut best: Option<(i32, Square)> = None;
    for atk_sq in attackers {
        let Some(p) = board.piece_at(atk_sq) else {
            continue;
        };
        let is_legal = if pos.turn() == attacker_color {
            pos.legal_moves()
                .iter()
                .any(|m| m.from() == Some(atk_sq) && m.to() == sq)
        } else {
            !is_pinned_off_ray(board, attacker_color, atk_sq, sq)
                && (p.role != Role::King
                    || board
                        .attacks_to(sq, !attacker_color, board.occupied())
                        .is_empty())
        };
        if !is_legal {
            continue;
        }
        let val = piece_value(p.role);
        if best.map_or(true, |(bv, _)| val < bv) {
            best = Some((val, atk_sq));
        }
    }
    best.map(|(_, s)| s)
}

pub fn see_capture(pos: &Chess, target_sq: Square, attacker_color: Color) -> i32 {
    let mut sim = pos.board().clone();
    let Some(target_piece) = sim.piece_at(target_sq) else {
        return 0;
    };
    let mut gains: Vec<i32> = Vec::with_capacity(16);
    let mut side = attacker_color;
    let mut cur_val = piece_value(target_piece.role);
    let target_rank = target_sq.rank();

    for step in 0..16 {
        let attackers = sim.attacks_to(target_sq, side, sim.occupied());
        let mut cands: Vec<(i32, Square, Piece)> = Vec::new();
        for atk_sq in attackers {
            let Some(ap) = sim.piece_at(atk_sq) else {
                continue;
            };
            if step <= 1 && is_pinned_off_ray(&sim, side, atk_sq, target_sq) {
                continue;
            }
            cands.push((piece_value(ap.role), atk_sq, ap));
        }
        if cands.is_empty() {
            break;
        }
        cands.sort_by_key(|(v, _, _)| *v);
        let (mut val, atk_sq, ap) = cands[0];

        let mut promo_bonus = 0;
        let mut placed = ap;
        if ap.role == Role::Pawn && (target_rank == Rank::First || target_rank == Rank::Eighth) {
            promo_bonus = piece_value(Role::Queen) - 1;
            placed = Piece {
                color: side,
                role: Role::Queen,
            };
            val = piece_value(Role::Queen);
        }

        gains.push(cur_val + promo_bonus);
        sim.discard_piece_at(atk_sq);
        sim.set_piece_at(target_sq, placed);
        if ap.role == Role::King && !sim.attacks_to(target_sq, !side, sim.occupied()).is_empty() {
            gains.pop();
            break;
        }
        cur_val = val;
        side = !side;
    }

    if gains.is_empty() {
        return 0;
    }
    for i in (0..gains.len().saturating_sub(1)).rev() {
        gains[i] = (gains[i] - gains[i + 1]).max(0);
    }
    gains[0]
}

pub fn analyze_threats(pos: &Chess, side_filter: &str, player_color: Color) -> Vec<ThreatItem> {
    if side_filter == "off" {
        return Vec::new();
    }
    let board = pos.board();
    let mut items = Vec::new();
    for (sq, piece) in board.iter() {
        if piece.role == Role::King {
            continue;
        }
        if side_filter == "you" && piece.color != player_color {
            continue;
        }
        if side_filter == "opp" && piece.color == player_color {
            continue;
        }
        let defended = !board
            .attacks_to(sq, piece.color, board.occupied())
            .is_empty();
        let attacked = !board
            .attacks_to(sq, !piece.color, board.occupied())
            .is_empty();
        if attacked {
            if let Some(atk_sq) = least_valuable_attacker(pos, sq, !piece.color) {
                let gain = see_capture(pos, sq, !piece.color);
                if !defended || gain > 0 {
                    items.push(ThreatItem {
                        square: sq,
                        attacker_square: Some(atk_sq),
                        kind: "threatened",
                    });
                    continue;
                }
            }
        }
        if !defended {
            items.push(ThreatItem {
                square: sq,
                attacker_square: None,
                kind: "undefended",
            });
        }
    }
    items
}

fn check_fork_on_pushed(sim: &Chess, mv: &Move, moved: Option<Piece>, turn: Color) -> bool {
    let Some(mp) = moved else {
        return false;
    };
    if sim.is_checkmate() {
        return false;
    }
    let moved_role = mv.promotion().unwrap_or(mp.role);
    let moved_val = piece_value(moved_role);
    let board = sim.board();
    let mut fork_targets = 0;
    for target_sq in board.attacks_from(mv.to()) {
        let Some(tp) = board.piece_at(target_sq) else {
            continue;
        };
        if tp.color == turn {
            continue;
        }
        let undefended = board.attacks_to(target_sq, !turn, board.occupied()).is_empty();
        if tp.role == Role::King || piece_value(tp.role) > moved_val || undefended {
            fork_targets += 1;
            if fork_targets >= 2 {
                return true;
            }
        }
    }
    false
}

pub fn detect_move_motifs(pos: &Chess, move_uci: &str) -> Vec<&'static str> {
    let Ok(uci) = move_uci.parse::<UciMove>() else {
        return Vec::new();
    };
    let Ok(mv) = uci.to_move(pos) else {
        return Vec::new();
    };
    let mut tags = Vec::new();
    let turn = pos.turn();
    let from_sq = mv.from();
    let moved = from_sq.and_then(|s| pos.board().piece_at(s));
    let cap_val = capture_value(pos, &mv);
    let is_cap = mv.is_capture();
    let is_castle = mv.is_castle();

    let was_hanging = match (from_sq, moved) {
        (Some(fsq), Some(mp)) if mp.role != Role::King => see_capture(pos, fsq, !turn) > 0,
        _ => false,
    };

    let mut sim = pos.clone();
    sim.play_unchecked(&mv);

    if sim.is_checkmate() {
        tags.push("Mate");
    } else if sim.is_check() {
        tags.push("Check");
    }
    if mv.promotion().is_some() {
        tags.push("Promotion");
    }
    if is_castle {
        tags.push("Castle");
    }
    if check_fork_on_pushed(&sim, &mv, moved, turn) {
        tags.push("Fork");
    }
    if let Some(mp) = moved {
        if !matches!(mp.role, Role::Pawn | Role::King) {
            let see_loss = (see_capture(&sim, mv.to(), !turn) - cap_val).max(0);
            if see_loss >= 2 {
                tags.push("Sacrifice");
            }
        }
    }
    if is_cap && !tags.contains(&"Capture") {
        tags.push("Capture");
    }
    if was_hanging && see_capture(&sim, mv.to(), !turn) == 0 {
        tags.push("Escape");
    }
    tags.truncate(2);
    tags
}

pub struct GradeOutcome {
    pub meta: GradeMeta,
    pub win_loss: f64,
    pub accuracy: f64,
    pub was_blunder: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn classify_move_grade(
    prev_gs: &GameState,
    curr_gs: &GameState,
    played_move: &Move,
    before_best_uci: &str,
    before_win: f64,
    after_win: f64,
    before_gap12_win: f64,
    opp_blundered_prev: bool,
    is_book: bool,
) -> GradeOutcome {
    let win_loss = (before_win - after_win).max(0.0);
    let played_uci = played_move.to_uci(CastlingMode::Standard).to_string();
    let is_best = !before_best_uci.is_empty() && played_uci == before_best_uci;
    let is_mate = curr_gs.current.is_checkmate();
    let has_alt = prev_gs.current.legal_moves().len() > 1;

    let moved_piece = played_move
        .from()
        .and_then(|s| prev_gs.current.board().piece_at(s));
    let cap_piece = prev_gs.current.board().piece_at(played_move.to());
    let cap_val = capture_value(&prev_gs.current, played_move);
    let is_recapture = prev_gs
        .moves
        .last()
        .map_or(false, |last_prev| last_prev.to() == played_move.to() && cap_val > 0);

    let mut dest_see_loss = 0;
    if let Some(mp) = moved_piece {
        if !matches!(mp.role, Role::Pawn | Role::King) {
            let is_q_trade =
                mp.role == Role::Queen && cap_piece.map_or(false, |c| c.role == Role::Queen);
            if !is_q_trade {
                dest_see_loss =
                    (see_capture(&curr_gs.current, played_move.to(), !prev_gs.current.turn())
                        - cap_val)
                        .max(0);
            }
        }
    }

    let is_brilliant = !is_mate
        && has_alt
        && !is_recapture
        && dest_see_loss >= 1
        && (is_best || win_loss <= 2.0)
        && before_win < 94.0
        && after_win >= 45.0;

    let is_great = has_alt
        && !is_mate
        && (is_best || win_loss <= 0.8)
        && ((before_gap12_win >= 12.0 && before_win < 88.0 && after_win >= 42.0)
            || (before_win <= 36.0 && after_win >= 46.0 && before_gap12_win >= 8.0));

    let code = if is_brilliant {
        "brilliant"
    } else if is_great {
        "great"
    } else if is_book && win_loss <= 3.0 {
        "book"
    } else if is_best || win_loss <= 0.6 {
        "best"
    } else if win_loss <= 2.4 {
        "excellent"
    } else if opp_blundered_prev && win_loss >= 8.0 && after_win >= 38.0 {
        "miss"
    } else if win_loss <= 5.5 || after_win >= 92.0 {
        "good"
    } else if win_loss <= 10.0 || after_win >= 84.0 {
        "inaccuracy"
    } else if win_loss <= 20.0 {
        "mistake"
    } else {
        "blunder"
    };

    GradeOutcome {
        meta: grade_meta(code),
        win_loss,
        accuracy: accuracy_from_win_loss(win_loss),
        was_blunder: win_loss >= 10.0,
    }
}

fn focus_weights(focus: &str) -> (f64, f64, f64) {
    match focus {
        "aggressive" => (1.50, -0.15, -0.45),
        "gambit" => (1.60, -0.35, -0.85),
        "traps" => (1.45, -0.25, -0.80),
        "safety" => (-0.30, 1.65, 0.55),
        "conversion" => (-0.25, 0.75, 1.75),
        _ => (0.0, 0.0, 0.0),
    }
}

fn square_distance(a: Square, b: Square) -> i32 {
    let df = (i32::from(a.file()) - i32::from(b.file())).abs();
    let dr = (i32::from(a.rank()) - i32::from(b.rank())).abs();
    df.max(dr)
}

fn focus_style_bonus(
    gs: &GameState,
    mv: &Move,
    focus: &str,
    top_cp: f64,
    atk_slider: i32,
    saf_slider: i32,
    sim_slider: i32,
) -> f64 {
    let (atk_w, saf_w, sim_w) = if focus == "custom" {
        (
            (atk_slider - 50) as f64 / 22.0,
            (saf_slider - 50) as f64 / 22.0,
            (sim_slider - 50) as f64 / 22.0,
        )
    } else {
        focus_weights(focus)
    };

    let pos = &gs.current;
    let turn = pos.turn();
    let enemy_king = pos.board().king_of(!turn);
    let moved = mv.from().and_then(|s| pos.board().piece_at(s));
    let captured = pos.board().piece_at(mv.to());
    let cap_val = capture_value(pos, mv);
    let is_cap = mv.is_capture();
    let is_castle = mv.is_castle();

    let mut sim_gs = gs.clone();
    sim_gs.push(mv.clone());
    let sim_after = &sim_gs.current;
    let gives_check = sim_after.is_check();
    let see_loss = match moved {
        Some(mp) if !matches!(mp.role, Role::Pawn | Role::King) => {
            (see_capture(sim_after, mv.to(), !turn) - cap_val).max(0)
        }
        _ => 0,
    };

    let mut atk_part = 0.0;
    if gives_check {
        atk_part += 26.0;
    }
    if see_loss >= 2 {
        atk_part += if focus == "gambit" { 60.0 } else { 24.0 };
    }
    if is_cap {
        atk_part += 12.0;
    }
    if let Some(ek) = enemy_king {
        if square_distance(mv.to(), ek) <= 2 {
            atk_part += 18.0;
        }
    }

    let mut saf_part = 0.0;
    if is_castle {
        saf_part += 42.0;
    }
    if let (Some(fsq), Some(_)) = (mv.from(), moved) {
        if see_capture(pos, fsq, !turn) > 0 && see_loss == 0 {
            saf_part += 26.0;
        }
    }
    if see_loss >= 2 {
        saf_part -= 28.0;
    }

    let mut sim_part = 0.0;
    if is_cap && cap_val >= 3 {
        sim_part += 26.0;
    }
    if moved.map_or(false, |m| m.role == Role::Queen)
        && captured.map_or(false, |c| c.role == Role::Queen)
    {
        sim_part += 40.0;
    }
    if sim_gs.is_repetition_2() && top_cp > 80.0 {
        sim_part -= 35.0;
    }

    atk_w * atk_part + saf_w * saf_part + sim_w * sim_part
}

pub fn pick_focus_move(
    gs: &GameState,
    pv_lines: &[PVLine],
    focus: &str,
    tolerance_cp: i32,
    atk_slider: i32,
    saf_slider: i32,
    sim_slider: i32,
) -> (String, String) {
    if pv_lines.is_empty() {
        return (String::new(), String::new());
    }
    if focus == "traps" {
        if let Some((trap_uci, trap_name)) = lookup_opening_trap(&gs.current) {
            return (trap_uci, trap_name.to_string());
        }
    }
    let pv1 = &pv_lines[0];
    if focus == "balanced" || pv_lines.len() <= 1 {
        return (pv1.move_uci.clone(), String::new());
    }
    let turn = gs.current.turn();
    if let Some(m) = pv1.mate_in {
        if (turn == Color::White && m > 0) || (turn == Color::Black && m < 0) {
            return (pv1.move_uci.clone(), String::new());
        }
    }
    let sign = if turn == Color::White { 1.0 } else { -1.0 };
    let top_cp = pv1.white_pov_cp * sign;
    let max_drop = match focus {
        "gambit" => 110.0,
        "traps" => 80.0,
        "aggressive" => 60.0,
        "safety" => 55.0,
        "conversion" => {
            if top_cp >= 250.0 {
                75.0
            } else {
                50.0
            }
        }
        "custom" => tolerance_cp.clamp(10, 120) as f64,
        _ => 45.0,
    };

    let cands: Vec<&PVLine> = pv_lines
        .iter()
        .filter(|p| {
            let cp_mover = p.white_pov_cp * sign;
            if (top_cp - cp_mover) > max_drop {
                return false;
            }
            if let Some(m) = p.mate_in {
                if (m as f64 * sign) < 0.0 {
                    return false;
                }
            }
            if top_cp >= 180.0 && cp_mover < 90.0 {
                return false;
            }
            true
        })
        .collect();

    if cands.len() <= 1 {
        return (pv1.move_uci.clone(), String::new());
    }

    let mut best_pv = pv1;
    let mut best_util = -1e9_f64;
    for p in cands {
        let Ok(uci) = p.move_uci.parse::<UciMove>() else {
            continue;
        };
        let Ok(mv) = uci.to_move(&gs.current) else {
            continue;
        };
        let cp_loss = (top_cp - p.white_pov_cp * sign).max(0.0);
        let style_b = focus_style_bonus(
            gs,
            &mv,
            focus,
            top_cp,
            atk_slider,
            saf_slider,
            sim_slider,
        );
        let util = style_b - cp_loss * 0.44;
        if util > best_util {
            best_util = util;
            best_pv = p;
        }
    }

    let tag = if best_pv.move_uci != pv1.move_uci {
        let mut chars = focus.chars();
        match chars.next() {
            Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
            None => String::new(),
        }
    } else {
        String::new()
    };
    (best_pv.move_uci.clone(), tag)
}

fn deterministic_pos_rng(session_salt: u64, gs: &GameState, tag: &str) -> StdRng {
    let key = format!(
        "{}|{}|{}|{}",
        session_salt,
        gs.board_fen(),
        if gs.current.turn() == Color::White { "w" } else { "b" },
        tag
    );
    let mut hasher = Blake2b::<U8>::new();
    hasher.update(key.as_bytes());
    let out = hasher.finalize();
    let seed = u64::from_be_bytes(out.into());
    StdRng::seed_from_u64(seed)
}

fn is_passed_pawn_push(pos: &Chess, mv: &Move, turn: Color) -> bool {
    let Some(fsq) = mv.from() else {
        return false;
    };
    let Some(mp) = pos.board().piece_at(fsq) else {
        return false;
    };
    if mp.role != Role::Pawn {
        return false;
    }
    let f = i32::from(mv.to().file());
    let r = i32::from(mv.to().rank());
    let enemy_pawns = pos.board().pawns() & pos.board().by_color(!turn);
    for ep_sq in enemy_pawns {
        let ef = i32::from(ep_sq.file());
        let er = i32::from(ep_sq.rank());
        if (ef - f).abs() <= 1
            && ((turn == Color::White && er > r) || (turn == Color::Black && er < r))
        {
            return false;
        }
    }
    true
}

pub fn score_human_naturalness(
    gs: &GameState,
    pv_line: &PVLine,
    mode: &str,
    top_cp_mover: Option<f64>,
) -> (f64, Vec<&'static str>) {
    let profile = humanize_profile(mode).unwrap_or_else(|| humanize_profile("master").unwrap());
    let Ok(uci) = pv_line.move_uci.parse::<UciMove>() else {
        return (0.0, Vec::new());
    };
    let Ok(mv) = uci.to_move(&gs.current) else {
        return (-999.0, Vec::new());
    };

    let pos = &gs.current;
    let turn = pos.turn();
    let sign = if turn == Color::White { 1.0 } else { -1.0 };
    let top_cp = top_cp_mover.unwrap_or(pv_line.white_pov_cp * sign);

    let mut score = 0.0_f64;
    let mut reasons: Vec<&'static str> = Vec::new();

    let moved = mv.from().and_then(|s| pos.board().piece_at(s));
    let cap_val = capture_value(pos, &mv);
    let is_cap = mv.is_capture();
    let is_castle = mv.is_castle();
    let back_rank = if turn == Color::White { 0 } else { 7 };
    let from_sq = mv.from().unwrap_or(mv.to());
    let from_rank = i32::from(from_sq.rank());
    let from_file = i32::from(from_sq.file());
    let to_rank = i32::from(mv.to().rank());
    let to_file = i32::from(mv.to().file());

    let eff_ply = gs.moves.len().max(
        (u32::from(pos.fullmoves()).saturating_sub(1) as usize) * 2
            + if turn == Color::Black { 1 } else { 0 },
    );
    let total_pieces = pos.board().occupied().count();

    let mut is_recapture = false;
    if let Some(last_mv) = gs.moves.last() {
        if is_cap && last_mv.to() == mv.to() {
            is_recapture = true;
            score += 32.0;
            reasons.push("obvious recapture");
        }
    }

    let mut sim_gs = gs.clone();
    sim_gs.push(mv.clone());
    let sim = &sim_gs.current;
    let in_book = !detect_opening_name(&sim_gs).is_empty() && eff_ply <= 12;
    if in_book {
        score += 24.0;
        reasons.push("opening theory");
    }
    if is_castle {
        score += 28.0;
        reasons.push("castles king safe");
    }

    let was_hanging = moved.map_or(false, |m| {
        m.role != Role::King && see_capture(pos, from_sq, !turn) > 0
    });
    let gives_check = sim.is_check();
    let is_mate = sim.is_checkmate();
    let has_fork = check_fork_on_pushed(sim, &mv, moved, turn);

    let see_loss = match moved {
        Some(mp) if !matches!(mp.role, Role::Pawn | Role::King) => {
            (see_capture(sim, mv.to(), !turn) - cap_val).max(0)
        }
        _ => 0,
    };

    if was_hanging && see_loss == 0 {
        score += 22.0;
        reasons.push("saves piece");
    }

    if eff_ply <= 18 && total_pieces >= 24 {
        if let Some(mp) = moved {
            if matches!(mp.role, Role::Knight | Role::Bishop)
                && from_rank == back_rank
                && to_rank != back_rank
            {
                score += 18.0;
                reasons.push("develops piece");
            } else if matches!(mp.role, Role::Knight | Role::Bishop)
                && from_rank != back_rank
                && eff_ply <= 12
                && total_pieces >= 26
                && !is_cap
                && !gives_check
                && !was_hanging
            {
                let undev = pos
                    .board()
                    .iter()
                    .filter(|(sq, p)| {
                        p.color == turn
                            && matches!(p.role, Role::Knight | Role::Bishop)
                            && i32::from(sq.rank()) == back_rank
                    })
                    .count();
                if undev >= 2 {
                    score -= 12.0;
                }
            }

            if mp.role == Role::Pawn
                && matches!(
                    mv.to(),
                    Square::D4 | Square::E4 | Square::C4 | Square::D5 | Square::E5 | Square::C5
                )
            {
                score += 10.0;
                reasons.push("controls center");
            }
            if mp.role == Role::Queen
                && eff_ply <= 10
                && total_pieces >= 26
                && !is_cap
                && !gives_check
                && !in_book
                && !was_hanging
            {
                score -= 14.0;
            }
            if mp.role == Role::Pawn
                && (from_file == 0 || from_file == 7)
                && (to_rank - from_rank).abs() == 1
                && eff_ply <= 12
                && total_pieces >= 26
                && !is_cap
                && !gives_check
                && !in_book
            {
                let undev = pos
                    .board()
                    .iter()
                    .filter(|(sq, p)| {
                        p.color == turn
                            && matches!(p.role, Role::Knight | Role::Bishop)
                            && i32::from(sq.rank()) == back_rank
                    })
                    .count();
                if undev >= 2 {
                    score -= 16.0;
                }
            }
        }
    }

    if let Some(mp) = moved {
        if mp.role == Role::Knight
            && (to_file == 0 || to_file == 7)
            && !is_cap
            && !gives_check
            && !has_fork
        {
            score -= 10.0;
        }
        if mp.role == Role::Rook && from_file != to_file {
            let own_pawns_on_file = (pos.board().pawns() & pos.board().by_color(turn))
                .into_iter()
                .any(|sq| i32::from(sq.file()) == to_file);
            if !own_pawns_on_file {
                score += 12.0;
                reasons.push("claims open file");
            }
        }
        if top_cp >= 180.0 && is_cap && cap_val >= 3 && see_loss == 0 {
            score += 16.0;
            reasons.push("simplifies ahead");
        }
        if total_pieces <= 12 && mp.role == Role::Pawn && is_passed_pawn_push(pos, &mv, turn) {
            score += 14.0;
            reasons.push("pushes passed pawn");
        }
        let enemy_has_queen = !(pos.board().queens() & pos.board().by_color(!turn)).is_empty();
        if let Some(king_sq) = pos.board().king_of(turn) {
            if enemy_has_queen
                && mp.role == Role::Pawn
                && from_rank == (if turn == Color::White { 1 } else { 6 })
                && (from_file - i32::from(king_sq.file())).abs() <= 1
                && i32::from(king_sq.rank()) == back_rank
                && !is_cap
                && !gives_check
            {
                score -= 16.0;
            }
        }
    }

    if is_mate || gives_check || has_fork {
        score += 14.0;
        if has_fork {
            reasons.push("tactical fork");
        } else if is_mate {
            reasons.push("checkmate");
        } else if gives_check {
            reasons.push("forces check");
        }
    }
    if see_loss >= 2 && !gives_check && !is_mate && !is_recapture {
        score -= profile.frag_penalty;
    }

    let mut seen = HashSet::new();
    let mut uniq = Vec::new();
    for r in reasons {
        if seen.insert(r) {
            uniq.push(r);
        }
    }
    (score, uniq)
}

fn format_human_reason(pos: &Chess, mv: &Move, reasons: &[&'static str]) -> String {
    if let Some(&head) = reasons.first() {
        let mut chars = head.chars();
        let cap = match chars.next() {
            Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
            None => String::new(),
        };
        if reasons.len() >= 2 && !head.contains(reasons[1]) {
            return format!("{cap} · {}", reasons[1]);
        }
        return cap;
    }
    let uci = mv.to_uci(CastlingMode::Standard).to_string();
    let motifs = detect_move_motifs(pos, &uci);
    if !motifs.is_empty() {
        return motifs.join(" · ");
    }
    if mv.is_capture() {
        return "Wins material".to_string();
    }
    "Improves piece coordination".to_string()
}

pub fn explain_move_plain_english(gs: &GameState, move_uci: &str, pv_lines: &[PVLine]) -> String {
    let Ok(uci) = move_uci.parse::<UciMove>() else {
        return String::new();
    };
    let Ok(mv) = uci.to_move(&gs.current) else {
        return String::new();
    };
    let dummy = pv_lines
        .iter()
        .find(|p| p.move_uci == move_uci)
        .cloned()
        .unwrap_or(PVLine {
            rank: 1,
            move_uci: move_uci.to_string(),
            move_san: String::new(),
            eval_text: String::new(),
            white_pov_cp: 0.0,
            mate_in: None,
            wdl: String::new(),
            pv_sans: String::new(),
            pv_ucis: Vec::new(),
        });
    let (_, reasons) = score_human_naturalness(gs, &dummy, "master", None);
    format_human_reason(&gs.current, &mv, &reasons)
}

pub fn compute_human_think_ms(
    gs: &GameState,
    pv_lines: &[PVLine],
    chosen_pv: &PVLine,
    session_salt: u64,
) -> u32 {
    let mut rng = deterministic_pos_rng(session_salt, gs, &format!("pace_{}", chosen_pv.move_uci));
    let legal_count = gs.current.legal_moves().len();
    let turn = gs.current.turn();
    let sign = if turn == Color::White { 1.0 } else { -1.0 };

    let Ok(uci) = chosen_pv.move_uci.parse::<UciMove>() else {
        return 500;
    };
    let Ok(mv) = uci.to_move(&gs.current) else {
        return 500;
    };

    if legal_count <= 1 || chosen_pv.mate_in.map_or(false, |m| m.abs() == 1) {
        return rng.gen_range(220..=420);
    }

    let is_recap = gs
        .moves
        .last()
        .map_or(false, |last| mv.is_capture() && last.to() == mv.to());
    let mut sim_gs = gs.clone();
    sim_gs.push(mv);
    let in_book = !detect_opening_name(&sim_gs).is_empty() && sim_gs.moves.len() <= 10;
    if is_recap || in_book {
        return rng.gen_range(280..=480);
    }

    if pv_lines.len() >= 2 {
        let cp1 = pv_lines[0].white_pov_cp * sign;
        let cp2 = pv_lines[1].white_pov_cp * sign;
        if cp1 - cp2 >= 90.0 {
            return rng.gen_range(450..=820);
        }
        let close_cnt = pv_lines
            .iter()
            .filter(|p| (cp1 - p.white_pov_cp * sign) <= 45.0)
            .count();
        if close_cnt >= 2 {
            return rng.gen_range(880..=1750);
        }
    }
    rng.gen_range(520..=1050)
}

#[allow(clippy::too_many_arguments)]
pub fn pick_humanized_move(
    gs: &GameState,
    pv_lines: &[PVLine],
    mode: &str,
    variety: i32,
    session_salt: u64,
    focus: &str,
    atk_slider: i32,
    saf_slider: i32,
    sim_slider: i32,
) -> Option<HumanMoveChoice> {
    let pv1 = pv_lines.first()?;
    let mode_l = mode.trim().to_ascii_lowercase();
    let profile = humanize_profile(&mode_l);

    if profile.is_none() || pv_lines.len() <= 1 {
        let reason = explain_move_plain_english(gs, &pv1.move_uci, pv_lines);
        return Some(HumanMoveChoice {
            move_uci: pv1.move_uci.clone(),
            move_san: pv1.move_san.clone(),
            pv_rank: pv1.rank,
            cp_loss: 0.0,
            human_score: 0.0,
            mode: if profile.is_some() {
                mode_l
            } else {
                "off".to_string()
            },
            reason,
            think_ms: compute_human_think_ms(gs, pv_lines, pv1, session_salt),
        });
    }
    let profile = profile.unwrap();
    let turn = gs.current.turn();
    let sign = if turn == Color::White { 1.0 } else { -1.0 };
    let top_cp = pv1.white_pov_cp * sign;

    let is_forced_mate = pv1
        .mate_in
        .map_or(false, |m| (m as f64 * sign) > 0.0 && m.abs() <= 3);
    if is_forced_mate {
        let mut reason = explain_move_plain_english(gs, &pv1.move_uci, pv_lines);
        if reason.is_empty() {
            reason = "Forced checkmate".to_string();
        }
        return Some(HumanMoveChoice {
            move_uci: pv1.move_uci.clone(),
            move_san: pv1.move_san.clone(),
            pv_rank: pv1.rank,
            cp_loss: 0.0,
            human_score: 100.0,
            mode: mode_l,
            reason,
            think_ms: compute_human_think_ms(gs, pv_lines, pv1, session_salt),
        });
    }

    if focus == "traps" {
        if let Some((trap_uci, trap_name)) = lookup_opening_trap(&gs.current) {
            if let Ok(uci) = trap_uci.parse::<UciMove>() {
                if let Ok(trap_mv) = uci.to_move(&gs.current) {
                    let trap_pv = pv_lines.iter().find(|p| p.move_uci == trap_uci);
                    let loss_cp = trap_pv
                        .map_or(0.0, |p| (top_cp - p.white_pov_cp * sign).max(0.0));
                    return Some(HumanMoveChoice {
                        move_uci: trap_uci,
                        move_san: gs.san_of(&trap_mv),
                        pv_rank: trap_pv.map_or(0, |p| p.rank),
                        cp_loss: loss_cp,
                        human_score: 95.0,
                        mode: mode_l,
                        reason: trap_name.to_string(),
                        think_ms: compute_human_think_ms(
                            gs,
                            pv_lines,
                            trap_pv.unwrap_or(pv1),
                            session_salt,
                        ),
                    });
                }
            }
        }
    }

    let pv2_cp = pv_lines[1].white_pov_cp * sign;
    let gap12_cp = top_cp - pv2_cp;
    let win1 = eval_to_win_pct(pv1.white_pov_cp, pv1.mate_in, turn);
    let win2 = eval_to_win_pct(pv_lines[1].white_pov_cp, pv_lines[1].mate_in, turn);
    let gap12_win = (win1 - win2).max(0.0);
    if gap12_win >= profile.sharpness_guard_win
        || (gap12_cp >= profile.sharpness_guard_cp && top_cp.abs() < 450.0)
    {
        let mut reason = explain_move_plain_english(gs, &pv1.move_uci, pv_lines);
        if reason.is_empty() {
            reason = "Forced best move".to_string();
        }
        return Some(HumanMoveChoice {
            move_uci: pv1.move_uci.clone(),
            move_san: pv1.move_san.clone(),
            pv_rank: pv1.rank,
            cp_loss: 0.0,
            human_score: 90.0,
            mode: mode_l,
            reason,
            think_ms: compute_human_think_ms(gs, pv_lines, pv1, session_salt),
        });
    }

    struct ScoredCand<'a> {
        util: f64,
        h_sc: f64,
        cp_loss: f64,
        pv: &'a PVLine,
        reasons: Vec<&'static str>,
    }

    let mut scored: Vec<ScoredCand> = Vec::new();
    for p in pv_lines {
        let cp_mover = p.white_pov_cp * sign;
        let cp_loss = (top_cp - cp_mover).max(0.0);
        if cp_loss > profile.max_cp_drop {
            continue;
        }
        if let Some(m) = p.mate_in {
            if (m as f64 * sign) < 0.0 {
                continue;
            }
        }
        if top_cp >= 220.0 && cp_mover < 90.0 {
            continue;
        }
        let (h_sc, reasons) = score_human_naturalness(gs, p, &mode_l, Some(top_cp));
        let style_bonus = if !focus.is_empty() && focus != "balanced" {
            p.move_uci
                .parse::<UciMove>()
                .ok()
                .and_then(|u| u.to_move(&gs.current).ok())
                .map_or(0.0, |mv| {
                    0.35 * focus_style_bonus(
                        gs,
                        &mv,
                        focus,
                        top_cp,
                        atk_slider,
                        saf_slider,
                        sim_slider,
                    )
                })
        } else {
            0.0
        };
        let util = h_sc + style_bonus - cp_loss * profile.eval_weight;
        scored.push(ScoredCand {
            util,
            h_sc,
            cp_loss,
            pv: p,
            reasons,
        });
    }

    if scored.is_empty() {
        let reason = explain_move_plain_english(gs, &pv1.move_uci, pv_lines);
        return Some(HumanMoveChoice {
            move_uci: pv1.move_uci.clone(),
            move_san: pv1.move_san.clone(),
            pv_rank: pv1.rank,
            cp_loss: 0.0,
            human_score: 0.0,
            mode: mode_l,
            reason,
            think_ms: compute_human_think_ms(gs, pv_lines, pv1, session_salt),
        });
    }

    scored.sort_by(|a, b| b.util.partial_cmp(&a.util).unwrap_or(std::cmp::Ordering::Equal));
    let var_clamped = variety.clamp(0, 100);
    let chosen_idx = if var_clamped <= 0 || scored.len() == 1 {
        0
    } else {
        let temp = (profile.temp * (var_clamped as f64 / 35.0) * 28.0).max(4.0);
        let max_u = scored[0].util;
        let weights: Vec<f64> = scored
            .iter()
            .map(|c| ((c.util - max_u) / temp).max(-20.0).exp())
            .collect();
        let tot_w: f64 = weights.iter().sum();
        let mut rng = deterministic_pos_rng(session_salt, gs, &format!("{mode_l}_{var_clamped}"));
        let pick_r = rng.gen::<f64>() * tot_w;
        let mut acc = 0.0;
        let mut idx_chosen = 0;
        for (i, w) in weights.iter().enumerate() {
            acc += w;
            if pick_r <= acc {
                idx_chosen = i;
                break;
            }
        }
        idx_chosen
    };

    let chosen = &scored[chosen_idx];
    let reason = chosen
        .pv
        .move_uci
        .parse::<UciMove>()
        .ok()
        .and_then(|u| u.to_move(&gs.current).ok())
        .map_or_else(
            || explain_move_plain_english(gs, &chosen.pv.move_uci, pv_lines),
            |mv| format_human_reason(&gs.current, &mv, &chosen.reasons),
        );

    Some(HumanMoveChoice {
        move_uci: chosen.pv.move_uci.clone(),
        move_san: chosen.pv.move_san.clone(),
        pv_rank: chosen.pv.rank,
        cp_loss: chosen.cp_loss,
        human_score: chosen.h_sc,
        mode: mode_l,
        reason,
        think_ms: compute_human_think_ms(gs, pv_lines, chosen.pv, session_salt),
    })
}
