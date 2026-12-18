//! Persistent Stockfish UCI subprocess manager with single non-blocking worker thread.

use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::{Color, Position};
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::chess_ai::{AnalysisResult, GameState, PVLine};
use crate::win32_utils::resolve_stockfish_path;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug)]
pub enum EngineEvent {
    Result(AnalysisResult),
    Error(String),
}

#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub threads: i32,
    pub hash_mb: i32,
    pub multipv: i32,
    pub skill_level: i32,
    pub move_overhead: i32,
    pub limit_strength: bool,
    pub uci_elo: i32,
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            threads: 4,
            hash_mb: 128,
            multipv: 3,
            skill_level: 20,
            move_overhead: 50,
            limit_strength: false,
            uci_elo: 2800,
        }
    }
}

struct PendingReq {
    req_id: u64,
    fen: String,
    pos_cmd: String,
    movetime_ms: i32,
    depth_limit: i32,
    tx: Sender<EngineEvent>,
    repaint: Option<egui::Context>,
}

struct SharedState {
    req_id: u64,
    pending_req: Option<PendingReq>,
    opts: EngineOpts,
    override_path: String,
    opts_dirty: bool,
    new_game_needed: bool,
    restart_needed: bool,
    stop_worker: bool,
}

struct ProcHandle {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<std::process::ChildStdout>>,
}

pub struct StockfishEngine {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    proc: Arc<Mutex<Option<ProcHandle>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl StockfishEngine {
    pub fn new(stockfish_path: &str) -> Self {
        Self {
            shared: Arc::new((
                Mutex::new(SharedState {
                    req_id: 0,
                    pending_req: None,
                    opts: EngineOpts::default(),
                    override_path: stockfish_path.to_string(),
                    opts_dirty: false,
                    new_game_needed: false,
                    restart_needed: false,
                    stop_worker: false,
                }),
                Condvar::new(),
            )),
            proc: Arc::new(Mutex::new(None)),
            worker: Mutex::new(None),
        }
    }

    pub fn executable_path(&self) -> Option<PathBuf> {
        let (mtx, _) = &*self.shared;
        let ov = mtx.lock().unwrap().override_path.clone();
        resolve_stockfish_path(&ov)
    }

    fn ensure_worker(&self) {
        let mut wg = self.worker.lock().unwrap();
        if wg.as_ref().map_or(false, |h| !h.is_finished()) {
            return;
        }
        let shared = self.shared.clone();
        let proc = self.proc.clone();
        *wg = Some(std::thread::spawn(move || {
            Self::worker_loop(shared, proc);
        }));
    }

    fn send_cmd(proc_mtx: &Mutex<Option<ProcHandle>>, cmd: &str) {
        let mut guard = proc_mtx.lock().unwrap();
        if let Some(ref mut ph) = *guard {
            if let Some(ref mut sin) = ph.stdin {
                if writeln!(sin, "{cmd}").is_err() || sin.flush().is_err() {
                    Self::close_proc_inner(guard);
                }
            }
        }
    }

    fn close_proc_inner(mut guard: std::sync::MutexGuard<'_, Option<ProcHandle>>) {
        if let Some(mut ph) = guard.take() {
            if let Some(mut sin) = ph.stdin.take() {
                let _ = writeln!(sin, "quit");
                let _ = sin.flush();
            }
            drop(ph.stdout.take());
            let start = Instant::now();
            loop {
                match ph.child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if start.elapsed() < Duration::from_millis(600) => {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    _ => {
                        let _ = ph.child.kill();
                        let _ = ph.child.wait();
                        break;
                    }
                }
            }
        }
    }

    fn read_line_from_proc(proc_mtx: &Mutex<Option<ProcHandle>>) -> Option<String> {
        let mut reader = {
            let mut guard = proc_mtx.lock().unwrap();
            guard.as_mut()?.stdout.take()?
        };
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        {
            let mut guard = proc_mtx.lock().unwrap();
            if let Some(ref mut ph) = *guard {
                ph.stdout = Some(reader);
            }
        }
        if n == 0 {
            None
        } else {
            Some(line)
        }
    }

    fn wait_for_token(
        proc_mtx: &Mutex<Option<ProcHandle>>,
        shared_mtx: &Mutex<SharedState>,
        token: &str,
        timeout_lines: usize,
        timeout_s: f64,
    ) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.2));
        for _ in 0..timeout_lines {
            if shared_mtx.lock().unwrap().stop_worker || Instant::now() > deadline {
                return false;
            }
            let Some(line) = Self::read_line_from_proc(proc_mtx) else {
                return false;
            };
            if line.contains(token) {
                return true;
            }
        }
        false
    }

    fn apply_uci_options(proc_mtx: &Mutex<Option<ProcHandle>>, opts: &EngineOpts) {
        Self::send_cmd(proc_mtx, &format!("setoption name Threads value {}", opts.threads));
        Self::send_cmd(proc_mtx, &format!("setoption name Hash value {}", opts.hash_mb));
        Self::send_cmd(proc_mtx, &format!("setoption name MultiPV value {}", opts.multipv));
        Self::send_cmd(proc_mtx, &format!("setoption name Skill Level value {}", opts.skill_level));
        Self::send_cmd(proc_mtx, &format!("setoption name Move Overhead value {}", opts.move_overhead));
        Self::send_cmd(
            proc_mtx,
            &format!(
                "setoption name UCI_LimitStrength value {}",
                if opts.limit_strength { "true" } else { "false" }
            ),
        );
        Self::send_cmd(proc_mtx, &format!("setoption name UCI_Elo value {}", opts.uci_elo));
        Self::send_cmd(proc_mtx, "setoption name UCI_ShowWDL value true");
    }

    fn start_proc(
        shared_mtx: &Mutex<SharedState>,
        proc_mtx: &Mutex<Option<ProcHandle>>,
    ) -> bool {
        {
            let mut guard = proc_mtx.lock().unwrap();
            if let Some(ref mut ph) = *guard {
                if matches!(ph.child.try_wait(), Ok(None)) {
                    return true;
                }
                Self::close_proc_inner(guard);
            }
        }

        let (override_path, opts_snap, do_ng) = {
            let mut st = shared_mtx.lock().unwrap();
            let ov = st.override_path.clone();
            let o = st.opts.clone();
            let ng = st.new_game_needed;
            st.opts_dirty = false;
            st.new_game_needed = false;
            (ov, o, ng)
        };

        let Some(exe) = resolve_stockfish_path(&override_path) else {
            return false;
        };

        let mut cmd = Command::new(&exe);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);

        let Ok(mut child) = cmd.spawn() else {
            return false;
        };
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().map(BufReader::new);
        *proc_mtx.lock().unwrap() = Some(ProcHandle {
            child,
            stdin,
            stdout,
        });

        Self::send_cmd(proc_mtx, "uci");
        if !Self::wait_for_token(proc_mtx, shared_mtx, "uciok", 300, 5.0) {
            Self::close_proc_inner(proc_mtx.lock().unwrap());
            return false;
        }
        Self::apply_uci_options(proc_mtx, &opts_snap);
        if do_ng {
            Self::send_cmd(proc_mtx, "ucinewgame");
        }
        Self::send_cmd(proc_mtx, "isready");
        if !Self::wait_for_token(proc_mtx, shared_mtx, "readyok", 200, 5.0) {
            Self::close_proc_inner(proc_mtx.lock().unwrap());
            return false;
        }
        true
    }

    pub fn configure(&self, mut opts: EngineOpts, stockfish_path: &str) {
        opts.threads = opts.threads.clamp(1, 32);
        opts.hash_mb = opts.hash_mb.clamp(16, 2048);
        opts.multipv = opts.multipv.clamp(1, 5);
        opts.skill_level = opts.skill_level.clamp(0, 20);
        opts.move_overhead = opts.move_overhead.clamp(0, 500);
        opts.uci_elo = opts.uci_elo.clamp(1320, 3190);

        {
            let (mtx, cv) = &*self.shared;
            let mut st = mtx.lock().unwrap();
            st.opts = opts;
            if stockfish_path != st.override_path {
                st.override_path = stockfish_path.to_string();
                st.restart_needed = true;
            }
            st.opts_dirty = true;
            st.req_id += 1;
            cv.notify_all();
        }
        Self::send_cmd(&self.proc, "stop");
        self.ensure_worker();
    }

    pub fn stop_search(&self) {
        {
            let (mtx, cv) = &*self.shared;
            let mut st = mtx.lock().unwrap();
            st.req_id += 1;
            st.pending_req = None;
            cv.notify_all();
        }
        Self::send_cmd(&self.proc, "stop");
    }

    pub fn new_game(&self) {
        let (mtx, cv) = &*self.shared;
        let mut st = mtx.lock().unwrap();
        st.new_game_needed = true;
        cv.notify_all();
    }

    pub fn stop_process(&self) {
        {
            let (mtx, cv) = &*self.shared;
            let mut st = mtx.lock().unwrap();
            st.stop_worker = true;
            st.req_id += 1;
            st.pending_req = None;
            cv.notify_all();
        }
        Self::send_cmd(&self.proc, "quit");
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
        Self::close_proc_inner(self.proc.lock().unwrap());
    }

    pub fn analyze_async(
        &self,
        fen: String,
        pos_cmd: String,
        movetime_ms: i32,
        depth_limit: i32,
        tx: Sender<EngineEvent>,
        repaint: Option<egui::Context>,
    ) -> u64 {
        self.ensure_worker();
        let req_id = {
            let (mtx, cv) = &*self.shared;
            let mut st = mtx.lock().unwrap();
            st.req_id += 1;
            let id = st.req_id;
            st.pending_req = Some(PendingReq {
                req_id: id,
                fen,
                pos_cmd,
                movetime_ms,
                depth_limit,
                tx,
                repaint,
            });
            cv.notify_all();
            id
        };
        Self::send_cmd(&self.proc, "stop");
        req_id
    }

    fn worker_loop(
        shared: Arc<(Mutex<SharedState>, Condvar)>,
        proc_mtx: Arc<Mutex<Option<ProcHandle>>>,
    ) {
        let (mtx, cv) = &*shared;
        loop {
            let (do_restart, do_opts, do_new_game, opts_snap, req) = {
                let mut st = mtx.lock().unwrap();
                while !st.stop_worker
                    && st.pending_req.is_none()
                    && !st.opts_dirty
                    && !st.new_game_needed
                    && !st.restart_needed
                {
                    st = cv.wait(st).unwrap();
                }
                if st.stop_worker {
                    return;
                }
                let r = st.restart_needed;
                let o = st.opts_dirty;
                let ng = st.new_game_needed;
                let os = st.opts.clone();
                st.restart_needed = false;
                st.opts_dirty = false;
                st.new_game_needed = false;
                let pq = st.pending_req.take();
                (r, o, ng, os, pq)
            };

            let mut already_ready = false;
            if do_restart {
                Self::close_proc_inner(proc_mtx.lock().unwrap());
            }

            let proc_alive = {
                let mut guard = proc_mtx.lock().unwrap();
                guard
                    .as_mut()
                    .map_or(false, |ph| matches!(ph.child.try_wait(), Ok(None)))
            };
            if (do_opts || do_new_game) && !do_restart && proc_alive {
                Self::send_cmd(&proc_mtx, "stop");
                Self::send_cmd(&proc_mtx, "isready");
                if Self::wait_for_token(&proc_mtx, mtx, "readyok", 400, 4.0) {
                    if do_new_game {
                        Self::send_cmd(&proc_mtx, "ucinewgame");
                    }
                    if do_opts {
                        Self::apply_uci_options(&proc_mtx, &opts_snap);
                    }
                    Self::send_cmd(&proc_mtx, "isready");
                    already_ready = Self::wait_for_token(&proc_mtx, mtx, "readyok", 200, 4.0);
                }
            }

            if let Some(req) = req {
                let current_id = mtx.lock().unwrap().req_id;
                let stop = mtx.lock().unwrap().stop_worker;
                if req.req_id == current_id && !stop {
                    Self::run_single_search(mtx, &proc_mtx, req, already_ready);
                }
            }
        }
    }

    fn run_single_search(
        shared_mtx: &Mutex<SharedState>,
        proc_mtx: &Mutex<Option<ProcHandle>>,
        req: PendingReq,
        mut already_ready: bool,
    ) {
        let emit_err = |msg: String| {
            let _ = req.tx.send(EngineEvent::Error(msg));
            if let Some(ref ctx) = req.repaint {
                ctx.request_repaint();
            }
        };
        let emit_res = |res: AnalysisResult| {
            let _ = req.tx.send(EngineEvent::Result(res));
            if let Some(ref ctx) = req.repaint {
                ctx.request_repaint();
            }
        };

        let stale = || -> bool {
            let st = shared_mtx.lock().unwrap();
            st.req_id != req.req_id || st.stop_worker
        };
        if stale() {
            return;
        }

        let was_running = {
            let mut guard = proc_mtx.lock().unwrap();
            guard
                .as_mut()
                .map_or(false, |ph| matches!(ph.child.try_wait(), Ok(None)))
        };
        if !Self::start_proc(shared_mtx, proc_mtx) {
            emit_err("Stockfish executable not found.".to_string());
            return;
        }
        if !was_running {
            already_ready = true;
        }
        if !already_ready {
            Self::send_cmd(proc_mtx, "stop");
            Self::send_cmd(proc_mtx, "isready");
            if !Self::wait_for_token(proc_mtx, shared_mtx, "readyok", 600, 4.0) {
                return;
            }
        }
        if stale() {
            return;
        }

        let Ok(gs) = GameState::from_fen(&req.fen) else {
            emit_err(format!("Invalid FEN: {}", req.fen));
            return;
        };
        let pos = gs.current;
        let turn = pos.turn();
        let pos_line = if req.pos_cmd.is_empty() {
            format!("position fen {}", req.fen)
        } else {
            req.pos_cmd.clone()
        };
        Self::send_cmd(proc_mtx, &pos_line);
        Self::send_cmd(
            proc_mtx,
            &format!("go movetime {} depth {}", req.movetime_ms, req.depth_limit),
        );

        let mut pv_map: BTreeMap<usize, PVLine> = BTreeMap::new();
        let mut cur_depth = 0u32;
        let mut cur_nps = 0u64;

        loop {
            if shared_mtx.lock().unwrap().stop_worker {
                return;
            }
            let Some(raw_line) = Self::read_line_from_proc(proc_mtx) else {
                Self::close_proc_inner(proc_mtx.lock().unwrap());
                return;
            };
            let line = raw_line.trim();
            if stale() {
                if !line.starts_with("bestmove") {
                    Self::send_cmd(proc_mtx, "stop");
                    Self::wait_for_token(proc_mtx, shared_mtx, "bestmove", 400, 2.0);
                }
                return;
            }

            if line.starts_with("bestmove") {
                let bm = line
                    .split_whitespace()
                    .nth(1)
                    .filter(|&s| s != "(none)")
                    .unwrap_or("")
                    .to_string();
                let ordered: Vec<PVLine> = pv_map.values().cloned().collect();
                emit_res(AnalysisResult {
                    fen: req.fen,
                    request_id: req.req_id,
                    depth: cur_depth,
                    nps: cur_nps,
                    bestmove: bm,
                    lines: ordered,
                    done: true,
                });
                return;
            }

            if line.contains(" upperbound ") || line.contains(" lowerbound ") {
                continue;
            }
            if !line.starts_with("info ") {
                continue;
            }

            if let Some(pv_line) = parse_uci_info_line(line, &pos, turn, &mut cur_depth, &mut cur_nps) {
                pv_map.insert(pv_line.rank, pv_line);
                let mut seen = HashSet::new();
                let keys: Vec<usize> = pv_map.keys().copied().collect();
                for rk in keys {
                    let u = pv_map[&rk].move_uci.clone();
                    if !seen.insert(u) {
                        pv_map.remove(&rk);
                    }
                }

                if cur_depth >= 6 {
                    let ordered: Vec<PVLine> = pv_map.values().cloned().collect();
                    let bestmove = ordered.first().map_or(String::new(), |p| p.move_uci.clone());
                    emit_res(AnalysisResult {
                        fen: req.fen.clone(),
                        request_id: req.req_id,
                        depth: cur_depth,
                        nps: cur_nps,
                        bestmove,
                        lines: ordered,
                        done: false,
                    });
                }
            }
        }
    }
}

impl Drop for StockfishEngine {
    fn drop(&mut self) {
        self.stop_process();
    }
}

pub fn parse_uci_info_line(
    line: &str,
    pos: &shakmaty::Chess,
    turn: Color,
    cur_depth: &mut u32,
    cur_nps: &mut u64,
) -> Option<PVLine> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut depth: Option<u32> = None;
    let mut rank: usize = 1;
    let mut score_kind: Option<&str> = None;
    let mut score_val: Option<i32> = None;
    let mut nps: Option<u64> = None;
    let mut wdl: Option<(i32, i32, i32)> = None;
    let mut pv_idx: Option<usize> = None;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "multipv" if i + 1 < tokens.len() => {
                if let Ok(r) = tokens[i + 1].parse::<usize>() {
                    rank = r.max(1);
                }
                i += 2;
            }
            "score" if i + 2 < tokens.len() => {
                let kind = tokens[i + 1];
                if kind == "cp" || kind == "mate" {
                    if let Ok(v) = tokens[i + 2].parse::<i32>() {
                        score_kind = Some(kind);
                        score_val = Some(v);
                    }
                }
                i += 3;
            }
            "nps" if i + 1 < tokens.len() => {
                nps = tokens[i + 1].parse().ok();
                i += 2;
            }
            "wdl" if i + 3 < tokens.len() => {
                if let (Ok(w), Ok(d), Ok(l)) = (
                    tokens[i + 1].parse::<i32>(),
                    tokens[i + 2].parse::<i32>(),
                    tokens[i + 3].parse::<i32>(),
                ) {
                    wdl = Some((w, d, l));
                }
                i += 4;
            }
            "pv" => {
                pv_idx = Some(i + 1);
                break;
            }
            _ => {
                i += 1;
            }
        }
    }

    let d = depth?;
    let sk = score_kind?;
    let sv = score_val?;
    let pi = pv_idx?;
    if pi >= tokens.len() {
        return None;
    }

    *cur_depth = (*cur_depth).max(d);
    if let Some(n) = nps {
        *cur_nps = n;
    }

    let sign = if turn == Color::White { 1 } else { -1 };
    let (white_cp, mate_in, eval_text) = if sk == "mate" {
        let mate_white = sv * sign;
        let txt = if mate_white > 0 {
            format!("#M{}", mate_white.abs())
        } else {
            format!("-#M{}", mate_white.abs())
        };
        let cp = if mate_white > 0 { 10000.0 } else { -10000.0 };
        (cp, Some(mate_white), txt)
    } else {
        let cp = (sv * sign) as f64;
        (cp, None, format!("{:+.2}", cp / 100.0))
    };

    let wdl_str = if let Some((mut wp, dp, mut lp)) = wdl {
        if turn == Color::Black {
            std::mem::swap(&mut wp, &mut lp);
        }
        format!("W{}% D{}% B{}%", wp / 10, dp / 10, lp / 10)
    } else {
        String::new()
    };

    let mut pv_ucis = Vec::new();
    let mut san_list = Vec::new();
    let mut tmp = pos.clone();
    for &u in tokens[pi..].iter().take(6) {
        if u.len() < 4 {
            break;
        }
        pv_ucis.push(u.to_string());
        if let Ok(uci) = u.parse::<UciMove>() {
            if let Ok(mv) = uci.to_move(&tmp) {
                san_list.push(SanPlus::from_move(tmp.clone(), &mv).to_string());
                tmp.play_unchecked(&mv);
                continue;
            }
        }
        break;
    }
    let move_uci = pv_ucis.first()?.clone();
    let move_san = san_list.first().cloned().unwrap_or_else(|| move_uci.clone());

    Some(PVLine {
        rank,
        move_uci,
        move_san,
        eval_text,
        white_pov_cp: white_cp,
        mate_in,
        wdl: wdl_str,
        pv_sans: san_list.join(" "),
        pv_ucis,
    })
}
