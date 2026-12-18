# ♟️ ChessX

> **Single-binary native Rust chess analysis studio & live board tracker — `shakmaty` rules, parallel CIE Lab/HOG vision, Stockfish UCI integration, move grading, and transparent click-through board overlays.**

![Rust](https://img.shields.io/badge/Built%20With-Rust-000000?style=flat-square&logo=rust)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-18181B?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-3F3F46?style=flat-square)

---

## 🚀 How to Use

1. **Prepare Stockfish & Gallery Templates**
   - Put `stockfish-windows-x86-64-universal.exe` in the same folder as **`ChessX.exe`** or inside `engines/stockfish/` (or set its path inside the **`Engine`** tab).
   - Keep the included **`gallery/`** folder next to `ChessX.exe` so piece recognition can match board themes cleanly.
2. **Connect to a Board (`Board` or `Preview` Tab)**
   - Open your chess board in a browser or app, then click **Auto-Find Board** (or **Select Board Area** to draw the 8×8 grid manually) and pick **Target Window** if you want background `PrintWindow` tracking.
   - Click **Sync Start** (`F7`) to lock onto the starting position, or **Analyze** (`Insert`) / **Watch** (`F4`) for live continuous tracking. Use **`F6`** to flip White/Black perspective.
3. **Read Best Moves, Threats & Grades (`Preview` & `Overlay` Tabs)**
   - Press **`F2`** to toggle the transparent click-through **Board Arrow Overlay** directly over your game board.
   - In **`Overlay`**, customize arrows/boxes, threat squares, undefended pieces, color themes (`Default`, `Chess.com`, `Lichess`, `Neon`, `Monochrome`), and auto-hide timing.
4. **Configure Playstyle & Strength (`Engine` Tab)**
   - Adjust **CPU Threads**, **Hash (MB)**, **MultiPV (1–5)**, **Skill Level**, **UCI Elo (1320–3190)**, **Focus** (`Balanced`, `Aggressive`, `Gambit`, `Traps`, `Safety`, `Conversion`), and **Humanize** (`Off`, `GM`, `Master`, `Club`, `Casual`).
5. **Optional Auto-Move & Privacy (`Detectable` & `System` Tabs)**
   - Under **`Detectable`**, enable Auto-Move with custom delay range, drag duration, curve jitter, and instant abort-on-mouse-move safety.
   - Under **`System`**, toggle Capture Guard (`WDA_EXCLUDEFROMCAPTURE`), opacity, discreet title, or rebind hotkeys (`F8` triggers Panic Exit).

---

## 🛠️ Build From Source

```bash
cargo test
cargo build --release
```

---

## 📄 License

Open source under the [MIT License](LICENSE). Built by **wburoli**.
