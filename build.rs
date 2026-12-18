fn main() {
    #[cfg(target_os = "windows")]
    {
        let ico = std::path::Path::new("assets/chessx_glossy.ico");
        if ico.exists() {
            println!("cargo:rerun-if-changed=assets/chessx_glossy.ico");
            let mut res = winres::WindowsResource::new();
            res.set_icon("assets/chessx_glossy.ico");
            let _ = res.compile();
        }
    }
}
