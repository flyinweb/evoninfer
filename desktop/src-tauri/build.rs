fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/workspace_toolbar.m");
        cc::Build::new()
            .file("src/workspace_toolbar.m")
            .flag("-fobjc-arc")
            .compile("workspace_toolbar");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=WebKit");
    }
    tauri_build::build()
}
