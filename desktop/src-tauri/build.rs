fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/server_menu.m");
        println!("cargo:rerun-if-changed=src/workspace_toolbar.m");
        println!("cargo:rerun-if-changed=src/software_updates.m");
        println!("cargo:rerun-if-changed=src/update_highlights.h");
        println!("cargo:rerun-if-env-changed=EVONWORK_SPARKLE_DIR");
        let mut build = cc::Build::new();
        if let Ok(sdk) = std::env::var("EVONWORK_SPARKLE_DIR") {
            build.flag(format!("-F{sdk}"));
        }
        build
            .file("src/software_updates.m")
            .file("src/workspace_toolbar.m")
            .file("src/server_menu.m")
            .flag("-fobjc-arc")
            .compile("workspace_toolbar");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=UserNotifications");
        println!("cargo:rustc-link-lib=framework=WebKit");
    }
    tauri_build::build()
}
