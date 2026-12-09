//! Own the loopback console sidecar for the lifetime of the native window.
use std::io::{BufRead, BufReader};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::time::Duration;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

struct Host(Mutex<Option<Child>>);

#[cfg(target_os = "macos")]
extern "C" {
    fn evoninfer_install_toolbar(window: *mut std::ffi::c_void, webview: *mut std::ffi::c_void);
}

fn stop_host(child: &mut Child) {
    let group = -(child.id() as i32);
    // The host has a dedicated process group, including its Python bootloader.
    unsafe {
        libc::kill(group, libc::SIGTERM);
    }
    // Studio drains the owned Harness process and its streaming connections.
    for _ in 0..220 {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    unsafe {
        libc::kill(group, libc::SIGKILL);
    }
    let _ = child.wait();
}

impl Drop for Host {
    fn drop(&mut self) {
        if let Ok(inner) = self.0.get_mut() {
            if let Some(mut child) = inner.take() {
                stop_host(&mut child);
            }
        }
    }
}

fn main() {
    let app = tauri::Builder::default()
        .setup(|app| {
            #[cfg(target_os = "macos")]
            {
                use tauri::menu::{Menu, MenuItem};
                let menu = Menu::default(app.handle())?;
                if let Some(application) = menu
                    .items()?
                    .first()
                    .and_then(|item| item.as_submenu())
                    .cloned()
                {
                    let settings = MenuItem::with_id(
                        app,
                        "evoninfer_settings",
                        "Settings…",
                        true,
                        Some("Cmd+,"),
                    )?;
                    application.insert(&settings, 2)?;
                }
                for item in menu.items()? {
                    let Some(view) = item.as_submenu() else {
                        continue;
                    };
                    if view.text()? == "View" {
                        for (id, label, shortcut) in [
                            ("evoninfer_sidebar", "Toggle Navigation", None),
                            (
                                "evoninfer_inspector",
                                "Toggle API Inspector",
                                Some("Cmd+Alt+0"),
                            ),
                        ] {
                            view.append(&MenuItem::with_id(app, id, label, true, shortcut)?)?;
                        }
                        break;
                    }
                }
                app.set_menu(menu)?;
                app.on_menu_event(|app, event| {
                    let script = match event.id().as_ref() {
                        "evoninfer_settings" => {
                            "window.dispatchEvent(new Event('evoninfer-settings'))"
                        }
                        "evoninfer_sidebar" => {
                            "window.dispatchEvent(new Event('evoninfer-sidebar'))"
                        }
                        "evoninfer_inspector" => {
                            "window.dispatchEvent(new Event('evoninfer-inspector'))"
                        }
                        _ => return,
                    };
                    if let Some(window) = app.get_webview_window("studio") {
                        let _ = window.set_focus();
                        let _ = window.eval(script);
                    }
                });
            }
            let host = app.path().resource_dir()?.join("evoninfer-client-host");
            let mut child = Command::new(host)
                .args(["console", "--port", "0", "--desktop"])
                .process_group(0)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?;
            let stdout = child
                .stdout
                .take()
                .ok_or("Console startup pipe unavailable")?;
            app.manage(Host(Mutex::new(Some(child))));
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let mut line = String::new();
                let _ = BufReader::new(stdout).read_line(&mut line);
                let _ = tx.send(line);
            });
            let address = rx
                .recv_timeout(Duration::from_secs(45))
                .ok()
                .and_then(|line| serde_json::from_str::<serde_json::Value>(&line).ok())
                .and_then(|data| {
                    data["launch_url"]
                        .as_str()
                        .and_then(|s| s.parse::<tauri::Url>().ok())
                })
                .filter(|url| {
                    url.host_str() == Some("127.0.0.1")
                        && url.scheme() == "http"
                        && url.port().is_some()
                });
            let url = address
                .clone()
                .map(WebviewUrl::External)
                .unwrap_or_else(|| WebviewUrl::App("startup-error.html".into()));
            let origin = address.map(|url| url.origin());
            let window = WebviewWindowBuilder::new(app, "studio", url)
                .title("evoninfer")
                .inner_size(1280.0, 850.0)
                .min_inner_size(720.0, 500.0)
                .on_navigation(move |url| {
                    origin.as_ref().map_or(
                        url.scheme() == "tauri" || url.host_str() == Some("tauri.localhost"),
                        |allowed| url.origin() == *allowed,
                    )
                })
                .build()?;
            #[cfg(target_os = "macos")]
            window.with_webview(|webview| {
                // Tauri supplies the live NSWindow and WKWebView on the UI thread.
                unsafe { evoninfer_install_toolbar(webview.ns_window(), webview.inner()) }
            })?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Could not initialize evoninfer");
    app.run(|handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(host) = handle.try_state::<Host>() {
                if let Ok(mut guard) = host.0.lock() {
                    if let Some(mut child) = guard.take() {
                        stop_host(&mut child);
                    }
                }
            }
        }
    });
}
