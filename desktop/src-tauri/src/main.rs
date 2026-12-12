//! Own the loopback console sidecar for the lifetime of the native window.
mod host;

use host::{Host, Status};
use std::sync::{Arc, Mutex};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

#[cfg(target_os = "macos")]
extern "C" {
    fn evon_start_updates();
    fn evon_menu_install(window: *mut std::ffi::c_void, web: *mut std::ffi::c_void);
    fn evon_menu_connect(port: u16, key: *const std::ffi::c_char);
    fn evon_show_updates(preferences: bool);
    fn evoninfer_install_toolbar(window: *mut std::ffi::c_void, webview: *mut std::ffi::c_void);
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
                    for (index, id, label) in [
                        (3, "evon_update_check", "Check for Updates…"),
                        (4, "evon_update_settings", "Software Update Settings…"),
                    ] {
                        application.insert(
                            &MenuItem::with_id(app, id, label, true, None::<&str>)?,
                            index,
                        )?;
                    }
                }
                for item in menu.items()? {
                    let Some(view) = item.as_submenu() else {
                        continue;
                    };
                    if view.text()? == "View" {
                        for (id, label, shortcut) in [
                            ("evon_show_work", "Work", Some("Cmd+1")),
                            ("evon_show_server", "Server", Some("Cmd+2")),
                            ("evoninfer_sidebar", "Toggle Navigation", None),
                            ("evon_retry", "Retry Local Service", None),
                            (
                                "evoninfer_inspector",
                                "Toggle API Inspector",
                                Some("Cmd+Alt+0"),
                            ),
                        ] {
                            view.append(&MenuItem::with_id(app, id, label, true, shortcut)?)?;
                        }
                    } else if view.text()? == "Help" {
                        view.append(&MenuItem::with_id(
                            app, "evon_workspace_guide", "Work and Server Guide", true, None::<&str>,
                        )?)?;
                    }
                }
                app.set_menu(menu)?;
                unsafe { evon_start_updates() };
                app.on_menu_event(|app, event| {
                    let script = match event.id().as_ref() {
                        "evon_retry" => {
                            if let Some(host) = app.try_state::<Host>() {
                                host.retry();
                            }
                            return;
                        }
                        "evon_update_check" | "evon_update_settings" => {
                            let preferences = event.id().as_ref() == "evon_update_settings";
                            let _ = app.run_on_main_thread(move || unsafe {
                                evon_show_updates(preferences)
                            });
                            return;
                        }
                        "evoninfer_settings" => {
                            "window.dispatchEvent(new Event('evoninfer-settings'))"
                        }
                        "evon_show_work" => {
                            "window.dispatchEvent(new CustomEvent('evon-workspace-mode',{detail:'bot'}))"
                        }
                        "evon_show_server" => {
                            "window.dispatchEvent(new CustomEvent('evon-workspace-mode',{detail:'server'}))"
                        }
                        "evon_workspace_guide" => {
                            "window.dispatchEvent(new Event('evon-workspace-guide'))"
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
            let origin = Arc::new(Mutex::new(None));
            let allowed = Arc::clone(&origin);
            let window =
                WebviewWindowBuilder::new(app, "studio", WebviewUrl::App("startup.html".into()))
                    .title("EvonWork")
                    .inner_size(1280.0, 850.0)
                    .min_inner_size(720.0, 500.0)
                    .on_navigation(move |url| {
                        (url.scheme() == "tauri"
                            && url.host_str() == Some("localhost")
                            && matches!(url.path(), "/startup.html" | "/startup-error.html"))
                            || allowed.lock().unwrap().as_ref()
                                == Some(&url.origin().ascii_serialization())
                    })
                    .build()?;
            #[cfg(target_os = "macos")]
            window.with_webview(|webview| {
                // Tauri supplies the live NSWindow and WKWebView on the UI thread.
                unsafe {
                    evoninfer_install_toolbar(webview.ns_window(), webview.inner());
                    evon_menu_install(webview.ns_window(), webview.inner());
                }
            })?;
            #[cfg(target_os = "macos")]
            {
                let hide = window.clone();
                window.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        let _ = hide.hide();
                    }
                });
            }
            let handle = app.handle().clone();
            app.manage(Host::start(host, move |status| {
                let app = handle.clone();
                let origin = Arc::clone(&origin);
                let _ = handle.run_on_main_thread(move || {
                    let Some(window) = app.get_webview_window("studio") else {
                        return;
                    };
                    let address = match status {
                        Status::Ready(address, key) => {
                            #[cfg(target_os = "macos")]
                            if let (Some(port), Ok(token)) = (address.port(), std::ffi::CString::new(key)) {
                                unsafe { evon_menu_connect(port, token.as_ptr()) };
                            }
                            *origin.lock().unwrap() = Some(address.origin().ascii_serialization());
                            address
                        }
                        Status::Recovering | Status::Unavailable => {
                            #[cfg(target_os = "macos")]
                            unsafe { evon_menu_connect(0, std::ptr::null()) };
                            *origin.lock().unwrap() = None;
                            let page = if matches!(status, Status::Unavailable) {
                                "startup-error"
                            } else {
                                "startup"
                            };
                            format!("tauri://localhost/{page}.html")
                                .parse()
                                .expect("local status page")
                        }
                    };
                    let _ = window.navigate(address);
                });
            }));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Could not initialize EvonWork");
    app.run(|handle, event| {
        #[cfg(target_os = "macos")]
        if let tauri::RunEvent::Reopen { .. } = event {
            if let Some(window) = handle.get_webview_window("studio") {
                let _ = window.show();
                let _ = window.set_focus();
            }
        }
        if let tauri::RunEvent::Exit = event {
            if let Some(host) = handle.try_state::<Host>() {
                host.stop();
            }
        }
    });
}
