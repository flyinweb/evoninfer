//! Supervise one desktop console sidecar. A restarted host never replays a request.
use std::{
    io::{BufRead, BufReader},
    os::unix::process::CommandExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tauri::Url;

pub enum Status {
    Ready(Url, String),
    Recovering,
    Unavailable,
}
enum Control {
    Stop,
    Retry,
}

pub struct Host {
    sender: mpsc::Sender<Control>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
}

struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let group = -(self.0.id() as i32);
        // The sidecar and its PyInstaller bootloader share our private process group.
        unsafe {
            libc::kill(group, libc::SIGTERM);
        }
        for _ in 0..220 {
            if matches!(self.0.try_wait(), Ok(Some(_))) && unsafe { libc::kill(group, 0) } == -1 {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        unsafe {
            libc::kill(group, libc::SIGKILL);
        }
        let _ = self.0.wait();
    }
}

fn launch_url(line: &str) -> Option<Url> {
    let data: serde_json::Value = serde_json::from_str(line).ok()?;
    let url: Url = data["launch_url"].as_str()?.parse().ok()?;
    let token = url.fragment()?.strip_prefix("ticket=")?;
    (url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port().is_some_and(|p| p != 0)
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
    .then_some(url)
}

enum Outcome {
    Stop,
    Failed { stable: bool },
}

fn run_once(
    path: &PathBuf,
    control: &mpsc::Receiver<Control>,
    notify: &impl Fn(Status),
) -> Outcome {
    let Ok(child) = Command::new(path)
        .args(["console", "--port", "0", "--desktop"])
        .env("EVONWORK_WINDOW_LIFELINE_FD", "0")
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Outcome::Failed { stable: false };
    };
    let mut child = Process(child);
    let stdout = child.0.stdout.take().expect("piped child output");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        let _ = BufReader::new(stdout).read_line(&mut line);
        let ready = launch_url(&line).and_then(|url| {
            let record: serde_json::Value = serde_json::from_str(&line).ok()?;
            let key = record["menu_key"].as_str()?;
            (key.len() == 43
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
            .then(|| (url, key.to_owned()))
        });
        let _ = tx.send(ready);
    });
    let start = Instant::now();
    let mut ready = None;
    loop {
        match control.recv_timeout(Duration::from_millis(200)) {
            Ok(Control::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => return Outcome::Stop,
            _ => {}
        }
        if !matches!(child.0.try_wait(), Ok(None)) {
            break;
        }
        if ready.is_none() {
            match rx.try_recv() {
                Ok(Some((url, key))) => {
                    ready = Some(Instant::now());
                    notify(Status::Ready(url, key));
                }
                Err(mpsc::TryRecvError::Empty) if start.elapsed() < Duration::from_secs(45) => {}
                _ => break,
            }
        }
    }
    Outcome::Failed {
        stable: ready.is_some_and(|t| t.elapsed() >= Duration::from_secs(120)),
    }
}

impl Host {
    pub fn start(path: PathBuf, notify: impl Fn(Status) + Send + 'static) -> Self {
        let (sender, control) = mpsc::channel();
        let thread = thread::spawn(move || {
            let mut failures = 0;
            loop {
                match run_once(&path, &control, &notify) {
                    Outcome::Stop => break,
                    Outcome::Failed { stable: true } => failures = 0,
                    Outcome::Failed { stable: false } => {}
                }
                let event = if let Some(delay) = [1, 3, 10].get(failures) {
                    failures += 1;
                    notify(Status::Recovering);
                    control.recv_timeout(Duration::from_secs(*delay))
                } else {
                    notify(Status::Unavailable);
                    control
                        .recv()
                        .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
                };
                match event {
                    Ok(Control::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Ok(Control::Retry) => failures = 0,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        });
        Self {
            sender,
            thread: Mutex::new(Some(thread)),
        }
    }

    pub fn retry(&self) {
        let _ = self.sender.send(Control::Retry);
    }

    pub fn stop(&self) {
        let _ = self.sender.send(Control::Stop);
        if let Some(thread) = self.thread.lock().unwrap().take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_sidecar_loopback_tickets() {
        for (url, accepted) in [
            ("http://127.0.0.1:12000/#ticket=abc_123-Z", true),
            ("https://example.org:443/#ticket=abc", false),
            ("http://user@127.0.0.1:12000/#ticket=abc", false),
            ("http://127.0.0.1:0/#ticket=abc", false),
            ("http://127.0.0.1:12000/other#ticket=abc", false),
            ("http://127.0.0.1:12000/#ticket=", false),
        ] {
            let line = serde_json::json!({"launch_url":url}).to_string();
            assert_eq!(launch_url(&line).is_some(), accepted);
        }
    }

    #[test]
    fn missing_sidecar_can_recover_and_shutdown_during_backoff() {
        let (tx, rx) = mpsc::channel();
        let host = Host::start(PathBuf::from("/nonexistent/evonwork-host"), move |s| {
            tx.send(matches!(s, Status::Recovering)).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        host.retry();
        assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        host.stop();
    }
}
