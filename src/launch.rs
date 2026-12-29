use std::{
    env,
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use fs2::FileExt;

pub fn acquire_lock() -> Option<File> {
    let path = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("mandelbrot-screensaver.lock");
    let mut file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
    {
        Ok(file) => file,
        Err(_) => return OpenOptions::new().read(true).open("/dev/null").ok(),
    };
    if FileExt::try_lock_exclusive(&file).is_err() {
        return None;
    }
    let _ = file.set_len(0);
    let _ = writeln!(file, "{}", std::process::id());
    Some(file)
}

pub fn quiet_walker() {
    if command_exists("walker") {
        let _ = Command::new("walker")
            .arg("-q")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

pub struct CursorGuard;

impl CursorGuard {
    pub fn hide() -> Self {
        set_cursor(true);
        Self
    }
}

impl Drop for CursorGuard {
    fn drop(&mut self) {
        set_cursor(false);
    }
}

fn set_cursor(invisible: bool) {
    if !command_exists("hyprctl") {
        return;
    }
    let _ = Command::new("hyprctl")
        .args([
            "keyword",
            "cursor:invisible",
            if invisible { "true" } else { "false" },
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn command_exists(name: &str) -> bool {
    if name.contains('/') {
        return Path::new(name).is_file();
    }
    env::var_os("PATH")
        .is_some_and(|path| env::split_paths(&path).any(|directory| directory.join(name).is_file()))
}
