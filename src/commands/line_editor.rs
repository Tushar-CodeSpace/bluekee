use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

const MAX_HISTORY: usize = 500;

pub enum ReadOutcome {
    Line(String),
    Interrupted,
    Eof,
}

/// Interactive line editor with persistent history and basic cursor editing.
/// Uses Unix raw-mode termios when stdin is a TTY, and falls back to plain
/// buffered `read_line` when piped/redirected or on non-Unix platforms.
pub struct LineEditor {
    history: Vec<String>,
    history_path: Option<PathBuf>,
}

impl LineEditor {
    pub fn new(history_path: Option<PathBuf>) -> Self {
        let history = history_path
            .as_deref()
            .and_then(|p| fs::read_to_string(p).ok())
            .map(|text| {
                text.lines()
                    .map(str::trim_end)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let mut editor = Self {
            history,
            history_path,
        };
        if editor.history.len() > MAX_HISTORY {
            let drain = editor.history.len() - MAX_HISTORY;
            editor.history.drain(..drain);
        }
        editor
    }

    pub fn default_history_path() -> Option<PathBuf> {
        dirs::home_dir().map(|h| h.join(".bluekee").join("history"))
    }

    pub fn push_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().map(String::as_str) == Some(trimmed) {
            return;
        }
        self.history.push(trimmed.to_string());
        if self.history.len() > MAX_HISTORY {
            self.history.remove(0);
        }
        self.persist_history();
    }

    fn persist_history(&self) {
        let Some(ref path) = self.history_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut content = self.history.join("\n");
        if !content.is_empty() {
            content.push('\n');
        }
        let _ = fs::write(path, content);
    }

    pub fn read_line(&mut self, prompt: &str) -> io::Result<ReadOutcome> {
        #[cfg(unix)]
        if is_stdin_tty() {
            return self.read_line_raw(prompt);
        }
        self.read_line_plain(prompt)
    }

    fn read_line_plain(&self, prompt: &str) -> io::Result<ReadOutcome> {
        print!("{prompt}");
        let _ = io::stdout().flush();
        let mut line = String::new();
        let n = io::stdin().lock().read_line(&mut line)?;
        if n == 0 {
            return Ok(ReadOutcome::Eof);
        }
        Ok(ReadOutcome::Line(
            line.trim_end_matches(&['\r', '\n'][..]).to_string(),
        ))
    }

    #[cfg(unix)]
    fn read_line_raw(&self, prompt: &str) -> io::Result<ReadOutcome> {
        let _guard = RawModeGuard::enable()?;
        let mut stdout = io::stdout();
        let mut stdin = io::stdin().lock();
        let mut state = LineState::new(&self.history);

        render_line(&mut stdout, prompt, &state)?;

        loop {
            let Some(byte) = read_byte(&mut stdin)? else {
                return Ok(ReadOutcome::Eof);
            };
            match byte {
                b'\r' | b'\n' => {
                    write!(stdout, "\r\n")?;
                    stdout.flush()?;
                    return Ok(ReadOutcome::Line(state.into_string()));
                }
                0x03 => {
                    // Ctrl-C
                    write!(stdout, "^C\r\n")?;
                    stdout.flush()?;
                    return Ok(ReadOutcome::Interrupted);
                }
                0x04 => {
                    // Ctrl-D: EOF on empty line, otherwise delete at cursor
                    if state.is_empty() {
                        write!(stdout, "\r\n")?;
                        stdout.flush()?;
                        return Ok(ReadOutcome::Eof);
                    }
                    state.delete_char();
                }
                0x7f | 0x08 => state.backspace(),
                0x01 => state.move_home(),
                0x05 => state.move_end(),
                0x0b => state.kill_to_end(),
                0x15 => state.kill_to_start(),
                0x17 => state.delete_prev_word(),
                0x0c => {
                    // Ctrl-L: clear screen
                    write!(stdout, "\x1b[2J\x1b[H")?;
                }
                0x10 => state.history_prev(), // Ctrl-P
                0x0e => state.history_next(), // Ctrl-N
                0x1b => match read_escape_key(&mut stdin)? {
                    Some(EscKey::Up) => state.history_prev(),
                    Some(EscKey::Down) => state.history_next(),
                    Some(EscKey::Left) => state.move_left(),
                    Some(EscKey::Right) => state.move_right(),
                    Some(EscKey::Home) => state.move_home(),
                    Some(EscKey::End) => state.move_end(),
                    Some(EscKey::Delete) => state.delete_char(),
                    None => {}
                },
                b if b >= 0x20 => {
                    if let Some(ch) = read_utf8_char(b, &mut stdin)? {
                        state.insert_char(ch);
                    }
                }
                _ => {}
            }
            render_line(&mut stdout, prompt, &state)?;
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum EscKey {
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Delete,
}

#[cfg(unix)]
fn is_stdin_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) == 1 }
}

#[cfg(unix)]
struct RawModeGuard {
    orig: libc::termios,
}

#[cfg(unix)]
impl RawModeGuard {
    fn enable() -> io::Result<Self> {
        let mut orig = unsafe { std::mem::zeroed::<libc::termios>() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut raw = orig;
        raw.c_iflag &= !(libc::ICRNL | libc::IXON | libc::BRKINT | libc::INPCK | libc::ISTRIP);
        raw.c_cflag |= libc::CS8;
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;

        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { orig })
    }
}

#[cfg(unix)]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &self.orig);
        }
    }
}

fn read_byte(reader: &mut impl Read) -> io::Result<Option<u8>> {
    let mut b = [0u8; 1];
    match reader.read(&mut b)? {
        0 => Ok(None),
        _ => Ok(Some(b[0])),
    }
}

fn read_utf8_char(first: u8, reader: &mut impl Read) -> io::Result<Option<char>> {
    let width = if first < 0x80 {
        return Ok(Some(first as char));
    } else if first & 0xe0 == 0xc0 {
        2
    } else if first & 0xf0 == 0xe0 {
        3
    } else if first & 0xf8 == 0xf0 {
        4
    } else {
        return Ok(None);
    };
    let mut buf = [0u8; 4];
    buf[0] = first;
    for slot in buf.iter_mut().take(width).skip(1) {
        let Some(b) = read_byte(reader)? else {
            return Ok(None);
        };
        *slot = b;
    }
    Ok(std::str::from_utf8(&buf[..width])
        .ok()
        .and_then(|s| s.chars().next()))
}

fn read_escape_key(reader: &mut impl Read) -> io::Result<Option<EscKey>> {
    let Some(next) = read_byte(reader)? else {
        return Ok(None);
    };
    match next {
        b'[' => {
            let mut params = Vec::new();
            let final_byte = loop {
                let Some(b) = read_byte(reader)? else {
                    return Ok(None);
                };
                if (0x40..=0x7e).contains(&b) {
                    break b;
                }
                if params.len() < 16 {
                    params.push(b);
                }
            };
            let key = match (final_byte, params.as_slice()) {
                (b'A', _) => Some(EscKey::Up),
                (b'B', _) => Some(EscKey::Down),
                (b'C', _) => Some(EscKey::Right),
                (b'D', _) => Some(EscKey::Left),
                (b'H', _) => Some(EscKey::Home),
                (b'F', _) => Some(EscKey::End),
                (b'~', b"1") | (b'~', b"7") => Some(EscKey::Home),
                (b'~', b"4") | (b'~', b"8") => Some(EscKey::End),
                (b'~', b"3") => Some(EscKey::Delete),
                _ => None,
            };
            Ok(key)
        }
        b'O' => {
            let Some(final_byte) = read_byte(reader)? else {
                return Ok(None);
            };
            let key = match final_byte {
                b'A' => Some(EscKey::Up),
                b'B' => Some(EscKey::Down),
                b'C' => Some(EscKey::Right),
                b'D' => Some(EscKey::Left),
                b'H' => Some(EscKey::Home),
                b'F' => Some(EscKey::End),
                _ => None,
            };
            Ok(key)
        }
        _ => Ok(None),
    }
}

fn render_line(stdout: &mut impl Write, prompt: &str, state: &LineState<'_>) -> io::Result<()> {
    let text = state.as_str();
    let cursor_chars = state.cursor_char_index();
    let prompt_chars = prompt.chars().count();
    let col = prompt_chars + cursor_chars + 1;
    write!(stdout, "\r\x1b[2K{prompt}{text}\x1b[{col}G")?;
    stdout.flush()
}

/// Pure editing and history-navigation state machine (unit-testable without a PTY).
struct LineState<'a> {
    history: &'a [String],
    history_idx: Option<usize>,
    draft: String,
    chars: Vec<char>,
    cursor: usize,
}

impl<'a> LineState<'a> {
    fn new(history: &'a [String]) -> Self {
        Self {
            history,
            history_idx: None,
            draft: String::new(),
            chars: Vec::new(),
            cursor: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    fn as_str(&self) -> String {
        self.chars.iter().collect()
    }

    fn into_string(self) -> String {
        self.chars.into_iter().collect()
    }

    fn cursor_char_index(&self) -> usize {
        self.cursor
    }

    fn set_line(&mut self, text: &str) {
        self.chars = text.chars().collect();
        self.cursor = self.chars.len();
    }

    fn insert_char(&mut self, ch: char) {
        self.chars.insert(self.cursor, ch);
        self.cursor += 1;
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
        }
    }

    fn delete_char(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
        }
    }

    fn move_right(&mut self) {
        if self.cursor < self.chars.len() {
            self.cursor += 1;
        }
    }

    fn move_home(&mut self) {
        self.cursor = 0;
    }

    fn move_end(&mut self) {
        self.cursor = self.chars.len();
    }

    fn kill_to_start(&mut self) {
        self.chars.drain(..self.cursor);
        self.cursor = 0;
    }

    fn kill_to_end(&mut self) {
        self.chars.truncate(self.cursor);
    }

    fn delete_prev_word(&mut self) {
        let orig = self.cursor;
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
        self.chars.drain(self.cursor..orig);
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        match self.history_idx {
            None => {
                self.draft = self.as_str();
                let idx = self.history.len() - 1;
                self.history_idx = Some(idx);
                self.set_line(&self.history[idx]);
            }
            Some(0) => {}
            Some(idx) => {
                let next = idx - 1;
                self.history_idx = Some(next);
                self.set_line(&self.history[next]);
            }
        }
    }

    fn history_next(&mut self) {
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 < self.history.len() {
            let next = idx + 1;
            self.history_idx = Some(next);
            self.set_line(&self.history[next]);
        } else {
            self.history_idx = None;
            let draft = self.draft.clone();
            self.set_line(&draft);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_navigation_preserves_draft() {
        let hist = vec!["hi".to_string(), "how are you?".to_string()];
        let mut s = LineState::new(&hist);
        for ch in "who".chars() {
            s.insert_char(ch);
        }

        s.history_prev();
        assert_eq!(s.as_str(), "how are you?");
        s.history_prev();
        assert_eq!(s.as_str(), "hi");
        // Clamps at oldest entry
        s.history_prev();
        assert_eq!(s.as_str(), "hi");

        s.history_next();
        assert_eq!(s.as_str(), "how are you?");
        s.history_next();
        assert_eq!(s.as_str(), "who");
    }

    #[test]
    fn cursor_editing_and_word_delete() {
        let hist = Vec::new();
        let mut s = LineState::new(&hist);
        for ch in "hello world".chars() {
            s.insert_char(ch);
        }
        s.move_left();
        s.move_left();
        s.insert_char('X');
        assert_eq!(s.as_str(), "hello worXld");
        s.backspace();
        assert_eq!(s.as_str(), "hello world");
        s.move_end();
        s.delete_prev_word();
        assert_eq!(s.as_str(), "hello ");
        s.move_home();
        s.delete_char();
        assert_eq!(s.as_str(), "ello ");
    }

    #[test]
    fn escape_sequence_parsing() {
        let mut cur = io::Cursor::new(b"[A[B[C[D[3~[HOA");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Up));
        let mut cur = io::Cursor::new(b"[B");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Down));
        let mut cur = io::Cursor::new(b"[C");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Right));
        let mut cur = io::Cursor::new(b"[D");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Left));
        let mut cur = io::Cursor::new(b"[3~");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Delete));
        let mut cur = io::Cursor::new(b"OA");
        assert_eq!(read_escape_key(&mut cur).unwrap(), Some(EscKey::Up));
    }

    #[test]
    fn history_deduplicates_consecutive_entries() {
        let mut ed = LineEditor::new(None);
        ed.push_history("hi");
        ed.push_history("hi");
        ed.push_history("   ");
        ed.push_history("who am i?");
        assert_eq!(ed.history, vec!["hi", "who am i?"]);
    }
}
