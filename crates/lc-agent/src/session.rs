use lc_core::Message;
use std::io::Write;
use std::path::Path;

pub fn save(path: &Path, history: &[Message]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
    let mut f = std::fs::File::create(path)?;
    for m in history {
        writeln!(f, "{}", serde_json::to_string(m).unwrap())?;
    }
    Ok(())
}

pub fn load(path: &Path) -> Vec<Message> {
    let Ok(text) = std::fs::read_to_string(path) else { return vec![] };
    text.lines().filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Message>(l).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::Message;
    #[test]
    fn save_then_load_roundtrips() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("session.jsonl");
        let hist = vec![Message::user("hi"), Message::assistant("yo")];
        save(&path, &hist).unwrap();
        assert_eq!(load(&path), hist);
    }
    #[test]
    fn load_missing_returns_empty() {
        assert!(load(std::path::Path::new("/no/such/file.jsonl")).is_empty());
    }
}
