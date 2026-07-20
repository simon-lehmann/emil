//! Instruction modules: the system prompt as a set of independent `NN-name.md`
//! files. Composition happens here, outside the agent loop — `Agent::new` still
//! receives one final system string, so modules stay decoupled from the core.

use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct InstructionModule {
    pub name: String,
    pub order: u32,
    pub text: String,
}

/// Load `NN-name.md` modules from `dir`, sorted by (order, name).
///
/// - A missing dir is not an error: it means "no modules" (legacy prompt applies).
/// - Files not matching `NN-name.md` (e.g. a README.md) are ignored.
/// - `enabled` non-empty ⇒ allowlist by module name; `disabled` always subtracts.
pub fn load(
    dir: &Path,
    enabled: &[String],
    disabled: &[String],
) -> std::io::Result<Vec<InstructionModule>> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e),
    };
    let mut modules = Vec::new();
    for entry in entries {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(file_name) = file_name.to_str() else { continue };
        let Some((order, name)) = parse_file_name(file_name) else { continue };
        if !enabled.is_empty() && !enabled.iter().any(|e| e == &name) {
            continue;
        }
        if disabled.iter().any(|d| d == &name) {
            continue;
        }
        let text = fs::read_to_string(entry.path())?;
        let text = text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        modules.push(InstructionModule { name, order, text });
    }
    modules.sort_by(|a, b| a.order.cmp(&b.order).then_with(|| a.name.cmp(&b.name)));
    Ok(modules)
}

/// Join module texts into the system prompt base. Empty set → empty string
/// (the caller falls back to its default prompt).
pub fn compose(modules: &[InstructionModule]) -> String {
    modules.iter().map(|m| m.text.as_str()).collect::<Vec<_>>().join("\n\n")
}

/// `NN-name.md` → (NN, name). Anything else → None.
fn parse_file_name(file_name: &str) -> Option<(u32, String)> {
    let stem = file_name.strip_suffix(".md")?;
    let (num, name) = stem.split_once('-')?;
    let order: u32 = num.parse().ok()?;
    if name.is_empty() {
        return None;
    }
    Some((order, name.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, text: &str) {
        fs::write(dir.join(name), text).unwrap();
    }

    fn tmp() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn missing_dir_is_empty_not_error() {
        let mods = load(Path::new("/nonexistent/instructions"), &[], &[]).unwrap();
        assert!(mods.is_empty());
    }

    #[test]
    fn loads_sorted_by_order_then_name() {
        let d = tmp();
        write(d.path(), "20-beta.md", "B");
        write(d.path(), "10-zulu.md", "Z");
        write(d.path(), "10-alpha.md", "A");
        let mods = load(d.path(), &[], &[]).unwrap();
        let names: Vec<_> = mods.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["alpha", "zulu", "beta"]);
    }

    #[test]
    fn ignores_non_module_files_and_empty_bodies() {
        let d = tmp();
        write(d.path(), "README.md", "docs, not a module");
        write(d.path(), "notes.txt", "nope");
        write(d.path(), "10-.md", "no name");
        write(d.path(), "10-empty.md", "   \n  ");
        write(d.path(), "10-real.md", "keep");
        let mods = load(d.path(), &[], &[]).unwrap();
        assert_eq!(mods.len(), 1);
        assert_eq!(mods[0].name, "real");
    }

    #[test]
    fn enabled_is_allowlist_disabled_subtracts() {
        let d = tmp();
        write(d.path(), "10-a.md", "A");
        write(d.path(), "20-b.md", "B");
        write(d.path(), "30-c.md", "C");
        let only = load(d.path(), &["a".into(), "c".into()], &[]).unwrap();
        assert_eq!(only.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), vec!["a", "c"]);
        let minus = load(d.path(), &[], &["b".into()]).unwrap();
        assert_eq!(minus.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), vec!["a", "c"]);
        // disabled wins even when also enabled
        let both = load(d.path(), &["a".into()], &["a".into()]).unwrap();
        assert!(both.is_empty());
    }

    #[test]
    fn compose_joins_with_blank_lines_and_trims_files() {
        let d = tmp();
        write(d.path(), "10-a.md", "first\n");
        write(d.path(), "20-b.md", "\nsecond");
        let mods = load(d.path(), &[], &[]).unwrap();
        assert_eq!(compose(&mods), "first\n\nsecond");
        assert_eq!(compose(&[]), "");
    }
}
