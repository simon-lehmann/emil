use lc_core::{Action, Decision, Policy};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Best-effort sink that persists a newly-granted bash prefix (e.g. to the config
/// file). Injected by the composition root so `lc-agent` stays config-agnostic.
pub type PersistHook = Arc<dyn Fn(&str) + Send + Sync>;

/// A bash-prefix allow/deny policy. `allow_bash` is behind a `Mutex` so the agent
/// can grant new prefixes at runtime (the TUI `[a]` choice); `persist_hook`, when
/// set, writes the grant back to the config file. `Debug` is intentionally not
/// derived (the hook is not `Debug`); nothing prints this type.
#[derive(Clone, Default)]
pub struct AllowlistPolicy {
    pub allow_bash: Arc<Mutex<Vec<String>>>, // prefix matches
    pub deny_bash: Vec<String>,              // prefix matches; win over allow
    pub auto_write: bool,                    // if true, file writes Allow without asking
    /// When true, memory saves are Denied (skipped, non-blocking) instead of Asked.
    pub autopilot: Arc<AtomicBool>,
    /// Optional sink that persists a newly-granted prefix (e.g. to the config file).
    pub persist_hook: Option<PersistHook>,
}

impl Policy for AllowlistPolicy {
    fn check(&self, action: &Action) -> Decision {
        match action {
            Action::ReadOnly => Decision::Allow,
            Action::WriteFile(_) => if self.auto_write { Decision::Allow } else { Decision::Ask },
            Action::SaveMemory(_) => {
                if self.autopilot.load(Ordering::Relaxed) { Decision::Deny } else { Decision::Ask }
            }
            Action::Bash(cmd) => {
                let c = cmd.trim_start();
                if self.deny_bash.iter().any(|d| c.starts_with(d.trim_start())) { return Decision::Deny; }
                if self.allow_bash.lock().unwrap().iter().any(|a| c.starts_with(a.trim_start())) {
                    return Decision::Allow;
                }
                Decision::Ask
            }
            Action::Workflow(_) => Decision::Ask,
        }
    }

    fn add_allow_bash(&self, entry: &str) {
        self.allow_bash.lock().unwrap().push(entry.to_string());
        if let Some(hook) = &self.persist_hook {
            hook(entry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::{Action, Decision, Policy};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn save_memory_asks_when_autopilot_off() {
        let p = AllowlistPolicy::default(); // autopilot defaults to false
        assert_eq!(p.check(&Action::SaveMemory("preview".into())), Decision::Ask);
    }

    #[test]
    fn save_memory_denied_when_autopilot_on() {
        let flag = Arc::new(AtomicBool::new(true));
        let p = AllowlistPolicy { autopilot: flag.clone(), ..Default::default() };
        assert_eq!(p.check(&Action::SaveMemory("preview".into())), Decision::Deny);
        // toggling the shared flag flips the decision live
        flag.store(false, Ordering::Relaxed);
        assert_eq!(p.check(&Action::SaveMemory("preview".into())), Decision::Ask);
    }

    #[test]
    fn reads_allowed_writes_ask_by_default() {
        let p = AllowlistPolicy::default();
        assert_eq!(p.check(&Action::ReadOnly), Decision::Allow);
        assert_eq!(p.check(&Action::WriteFile(PathBuf::from("a"))), Decision::Ask);
    }

    #[test]
    fn bash_allowlist_prefix_allows() {
        let p = AllowlistPolicy { allow_bash: Arc::new(Mutex::new(vec!["cargo ".into(), "ls".into()])), ..Default::default() };
        assert_eq!(p.check(&Action::Bash("cargo test".into())), Decision::Allow);
        assert_eq!(p.check(&Action::Bash("ls -la".into())), Decision::Allow);
        assert_eq!(p.check(&Action::Bash("rm -rf /".into())), Decision::Ask);
    }

    #[test]
    fn bash_denylist_wins_over_allow() {
        let p = AllowlistPolicy { allow_bash: Arc::new(Mutex::new(vec!["git ".into()])), deny_bash: vec!["git push".into()], ..Default::default() };
        assert_eq!(p.check(&Action::Bash("git status".into())), Decision::Allow);
        assert_eq!(p.check(&Action::Bash("git push origin main".into())), Decision::Deny);
    }

    #[test]
    fn workflow_asks() {
        let p = AllowlistPolicy::default();
        assert_eq!(p.check(&Action::Workflow("script".into())), Decision::Ask);
    }

    #[test]
    fn add_allow_bash_grants_at_runtime_and_calls_hook() {
        use std::sync::Mutex as StdMutex;
        let seen = Arc::new(StdMutex::new(Vec::<String>::new()));
        let seen2 = seen.clone();
        let p = AllowlistPolicy {
            persist_hook: Some(Arc::new(move |e: &str| seen2.lock().unwrap().push(e.to_string()))),
            ..Default::default()
        };
        // before: an unknown command Asks
        assert_eq!(p.check(&Action::Bash("npm test".into())), Decision::Ask);
        p.add_allow_bash("npm ");
        // after: same command is Allowed, and the hook was invoked
        assert_eq!(p.check(&Action::Bash("npm test".into())), Decision::Allow);
        assert_eq!(*seen.lock().unwrap(), vec!["npm ".to_string()]);
    }
}
