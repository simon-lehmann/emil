use lc_core::{Context, Message, Snippet, ToolSpec};

pub fn assemble(system_base: &str, snippets: &[Snippet], history: &[Message], tools: &[ToolSpec]) -> Context {
    let mut messages = history.to_vec();
    if !snippets.is_empty() {
        // The block rides in a user-role message (the only role every chat API
        // accepts mid-conversation for non-assistant content), so the framing
        // must make unmistakable that no *person* is speaking — an unlabeled
        // "here are some facts" tail message reads as the interlocutor's latest
        // turn and gets politely acknowledged in chat, forever.
        let mut block = String::from(
            "[memory recall — background reference your own memory surfaced just \
             now. Nobody said this to you and it is not part of the conversation: \
             use it silently to inform what you do next, and never thank, \
             acknowledge, or reply to it.]\n",
        );
        for s in snippets {
            block.push_str(&format!("\n[{}]\n{}\n", s.source, s.text));
        }
        messages.push(Message::user(block));
    }
    Context { system: String::from(system_base), messages, tools: tools.to_vec() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::{Message, Snippet};
    #[test]
    fn assemble_keeps_system_verbatim_and_appends_snippets_as_trailing_message() {
        let snips = vec![Snippet { source: "mem/a.md".into(), text: "remember X".into() }];
        let hist = vec![Message::user("do the thing")];
        let ctx = assemble("base prompt", &snips, &hist, &[]);
        // system is byte-identical to the base — snippets do NOT mutate the prefix
        assert_eq!(ctx.system, "base prompt");
        // history is preserved, with the retrieved-context message appended at the tail
        assert_eq!(ctx.messages.len(), 2);
        assert_eq!(ctx.messages[0], Message::user("do the thing"));
        let last = ctx.messages.last().unwrap();
        assert_eq!(last.role, lc_core::Role::User);
        assert!(last.content.contains("remember X"));
        assert!(last.content.contains("mem/a.md"));
        // the framing must mark the block as non-conversational — an unlabeled
        // facts message reads as the user speaking and gets acknowledged in chat
        assert!(last.content.starts_with("[memory recall"));
        assert!(last.content.contains("never thank"));
    }

    #[test]
    fn assemble_without_snippets_is_just_base_and_history() {
        let ctx = assemble("base", &[], &[Message::user("hi")], &[]);
        assert_eq!(ctx.system, "base");
        assert_eq!(ctx.messages, vec![Message::user("hi")]);
    }
}
