//! Minimal parser/renderer for lehmann-code's memory-file format:
//! YAML-style frontmatter (`name`, `description`, `metadata.type`) + markdown body.
//! We only read files this harness wrote, so the schema is fixed and a tiny
//! hand parser is enough — and it never panics on bad input (returns None).

/// A parsed memory file.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub name: String,
    pub description: String,
    pub kind: String,
    pub body: String,
}

/// Parse a memory file. Returns None if the frontmatter block or `name`/`description` are missing.
pub fn parse(text: &str) -> Option<Parsed> {
    let rest = text.strip_prefix("---\n")?;
    let end = rest.find("\n---\n")?;
    let front = &rest[..end];
    let body_start = rest[end..].strip_prefix("\n---\n").unwrap_or("");
    // Skip leading blank lines after the frontmatter separator
    let body = body_start.trim_start_matches('\n').to_string();

    let mut name = None;
    let mut description = None;
    let mut kind = None;
    for line in front.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("name:") {
            name = Some(unquote(v));
        } else if let Some(v) = t.strip_prefix("description:") {
            description = Some(unquote(v));
        } else if let Some(v) = t.strip_prefix("type:") {
            kind = Some(unquote(v));
        }
    }
    Some(Parsed {
        name: name?,
        description: description?,
        kind: kind.unwrap_or_else(|| "reference".to_string()),
        body: body.trim_end().to_string(),
    })
}

/// Render the four fields into the canonical file layout.
pub fn render(name: &str, description: &str, kind: &str, body: &str) -> String {
    format!(
        "---\nname: {name}\ndescription: {desc}\nmetadata:\n  type: {kind}\n---\n\n{body}\n",
        desc = quote_if_needed(description),
        body = body.trim_end(),
    )
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].replace("\\\"", "\"")
    } else {
        s.to_string()
    }
}

fn quote_if_needed(s: &str) -> String {
    if s.contains(':') || s.contains('#') {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_then_parse_roundtrips() {
        let text = render("spark-only", "Spark runs models only", "feedback", "Body line one.\nLine two.");
        let p = parse(&text).expect("should parse");
        assert_eq!(p.name, "spark-only");
        assert_eq!(p.description, "Spark runs models only");
        assert_eq!(p.kind, "feedback");
        assert_eq!(p.body, "Body line one.\nLine two.");
    }

    #[test]
    fn parses_a_known_file() {
        let text = "---\nname: x\ndescription: a one liner\nmetadata:\n  type: project\n---\n\nthe fact\n";
        let p = parse(text).unwrap();
        assert_eq!(p.name, "x");
        assert_eq!(p.kind, "project");
        assert_eq!(p.body, "the fact");
    }

    #[test]
    fn missing_frontmatter_is_none() {
        assert!(parse("just a body, no frontmatter").is_none());
    }

    #[test]
    fn missing_required_name_is_none() {
        let text = "---\ndescription: d\nmetadata:\n  type: user\n---\nbody\n";
        assert!(parse(text).is_none());
    }

    #[test]
    fn type_defaults_to_reference_when_absent() {
        let text = "---\nname: n\ndescription: d\n---\nbody\n";
        assert_eq!(parse(text).unwrap().kind, "reference");
    }

    #[test]
    fn quoted_description_with_colon_roundtrips() {
        let text = render("n", "has: a colon", "reference", "b");
        assert_eq!(parse(&text).unwrap().description, "has: a colon");
    }
}
