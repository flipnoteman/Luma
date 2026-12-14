//! The revision of a set of Rust sources, as the build scripts of the crates that generate kernels compute it (`build.rs` of `luma-core`,
//! `luma` and `luma-cuda` each include this file, so the three copies are the same text; a test of `luma-core` checks it).
//!
//! The revision is a hash of the *normalised* text of each file: comments (doc comments too), whitespace between tokens, lint attributes
//! and `#[cfg(test)]` items are left out, so an edit that cannot change what a generator emits does not change it. Strings are kept as
//! they are (a kernel's source text lives in them).

use std::path::{Path, PathBuf};

/// The start of the hash: FNV-1a, 64 bits.
pub const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Folds `bytes` into `hash`.
pub fn fold(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Every `.rs` file under `dir`, in no order.
pub fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
}

/// The revision of `files` (read relative to the crate root): the hash of each file's name and normalised text, in the order of the names.
/// A file that cannot be read counts as empty, as it does for `rerun-if-changed`.
pub fn revision(files: &[PathBuf]) -> u64 {
    let mut files: Vec<&PathBuf> = files.iter().collect();
    files.sort();
    let mut hash = SEED;
    let mut text = Vec::new();
    for file in files {
        let source = std::fs::read_to_string(file).unwrap_or_default();
        text.clear();
        normalize(&source, &mut text);
        hash = fold(hash, file.to_string_lossy().replace('\\', "/").as_bytes());
        hash = fold(hash, &[0]);
        hash = fold(hash, &text);
        hash = fold(hash, &[0]);
    }
    hash
}

/// The sources under `root/src` that are outside the scope of a revision (`in_scope`, by path from `root`, `/`-separated) and yet hold
/// something that generates kernels: one of `markers` in their normalised text (tests and comments do not count). Each is a source that a
/// revision should cover and does not, as when a module is split and a part of it lands outside the scope; a crate's test asserts there are none.
#[cfg(test)]
pub fn uncovered(root: &Path, in_scope: &dyn Fn(&str) -> bool, markers: &[&str]) -> Vec<String> {
    let mut files = Vec::new();
    walk(&root.join("src"), &mut files);
    files.sort();
    let mut found = Vec::new();
    for file in files {
        let relative = file.strip_prefix(root).unwrap_or(&file).to_string_lossy().replace('\\', "/");
        if in_scope(&relative) {
            continue;
        }
        let mut text = Vec::new();
        normalize(&std::fs::read_to_string(&file).unwrap_or_default(), &mut text);
        let text = String::from_utf8_lossy(&text);
        if let Some(marker) = markers.iter().find(|marker| text.contains(**marker)) {
            found.push(format!("{relative} holds `{marker}`"));
        }
    }
    found
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// An identifier, keyword or number: two of them side by side need a space between them.
    Word,
    /// A string or character literal, kept whole.
    Literal,
    /// One byte of punctuation.
    Punct,
}

#[derive(Clone, Copy)]
struct Token {
    kind: Kind,
    start: usize,
    end: usize,
    /// Whitespace or a comment came before it.
    spaced: bool,
}

/// Punctuation that makes another token where it meets its like (`& &` is no `&&`).
fn is_operator(byte: u8) -> bool {
    b"!#$%&*+-./:<=>?@^|~".contains(&byte)
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte >= 0x80
}

/// The end of the string literal whose opening quote is at `at` (`hashes` `#`s close a raw one), or of the source.
fn string_end(bytes: &[u8], mut at: usize, raw: Option<usize>) -> usize {
    at += 1;
    while at < bytes.len() {
        match (bytes[at], raw) {
            (b'\\', None) => at += 2,
            (b'"', None) => return at + 1,
            (b'"', Some(hashes)) if bytes[at + 1..].iter().take(hashes).filter(|&&b| b == b'#').count() == hashes => return at + 1 + hashes,
            _ => at += 1,
        }
    }
    bytes.len()
}

/// The end of the literal that starts at `at` if one does (`"`, `r"`, `r#"`, `b"`, `br"`, `c"`, `b'x'`, `'x'`), else `None`.
fn literal_end(bytes: &[u8], at: usize) -> Option<usize> {
    let rest = &bytes[at..];
    let prefix = match rest {
        [b'b' | b'c', b'r', ..] => 2,
        [b'b' | b'c' | b'r', ..] => 1,
        _ => 0,
    };
    let raw = rest[..prefix].contains(&b'r');
    match rest.get(prefix)? {
        b'"' if !raw => Some(string_end(bytes, at + prefix, None)),
        b'#' | b'"' if raw => {
            let hashes = rest[prefix..].iter().take_while(|&&b| b == b'#').count();
            (rest.get(prefix + hashes) == Some(&b'"')).then(|| string_end(bytes, at + prefix + hashes, Some(hashes)))
        }
        b'\'' if prefix == 1 && rest[0] == b'b' => char_end(bytes, at + 1),
        b'\'' if prefix == 0 => char_end(bytes, at),
        _ => None,
    }
}

/// The end of the character literal whose quote is at `at`; `None` where the quote opens a lifetime or a label.
fn char_end(bytes: &[u8], at: usize) -> Option<usize> {
    match bytes.get(at + 1)? {
        b'\\' => {
            let mut end = at + 3;
            while end < bytes.len() && bytes[end] != b'\'' {
                end += 1;
            }
            Some((end + 1).min(bytes.len()))
        }
        &first => {
            let width = match first {
                0..0x80 => 1,
                0xc0..0xe0 => 2,
                0xe0..0xf0 => 3,
                _ => 4,
            };
            (bytes.get(at + 1 + width) == Some(&b'\'')).then_some(at + 2 + width)
        }
    }
}

fn tokens(src: &str) -> Vec<Token> {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (mut at, mut spaced) = (0, false);
    while at < bytes.len() {
        let byte = bytes[at];
        if byte.is_ascii_whitespace() {
            at += 1;
            spaced = true;
        } else if bytes[at..].starts_with(b"//") {
            at = bytes[at..].iter().position(|&b| b == b'\n').map_or(bytes.len(), |end| at + end);
            spaced = true;
        } else if bytes[at..].starts_with(b"/*") {
            let mut depth = 0;
            while at < bytes.len() {
                if bytes[at..].starts_with(b"/*") {
                    depth += 1;
                    at += 2;
                } else if bytes[at..].starts_with(b"*/") {
                    depth -= 1;
                    at += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    at += 1;
                }
            }
            spaced = true;
        } else if let Some(end) = literal_end(bytes, at) {
            out.push(Token { kind: Kind::Literal, start: at, end, spaced });
            (at, spaced) = (end, false);
        } else if is_word(byte) {
            let end = at + bytes[at..].iter().take_while(|&&b| is_word(b)).count();
            out.push(Token { kind: Kind::Word, start: at, end, spaced });
            (at, spaced) = (end, false);
        } else {
            out.push(Token { kind: Kind::Punct, start: at, end: at + 1, spaced });
            (at, spaced) = (at + 1, false);
        }
    }
    out
}

/// Attributes whose text is no part of what the code does.
const LINT_ATTRIBUTES: [&str; 6] = ["allow", "expect", "warn", "deny", "forbid", "doc"];

/// Appends the normalised text of `src` to `out`.
pub fn normalize(src: &str, out: &mut Vec<u8>) {
    let bytes = src.as_bytes();
    let all = tokens(src);
    let text = |token: &Token| &bytes[token.start..token.end];
    let is = |at: usize, what: &[u8]| all.get(at).is_some_and(|token| text(token) == what);
    let mut kept: Vec<Token> = Vec::with_capacity(all.len());
    let mut at = 0;
    while at < all.len() {
        if is(at, b"#") {
            let inner = is(at + 1, b"!");
            let open = at + 1 + usize::from(inner);
            if is(open, b"[") {
                let close = matching(&all, bytes, open);
                let lint = all.get(open + 1).is_some_and(|name| LINT_ATTRIBUTES.iter().any(|lint| text(name) == lint.as_bytes()));
                let test = is(open + 1, b"cfg") && is(open + 2, b"(") && is(open + 3, b"test") && is(open + 4, b")") && close == open + 5;
                if test && !inner {
                    at = skip_item(&all, bytes, close + 1);
                    continue;
                }
                if lint || test {
                    at = close + 1;
                    continue;
                }
            }
        }
        kept.push(all[at]);
        at += 1;
    }
    let mut previous: Option<Token> = None;
    for token in kept {
        if let Some(previous) = previous {
            let operators = previous.kind == Kind::Punct && token.kind == Kind::Punct && is_operator(bytes[previous.start]) && is_operator(bytes[token.start]);
            if (previous.kind == Kind::Word && token.kind == Kind::Word) || (token.spaced && operators) {
                out.push(b' ');
            }
        }
        out.extend_from_slice(text(&token));
        previous = Some(token);
    }
}

/// The index of the token that closes the bracket at `open` (the last token if it is never closed).
fn matching(tokens: &[Token], bytes: &[u8], open: usize) -> usize {
    let mut depth = 0usize;
    for (at, token) in tokens.iter().enumerate().skip(open) {
        if token.kind != Kind::Punct {
            continue;
        }
        match bytes[token.start] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return at;
                }
            }
            _ => {}
        }
    }
    tokens.len().saturating_sub(1)
}

/// The index after the item (or statement, or field) that starts at `at`, which an attribute that keeps it out of the build precedes:
/// after its attributes, a field (`name:`) ends at the next comma at the level it starts; any other item at its `;`, or at the `}` that
/// closes its first block (and the `;` or `else` after it).
fn skip_item(tokens: &[Token], bytes: &[u8], mut at: usize) -> usize {
    let punct = |at: usize, what: u8| tokens.get(at).is_some_and(|token| token.kind == Kind::Punct && bytes[token.start] == what);
    // Further attributes of the same item.
    while punct(at, b'#') && punct(at + 1, b'[') {
        at = matching(tokens, bytes, at + 1) + 1;
    }
    let field = {
        let mut head = at;
        if tokens.get(head).is_some_and(|token| &bytes[token.start..token.end] == b"pub") {
            head += 1;
            if punct(head, b'(') {
                head = matching(tokens, bytes, head) + 1;
            }
        }
        tokens.get(head).is_some_and(|token| token.kind == Kind::Word) && punct(head + 1, b':') && !punct(head + 2, b':')
    };
    let (mut depth, mut angle) = (0usize, 0usize);
    while at < tokens.len() {
        let token = &tokens[at];
        at += 1;
        if token.kind != Kind::Punct {
            continue;
        }
        match bytes[token.start] {
            // The generics of a field's type (`Vec<A, B>`: the comma in them ends nothing); a comparison is no generic.
            b'<' if field && at >= 2 && tokens[at - 2].kind == Kind::Word && bytes[tokens[at - 2].start].is_ascii_uppercase() => angle += 1,
            b'>' if angle > 0 && bytes[token.start - 1] != b'-' => angle -= 1,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    // The close of what holds the item: it stays.
                    return at - 1;
                }
                depth -= 1;
                if depth == 0 && bytes[token.start] == b'}' && !field {
                    if punct(at, b';') {
                        at += 1;
                    }
                    let more = tokens.get(at).is_some_and(|token| &bytes[token.start..token.end] == b"else");
                    if !more {
                        return at;
                    }
                }
            }
            b';' if depth == 0 => return at,
            b',' if depth == 0 && angle == 0 && field => return at,
            _ => {}
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(src: &str) -> String {
        let mut out = Vec::new();
        normalize(src, &mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn comments_and_whitespace_do_not_show() {
        let plain = "fn emit(x: u32) -> String { format!(\"a // b {x}\") }";
        let noisy = "/// Emits.\nfn   emit( x : u32 )\n  -> String { // why\n    /* block /* nested */ */ format!( \"a // b {x}\" )\n}\n";
        assert_eq!(norm(plain), norm(noisy));
    }

    #[test]
    fn strings_are_kept_as_written() {
        assert_ne!(norm("let s = \"a  b\";"), norm("let s = \"a b\";"));
        assert_ne!(norm("let s = r#\"x // y\"#;"), norm("let s = r#\"x // z\"#;"));
        assert_ne!(norm("let c = '\\n';"), norm("let c = '\\t';"));
        assert_eq!(norm("fn f<'a>(x: &'a str) -> &'a str { x } // c"), norm("fn f<'a>(x: &'a str) -> &'a str { x }"));
    }

    #[test]
    fn a_change_of_code_shows() {
        assert_ne!(norm("fn f() { emit(1) }"), norm("fn f() { emit(2) }"));
        assert_ne!(norm("let a = b c;"), norm("let a = bc;"));
    }

    #[test]
    fn tests_and_lints_do_not_show() {
        let production = "fn f() {}\nstruct S { a: u32, b: u32 }\nfn g() { let a = 1; }";
        let with_tests = "#![allow(dead_code)]\n#[allow(unused)]\nfn f() {}\n#[cfg(test)]\nmod tests { fn t() { assert!(true); } }\n#[cfg(test)]\nuse std::fmt;\nstruct S { a: u32,\n #[cfg(test)] pub t: Vec<u8>,\n b: u32 }\nfn g() { let a = 1;\n #[cfg(test)] if a == 1 { drop(a); }\n #[cfg(test)] a.store(1);\n}\n#[cfg(test)]\nmod more;\n";
        assert_eq!(norm(production), norm(with_tests));
        assert_ne!(norm(production), norm("fn f() {}\n#[cfg(not(test))]\nmod tests {}\nstruct S { a: u32, b: u32 }\nfn g() { let a = 1; }"));
    }

    #[test]
    fn an_if_with_an_else_is_skipped_whole() {
        assert_eq!(norm("fn g() { #[cfg(test)] if a { b } else { c } d(); }"), norm("fn g() { d(); }"));
    }

    /// What an edit does to the revision of a file: a comment, a reflow and a test do nothing, a change of code changes it.
    #[test]
    fn a_revision_follows_code_only() {
        let dir = std::env::temp_dir().join(format!("luma-srcrev-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("generator.rs");
        let of = |text: &str| {
            std::fs::write(&file, text).unwrap();
            revision(std::slice::from_ref(&file))
        };
        let base = of("fn emit() -> &'static str { \"@compute\" }\n");
        assert_eq!(base, of("/// Emits.\nfn emit() -> &'static str {\n    // the entry\n    \"@compute\"\n}\n#[cfg(test)]\nmod tests { fn t() {} }\n"));
        assert_ne!(base, of("fn emit() -> &'static str { \"@compute @workgroup_size(1)\" }\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
