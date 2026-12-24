# Flash

Find notes by meaning using a local MiniLM index and cosine ranking.

## Try it

Install stable Rust and run from the repository root.

```sh
ollama pull all-minilm
cargo run -- index ./notes
cargo run -- find "railway tickets"
```

Indexes the first 800 characters after leading whitespace in each visible UTF-8 .txt or .md file up to 1 MiB. No symlink traversal. Choose a dedicated notes directory. Non-UTF-8 notes emit a warning and are skipped. Search omits deleted paths and symlink replacements. Rebuild after edits to refresh embeddings and remove old paths from disk. The local .flash.json contains paths and embeddings. Keep it private. Searches embed only the query via local Ollama.

## Development

Run `cargo test` for regression checks and `cargo run -- --help` for this guide. MIT licensed.
