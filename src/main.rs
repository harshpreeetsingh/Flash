use anyhow::{Result, ensure};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" {
        println!("{}", include_str!("../README.md"));
        return Ok(());
    }
    run(&args)
}

use serde_json::{Value, json};
use std::{fs, time::Duration};
fn embed(s: &str) -> Result<Vec<f64>> {
    let v: Value = ureq::post("http://127.0.0.1:11434/api/embed")
        .timeout(Duration::from_secs(60))
        .send_json(json!({"model":"all-minilm","input":s}))?
        .into_json()?;
    let vec: Vec<f64> = serde_json::from_value(v["embeddings"][0].clone())?;
    cosine(&vec, &vec)?;
    Ok(vec)
}
fn cosine(a: &[f64], b: &[f64]) -> Result<f64> {
    ensure!(a.len() == b.len(), "rebuild the index");
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>();
    let norm = (dot(a, a) * dot(b, b)).sqrt();
    ensure!(norm > 0., "empty vector");
    Ok(dot(a, b) / norm)
}
fn run(a: &[String]) -> Result<()> {
    ensure!(a.len() == 2, "see --help");
    let file = ".flash.json";
    match a[0].as_str() {
        "index" => {
            let mut rows = Vec::new();
            ensure!(
                fs::symlink_metadata(&a[1])?.is_dir(),
                "choose a real directory"
            );
            for e in walkdir::WalkDir::new(&a[1]).into_iter().filter_entry(|e| {
                e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.')
            }) {
                let e = e?;
                let p = e.path();
                if !e.file_type().is_file()
                    || !matches!(p.extension().and_then(|x| x.to_str()), Some("md" | "txt"))
                    || e.metadata()?.len() > 1048576
                {
                    continue;
                }
                let s = fs::read_to_string(p)?;
                if s.trim().is_empty() {
                    continue;
                }
                rows.push((
                    p.canonicalize()?,
                    embed(&s.chars().take(800).collect::<String>())?,
                ));
            }
            ensure!(!rows.is_empty(), "no notes, preserving previous index");
            let mut tmp = tempfile::NamedTempFile::new_in(".")?;
            serde_json::to_writer(&mut tmp, &rows)?;
            tmp.persist(file)?;
            println!("{} notes indexed", rows.len())
        }
        "find" => {
            let rows: Vec<(String, Vec<f64>)> = serde_json::from_slice(&fs::read(file)?)?;
            ensure!(!a[1].trim().is_empty(), "empty search");
            let query = embed(&a[1])?;
            let mut hits = Vec::new();
            for (p, v) in rows {
                hits.push((cosine(&query, &v)?, p))
            }
            hits.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (score, p) in hits.iter().take(8) {
                println!("{score:.3}  {p:?}")
            }
        }
        _ => anyhow::bail!("see --help"),
    };
    Ok(())
}
#[test]
fn ranking() {
    assert_eq!(cosine(&[1., 0.], &[0., 1.]).unwrap(), 0.);
    assert!(cosine(&[0.], &[1.]).is_err());
    assert!(cosine(&[1.], &[]).is_err())
}
