use std::io::{self, Write};
use std::time::Duration;

use futures_util::StreamExt;
use serde::Deserialize;

use crate::error::{BluekeeError, Result};
use crate::tokenizer::ChatMessage;

#[derive(Clone)]
pub struct ApiClient {
    base_url: String,
    http: reqwest::Client,
}

#[derive(Debug, Deserialize)]
pub struct PsModelEntry {
    pub name: String,
    pub size: u64,
    pub digest: String,
    pub context_length: usize,
    pub expires_at: String,
    #[serde(default)]
    pub mode: String,
}

#[derive(Debug, Deserialize)]
struct PsResp {
    models: Vec<PsModelEntry>,
}

impl ApiClient {
    pub fn new(base_url: String) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(500))
            .build()
            .unwrap_or_default();
        Self { base_url, http }
    }

    /// Returns true if a Bluekee-compatible server responds at base_url.
    pub async fn is_server_up(&self) -> bool {
        let url = format!("{}/api/version", self.base_url);
        let Ok(resp) = self
            .http
            .get(url)
            .timeout(Duration::from_millis(500))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        // Only treat the server as Bluekee if root says "Bluekee is running"
        // so we don't accidentally hit an old Ollama snap on port 11434.
        let Ok(root_resp) = self
            .http
            .get(format!("{}/", self.base_url))
            .timeout(Duration::from_millis(500))
            .send()
            .await
        else {
            return false;
        };
        root_resp
            .text()
            .await
            .is_ok_and(|t| t.contains("Bluekee"))
    }

    pub async fn ps(&self) -> Result<Vec<PsModelEntry>> {
        let url = format!("{}/api/ps", self.base_url);
        let resp = self.http.get(&url).send().await?;
        if !resp.status().is_success() {
            return Err(BluekeeError::Other(anyhow::anyhow!(
                "GET /api/ps failed ({}): {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            )));
        }
        let body: PsResp = resp.json().await?;
        Ok(body.models)
    }

    pub async fn stop(&self, model: &str) -> Result<bool> {
        let url = format!("{}/api/generate", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&serde_json::json!({
                "model": model,
                "keep_alive": 0,
                "prompt": ""
            }))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(BluekeeError::Other(anyhow::anyhow!(
                "stop failed ({}): {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            )));
        }
        Ok(true)
    }

    pub async fn stream_generate(
        &self,
        model: &str,
        prompt: &str,
        system: Option<&str>,
        temperature: Option<f64>,
        max_tokens: Option<usize>,
        num_ctx: Option<usize>,
    ) -> Result<String> {
        let mut options = serde_json::Map::new();
        if let Some(t) = temperature {
            options.insert("temperature".into(), t.into());
        }
        if let Some(n) = max_tokens {
            options.insert("num_predict".into(), (n as u64).into());
        }
        if let Some(c) = num_ctx {
            options.insert("num_ctx".into(), (c as u64).into());
        }

        let mut payload = serde_json::json!({
            "model": model,
            "prompt": prompt,
            "stream": true,
            "options": options,
        });
        if let Some(sys) = system {
            payload["system"] = serde_json::Value::String(sys.to_string());
        }

        let url = format!("{}/api/generate", self.base_url);
        let resp = self.http.post(&url).json(&payload).send().await?;
        if !resp.status().is_success() {
            return Err(BluekeeError::Other(anyhow::anyhow!(
                "{}",
                resp.text().await.unwrap_or_default()
            )));
        }

        let mut out = String::new();
        let mut buf = String::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                if line.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(&line)?;
                if let Some(err) = val.get("error").and_then(|e| e.as_str()) {
                    return Err(BluekeeError::Inference(err.to_string()));
                }
                if let Some(tok) = val.get("response").and_then(|r| r.as_str()) {
                    print!("{tok}");
                    let _ = io::stdout().flush();
                    out.push_str(tok);
                }
                if val.get("done").and_then(|d| d.as_bool()).unwrap_or(false) {
                    println!();
                    return Ok(out);
                }
            }
        }
        println!();
        Ok(out)
    }

    pub async fn stream_chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        temperature: Option<f64>,
        max_tokens: Option<usize>,
        num_ctx: Option<usize>,
    ) -> Result<String> {
        let mut options = serde_json::Map::new();
        if let Some(t) = temperature {
            options.insert("temperature".into(), t.into());
        }
        if let Some(n) = max_tokens {
            options.insert("num_predict".into(), (n as u64).into());
        }
        if let Some(c) = num_ctx {
            options.insert("num_ctx".into(), (c as u64).into());
        }

        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();

        let payload = serde_json::json!({
            "model": model,
            "messages": msgs,
            "stream": true,
            "options": options,
        });

        let url = format!("{}/api/chat", self.base_url);
        let resp = self.http.post(&url).json(&payload).send().await?;
        if !resp.status().is_success() {
            return Err(BluekeeError::Other(anyhow::anyhow!(
                "{}",
                resp.text().await.unwrap_or_default()
            )));
        }

        let mut out = String::new();
        let mut buf = String::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                if line.is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(&line)?;
                if let Some(err) = val.get("error").and_then(|e| e.as_str()) {
                    return Err(BluekeeError::Inference(err.to_string()));
                }
                if let Some(tok) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                {
                    print!("{tok}");
                    let _ = io::stdout().flush();
                    out.push_str(tok);
                }
                if val.get("done").and_then(|d| d.as_bool()).unwrap_or(false) {
                    println!();
                    return Ok(out);
                }
            }
        }
        println!();
        Ok(out)
    }
}
