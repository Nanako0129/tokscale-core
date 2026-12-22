use super::cache;
use super::off_peak::{self, OffPeakPricing};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

const CACHE_FILENAME: &str = "pricing-litellm.json";
const PRICING_URL: &str =
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";
const MAX_RETRIES: u32 = 3;
const INITIAL_BACKOFF_MS: u64 = 200;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelPricing {
    pub input_cost_per_token: Option<f64>,
    pub input_cost_per_token_above_100k_tokens: Option<f64>,
    pub input_cost_per_token_above_128k_tokens: Option<f64>,
    pub input_cost_per_token_above_200k_tokens: Option<f64>,
    pub input_cost_per_token_above_256k_tokens: Option<f64>,
    pub input_cost_per_token_above_272k_tokens: Option<f64>,
    pub output_cost_per_token: Option<f64>,
    pub output_cost_per_token_above_100k_tokens: Option<f64>,
    pub output_cost_per_token_above_128k_tokens: Option<f64>,
    pub output_cost_per_token_above_200k_tokens: Option<f64>,
    pub output_cost_per_token_above_256k_tokens: Option<f64>,
    pub output_cost_per_token_above_272k_tokens: Option<f64>,
    pub cache_creation_input_token_cost: Option<f64>,
    pub cache_creation_input_token_cost_above_100k_tokens: Option<f64>,
    pub cache_creation_input_token_cost_above_200k_tokens: Option<f64>,
    pub cache_read_input_token_cost: Option<f64>,
    pub cache_read_input_token_cost_above_100k_tokens: Option<f64>,
    pub cache_read_input_token_cost_above_200k_tokens: Option<f64>,
    pub cache_read_input_token_cost_above_272k_tokens: Option<f64>,
    /// When present, the base rates above are the peak rates.
    #[serde(
        default,
        deserialize_with = "off_peak::deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub off_peak_pricing: Option<Box<OffPeakPricing>>,
    /// Who sells the row. LiteLLM files a model vendor's own row under the bare
    /// model id, so this is the only thing that says which provider it is.
    pub litellm_provider: Option<String>,
}

pub type PricingDataset = HashMap<String, ModelPricing>;

pub fn load_cached() -> Option<PricingDataset> {
    cache::load_cache(CACHE_FILENAME)
}

pub fn load_cached_any_age() -> Option<PricingDataset> {
    cache::load_cache_any_age(CACHE_FILENAME)
}

pub(crate) fn load_cached_any_age_from_dir(cache_dir: &Path) -> Option<PricingDataset> {
    cache::load_cache_any_age_from_dir(cache_dir, CACHE_FILENAME)
}

/// Unix-seconds time the LiteLLM pricing cache was last fetched, if present.
pub fn cached_at() -> Option<u64> {
    cache::cache_timestamp(CACHE_FILENAME)
}

/// Whether a cached table was written by a build that keeps the fields pricing
/// reads now. An older build drops them on save, so its file still looks fresh
/// while it can no longer price the rows that need them. LiteLLM names a
/// `litellm_provider` on nearly every row, so its total absence is that case.
fn keeps_current_fields(data: &PricingDataset) -> bool {
    data.values().any(|row| row.litellm_provider.is_some())
}

pub async fn fetch() -> Result<PricingDataset, reqwest::Error> {
    fetch_from(PRICING_URL).await
}

/// The fresh cache when it is current, otherwise a download. A fresh cache from
/// an older build is still served if the download fails, so an offline start
/// keeps the prices it had.
async fn fetch_from(url: &str) -> Result<PricingDataset, reqwest::Error> {
    match load_cached() {
        Some(cached) if keeps_current_fields(&cached) => Ok(cached),
        Some(cached) => Ok(download(url).await.unwrap_or(cached)),
        None => download(url).await,
    }
}

async fn download(url: &str) -> Result<PricingDataset, reqwest::Error> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;

    let mut last_error: Option<reqwest::Error> = None;

    for attempt in 0..MAX_RETRIES {
        match client.get(url).send().await {
            Ok(response) => {
                let status = response.status();

                if status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    eprintln!(
                        "[tokscale] LiteLLM HTTP {} (attempt {}/{})",
                        status,
                        attempt + 1,
                        MAX_RETRIES
                    );
                    let _ = response.bytes().await;
                    if attempt < MAX_RETRIES - 1 {
                        tokio::time::sleep(std::time::Duration::from_millis(
                            INITIAL_BACKOFF_MS * (1 << attempt),
                        ))
                        .await;
                    }
                    continue;
                }

                if !status.is_success() {
                    eprintln!("[tokscale] LiteLLM HTTP {}", status);
                    return Err(response.error_for_status().unwrap_err());
                }

                match response.json::<PricingDataset>().await {
                    Ok(data) => {
                        if let Err(e) = cache::save_cache(CACHE_FILENAME, &data) {
                            eprintln!(
                                "[tokscale] Warning: Failed to cache LiteLLM pricing at {}: {}",
                                cache::get_cache_path(CACHE_FILENAME).display(),
                                e
                            );
                        }
                        return Ok(data);
                    }
                    Err(e) => {
                        eprintln!("[tokscale] LiteLLM JSON parse failed: {}", e);
                        return Err(e);
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "[tokscale] LiteLLM network error (attempt {}/{}): {}",
                    attempt + 1,
                    MAX_RETRIES,
                    e
                );
                last_error = Some(e);
                if attempt < MAX_RETRIES - 1 {
                    tokio::time::sleep(std::time::Duration::from_millis(
                        INITIAL_BACKOFF_MS * (1 << attempt),
                    ))
                    .await;
                }
            }
        }
    }

    Err(last_error.expect("should have error after retries"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deserialize_model_pricing_with_above_200k_fields() {
        let pricing: ModelPricing = serde_json::from_str(
            r#"{
                "input_cost_per_token": 0.0000015,
                "input_cost_per_token_above_200k_tokens": 0.000003,
                "output_cost_per_token": 0.0000075,
                "output_cost_per_token_above_200k_tokens": 0.000015,
                "cache_creation_input_token_cost": 0.000001875,
                "cache_creation_input_token_cost_above_200k_tokens": 0.00000375,
                "cache_read_input_token_cost": 0.00000015,
                "cache_read_input_token_cost_above_200k_tokens": 0.0000003
            }"#,
        )
        .unwrap();

        assert_eq!(pricing.input_cost_per_token, Some(0.0000015));
        assert_eq!(
            pricing.input_cost_per_token_above_200k_tokens,
            Some(0.000003)
        );
        assert_eq!(pricing.output_cost_per_token, Some(0.0000075));
        assert_eq!(
            pricing.output_cost_per_token_above_200k_tokens,
            Some(0.000015)
        );
        assert_eq!(pricing.cache_creation_input_token_cost, Some(0.000001875));
        assert_eq!(
            pricing.cache_creation_input_token_cost_above_200k_tokens,
            Some(0.00000375)
        );
        assert_eq!(pricing.cache_read_input_token_cost, Some(0.00000015));
        assert_eq!(
            pricing.cache_read_input_token_cost_above_200k_tokens,
            Some(0.0000003)
        );
    }

    #[test]
    fn test_deserialize_model_pricing_without_above_200k_fields() {
        let pricing: ModelPricing = serde_json::from_str(
            r#"{
                "input_cost_per_token": 0.00000125,
                "output_cost_per_token": 0.00001,
                "cache_creation_input_token_cost": 0.00000125,
                "cache_read_input_token_cost": 0.000000125
            }"#,
        )
        .unwrap();

        assert_eq!(pricing.input_cost_per_token, Some(0.00000125));
        assert_eq!(pricing.input_cost_per_token_above_200k_tokens, None);
        assert_eq!(pricing.output_cost_per_token, Some(0.00001));
        assert_eq!(pricing.output_cost_per_token_above_200k_tokens, None);
        assert_eq!(pricing.cache_creation_input_token_cost, Some(0.00000125));
        assert_eq!(
            pricing.cache_creation_input_token_cost_above_200k_tokens,
            None
        );
        assert_eq!(pricing.cache_read_input_token_cost, Some(0.000000125));
        assert_eq!(pricing.cache_read_input_token_cost_above_200k_tokens, None);
    }

    #[test]
    fn test_deserialize_model_pricing_with_above_272k_fields() {
        let pricing: ModelPricing = serde_json::from_str(
            r#"{
                "input_cost_per_token": 0.000005,
                "input_cost_per_token_above_272k_tokens": 0.000010,
                "output_cost_per_token": 0.000030,
                "output_cost_per_token_above_272k_tokens": 0.000045,
                "cache_read_input_token_cost": 0.0000005,
                "cache_read_input_token_cost_above_272k_tokens": 0.000001
            }"#,
        )
        .unwrap();

        assert_eq!(pricing.input_cost_per_token, Some(0.000005));
        assert_eq!(
            pricing.input_cost_per_token_above_272k_tokens,
            Some(0.000010)
        );
        assert_eq!(pricing.output_cost_per_token, Some(0.000030));
        assert_eq!(
            pricing.output_cost_per_token_above_272k_tokens,
            Some(0.000045)
        );
        assert_eq!(pricing.cache_read_input_token_cost, Some(0.0000005));
        assert_eq!(
            pricing.cache_read_input_token_cost_above_272k_tokens,
            Some(0.000001)
        );
    }

    #[test]
    fn deserializes_the_above_100k_card_and_the_seller() {
        let pricing: ModelPricing = serde_json::from_str(
            r#"{
                "input_cost_per_token": 0.0000001,
                "input_cost_per_token_above_100k_tokens": 0.0000005,
                "output_cost_per_token_above_100k_tokens": 0.0000025,
                "cache_creation_input_token_cost_above_100k_tokens": 0.000000625,
                "cache_read_input_token_cost_above_100k_tokens": 0.00000005,
                "litellm_provider": "anthropic"
            }"#,
        )
        .unwrap();

        assert_eq!(pricing.input_cost_per_token_above_100k_tokens, Some(5e-7));
        assert_eq!(
            pricing.output_cost_per_token_above_100k_tokens,
            Some(2.5e-6)
        );
        assert_eq!(
            pricing.cache_creation_input_token_cost_above_100k_tokens,
            Some(6.25e-7)
        );
        assert_eq!(
            pricing.cache_read_input_token_cost_above_100k_tokens,
            Some(5e-8)
        );
        assert_eq!(pricing.litellm_provider.as_deref(), Some("anthropic"));
    }

    struct ConfigDir {
        previous: Option<std::ffi::OsString>,
        _dir: tempfile::TempDir,
    }

    impl ConfigDir {
        fn new() -> Self {
            let dir = tempfile::TempDir::new().unwrap();
            let previous = std::env::var_os("TOKSCALE_CONFIG_DIR");
            unsafe { std::env::set_var("TOKSCALE_CONFIG_DIR", dir.path()) };
            Self {
                previous,
                _dir: dir,
            }
        }
    }

    impl Drop for ConfigDir {
        fn drop(&mut self) {
            unsafe {
                match self.previous.take() {
                    Some(value) => std::env::set_var("TOKSCALE_CONFIG_DIR", value),
                    None => std::env::remove_var("TOKSCALE_CONFIG_DIR"),
                }
            }
        }
    }

    fn table(rate: f64, seller: Option<&str>) -> PricingDataset {
        HashMap::from([(
            "m".to_string(),
            ModelPricing {
                input_cost_per_token: Some(rate),
                litellm_provider: seller.map(str::to_string),
                ..Default::default()
            },
        )])
    }

    /// Answers one request with `body`, and reports whether one arrived.
    fn serve_once(body: &'static str) -> (String, std::sync::mpsc::Receiver<()>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/prices.json", listener.local_addr().unwrap());
        let (arrived, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 4096]);
            let _ = arrived.send(());
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        });
        (url, receiver)
    }

    const DOWNLOADED: &str = r#"{"m":{"input_cost_per_token":2.0,"litellm_provider":"anthropic"}}"#;

    #[tokio::test]
    #[serial_test::serial]
    async fn a_fresh_cache_from_an_older_build_is_downloaded_again() {
        let _config = ConfigDir::new();
        cache::save_cache(CACHE_FILENAME, &table(1.0, None)).unwrap();
        let (url, _) = serve_once(DOWNLOADED);

        let data = fetch_from(&url).await.unwrap();

        assert_eq!(data["m"].input_cost_per_token, Some(2.0));
        let saved = load_cached().unwrap();
        assert_eq!(saved["m"].litellm_provider.as_deref(), Some("anthropic"));
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_current_fresh_cache_is_served_without_a_request() {
        let _config = ConfigDir::new();
        cache::save_cache(CACHE_FILENAME, &table(1.0, Some("anthropic"))).unwrap();
        let (url, arrived) = serve_once(DOWNLOADED);

        let data = fetch_from(&url).await.unwrap();

        assert_eq!(data["m"].input_cost_per_token, Some(1.0));
        assert!(arrived.try_recv().is_err(), "no request was expected");
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn an_older_cache_is_still_served_when_the_download_fails() {
        let _config = ConfigDir::new();
        cache::save_cache(CACHE_FILENAME, &table(1.0, None)).unwrap();
        // Nothing listens here: the listener is dropped with its port.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();

        let data = fetch_from(&format!("http://127.0.0.1:{port}/"))
            .await
            .unwrap();

        assert_eq!(data["m"].input_cost_per_token, Some(1.0));
    }
}
