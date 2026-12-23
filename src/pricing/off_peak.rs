//! LiteLLM's `off_peak_pricing` block: lower rates a provider bills during
//! published hours of the day.
//!
//! LiteLLM publishes three shapes, all read here:
//!
//! - `"hours_utc": "14:00-00:00"`: one daily range, every day.
//! - `"windows": [{"hours_utc": [..], "weekdays": [1, 2, 3, 4, 5]}, ..]`:
//!   ranges per ISO weekday (Monday is 1).
//! - the same with `"weekday_timezone": "Asia/Shanghai"`: the hours are still
//!   UTC, but the weekday is the one on the calendar in that zone.
//!
//! The row's own rates are the peak rates, so anything this module cannot read
//! leaves the row at the price it already had.

use super::litellm::ModelPricing;
use chrono::{DateTime, Datelike, Duration, Timelike, Utc};
use serde::{Deserialize, Deserializer, Serialize};

const MINUTES_PER_DAY: u16 = 24 * 60;

/// Rates that replace the row's base rates inside `windows`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawOffPeakPricing", into = "RawOffPeakPricing")]
pub struct OffPeakPricing {
    input_cost_per_token: Option<f64>,
    output_cost_per_token: Option<f64>,
    cache_read_input_token_cost: Option<f64>,
    cache_creation_input_token_cost: Option<f64>,
    windows: Vec<Window>,
    weekday_zone: WeekdayZone,
}

#[derive(Debug, Clone, PartialEq)]
struct Window {
    /// Half-open minute-of-day ranges in UTC, with `start < end`.
    minutes_utc: Vec<(u16, u16)>,
    /// ISO weekdays, Monday is 1.
    weekdays: Vec<u8>,
}

/// The calendar `weekdays` is read on.
#[derive(Debug, Clone, Copy, PartialEq)]
enum WeekdayZone {
    Utc,
    /// China has had no daylight saving since 1991, so a fixed offset is exact.
    Shanghai,
}

impl OffPeakPricing {
    /// Whether the off-peak rates are in force at `timestamp_ms`.
    pub(crate) fn applies_at(&self, timestamp_ms: i64) -> bool {
        let Some(at) = DateTime::<Utc>::from_timestamp_millis(timestamp_ms) else {
            return false;
        };
        let minute = (at.hour() * 60 + at.minute()) as u16;
        let calendar = match self.weekday_zone {
            WeekdayZone::Utc => Some(at),
            WeekdayZone::Shanghai => at.checked_add_signed(Duration::hours(8)),
        };
        let Some(calendar) = calendar else {
            return false;
        };
        let weekday = calendar.weekday().number_from_monday() as u8;
        self.windows.iter().any(|window| {
            window.weekdays.contains(&weekday)
                && window
                    .minutes_utc
                    .iter()
                    .any(|(start, end)| (*start..*end).contains(&minute))
        })
    }

    /// `row` with its base rates replaced by the off-peak ones. A rate the
    /// block omits keeps the row's own value, and so do the long-context tiers:
    /// LiteLLM publishes no off-peak rate for them.
    pub(crate) fn applied_to(&self, row: &ModelPricing) -> ModelPricing {
        let mut priced = row.clone();
        priced.input_cost_per_token = self.input_cost_per_token.or(row.input_cost_per_token);
        priced.output_cost_per_token = self.output_cost_per_token.or(row.output_cost_per_token);
        priced.cache_read_input_token_cost = self
            .cache_read_input_token_cost
            .or(row.cache_read_input_token_cost);
        priced.cache_creation_input_token_cost = self
            .cache_creation_input_token_cost
            .or(row.cache_creation_input_token_cost);
        priced
    }
}

/// Read `off_peak_pricing`, treating a block this module cannot read as absent.
/// The whole LiteLLM table is one JSON document, so an error here would discard
/// every model's price over one row.
pub(crate) fn deserialize_lenient<'de, D>(
    deserializer: D,
) -> Result<Option<Box<OffPeakPricing>>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value
        .and_then(|value| serde_json::from_value(value).ok())
        .map(Box::new))
}

/// The block as LiteLLM spells it, which is also how the pricing cache stores it.
#[derive(Serialize, Deserialize)]
struct RawOffPeakPricing {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_cost_per_token: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_cost_per_token: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cache_read_input_token_cost: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cache_creation_input_token_cost: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hours_utc: Option<RawHours>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    windows: Option<Vec<RawWindow>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weekday_timezone: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct RawWindow {
    hours_utc: RawHours,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weekdays: Option<Vec<u8>>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum RawHours {
    One(String),
    Many(Vec<String>),
}

impl TryFrom<RawOffPeakPricing> for OffPeakPricing {
    type Error = String;

    fn try_from(raw: RawOffPeakPricing) -> Result<Self, Self::Error> {
        let rates = [
            raw.input_cost_per_token,
            raw.output_cost_per_token,
            raw.cache_read_input_token_cost,
            raw.cache_creation_input_token_cost,
        ];
        if rates
            .iter()
            .flatten()
            .any(|rate| !rate.is_finite() || *rate < 0.0)
        {
            return Err("off-peak rate must be finite and non-negative".into());
        }

        let weekday_zone = match raw.weekday_timezone.as_deref() {
            None | Some("UTC") => WeekdayZone::Utc,
            Some("Asia/Shanghai") => WeekdayZone::Shanghai,
            Some(other) => return Err(format!("unsupported weekday_timezone {other}")),
        };

        let raw_windows = match (raw.windows, raw.hours_utc) {
            (Some(windows), None) => windows,
            (None, Some(hours_utc)) => vec![RawWindow {
                hours_utc,
                weekdays: None,
            }],
            _ => return Err("expected exactly one of windows and hours_utc".into()),
        };
        let windows = raw_windows
            .into_iter()
            .map(Window::try_from)
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            input_cost_per_token: raw.input_cost_per_token,
            output_cost_per_token: raw.output_cost_per_token,
            cache_read_input_token_cost: raw.cache_read_input_token_cost,
            cache_creation_input_token_cost: raw.cache_creation_input_token_cost,
            windows,
            weekday_zone,
        })
    }
}

impl TryFrom<RawWindow> for Window {
    type Error = String;

    fn try_from(raw: RawWindow) -> Result<Self, Self::Error> {
        let weekdays = raw.weekdays.unwrap_or_else(|| (1..=7).collect());
        if weekdays.iter().any(|day| !(1..=7).contains(day)) {
            return Err("weekdays must be ISO weekdays 1-7".into());
        }
        let ranges = match raw.hours_utc {
            RawHours::One(range) => vec![range],
            RawHours::Many(ranges) => ranges,
        };
        let mut minutes_utc = Vec::with_capacity(ranges.len());
        for range in &ranges {
            let (start, end) = parse_range(range)?;
            minutes_utc.push((start, end));
        }
        Ok(Self {
            minutes_utc,
            weekdays,
        })
    }
}

/// `"HH:MM-HH:MM"` as minutes of the day. An end of `00:00` is midnight at the
/// end of the day, so `00:00-00:00` is the whole day. A range that runs past
/// midnight is refused: the block does not say which weekday its tail is on.
fn parse_range(range: &str) -> Result<(u16, u16), String> {
    let invalid = || format!("invalid hours_utc range {range}");
    let (start, end) = range.split_once('-').ok_or_else(invalid)?;
    let start = parse_clock(start).ok_or_else(invalid)?;
    let end = match parse_clock(end).ok_or_else(invalid)? {
        0 => MINUTES_PER_DAY,
        end => end,
    };
    if start >= end {
        return Err(invalid());
    }
    Ok((start, end))
}

fn parse_clock(clock: &str) -> Option<u16> {
    let (hour, minute) = clock.trim().split_once(':')?;
    let (hour, minute) = (hour.parse::<u16>().ok()?, minute.parse::<u16>().ok()?);
    (hour < 24 && minute < 60).then_some(hour * 60 + minute)
}

impl From<OffPeakPricing> for RawOffPeakPricing {
    fn from(block: OffPeakPricing) -> Self {
        let clock = |minute: u16| {
            let minute = minute % MINUTES_PER_DAY;
            format!("{:02}:{:02}", minute / 60, minute % 60)
        };
        Self {
            input_cost_per_token: block.input_cost_per_token,
            output_cost_per_token: block.output_cost_per_token,
            cache_read_input_token_cost: block.cache_read_input_token_cost,
            cache_creation_input_token_cost: block.cache_creation_input_token_cost,
            hours_utc: None,
            windows: Some(
                block
                    .windows
                    .into_iter()
                    .map(|window| RawWindow {
                        hours_utc: RawHours::Many(
                            window
                                .minutes_utc
                                .into_iter()
                                .map(|(start, end)| format!("{}-{}", clock(start), clock(end)))
                                .collect(),
                        ),
                        weekdays: Some(window.weekdays),
                    })
                    .collect(),
            ),
            weekday_timezone: match block.weekday_zone {
                WeekdayZone::Utc => None,
                WeekdayZone::Shanghai => Some("Asia/Shanghai".into()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn row(off_peak: serde_json::Value) -> ModelPricing {
        serde_json::from_value(json!({
            "input_cost_per_token": 3e-7,
            "output_cost_per_token": 1.2e-6,
            "cache_read_input_token_cost": 6e-9,
            "off_peak_pricing": off_peak,
        }))
        .unwrap()
    }

    fn deepseek_windows() -> serde_json::Value {
        json!([
            {"hours_utc": ["00:00-01:00", "04:00-06:00", "10:00-00:00"], "weekdays": [1, 2, 3, 4, 5]},
            {"hours_utc": "00:00-00:00", "weekdays": [6, 7]}
        ])
    }

    fn off_peak_at(row: &ModelPricing, rfc3339: &str) -> bool {
        let at = DateTime::parse_from_rfc3339(rfc3339).unwrap();
        row.off_peak_pricing
            .as_ref()
            .expect("block must parse")
            .applies_at(at.timestamp_millis())
    }

    #[test]
    fn weekday_windows_are_half_open_at_every_boundary() {
        let row = row(json!({"input_cost_per_token": 1.5e-7, "windows": deepseek_windows()}));
        // 2026-12-22 is a Tuesday.
        for (at, off_peak) in [
            ("2026-12-22T00:00:00Z", true),
            ("2026-12-22T00:59:59.999Z", true),
            ("2026-12-22T01:00:00Z", false),
            ("2026-12-22T03:59:59.999Z", false),
            ("2026-12-22T04:00:00Z", true),
            ("2026-12-22T05:59:59.999Z", true),
            ("2026-12-22T06:00:00Z", false),
            ("2026-12-22T09:59:59.999Z", false),
            ("2026-12-22T10:00:00Z", true),
            ("2026-12-22T23:59:59.999Z", true),
        ] {
            assert_eq!(off_peak_at(&row, at), off_peak, "{at}");
        }
    }

    #[test]
    fn weekend_is_off_peak_all_day() {
        let row = row(json!({"input_cost_per_token": 1.5e-7, "windows": deepseek_windows()}));
        for at in ["2026-12-19T02:00:00Z", "2026-12-20T08:00:00Z"] {
            assert!(off_peak_at(&row, at), "{at}");
        }
        // Friday and Monday around it are not.
        for at in ["2026-12-18T08:00:00Z", "2026-12-21T02:00:00Z"] {
            assert!(!off_peak_at(&row, at), "{at}");
        }
    }

    #[test]
    fn one_daily_range_applies_every_day() {
        let row = row(json!({"input_cost_per_token": 1.5e-7, "hours_utc": "14:00-00:00"}));
        for at in ["2026-12-19T14:00:00Z", "2026-12-22T23:59:00Z"] {
            assert!(off_peak_at(&row, at), "{at}");
        }
        for at in ["2026-12-19T13:59:59Z", "2026-12-22T00:00:00Z"] {
            assert!(!off_peak_at(&row, at), "{at}");
        }
    }

    #[test]
    fn weekday_timezone_moves_the_weekday_but_not_the_hours() {
        let windows = json!([{"hours_utc": "00:00-00:00", "weekdays": [6]}]);
        let utc = row(json!({"input_cost_per_token": 1.5e-7, "windows": windows}));
        let shanghai = row(json!({
            "input_cost_per_token": 1.5e-7,
            "windows": windows,
            "weekday_timezone": "Asia/Shanghai",
        }));
        // Friday 16:00 UTC is Saturday 00:00 in Shanghai.
        assert!(!off_peak_at(&utc, "2026-12-18T16:00:00Z"));
        assert!(off_peak_at(&shanghai, "2026-12-18T16:00:00Z"));
        assert!(!off_peak_at(&shanghai, "2026-12-18T15:59:59Z"));
        // Saturday 16:00 UTC is Sunday in Shanghai.
        assert!(off_peak_at(&utc, "2026-12-19T16:00:00Z"));
        assert!(!off_peak_at(&shanghai, "2026-12-19T16:00:00Z"));
    }

    #[test]
    fn a_timestamp_at_the_end_of_the_calendar_is_not_off_peak() {
        let row = row(json!({
            "input_cost_per_token": 1.5e-7,
            "hours_utc": "00:00-00:00",
            "weekday_timezone": "Asia/Shanghai",
        }));
        let block = row.off_peak_pricing.as_ref().unwrap();
        let last = DateTime::<Utc>::MAX_UTC;
        assert!(!block.applies_at(last.timestamp_millis()));
        assert!(block.applies_at((last - Duration::hours(9)).timestamp_millis()));
    }

    #[test]
    fn unreadable_block_keeps_the_row_at_its_published_rates() {
        for block in [
            json!("half price at night"),
            json!({"input_cost_per_token": 1.5e-7}),
            json!({"input_cost_per_token": 1.5e-7, "hours_utc": "25:00-00:00"}),
            json!({"input_cost_per_token": 1.5e-7, "hours_utc": "22:00-02:00"}),
            json!({"input_cost_per_token": -1.0, "hours_utc": "14:00-00:00"}),
            json!({"input_cost_per_token": 1.5e-7, "windows": [{"hours_utc": "14:00-00:00", "weekdays": [0]}]}),
            json!({"input_cost_per_token": 1.5e-7, "hours_utc": "14:00-00:00", "weekday_timezone": "Mars/Olympus"}),
        ] {
            let row = row(block.clone());
            assert_eq!(row.off_peak_pricing, None, "{block}");
            assert_eq!(row.input_cost_per_token, Some(3e-7), "{block}");
        }
    }

    #[test]
    fn omitted_rate_keeps_the_published_one() {
        let row = row(json!({"input_cost_per_token": 1.5e-7, "hours_utc": "14:00-00:00"}));
        let priced = row.off_peak_pricing.as_ref().unwrap().applied_to(&row);
        assert_eq!(priced.input_cost_per_token, Some(1.5e-7));
        assert_eq!(priced.output_cost_per_token, Some(1.2e-6));
        assert_eq!(priced.cache_read_input_token_cost, Some(6e-9));
    }

    #[test]
    fn block_survives_the_pricing_cache_round_trip() {
        for block in [
            json!({"input_cost_per_token": 1.5e-7, "hours_utc": "14:00-00:00"}),
            json!({
                "input_cost_per_token": 1.5e-7,
                "windows": deepseek_windows(),
                "weekday_timezone": "Asia/Shanghai",
            }),
        ] {
            let row = row(block);
            let cached: ModelPricing =
                serde_json::from_str(&serde_json::to_string(&row).unwrap()).unwrap();
            assert!(row.off_peak_pricing.is_some());
            assert_eq!(cached.off_peak_pricing, row.off_peak_pricing);
        }
    }
}
