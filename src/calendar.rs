//! The proleptic Gregorian calendar, shared by expressions and series.
//!
//! Howard Hinnant's O(1) `days_from_civil` / `civil_from_days` algorithms
//! (<https://howardhinnant.github.io/date_algorithms.html>), in `i64` so that
//! every `Date32` day count and year works without overflow.
//!
//! The constants of `civil_from_days` represent:
//!   - 719468 — days from 0000-03-01 to Unix epoch (1970-01-01) in the
//!     proleptic Gregorian calendar
//!   - 146097 — days in a 400-year Gregorian cycle (400 * 365 + 97 leap days)
//!   - 1460   — days in a 4-year cycle (4 * 365 + 1 leap day)
//!   - 36524  — days in a 100-year cycle (100 * 365 + 24 leap days)
//!   - 146096 — days in a 400-year cycle minus 1 (used in negative-era math)

/// Days since 1970-01-01 for a valid proleptic Gregorian date.
///
/// Uses a March-based year internally: January and February count as months
/// 13 and 14 of the previous year, so the leap day falls at the end of the
/// year.
pub(crate) fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The `(year, month, day)` of a day count since 1970-01-01; the inverse of
/// [`days_from_civil`].
///
/// Shifts the epoch so that 0000-03-01 is day 0, splits the count into a
/// 400-year era and a day of era, then reads year, month and day from it.
pub(crate) fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// The number of days in `month` (1-12) of `year`.
///
/// Any other month gives 31: callers validate the month first.
pub(crate) fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
            if leap { 29 } else { 28 }
        }
        _ => 31,
    }
}
