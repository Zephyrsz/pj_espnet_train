use std::ffi::{OsStr, OsString};

pub const MAX_EPOCH: u32 = 1200;
const SNAPSHOT_EPOCHS: [u32; 13] = [
    1, 2, 10, 20, 50, 100, 200, 300, 400, 600, 800, 1000, MAX_EPOCH,
];

pub fn plan(args: &[OsString]) -> Result<String, String> {
    let mut target = MAX_EPOCH;
    let mut chunk = 10;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let (option, inline) = arg
            .to_str()
            .and_then(|arg| arg.split_once('='))
            .map_or((arg.as_os_str(), None), |(option, value)| {
                (OsStr::new(option), Some(OsStr::new(value)))
            });
        let destination = match option.to_str() {
            Some("--until-epoch") => &mut target,
            Some("--chunk-epochs") => &mut chunk,
            _ => continue,
        };
        *destination = inline
            .or_else(|| args.next().map(OsString::as_os_str))
            .and_then(OsStr::to_str)
            .and_then(|value| value.parse().ok())
            .filter(|&value| value > 0)
            .ok_or_else(|| format!("{} expects a positive integer", option.to_string_lossy()))?;
    }
    if target > MAX_EPOCH {
        return Err(format!("--until-epoch cannot exceed {MAX_EPOCH}"));
    }
    let mut current = 0u32;
    let mut ends = Vec::new();
    for milestone in SNAPSHOT_EPOCHS
        .into_iter()
        .filter(|&epoch| epoch < target)
        .chain([target])
    {
        while current < milestone {
            current = current.saturating_add(chunk).min(milestone);
            ends.push(current.to_string());
        }
    }
    Ok(ends.join(","))
}
