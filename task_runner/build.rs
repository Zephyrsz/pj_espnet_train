use std::{env, fs, path::PathBuf};

fn main() -> std::io::Result<()> {
    println!("cargo:rerun-if-env-changed=TTS_TASK_WHEEL");
    let destination = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("tts_task.whl");
    if let Some(wheel) = env::var_os("TTS_TASK_WHEEL") {
        let wheel = PathBuf::from(wheel);
        println!("cargo:rerun-if-changed={}", wheel.display());
        fs::copy(wheel, destination)?;
    } else {
        fs::write(destination, b"")?;
    }
    Ok(())
}
