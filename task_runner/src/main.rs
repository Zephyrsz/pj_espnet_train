use std::env;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

mod schedule;

const USAGE: &str = "Usage: tts-runner [--root TASK_ROOT --recipe RECIPE_DIR] ACTION [RECIPE_OPTIONS...]\n       tts-runner [zh|jp] ACTION [RECIPE_OPTIONS...]\n\nActions: check, prepare, stats, run, status, sample, package\nLanguage tasks also include: plan, launch (zh also supports audit)";
const TASK_WHEEL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tts_task.whl"));

fn directory(
    args: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    if args.next().as_deref() != Some(OsStr::new(flag)) {
        return Err(format!("expected {flag}\n{USAGE}").into());
    }
    let path = PathBuf::from(
        args.next()
            .ok_or_else(|| format!("missing path for {flag}"))?,
    );
    path.canonicalize()
        .map_err(|error| format!("{flag} {}: {error}", path.display()).into())
}

fn run(args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let mut args = args.peekable();
    let language = args.next_if(|arg| arg == "zh" || arg == "jp");
    let language = language.as_deref().and_then(OsStr::to_str);
    if language.is_some() {
        let action = args.peek().ok_or(USAGE)?;
        if action == "plan" || action == "run" || action == "launch" {
            let rest: Vec<_> = args.collect();
            let plan = schedule::plan(&rest[1..])?;
            if rest[0] == "plan" {
                println!("{plan}");
                return Ok(());
            }
            return launch(rest.into_iter(), language, Some(&plan));
        }
    }
    launch(args, language, None)
}

fn launch(
    args: impl Iterator<Item = OsString>,
    language: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let mut args = args.peekable();
    let bundled = args.peek().is_none_or(|arg| arg != "--root");
    if language.is_some() && !bundled {
        return Err("Language tasks use their deployed Python runtime".into());
    }
    let (root, recipe, python) = if bundled {
        let executable = env::current_exe()?.canonicalize()?;
        let root = executable.parent().ok_or("missing package directory")?;
        (
            root.to_owned(),
            None,
            root.join(
                if language == Some("jp")
                    || (language == Some("zh") && !root.join("runtime").exists())
                {
                    ".venv/bin/python"
                } else {
                    "runtime/bin/python3.12"
                },
            ),
        )
    } else {
        let root = directory(&mut args, "--root")?;
        let recipe = directory(&mut args, "--recipe")?.join("pipeline.py");
        let python = root.join(".venv/bin/python");
        (root, Some(recipe), python)
    };
    let action = args.next().ok_or(USAGE)?;
    // The bundled recipe retains its original action and frozen file hashes.
    let recipe_action = if action == "run" {
        OsStr::new("train")
    } else {
        &action
    };
    if !python.is_file() {
        return Err(format!("missing file: {}", python.display()).into());
    }

    let threads = env::var_os("OMP_NUM_THREADS")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "2".into());
    let mut command = Command::new(&python);
    if let Some(recipe) = recipe {
        if !recipe.is_file() {
            return Err(format!("missing file: {}", recipe.display()).into());
        }
        command.arg(recipe);
    } else {
        command.args([
            "-P",
            "-m",
            match language {
                Some("zh") => "tts_task.zh",
                Some("jp") => "tts_task.jp",
                _ => "tts_task",
            },
        ]);
    }
    command.arg(recipe_action);
    if bundled && python == root.join(".venv/bin/python") {
        // The two isolated GPU server environments share physical GPU 5.
        command
            .env(
                "CUDA_VISIBLE_DEVICES",
                "GPU-301ba0b7-1618-15dd-b663-d8c439a84f12",
            )
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONSAFEPATH", "1")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME");
    } else if bundled {
        let runtime = root.join("runtime");
        let mut paths = vec![runtime.join("bin")];
        paths.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
        command
            .arg("--source")
            .arg(if language == Some("zh") {
                PathBuf::from("/app/jp_tts_tr/ds/liufei")
            } else {
                root.join("input/jingshanghe")
            })
            .env("PYTHONHOME", &runtime)
            .env("LD_LIBRARY_PATH", runtime.join("lib"))
            .env("PATH", env::join_paths(paths)?)
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONSAFEPATH", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env_remove("PYTHONPATH");
    }
    if language == Some("zh") {
        // The Mandarin frontend reads its polyphone model and tokenizer from
        // the task directory and must not wait on the network during a run.
        if env::var_os("G2PW_MODEL_DIR").is_none() {
            command.env("G2PW_MODEL_DIR", root.join("cache/g2pw/G2PWModel"));
        }
        if env::var_os("HF_HUB_OFFLINE").is_none() {
            command.env("HF_HUB_OFFLINE", "1");
        }
    }
    if let Some(schedule) = schedule {
        command.env("TTS_TASK_EPOCH_PLAN", schedule);
    } else if language.is_some() {
        command.env_remove("TTS_TASK_EPOCH_PLAN");
    }
    let error = command
        .args(args)
        .arg("--root")
        .arg(&root)
        .env("JP_TTS_ROOT", &root)
        .env("HF_HOME", root.join("cache/huggingface"))
        .env("NLTK_DATA", root.join("cache/nltk_data"))
        .env("OMP_NUM_THREADS", threads)
        .env("PYTHONUNBUFFERED", "1")
        .exec();
    Err(format!("cannot execute {}: {error}", python.display()).into())
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    match args.peek().and_then(|arg| arg.to_str()) {
        None | Some("-h" | "--help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some("--version") => {
            println!("tts-runner {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("--print-task-wheel") => {
            if TASK_WHEEL.is_empty() {
                eprintln!("tts-runner: no task wheel embedded; build with TTS_TASK_WHEEL");
                return ExitCode::FAILURE;
            }
            return match io::stdout().lock().write_all(TASK_WHEEL) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("tts-runner: cannot write task wheel: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        _ => {}
    }
    if let Err(error) = run(args) {
        eprintln!("tts-runner: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
