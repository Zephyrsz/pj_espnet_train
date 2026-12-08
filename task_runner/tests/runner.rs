use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn chinese_plan_reaches_1200_and_stops_at_review_epochs() {
    let result = Command::new(env!("CARGO_BIN_EXE_tts-runner"))
        .args(["zh", "plan"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{:?}", result);
    let plan = String::from_utf8(result.stdout).unwrap();
    let ends: Vec<u32> = plan
        .trim()
        .split(',')
        .map(|end| end.parse().unwrap())
        .collect();
    assert_eq!(ends.last(), Some(&1200));
    assert!(ends.contains(&50) && ends.contains(&1000));
    assert!(ends
        .windows(2)
        .all(|pair| (1..=10).contains(&(pair[1] - pair[0]))));
    assert!(!Command::new(env!("CARGO_BIN_EXE_tts-runner"))
        .args(["zh", "plan", "--until-epoch", "1201"])
        .output()
        .unwrap()
        .status
        .success());
}

#[test]
fn runs_the_legacy_recipe_with_its_environment_and_exit_status() {
    let temp = std::env::temp_dir().join(format!("tts-runner-test-{}", std::process::id()));
    let root = temp.join("task root");
    let recipe = temp.join("recipe with spaces");
    let python = root.join(".venv/bin/python");
    fs::create_dir_all(python.parent().unwrap()).unwrap();
    fs::create_dir_all(&recipe).unwrap();
    fs::write(recipe.join("pipeline.py"), "").unwrap();
    fs::write(
        &python,
        "#!/bin/sh\nprintf '%s\\n' \"$JP_TTS_ROOT\" \"$HF_HOME\" \"$NLTK_DATA\" \"$OMP_NUM_THREADS\" \"$@\"\nexit 23\n",
    )
    .unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_tts-runner"))
        .args(["--root"])
        .arg(&root)
        .arg("--recipe")
        .arg(&recipe)
        .args(["run", "--name", "jingshanghe_fixture"])
        .env("OMP_NUM_THREADS", "3")
        .output();
    let root = root.canonicalize().unwrap();
    let recipe = recipe.canonicalize().unwrap();
    fs::remove_dir_all(temp).unwrap();
    let result = result.unwrap();

    assert_eq!(result.status.code(), Some(23));
    let expected = format!(
        "{root}\n{root}/cache/huggingface\n{root}/cache/nltk_data\n3\n{recipe}/pipeline.py\ntrain\n--name\njingshanghe_fixture\n--root\n{root}\n",
        root = root.display(),
        recipe = recipe.display(),
    );
    assert_eq!(String::from_utf8(result.stdout).unwrap(), expected);
}

#[test]
fn locates_the_bundled_runtime_and_calls_the_installed_module() {
    let temp = std::env::temp_dir().join(format!("tts-runner-bundle-test-{}", std::process::id()));
    let root = temp.join("relocated");
    let python = root.join("runtime/bin/python3.12");
    fs::create_dir_all(python.parent().unwrap()).unwrap();
    fs::write(
        &python,
        "#!/bin/sh\nprintf '%s\\n' \"$PYTHONHOME\" \"$PYTHONPATH\" \"$@\"\n",
    )
    .unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
    let binary = root.join("tts-runner");
    fs::copy(env!("CARGO_BIN_EXE_tts-runner"), &binary).unwrap();
    let result = Command::new(binary)
        .arg("prepare")
        .env("PYTHONPATH", "/foreign")
        .current_dir(&temp)
        .output();
    let root = root.canonicalize().unwrap();
    fs::remove_dir_all(temp).unwrap();
    let result = result.unwrap();
    assert!(result.status.success(), "{:?}", result);
    assert_eq!(
        String::from_utf8(result.stdout).unwrap(),
        format!("{root}/runtime\n\n-P\n-m\ntts_task\nprepare\n--source\n{root}/input/jingshanghe\n--root\n{root}\n", root=root.display())
    );
}

#[test]
fn mandarin_task_gets_its_frontend_model_and_stays_offline() {
    let temp = std::env::temp_dir().join(format!("tts-runner-zh-test-{}", std::process::id()));
    let root = temp.join("relocated");
    let python = root.join("runtime/bin/python3.12");
    fs::create_dir_all(python.parent().unwrap()).unwrap();
    fs::write(
        &python,
        "#!/bin/sh\nprintf '%s\\n' \"$G2PW_MODEL_DIR\" \"$HF_HUB_OFFLINE\" \"$@\"\n",
    )
    .unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
    let binary = root.join("tts-runner");
    fs::copy(env!("CARGO_BIN_EXE_tts-runner"), &binary).unwrap();
    let run = |model: Option<&str>| {
        let mut command = Command::new(&binary);
        command
            .args(["zh", "status"])
            .env_remove("G2PW_MODEL_DIR")
            .env_remove("HF_HUB_OFFLINE");
        if let Some(model) = model {
            command
                .env("G2PW_MODEL_DIR", model)
                .env("HF_HUB_OFFLINE", "0");
        }
        String::from_utf8(command.output().unwrap().stdout).unwrap()
    };
    let default = run(None);
    let chosen = run(Some("/models/g2pw"));
    let root = root.canonicalize().unwrap();
    fs::remove_dir_all(temp).unwrap();
    let arguments = format!(
        "-P\n-m\ntts_task.zh\nstatus\n--source\n/app/jp_tts_tr/ds/liufei\n--root\n{root}\n",
        root = root.display()
    );
    assert_eq!(
        default,
        format!(
            "{root}/cache/g2pw/G2PWModel\n1\n{arguments}",
            root = root.display()
        )
    );
    // An operator's own model location and network policy are kept.
    assert_eq!(chosen, format!("/models/g2pw\n0\n{arguments}"));
}
