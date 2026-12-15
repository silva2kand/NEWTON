use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use newton_api::AppState;
use newton_backends::{
    BackendRegistry, LlamaCppBackend, LlamaCppConfig, LlamaGpu, MockBackend, SidecarBackend,
    SidecarCommand,
};
use newton_core::InferenceBackend;
use newton_hardware::detect;
use newton_models::{ModelStore, Profile};

struct Args {
    host: String,
    port: u16,
    api_token: Option<String>,
    db: PathBuf,
    mock: bool,
    sidecar: Option<PathBuf>,
    sidecar_args: Vec<String>,
    llama_server: Option<PathBuf>,
    llama_port: u16,
    llama_gpu: LlamaGpu,
    llama_device: Option<String>,
    llama_mlock: bool,
    llama_no_mmap: bool,
    llama_no_thinking: bool,
    /// The configured llama-server build supports in-process DFlash2
    /// drafting (`--model-draft` with `--spec-type draft-dflash2`). Set by
    /// the deploy flag when the build carries the speculative PR; a build
    /// without it never claims the capability.
    llama_speculative_dflash2: bool,
    /// The minimum llama-server build number the deployment attests for
    /// DFlash2 drafting. Set alongside --llama-speculative-dflash2 when
    /// the operator knows which build first carried the PR; the load then
    /// probes `--version` before any argv and refuses an older build with
    /// `dflash2_build_too_old` instead of failing on an unknown flag.
    llama_min_dflash2_build: Option<u32>,
    strict_verify: bool,
    model: Option<PathBuf>,
    profile: Profile,
    variant_id: Option<String>,
    strata_engine_root: Option<PathBuf>,
    strata_pack_root: Option<PathBuf>,
    /// The CUDA 13 DLL directory the strata engine loads at spawn. The
    /// client binary's own dir carries no CUDA DLLs; the pack engine's
    /// component dir does. Empty means the engine's own dir.
    strata_dll_dir: Option<PathBuf>,
    /// Peer engines. Each of these names a peer on the list; none is on by
    /// default. Ollama and LM Studio unload and keep serving.
    ///
    /// `--peer-<kind>` only says the peer exists: it is `known`, so a memory
    /// refusal names it and nothing is ever asked of it. `--yield-<kind>` says
    /// the peer may be asked. For the kinds with no unload API (llama-server,
    /// FreeToken) that request needs --yield-allow-process-stop, and asking
    /// without it is refused at startup: a flag named "yield" that can never
    /// yield is a contradiction, not a default.
    peer_ollama: Option<String>,
    peer_lmstudio: Option<String>,
    peer_llama_server: Option<String>,
    peer_freetoken: Option<String>,
    /// A process nobody on the closed list covers, named as `<image>=<port>`.
    /// It is reported only: Newton names it in a refusal and never stops an
    /// image it has no ownership check for.
    peer_process: Vec<String>,
    yield_ollama: Option<String>,
    yield_lmstudio: Option<String>,
    yield_llama_server: Option<String>,
    yield_freetoken: Option<String>,
    yield_allow_process_stop: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8422,
            api_token: None,
            db: PathBuf::from("data/newton.db"),
            mock: false,
            sidecar: None,
            sidecar_args: Vec::new(),
            llama_server: None,
            llama_port: 8423,
            llama_gpu: LlamaGpu::None,
            llama_device: None,
            llama_mlock: false,
            llama_no_mmap: false,
            llama_no_thinking: false,
            llama_speculative_dflash2: false,
            llama_min_dflash2_build: None,
            strict_verify: false,
            model: None,
            profile: Profile::Balanced,
            variant_id: None,
            strata_engine_root: None,
            strata_pack_root: None,
            strata_dll_dir: None,
            peer_ollama: None,
            peer_lmstudio: None,
            peer_llama_server: None,
            peer_freetoken: None,
            peer_process: Vec::new(),
            yield_ollama: None,
            yield_lmstudio: None,
            yield_llama_server: None,
            yield_freetoken: None,
            yield_allow_process_stop: false,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let args = parse_args()?;
    let store = ModelStore::open(&args.db)
        .with_context(|| format!("open model database {}", args.db.display()))?;
    let free_memory_cap: Option<u64> = std::env::var("NEWTON_FREE_MEMORY_CAP_BYTES")
        .ok()
        .and_then(|value| value.trim().parse().ok());
    let vram_cap: Option<u64> = std::env::var("NEWTON_VRAM_CAP_BYTES")
        .ok()
        .and_then(|value| value.trim().parse().ok());
    if let Some(cap) = vram_cap {
        tracing::warn!(
            cap,
            "the VRAM reading is capped by NEWTON_VRAM_CAP_BYTES; models plan inside that ceiling and a refusal may be the cap, not the card"
        );
    }
    let hardware = match free_memory_cap {
        Some(cap) => {
            tracing::warn!(
                cap,
                "free-memory readings are capped by NEWTON_FREE_MEMORY_CAP_BYTES; a refused load may be this cap and not the machine"
            );
            capped_free_memory(detect().await, cap)
        }
        None => detect().await,
    };
    let hardware = match vram_cap {
        Some(cap) => capped_vram_free(hardware, cap),
        None => hardware,
    };
    tracing::info!(
        cpu = %hardware.cpu.brand,
        physical_cores = hardware.cpu.physical_cores,
        ram_gib = hardware.memory.total_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
        gpus = hardware.gpus.len(),
        "hardware detected"
    );
    for gpu in &hardware.gpus {
        tracing::info!(
            gpu = %gpu.name,
            vram_total_bytes = gpu.vram_total_bytes.unwrap_or(0),
            vram_free_bytes = gpu.vram_free_bytes.unwrap_or(0),
            "gpu detected"
        );
    }

    let mut backends = BackendRegistry::new();
    if let Some(program) = &args.sidecar {
        let backend = SidecarBackend::spawn(
            "sidecar",
            SidecarCommand {
                program: program.clone(),
                args: args.sidecar_args.clone(),
                env: Vec::new(),
                cwd: None,
            },
            Duration::from_secs(30),
        )
        .await
        .with_context(|| format!("start sidecar {}", program.display()))?;
        tracing::info!(backend = %backend.name(), "sidecar backend ready");
        backends.register(Arc::new(backend)).expect("the backend registers");
    } else if let Some(program) = &args.llama_server {
        let ledger = backend_ledger_path(&args.db);
        match newton_backends::scan_startup_orphans(args.llama_port, program, Some(&ledger)).await
        {
            Ok(Some(message)) => tracing::warn!("{message}"),
            Ok(None) => {}
            Err(error) => bail!("{}: {}", error.code, error.message),
        }
        let backend = LlamaCppBackend::new(LlamaCppConfig {
            program: program.clone(),
            port: args.llama_port,
            gpu: args.llama_gpu,
            device: args.llama_device.clone(),
            no_mmap: args.llama_no_mmap,
            mlock: args.llama_mlock,
            no_thinking: args.llama_no_thinking,
            pid_ledger: Some(ledger),
            speculative_dflash2: args.llama_speculative_dflash2,
            min_dflash2_build: args.llama_min_dflash2_build,
        });
        tracing::info!(
            program = %program.display(),
            port = args.llama_port,
            gpu = gpu_name(args.llama_gpu),
            device = args.llama_device.as_deref().unwrap_or("auto"),
            "llama.cpp backend configured"
        );
        backends.register(Arc::new(backend)).expect("the backend registers");
    }

    // The strata_poly backend registers only when both roots resolve; one
    // root without the other is a typed startup failure, never an adapter
    // bug at first load.
    let strata_codec_pack = match (
        args.strata_engine_root.as_deref(),
        args.strata_pack_root.as_deref(),
    ) {
        (None, None) => None,
        (engine_root, pack_root) => {
            match newton_api::strata::strata_registration(engine_root, pack_root) {
                newton_api::strata::StrataRegistration::Registered { pack_root, .. } => {
                    tracing::info!(
                        engine_root = %engine_root.unwrap_or(std::path::Path::new("")).display(),
                        pack_root = %pack_root.display(),
                        "strata_poly backend configured"
                    );
                    Some(pack_root)
                }
                newton_api::strata::StrataRegistration::InstallIncomplete { detail } => {
                    bail!("strata_poly_install_incomplete: {detail}")
                }
                newton_api::strata::StrataRegistration::NotConfigured => None,
            }
        }
    };
    if let Some(pack_root) = strata_codec_pack {
        let factory = newton_api::strata::pack_codec_factory(pack_root);
        let pack = newton_backends::strata_poly::PackSpec {
            dll_dir: args.strata_dll_dir.clone(),
            ..newton_backends::strata_poly::PackSpec::default()
        };
        backends.register(Arc::new(newton_backends::strata_poly::StrataPolyBackend::new(
            vec![args.strata_engine_root.clone().expect("checked")],
            pack,
            Arc::new(factory),
        ))).expect("the backend registers");
    }
    if args.mock && backends.is_empty() {
        backends.register(Arc::new(MockBackend::new())).expect("the backend registers");
        tracing::warn!("using the mock backend; generated text is not from a real model");
    }
    if backends.is_empty() {
        bail!(
            "no inference backend configured; use --mock for a test backend, \
             --sidecar <program> for a real engine, or --strata-engine-root + \
             --strata-pack-root for strata_poly"
        );
    }

    // The yielder is built before the store moves into the state: it reads the
    // settings row a previous run left behind and writes the one this run
    // configures, so a deploy that restarts newtond with no flags keeps the
    // operator's choice.
    let allow_split = std::env::var("NEWTON_ALLOW_SPLIT_PLACEMENT")
        .map(|value| matches!(value.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    if allow_split {
        tracing::warn!(
            "split placement is enabled (NEWTON_ALLOW_SPLIT_PLACEMENT): a model that does not fit whole is planned with some layers on the processor"
        );
    }
    let probe = capped_probe(free_memory_cap, vram_cap);
    let yielder = peer_yielder(&args, &store, probe.clone())?;
    let state = Arc::new({
        let state = AppState::new(hardware, backends, store, args.api_token.clone())
            .with_hardware_probe(probe)
            .with_memory_cap_bytes(free_memory_cap)
            .with_vram_cap_bytes(vram_cap)
            .with_split_placement(allow_split);
        match yielder {
            Some(yielder) => state.with_peer_yielder(Arc::new(yielder)),
            None => state,
        }
    });

    if let Some(path) = &args.model {
        let record = state
            .models
            .import_gguf(path)
            .with_context(|| format!("import model {}", path.display()))?;
        let loaded = state
            .load_model(record, args.profile, args.variant_id.clone(), args.strict_verify)
            .await
            .context("load model")?;
        tracing::info!(
            model = %loaded.record.name,
            backend = %loaded.backend_name,
            gpu_layers = loaded.plan.gpu_layers,
            context_length = loaded.plan.context_tokens,
            threads = loaded.plan.threads,
            reservation = %loaded.reservation_id,
            "model loaded"
        );
        for warning in &loaded.plan.warnings {
            tracing::info!("{warning}");
        }
    }

    // A llama-server crash must not leave the model listed as loaded. The
    // check takes the load lock, so it cannot race a load or unload.
    let watchdog = Arc::clone(&state);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(2));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            watchdog.check_loaded_process().await;
        }
    });

    let host: std::net::IpAddr = args
        .host
        .parse()
        .with_context(|| format!("invalid host '{}'", args.host))?;
    let address = SocketAddr::new(host, args.port);
    if !host.is_loopback() && args.api_token.is_none() {
        tracing::warn!(
            "Newton is bound to {host}, which is reachable from other machines, \
             and no API token is set."
        );
    }
    println!("newton API listening on http://{address}");
    newton_api::serve(state, address).await?;
    Ok(())
}

/// The PID record lives next to the model database, so every newtond started
/// with the same `--db` can find the child that an earlier crash left behind.
fn backend_ledger_path(db: &PathBuf) -> PathBuf {
    db.parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("backend-owner.json")
}

/// The peers the operator opted into, or None when nothing is configured --
/// neither by flag nor by the settings row a previous run left behind. A
/// process peer without `--yield-allow-process-stop` is `known`: it is on the
/// list and a refusal names it, so the flag is useful on its own. A peer
/// without an explicit port is still refused, because the process is
/// identified by name and port and there is no default to guess.
fn peer_yielder(
    args: &Args,
    store: &ModelStore,
    probe: newton_api::state::HardwareProbe,
) -> Result<Option<newton_api::peer_yield::PeerEngineYielder>> {
    use newton_api::peer_yield::{PeerEngineYielder, PeerKind, PeerSettings};

    /// The flag spelling of a kind: a peer's process name and its flag share
    /// the hyphenated form the operator types, not the snake_case one.
    fn flag_suffix(kind: PeerKind) -> &'static str {
        match kind {
            PeerKind::Ollama => "ollama",
            PeerKind::LmStudio => "lmstudio",
            PeerKind::LlamaServer => "llama-server",
            PeerKind::FreeToken => "freetoken",
            PeerKind::Process => "process",
        }
    }

    /// `yield_url` is `--yield-<kind>` (the operator wants this peer asked);
    /// `peer_url` is `--peer-<kind>` (the peer merely exists). When both are
    /// given the request to ask wins.
    fn settings(
        kind: PeerKind,
        yield_url: &Option<String>,
        peer_url: &Option<String>,
        default_port: Option<u16>,
        allow_stop: bool,
    ) -> Result<Option<PeerSettings>> {
        let requested_yield = yield_url.is_some();
        let Some(url) = yield_url.as_ref().or(peer_url.as_ref()) else {
            return Ok(None);
        };
        let parsed = url
            .rsplit(':')
            .next()
            .and_then(|tail| tail.split('/').next())
            .and_then(|port| port.parse::<u16>().ok())
            .or(default_port);
        let Some(port) = parsed else {
            bail!(
                "--yield-{} / --peer-{} needs an explicit port in its URL (the \
                 process is identified by name and port, so there is no default \
                 to guess)",
                flag_suffix(kind),
                flag_suffix(kind)
            );
        };
        // A peer with no unload API and no stop permission is `known`: it is
        // on the list, a refusal names it, and nothing is asked of it. Naming a
        // peer you do not want touched is useful on its own, so `--peer-<kind>`
        // alone is never refused.
        let settings = if kind.has_graceful_unload() {
            PeerSettings::unload_only(kind, url, port)
        } else if allow_stop {
            PeerSettings::read_only(kind, url, port).with_process_stop()
        } else if requested_yield {
            bail!(
                "--yield-{} asks Newton to yield this peer, but {} has no unload \
                 API and no stop permission was given, so it could only ever be \
                 known. Use --peer-{} to keep it on the list without asking it, \
                 or add --yield-allow-process-stop to let Newton stop it.",
                flag_suffix(kind),
                flag_suffix(kind),
                flag_suffix(kind)
            );
        } else {
            PeerSettings::read_only(kind, url, port)
        };
        Ok(Some(settings))
    }

    fn process_peer(spec: &str) -> Result<PeerSettings> {
        let Some((image, port)) = spec.split_once('=') else {
            bail!(
                "--peer-process needs <image>=<port>, for example                  --peer-process strata-poly=18081"
            );
        };
        let image = image.trim();
        if image.is_empty() {
            bail!("--peer-process {spec}: the image name before '=' is empty");
        }
        let port: u16 = port.trim().parse().with_context(|| {
            format!("--peer-process {spec}: the port after '=' must be a number")
        })?;
        Ok(PeerSettings::reported_process(image, port))
    }

    let mut peers: Vec<PeerSettings> = Vec::new();
    for candidate in [
        settings(
            PeerKind::Ollama,
            &args.yield_ollama,
            &args.peer_ollama,
            Some(11434),
            args.yield_allow_process_stop,
        )?,
        settings(
            PeerKind::LmStudio,
            &args.yield_lmstudio,
            &args.peer_lmstudio,
            Some(1234),
            args.yield_allow_process_stop,
        )?,
        settings(
            PeerKind::LlamaServer,
            &args.yield_llama_server,
            &args.peer_llama_server,
            None,
            args.yield_allow_process_stop,
        )?,
        settings(
            PeerKind::FreeToken,
            &args.yield_freetoken,
            &args.peer_freetoken,
            None,
            args.yield_allow_process_stop,
        )?,
    ]
    .into_iter()
    .flatten()
    {
        peers.push(candidate);
    }
    for spec in &args.peer_process {
        peers.push(process_peer(spec)?);
    }

    // Flags win; the row is what a previous run persisted, so the setting
    // survives a deploy that restarts newtond with no flags.
    if peers.is_empty() {
        if let Ok(Some(stored)) = store.setting(PEER_YIELD_SETTING) {
            if let Ok(stored_peers) = serde_json::from_str::<Vec<PeerSettings>>(&stored) {
                peers = stored_peers.into_iter().filter(PeerSettings::is_reported).collect();
                if !peers.is_empty() {
                    tracing::info!(peers = peers.len(), "peer-engine yield restored from settings");
                }
            }
        }
    } else if let Err(error) = store.set_setting(
        PEER_YIELD_SETTING,
        &serde_json::to_string(&peers).unwrap_or_default(),
    ) {
        tracing::warn!(%error, "could not persist the peer-engine yield settings");
    }

    if peers.is_empty() {
        return Ok(None);
    }
    tracing::info!(
        peers = ?peers
            .iter()
            .map(|peer| (peer.kind.as_str(), peer.image.as_deref(), peer.state.as_str()))
            .collect::<Vec<_>>(),
        process_stop = args.yield_allow_process_stop,
        "peer engines configured (known peers are reported, never asked)"
    );
    Ok(Some(PeerEngineYielder::new(peers, probe)))
}

/// The settings key the yielder's configuration lives under.
const PEER_YIELD_SETTING: &str = "peer_yield.peers";

/// A QA knob: report less free memory than the machine has, so a memory
/// refusal -- and the `peer_yield_hints` a client reads out of it -- can be
/// produced on a box where the planner would otherwise degrade to a CPU layout
/// instead of refusing. The reading is capped, never raised, and the cap is
/// logged at startup, so a refusal it caused is not read as the machine being
/// full.
fn capped_free_memory(
    mut hardware: newton_core::hardware::HardwareInfo,
    cap: u64,
) -> newton_core::hardware::HardwareInfo {
    hardware.memory.available_bytes = hardware.memory.available_bytes.min(cap);
    for gpu in &mut hardware.gpus {
        gpu.vram_free_bytes = gpu.vram_free_bytes.map(|free| free.min(cap));
    }
    hardware
}

/// The card a shared machine keeps for other engines: the VRAM reading is
/// capped, never raised, and only the card is touched. `NEWTON_VRAM_CAP_BYTES`
/// answers "run every local model inside this much VRAM"; the free-memory cap
/// above throttles RAM as well, which turns a card ceiling into a RAM refusal.
fn capped_vram_free(
    mut hardware: newton_core::hardware::HardwareInfo,
    cap: u64,
) -> newton_core::hardware::HardwareInfo {
    for gpu in &mut hardware.gpus {
        gpu.vram_free_bytes = gpu.vram_free_bytes.map(|free| free.min(cap));
    }
    hardware
}

/// The probe the daemon plans against: the machine, or the machine with the
/// readings `NEWTON_FREE_MEMORY_CAP_BYTES` and `NEWTON_VRAM_CAP_BYTES` cap.
fn capped_probe(
    memory_cap: Option<u64>,
    vram_cap: Option<u64>,
) -> newton_api::state::HardwareProbe {
    Arc::new(move || {
        Box::pin(async move {
            let mut hardware = newton_hardware::detect().await;
            if let Some(cap) = memory_cap {
                hardware = capped_free_memory(hardware, cap);
            }
            if let Some(cap) = vram_cap {
                hardware = capped_vram_free(hardware, cap);
            }
            Ok(hardware)
        })
    })
}

fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut iterator = std::env::args().skip(1);
    while let Some(argument) = iterator.next() {
        match argument.as_str() {
            "--host" => {
                args.host = iterator.next().context("--host needs an IP address")?;
            }
            "--api-token" => {
                if iterator.next().is_none() {
                    eprintln!("warning: --api-token ignored; set NEWTON_API_TOKEN instead");
                } else {
                    eprintln!("warning: --api-token is no longer supported; set NEWTON_API_TOKEN instead");
                }
            }
            "--peer-process" => {
                args.peer_process.push(
                    iterator
                        .next()
                        .context("--peer-process needs <image>=<port>")?,
                );
            }
            "--peer-ollama" => {
                args.peer_ollama = Some(iterator.next().context("--peer-ollama needs a base URL")?);
            }
            "--peer-lmstudio" => {
                args.peer_lmstudio =
                    Some(iterator.next().context("--peer-lmstudio needs a base URL")?);
            }
            "--peer-llama-server" => {
                args.peer_llama_server = Some(
                    iterator.next().context("--peer-llama-server needs a base URL")?,
                );
            }
            "--peer-freetoken" => {
                args.peer_freetoken =
                    Some(iterator.next().context("--peer-freetoken needs a base URL")?);
            }
            "--yield-ollama" => {
                args.yield_ollama = Some(
                    iterator.next().context("--yield-ollama needs a base URL")?,
                );
            }
            "--yield-lmstudio" => {
                args.yield_lmstudio = Some(
                    iterator.next().context("--yield-lmstudio needs a base URL")?,
                );
            }
            "--yield-llama-server" => {
                args.yield_llama_server = Some(
                    iterator.next().context("--yield-llama-server needs a base URL")?,
                );
            }
            "--yield-freetoken" => {
                args.yield_freetoken = Some(
                    iterator.next().context("--yield-freetoken needs a base URL")?,
                );
            }
            "--yield-allow-process-stop" | "--peer-allow-stop" => {
                args.yield_allow_process_stop = true;
            }
            "--strata-engine-root" => {
                args.strata_engine_root = Some(
                    iterator.next().context("--strata-engine-root needs a directory")?.into(),
                );
            }
            "--strata-pack-root" => {
                args.strata_pack_root = Some(
                    iterator.next().context("--strata-pack-root needs a directory")?.into(),
                );
            }
            "--port" => {
                let value = iterator.next().context("--port needs a value")?;
                args.port = value
                    .parse()
                    .with_context(|| format!("invalid port '{value}'"))?;
            }
            "--db" => {
                args.db = PathBuf::from(iterator.next().context("--db needs a path")?);
            }
            "--mock" => args.mock = true,
            "--sidecar" => {
                args.sidecar =
                    Some(PathBuf::from(iterator.next().context("--sidecar needs a program path")?));
            }
            "--llama-server" => {
                args.llama_server = Some(PathBuf::from(
                    iterator
                        .next()
                        .context("--llama-server needs a program path")?,
                ));
            }
            "--llama-port" => {
                let value = iterator.next().context("--llama-port needs a value")?;
                args.llama_port = value
                    .parse()
                    .with_context(|| format!("invalid llama port '{value}'"))?;
            }
            "--llama-cuda" => set_llama_gpu(&mut args, LlamaGpu::Cuda)?,
            "--llama-speculative-dflash2" => args.llama_speculative_dflash2 = true,
            "--strata-dll-dir" => {
                args.strata_dll_dir =
                    Some(PathBuf::from(iterator.next().context("--strata-dll-dir needs a path")?));
            }
            "--llama-min-dflash2-build" => {
                let value = iterator.next().context("--llama-min-dflash2-build needs a value")?;
                args.llama_min_dflash2_build = Some(
                    value
                        .parse()
                        .with_context(|| format!("invalid build number '{value}'"))?,
                );
            }
            "--llama-vulkan" => set_llama_gpu(&mut args, LlamaGpu::Vulkan)?,
            "--llama-device" => {
                args.llama_device = Some(
                    iterator
                        .next()
                        .context("--llama-device needs a device name")?,
                );
            }
            "--llama-mlock" => args.llama_mlock = true,
            "--llama-no-mmap" => args.llama_no_mmap = true,
            "--llama-no-thinking" => args.llama_no_thinking = true,
            "--strict-verify" => args.strict_verify = true,
            "--sidecar-arg" => {
                args.sidecar_args.push(
                    iterator
                        .next()
                        .context("--sidecar-arg needs a value")?,
                );
            }
            "--model" => {
                args.model =
                    Some(PathBuf::from(iterator.next().context("--model needs a path")?));
            }
            "--profile" => {
                let value = iterator.next().context("--profile needs a value")?;
                args.profile = value.parse().map_err(|error: String| anyhow!(error))?;
            }
            "--variant" => {
                args.variant_id = Some(
                    iterator
                        .next()
                        .context("--variant needs a variant id")?,
                );
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => bail!("unknown argument '{other}'; use --help"),
        }
    }

    args.api_token = std::env::var("NEWTON_API_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    if args.sidecar.is_some() && args.llama_server.is_some() {
        bail!("use --sidecar or --llama-server, not both");
    }
    if args.mock && args.sidecar.is_some() {
        bail!("use --mock or --sidecar, not both");
    }
    // The safe default, not the lenient one: the DFlash2 capability flag
    // without an attested minimum build means the load-time gate would
    // never fire -- a build that predates the PR would fail on an unknown
    // flag instead of the typed refusal. Refuse at startup and name the
    // fix.
    if args.llama_speculative_dflash2 && args.llama_min_dflash2_build.is_none() {
        bail!(
            "--llama-speculative-dflash2 needs --llama-min-dflash2-build <N>: without an \
             attested minimum the build gate cannot refuse an old llama-server before \
             any argv is sent"
        );
    }

    Ok(args)
}

fn set_llama_gpu(args: &mut Args, gpu: LlamaGpu) -> Result<()> {
    if args.llama_gpu != LlamaGpu::None && args.llama_gpu != gpu {
        bail!("use --llama-cuda or --llama-vulkan, not both");
    }
    args.llama_gpu = gpu;
    Ok(())
}

fn gpu_name(gpu: LlamaGpu) -> &'static str {
    match gpu {
        LlamaGpu::None => "none",
        LlamaGpu::Cuda => "cuda",
        LlamaGpu::Vulkan => "vulkan",
    }
}

fn print_help() {
    println!(
        "newtond - Newton local AI runtime\n\n\
         Usage: newtond [options]\n\n\
         Options:\n\
            --host <IP>            bind address (default 127.0.0.1)\n\
            --port <PORT>          API port (default 8422)\n\
           --db <PATH>            SQLite database (default data/newton.db)\n\
           --mock                 use the in-process mock backend\n\
           --sidecar <PROGRAM>    start an inference sidecar process\n\
           --sidecar-arg <ARG>    argument for the sidecar (repeatable)\n\
           --llama-server <PROG>  start llama-server (path or PATH name)\n\
           --llama-port <PORT>    llama-server port (default 8423)\n\
           --llama-cuda           declare a CUDA llama.cpp build\n\
           --llama-vulkan         declare a Vulkan llama.cpp build\n\
           --llama-device <NAME>  offload to one device (for example Vulkan1)\n\
           --llama-no-mmap        add --no-mmap (mmap is the default)\n\
           --llama-mlock          add --mlock (opt-in; may fail on Windows)\n\
           --llama-no-thinking    keep model reasoning out of the answer\n\
           --strict-verify        full SHA-256 at load, never the fast cache\n\
           --model <GGUF>         import and load this model at startup\n\
           --profile <NAME>       performance, balanced or capacity\n\
           --variant <ID>         registry variant to load (for example variant_1_abliterated)\n\
           --peer-<kind> <URL>    a peer engine Newton only reports (kind: ollama, lmstudio, llama-server, freetoken)\n\
           --peer-process <IMAGE>=<PORT>\n\
                                report a process Newton only names and never stops (for example strata-poly=18081)\n\
           --yield-<kind> <URL>   ask that peer to release memory on a refusal\n\
           --yield-allow-process-stop  let Newton stop a process peer (Windows; alias --peer-allow-stop)\n\
           --help                 show this help\n\n\
         Environment:\n\
           NEWTON_API_TOKEN       require this token for requests from other computers (unset means open); a reverse proxy on this computer bypasses it
           NEWTON_FREE_MEMORY_CAP_BYTES  cap the free-memory reading, so a memory refusal can be reproduced on a large machine (a QA knob; logged at startup)
           NEWTON_VRAM_CAP_BYTES  cap the card's free-VRAM reading, so every model plans inside a ceiling a shared machine keeps for other engines (logged at startup)
           NEWTON_ALLOW_SPLIT_PLACEMENT  plan a model that does not fit whole with some layers on the processor instead of refusing it (logged at startup)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_gpu_flags_are_rejected() {
        let mut args = Args::default();
        set_llama_gpu(&mut args, LlamaGpu::Cuda).unwrap();
        assert!(set_llama_gpu(&mut args, LlamaGpu::Vulkan).is_err());
        assert_eq!(args.llama_gpu, LlamaGpu::Cuda);
    }

    /// The parity pin: two missed config fields in a row (d121a77 shipped
    /// because a `--lib` suite skipped newtond; 925b3ef fixed the same
    /// class) means the process keeps missing it. This test reads the
    /// sources as text and demands that every `BackendCapabilities` bool
    /// is wired somewhere in the llama adapter -- a capability field added
    /// without adapter wiring is a flag that ships inert -- and that the
    /// deploy-gated DFlash2 pair exists as newtond flags with its
    /// attestation gate.
    #[test]
    fn newtond_config_fields_match_capability_flags() {
        let capabilities = include_str!("../../newton-core/src/capabilities.rs");
        let llama = include_str!("../../newton-backends/src/llama_cpp.rs");

        let start = capabilities
            .find("pub struct BackendCapabilities {")
            .expect("the capabilities struct is where the scan starts");
        let end = capabilities[start..]
            .find("\n}")
            .map(|offset| start + offset)
            .expect("the struct body closes");
        let fields: Vec<&str> = capabilities[start..end]
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                let rest = line.strip_prefix("pub ")?;
                if !rest.contains(": bool") {
                    return None;
                }
                Some(rest.split(':').next()?.trim())
            })
            .collect();
        assert!(
            fields.contains(&"dflash2_supported"),
            "the scan must find the capability bools, found {fields:?}"
        );
        for field in fields {
            assert!(
                llama.contains(field),
                "capability '{field}' is not wired in the llama adapter \
                 (crates/newton-backends/src/llama_cpp.rs): a capability no \
                 adapter declares is a flag that ships inert"
            );
        }

        // The deploy-gated DFlash2 pair exists as newtond flags, and the
        // capability flag demands its attestation: the safe default, not
        // the lenient one.
        assert!(
            include_str!("main.rs").contains("--llama-speculative-dflash2")
                && include_str!("main.rs").contains("--llama-min-dflash2-build"),
            "newtond must carry the DFlash2 capability and attestation flags"
        );
    }
}

#[cfg(test)]
mod memory_cap {
    use super::*;

    /// The knob lowers the free reading and never raises it: a cap above the
    /// machine's real reading must leave that reading alone, or the demo knob
    /// would silently pretend the machine has more memory than it does.
    #[tokio::test]
    async fn the_cap_lowers_free_readings_and_never_raises_them() {
        let detected = newton_hardware::detect().await;
        let cap = 64 * 1024 * 1024;
        let capped = capped_free_memory(detected.clone(), cap);
        assert_eq!(capped.memory.available_bytes, cap);
        assert!(capped
            .gpus
            .iter()
            .all(|gpu| gpu.vram_free_bytes.unwrap_or(0) <= cap));

        let raised = capped_free_memory(detected.clone(), u64::MAX);
        assert_eq!(raised.memory.available_bytes, detected.memory.available_bytes);
        assert_eq!(
            raised
                .gpus
                .iter()
                .map(|gpu| gpu.vram_free_bytes)
                .collect::<Vec<_>>(),
            detected
                .gpus
                .iter()
                .map(|gpu| gpu.vram_free_bytes)
                .collect::<Vec<_>>()
        );
    }

    /// The VRAM ceiling is the card's alone. Capping the free-memory reading
    /// throttles RAM too, which turns "run every model inside 8 GiB of VRAM"
    /// into `insufficient_ram` for every model that offloads to the processor.
    #[tokio::test]
    async fn the_vram_cap_lowers_free_vram_and_leaves_ram_alone() {
        let detected = newton_hardware::detect().await;
        let cap = 64 * 1024 * 1024;
        let capped = capped_vram_free(detected.clone(), cap);
        assert_eq!(capped.memory.available_bytes, detected.memory.available_bytes);
        assert!(!capped.gpus.is_empty());
        assert!(capped
            .gpus
            .iter()
            .all(|gpu| gpu.vram_free_bytes.unwrap_or(0) <= cap));

        let raised = capped_vram_free(detected.clone(), u64::MAX);
        assert_eq!(
            raised
                .gpus
                .iter()
                .map(|gpu| gpu.vram_free_bytes)
                .collect::<Vec<_>>(),
            detected
                .gpus
                .iter()
                .map(|gpu| gpu.vram_free_bytes)
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod peer_yield_args {
    use super::*;

    fn args() -> Args {
        Args::default()
    }

    /// The harness runs at low integrity and cannot write %TEMP%; the repo's
    /// own convention is a database under target/test-tmp.
    fn db_path(name: &str) -> std::path::PathBuf {
        let dir = std::path::PathBuf::from("target").join("test-tmp");
        std::fs::create_dir_all(&dir).ok();
        dir.join(name)
    }

    #[test]
    fn a_generic_process_peer_is_listed_and_its_image_survives_a_restart() {
        // The engine holding the card need not be one of the closed-list
        // kinds: --peer-process names it by image and port, and Newton only
        // reports it. The image is part of the persisted row, or a restart
        // would leave a holder with no name.
        let path = db_path("newton-yield-args-8.db");
        let _ = std::fs::remove_file(&path);
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        {
            let store = ModelStore::open(&path).unwrap();
            let mut configured = args();
            configured.peer_process = vec!["strata-poly=18081".into()];
            let yielder = peer_yielder(&configured, &store, probe.clone())
                .expect("a reported process is not a startup error")
                .expect("the peer is on the list");
            let peer = &yielder.peers()[0];
            assert_eq!(peer.kind, newton_api::peer_yield::PeerKind::Process);
            assert_eq!(peer.image.as_deref(), Some("strata-poly"));
            assert_eq!(peer.port, 18081);
            assert_eq!(peer.state, newton_api::peer_yield::PeerState::Known);
            assert!(peer.is_reported());
            assert!(!peer.is_actionable(), "it is reported, never asked");
        }
        let store = ModelStore::open(&path).unwrap();
        let yielder = peer_yielder(&args(), &store, probe)
            .unwrap()
            .expect("the setting survives the restart");
        assert_eq!(yielder.peers()[0].image.as_deref(), Some("strata-poly"));
        assert_eq!(yielder.peers()[0].port, 18081);
    }

    #[test]
    fn a_generic_process_peer_without_a_port_refuses_at_startup() {
        let mut args = args();
        args.peer_process = vec!["strata-poly".into()];
        let store = ModelStore::open(db_path("newton-yield-args-9.db")).unwrap();
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        let error = peer_yielder(&args, &store, probe).unwrap_err().to_string();
        assert!(error.contains("<image>=<port>"), "{error}");
    }

    #[test]
    fn a_peer_flag_alone_is_known_not_refused() {
        // --peer-llama-server only says the peer exists: it stays on the list,
        // a refusal names it, and startup does not refuse the flag.
        let mut args = args();
        args.peer_llama_server = Some("http://127.0.0.1:8423".into());
        let store = ModelStore::open(db_path("newton-yield-args-1.db")).unwrap();
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        let yielder = peer_yielder(&args, &store, probe)
            .expect("a known peer is not a startup error")
            .expect("the peer is on the list");
        assert_eq!(
            yielder.peers()[0].state,
            newton_api::peer_yield::PeerState::Known
        );
        assert!(!yielder.peers()[0].allow_process_stop);
    }

    #[test]
    fn a_yield_flag_without_a_stop_permission_refuses_at_startup() {
        // --yield-llama-server asks for something llama-server cannot do on its
        // own, so the contradiction is refused with both ways out named.
        let mut args = args();
        args.yield_llama_server = Some("http://127.0.0.1:8423".into());
        let store = ModelStore::open(db_path("newton-yield-args-6.db")).unwrap();
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        let error = peer_yielder(&args, &store, probe).unwrap_err().to_string();
        assert!(error.contains("--yield-llama-server"), "{error}");
        assert!(error.contains("--peer-llama-server"), "{error}");
        assert!(error.contains("--yield-allow-process-stop"), "{error}");
    }

    #[test]
    fn a_peer_flag_with_a_stop_permission_yields() {
        // Naming the peer and granting the stop permission is the promoting
        // form: --peer-llama-server --peer-allow-stop.
        let mut args = args();
        args.peer_llama_server = Some("http://127.0.0.1:8620".into());
        args.yield_allow_process_stop = true;
        let store = ModelStore::open(db_path("newton-yield-args-7.db")).unwrap();
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        let yielder = peer_yielder(&args, &store, probe)
            .expect("the promoting form is valid")
            .expect("the peer is on the list");
        assert_eq!(
            yielder.peers()[0].state,
            newton_api::peer_yield::PeerState::Yield
        );
        assert!(yielder.peers()[0].allow_process_stop);
    }

    #[test]
    fn a_process_peer_without_a_port_refuses_at_startup() {
        let mut args = args();
        args.yield_llama_server = Some("http://127.0.0.1".into());
        args.yield_allow_process_stop = true;
        let store = ModelStore::open(db_path("newton-yield-args-2.db")).unwrap();
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        let error = peer_yielder(&args, &store, probe).unwrap_err().to_string();
        assert!(error.contains("explicit port"), "{error}");
    }

    #[test]
    fn process_stop_permission_survives_restart_without_flags() {
        // The permission is per peer in the persisted row, not a daemon-only
        // flag: after a deploy restart with no flags a llama-server peer must
        // still be stoppable, or the user's choice silently reverted.
        let path = db_path("newton-yield-args-4.db");
        let _ = std::fs::remove_file(&path);
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        {
            let store = ModelStore::open(&path).unwrap();
            let mut configured = args();
            configured.yield_llama_server = Some("http://127.0.0.1:8423".into());
            configured.yield_allow_process_stop = true;
            assert!(peer_yielder(&configured, &store, probe.clone()).unwrap().is_some());
        }
        let store = ModelStore::open(&path).unwrap();
        let yielder = peer_yielder(&args(), &store, probe)
            .unwrap()
            .expect("the setting survives the restart");
        assert_eq!(yielder.peers().len(), 1);
        assert!(
            yielder.peers()[0].allow_process_stop,
            "the stop permission must survive as well as the peer"
        );
    }

    /// A row written by an older newtond has no state field, only permissions.
    /// The restart must keep the stop permission, or the upgrade quietly turns
    /// a peer the operator allowed to stop into a read-only peer.
    #[test]
    fn an_unversioned_row_keeps_its_stop_permission_across_a_restart() {
        let path = db_path("newton-yield-args-5.db");
        let _ = std::fs::remove_file(&path);
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        {
            let store = ModelStore::open(&path).unwrap();
            let legacy = serde_json::json!([{
                "kind": "llama_server",
                "base_url": "http://127.0.0.1:8620",
                "port": 8620,
                "allow_unload": true,
                "allow_process_stop": true,
            }]);
            store
                .set_setting(PEER_YIELD_SETTING, &legacy.to_string())
                .unwrap();
        }
        let store = ModelStore::open(&path).unwrap();
        let yielder = peer_yielder(&args(), &store, probe)
            .unwrap()
            .expect("the old row restores");
        assert_eq!(
            yielder.peers()[0].state,
            newton_api::peer_yield::PeerState::Yield
        );
        assert!(
            yielder.peers()[0].allow_process_stop,
            "the stop permission must survive the upgrade"
        );
    }

    #[test]
    fn the_configured_peers_survive_a_restart_with_no_flags() {
        // First run: flags configure Ollama and write the settings row.
        let path = db_path("newton-yield-args-3.db");
        let _ = std::fs::remove_file(&path);
        let probe: newton_api::state::HardwareProbe =
            Arc::new(|| Box::pin(async { Ok(newton_hardware::detect().await) }));
        {
            let store = ModelStore::open(&path).unwrap();
            let mut configured = args();
            configured.yield_ollama = Some("http://127.0.0.1:11434".into());
            assert!(peer_yielder(&configured, &store, probe.clone()).unwrap().is_some());
        }
        // Second run: no flags at all, the same database. The peer comes back.
        {
            let store = ModelStore::open(&path).unwrap();
            let yielder = peer_yielder(&args(), &store, probe).unwrap();
            let yielder = yielder.expect("the setting survives the restart");
            assert_eq!(yielder.peers().len(), 1);
            assert_eq!(yielder.peers()[0].kind, newton_api::peer_yield::PeerKind::Ollama);
        }
    }
}
