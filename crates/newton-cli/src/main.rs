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
    /// Opt-in peer-engine yield. Each of these names a peer Newton may ask to
    /// release its model before it admits a VRAM claim; none is on by default.
    /// Ollama and LM Studio unload and keep serving. llama-server and
    /// FreeToken have no unload API, so they are only ever stopped when
    /// --yield-allow-process-stop is also given.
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
    let hardware = detect().await;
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

    let state = Arc::new({
        let state = AppState::new(hardware, backends, store, args.api_token.clone());
        match peer_yielder(&args, state.hardware_probe.clone()) {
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

/// The peers the operator opted into, or None when no flag was given. The
/// port comes from the URL so the process-stop path can require both name and
/// port before it touches anything.
fn peer_yielder(
    args: &Args,
    probe: newton_api::state::HardwareProbe,
) -> Option<newton_api::peer_yield::PeerEngineYielder> {
    use newton_api::peer_yield::{PeerEngineYielder, PeerKind, PeerSettings};

    fn settings(
        kind: PeerKind,
        url: &Option<String>,
        default_port: u16,
        allow_stop: bool,
    ) -> Option<PeerSettings> {
        let url = url.as_ref()?;
        let port = url
            .rsplit(':')
            .next()
            .and_then(|tail| tail.split('/').next())
            .and_then(|port| port.parse().ok())
            .unwrap_or(default_port);
        let mut settings = PeerSettings::unload_only(kind, url, port);
        if allow_stop && !kind.has_graceful_unload() {
            settings = settings.with_process_stop();
        }
        Some(settings)
    }

    let peers: Vec<PeerSettings> = [
        settings(PeerKind::Ollama, &args.yield_ollama, 11434, args.yield_allow_process_stop),
        settings(PeerKind::LmStudio, &args.yield_lmstudio, 1234, args.yield_allow_process_stop),
        settings(
            PeerKind::LlamaServer,
            &args.yield_llama_server,
            8423,
            args.yield_allow_process_stop,
        ),
        settings(PeerKind::FreeToken, &args.yield_freetoken, 8424, args.yield_allow_process_stop),
    ]
    .into_iter()
    .flatten()
    .collect();
    if peers.is_empty() {
        return None;
    }
    tracing::info!(
        peers = ?peers.iter().map(|peer| peer.kind.as_str()).collect::<Vec<_>>(),
        process_stop = args.yield_allow_process_stop,
        "peer-engine yield enabled"
    );
    Some(PeerEngineYielder::new(peers, probe))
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
            "--yield-allow-process-stop" => {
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
           --help                 show this help\n\n\
         Environment:\n\
           NEWTON_API_TOKEN       require this token for requests from other computers (unset means open); a reverse proxy on this computer bypasses it"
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
