use std::time::Duration;

use newton_backends::{SidecarBackend, SidecarCommand};
use newton_core::{
    ChatMessage, GenerationEvent, GenerationRequest, InferenceBackend, ModelLoadConfig, Role,
};
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn sidecar_handshake_load_and_stream() {
    let program = env!("CARGO_BIN_EXE_newton-mock-sidecar");
    let backend = SidecarBackend::spawn(
        "mock-sidecar",
        SidecarCommand {
            program: program.into(),
            args: Vec::new(),
            env: Vec::new(),
            cwd: None,
        },
        Duration::from_secs(15),
    )
    .await
    .expect("sidecar must complete the hello handshake");

    assert_eq!(backend.name(), "mock-sidecar");
    assert!(backend.capabilities().streaming_cancellation);
    assert!(backend.capabilities().mmap);

    let handle = backend
        .load_model(ModelLoadConfig {
            model_path: "mock.gguf".into(),
            ..Default::default()
        })
        .await
        .expect("mock sidecar must accept the load");

    let request = GenerationRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello sidecar world".into(),
            tool_call_id: None,
            tool_calls: None,
        }],
        max_tokens: 8,
        temperature: 0.0,
        top_p: 1.0,
        stop: Vec::new(),
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
    };
    let mut stream = backend
        .generate(&handle, request, CancellationToken::new())
        .await
        .expect("mock sidecar must accept the generation");

    let mut text = String::new();
    let mut finished = false;
    while let Some(event) = stream.recv().await {
        match event {
            GenerationEvent::Token { text: token, .. } => text.push_str(&token),
            GenerationEvent::Finished { .. } => {
                finished = true;
                break;
            }
            GenerationEvent::Error { error, .. } => panic!("generation failed: {error}"),
            GenerationEvent::Started { .. } => {}
            // The request asks for no tools, so a ToolCall here would be a
            // sidecar bug; anything else may stream it out untouched.
            GenerationEvent::ToolCall { .. } => {}
        }
    }

    assert!(finished, "the stream must produce a finished event");
    assert!(text.contains("hello"), "unexpected text: {text}");

    backend.shutdown().await;
}
