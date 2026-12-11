# Real MoE GGUF fixture

`tinymoe2m.F16.gguf` is a real, trained Mixtral-format MoE model. It is used to
check that the GGUF parser reads real tensor tables, not only synthetic
metadata.

- Source: https://huggingface.co/shibatch/tinymoe2m
- File: `tinymoe2m.F16.gguf`
- License: MIT
- Size: 3,922,816 bytes
- SHA-256: `17fe96d98c1c7d047ca86efdd27a5d14543d4006d1a4b270b40e914493e66e58`
- Architecture: `llama` (Mixtral layout)
- Experts: 4, active: 2
- MoE layers: 3
- Expert tensors: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`
- F16 expert size: 270,336 bytes per expert per layer

The test `gguf::tests::reads_a_real_mixtral_moe_fixture` reads this file. It does
not load or run the model.
