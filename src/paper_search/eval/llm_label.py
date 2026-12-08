"""Ask a local LLM a multiple-choice question and read its answer probabilities.

One forward pass per prompt: the next-token distribution over the choices (each a single
token, e.g. "0"/"1"/"2" or "Yes"/"No") is the answer, so nothing is generated or parsed.
Loaded in-process (DECIDE-7). Labels data in place of people: relevance (BT6-BT8, see
scripts/llm_judge.py) and entity-name pairs (BT4, scripts/bt4_normalize.py).
"""

from collections.abc import Callable

Choose = Callable[[list[str], list[str]], list[list[float]]]


def chooser(model_id: str, quantize: str | None = None) -> Choose:
    """Load the model once; return choose(user prompts, choices) -> probabilities each.

    `quantize` = "8bit" or "4bit" loads it with bitsandbytes (CUDA only), for a model too
    large for the GPU in 16 bits (Qwen3-14B on 24 GB).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from paper_search.extraction.ner import device

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    where = device()
    # bf16 where the hardware has it (Apple silicon, Ampere+); older CUDA cards (Turing,
    # e.g. Quadro RTX 6000) only emulate it, so they get fp16.
    cuda_without_bf16 = where == "cuda" and not torch.cuda.is_bf16_supported()
    dtype = torch.float16 if cuda_without_bf16 else torch.bfloat16
    if quantize:
        from transformers import BitsAndBytesConfig

        bits = {"8bit": {"load_in_8bit": True}, "4bit": {"load_in_4bit": True}}[quantize]
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(**bits, bnb_4bit_compute_dtype=dtype),
        ).eval()
    else:
        # Load on CPU, then move: device_map="mps" segfaults while loading (see ner.llm).
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        model = model.to(where).eval()

    def token(choice: str) -> int:
        ids = tokenizer.encode(choice, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"choice {choice!r} is {len(ids)} tokens, not one")
        return ids[0]

    def choose(prompts: list[str], choices: list[str]) -> list[list[float]]:
        ids = [token(c) for c in choices]
        out = []
        # One prompt at a time: batching is no faster on MPS, and left padding flipped a
        # borderline relevance grade (2026-11-25).
        for user in prompts:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                add_generation_prompt=True,
                enable_thinking=False,  # Qwen3-style templates; ignored by others
                tokenize=False,
            )
            enc = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                row = model(**enc).logits[0, -1, ids].float().softmax(-1).tolist()
            out.append([round(x, 4) for x in row])
        if model.device.type == "mps":
            # The MPS cache grows with every new input length; on 16 GB it reached 11 GB
            # and swapped to a crawl (2026-11-25).
            torch.mps.empty_cache()
        return out

    return choose


def compute_in_fp32(model) -> None:
    """Keep Linear weights bf16 in memory, multiply in fp32; everything else becomes fp32.

    A CPU without native bf16 (AVX2 only, e.g. i7-1360P) multiplies bf16 ~500x slower
    than fp32 (50 s vs 0.1 s for one MLP-sized matmul, 2026-12-04), so a 4B model took
    30-60 min per abstract. All of it in fp32 would need 16 GB for 4B weights. bf16 values
    are exact in fp32, so this changes only rounding during the computation.
    """
    import torch
    import torch.nn.functional as F

    linear_weights = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight.dtype == torch.bfloat16:
            linear_weights.add(id(module.weight))

            def forward(x, m=module):
                bias = None if m.bias is None else m.bias.float()
                return F.linear(x, m.weight.float(), bias)

            module.forward = forward
    # The embedding table stays bf16 (fp32 would add 1.5 GB, and on 16 GB of RAM that
    # pushed the run into swap, 2026-12-05); its output is cast so hidden states are fp32.
    embedding = model.get_input_embeddings()
    embedding.register_forward_hook(lambda _m, _i, out: out.float())
    for param in model.parameters():
        if id(param) not in linear_weights and param is not embedding.weight:
            param.data = param.data.float()
    for buf in model.buffers():
        if buf.is_floating_point():
            buf.data = buf.data.float()
    model.config.dtype = torch.float32


ChooseSuffixes = Callable[[str, list[str], list[str]], list[list[float]]]


def suffix_chooser(model_id: str) -> ChooseSuffixes:
    """Like `chooser`, for many questions that share one long start.

    choose(shared start, endings, choices) -> probabilities per ending, e.g. one abstract
    and its many candidates.

    The shared start is encoded once and its key/value cache reused; each ending costs
    only its own tokens. On a CPU, weights stay bf16 but compute is fp32 (see
    `compute_in_fp32`).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from paper_search.extraction.ner import device

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to(device()).eval()
    if model.device.type == "cpu":
        compute_in_fp32(model)

    def render(user: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )

    def choose(start: str, endings: list[str], choices: list[str]) -> list[list[float]]:
        ids = []
        for c in choices:
            tok = tokenizer.encode(c, add_special_tokens=False)
            if len(tok) != 1:
                raise ValueError(f"choice {c!r} is {len(tok)} tokens, not one")
            ids.append(tok[0])
        texts = [render(start + e) for e in endings]
        cut = texts[0].index(start) + len(start)
        head = texts[0][:cut]
        assert all(t[:cut] == head for t in texts), "chat template changed the shared start"
        head_ids = tokenizer(head, add_special_tokens=False, return_tensors="pt").input_ids
        # Only the choices' rows of the output layer: the answer is a softmax over them,
        # so the other ~150k logits are never needed (and cost 1.5 GB in fp32 on CPU).
        rows = model.get_output_embeddings().weight[ids]
        with torch.no_grad():
            cache = model.model(head_ids.to(model.device), use_cache=True).past_key_values
            out = []
            for t in texts:
                tail = tokenizer(t[cut:], add_special_tokens=False, return_tensors="pt")
                hidden = model.model(tail.input_ids.to(model.device), past_key_values=cache)
                last = hidden.last_hidden_state[0, -1]
                logits = last.float() @ rows.float().T
                out.append([round(x, 4) for x in logits.softmax(-1).tolist()])
                cache.crop(-tail.input_ids.shape[1])  # drop this ending, keep the shared start
        return out

    return choose
