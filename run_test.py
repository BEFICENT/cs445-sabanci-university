import json
from pathlib import Path

import tinker
from tinker import types
from transformers import AutoTokenizer


def main() -> None:
    model_name = "Qwen/Qwen3-4B-Instruct-2507"

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=model_name)

    prompt_text = (
        "Summarize the following text in exactly 2 bullet points.\n\n"
        "Artificial intelligence improves productivity but introduces new risks.\n\n"
        "Summary:"
    )

    prompt = types.ModelInput.from_ints(
        tokenizer.encode(prompt_text, add_special_tokens=True)
    )

    params = types.SamplingParams(
        max_tokens=60,
        temperature=0.0,
        stop=["\n\n"],
    )

    result = sampling_client.sample(
        prompt=prompt,
        sampling_params=params,
        num_samples=1,
    ).result()

    decoded = tokenizer.decode(result.sequences[0].tokens)

    print(decoded)

    output_path = Path("tinker_output.json")
    output = {
        "model": model_name,
        "prompt": prompt_text,
        "output_text": decoded,
        "tokens": result.sequences[0].tokens,
        "token_count": len(result.sequences[0].tokens),
    }
    output_path.write_text(json.dumps(output, indent=2))
    print(f"Saved output to {output_path.resolve()}")


if __name__ == "__main__":
    main()
