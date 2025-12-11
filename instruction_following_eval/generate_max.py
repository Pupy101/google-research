import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from tqdm import tqdm

from instruction_following_eval.utils import (
    DIR, create_model, load_data, load_processed_prompts, process
)


def main() -> None:
    output = DIR / "data" / "input_respose_giga_max.jsonl"
    model = create_model(model="GigaChat-2-Max")
    data = load_data()
    processed_prompts = load_processed_prompts(output)
    mode = "a" if processed_prompts else "w"

    with open(output, mode=mode) as fp, ThreadPoolExecutor(max_workers=5) as executor:
        function = partial(process, model=model, fp=fp, processed_prompts=processed_prompts)
        list(tqdm(executor.map(function, data), total=len(data)))


if __name__ == "__main__":
    main()
