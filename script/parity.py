"""The Python half of script/parity.rb: rpeft's own Python backend, with the run's chance fixed.

Run by script/parity.rb with the path of a JSON file that says what to do. It uses rpeft's bundled
backend (rpeft_backend) for everything it can, so that what is compared is what rpeft runs:

- the dataset as rpeft tokenizes it (_data.load_tokenized_dataset), written out for the comparison;
- the model with PEFT's LoRA on it (_training._apply_lora), with no dropout, and its adapter as PEFT
  drew it saved before any step (the start rpeft-torobi is given);
- the Trainer rpeft builds (_training._build_trainer), with a log line every step and the order of
  the examples in each epoch given rather than drawn.
"""

import json
import os
import shutil
import sys


def main(job_path):
    with open(job_path) as f:
        job = json.load(f)
    sys.path.insert(0, job["rpeft_python"])

    import torch

    from rpeft_backend import _data, _device, _models, _training

    out = job["out_dir"]
    resolved = _device.resolve_device(None)
    device, dtype = resolved["device"], resolved["dtype"]
    tokenizer, model = _models.load_tokenizer_and_model(job["model_dir"], dtype=dtype, device=device)

    dataset, skipped = _data.load_tokenized_dataset(
        job["dataset"],
        tokenizer,
        text_field="text",
        max_length=job["max_length"],
        dataset_format=job["format"],
        train_on_prompt=False,
    )
    with open(os.path.join(out, "python_examples.json"), "w") as f:
        examples = [{"input_ids": e["input_ids"], "labels": e["labels"]} for e in dataset]
        json.dump({"examples": examples, "skipped": skipped}, f)

    lora = {"r": job["rank"], "alpha": job["alpha"], "dropout": 0.0, "target_modules": None}
    token_rows = _training._token_rows({"dataset_format": job["format"]}, tokenizer, model, None)
    torch.manual_seed(job["seed"])
    model, _targets, _counts = _training._apply_lora(model, lora, token_rows)
    model.save_pretrained(os.path.join(out, "initial"))

    config = {
        "output_dir": os.path.join(out, "python"),
        "epochs": job["epochs"],
        "batch_size": job["batch_size"],
        "learning_rate": job["learning_rate"],
        "logging_steps": 1,
        "seed": job["seed"],
    }
    trainer = _training._build_trainer(model, tokenizer, dataset, None, config, device, dtype)
    sampler = GivenOrder(job["order"])
    trainer._get_train_sampler = lambda *args, **kwargs: sampler
    trainer.train()

    model.save_pretrained(config["output_dir"])
    shutil.rmtree(_training._trainer_dir(config["output_dir"]), ignore_errors=True)
    history = [
        {"step": log["step"], "loss": log["loss"], "learning_rate": log["learning_rate"]}
        for log in trainer.state.log_history
        if "loss" in log
    ]
    with open(os.path.join(out, "python_run.json"), "w") as f:
        json.dump({"history": history, "order": sampler.given, "device": device, "dtype": dtype}, f)


class GivenOrder:
    """The examples of each epoch in the order given, one list per epoch, as a sampler. What it gave
    is kept, so that the comparison can see the Trainer took the order it was given."""

    def __init__(self, order):
        self.order = order
        self.given = []

    def __len__(self):
        return len(self.order[0])

    def __iter__(self):
        indices = self.order[min(len(self.given), len(self.order) - 1)]
        self.given.append(list(indices))
        return iter(indices)


if __name__ == "__main__":
    main(sys.argv[1])
