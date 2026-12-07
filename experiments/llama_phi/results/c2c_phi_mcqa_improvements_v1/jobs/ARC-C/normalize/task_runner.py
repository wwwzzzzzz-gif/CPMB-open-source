"""Isolated C2C MCQA entry point. Default is a check without optimizer steps."""
import argparse, json, math, os, random, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))

def parse_label(raw, labels):
    for chars in ["".join(labels), "".join(labels).lower()]:
        m = re.search(r"\b([" + re.escape(chars) + r"])\b", raw.strip())
        if m:
            return m.group(1).upper()
    return ""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["check", "train", "eval"], default="check")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["kind"] != "mcqa":
        raise ValueError("Use entry.py train_qasper for long-form QA")
    if args.mode == "eval" and args.checkpoint is None:
        raise ValueError("Evaluation requires an explicitly supplied trained checkpoint")
    os.environ["C2C_PHI_BACKEND"] = cfg["phi_attention_backend"]
    os.environ["C2C_NATIVE_STOPS"] = str(int(cfg["native_stops"]))
    import phi_c2c_compat as compat
    import research_extensions
    import torch
    from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel
    from cpmb.data.train_dataset import CPMBTrainDataset
    seed = cfg["training"]["seed"]
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    data = ROOT / "data" / cfg["dataset"]
    model = C2CFactPrefixModel(
        sender_model_name_or_path=cfg["models"]["sender"],
        receiver_model_name_or_path=cfg["models"]["receiver"],
        device="cuda", sender_layer_indices=cfg["sender_layers"],
        receiver_layer_indices=cfg["receiver_layers"], fuser_rank=cfg["fuser_rank"],
        max_seq_len=cfg["max_sender_input_length"],
        c2c_target_comm_bytes_bf16=cfg["target_bf16_payload_bytes"],
        cpmb_slots=cfg["cpmb_slots"], cpmb_latent_dim=cfg["latent_dim"],
        sender_sees_receiver_text=True, torch_dtype_name=cfg["torch_dtype"], normalize_kv=cfg["normalize_kv"])
    model.research_config = cfg["research"]
    if args.checkpoint:
        model.load_trainable_checkpoint(args.checkpoint)
    if args.mode == "check":
        from dataclasses import replace
        sample = CPMBTrainDataset(data / "train.jsonl", max_samples=1).samples[0]
        model.eval()
        with torch.no_grad():
            out = model.compute_option_scores([sample], option_labels=[c["label"] for c in sample.choices])
        assert torch.isfinite(out.option_scores).all()
        # Synthetic debug case only; no formal dataset rows are changed.
        five = replace(sample, choices=[{"label": c, "text": "debug " + c} for c in "ABCDE"], answer="E")
        out = model.forward_option_ce([five]); out.loss.backward()
        norm = math.sqrt(sum(float(p.grad.float().square().sum()) for p in model.trainable_parameters() if p.grad is not None))
        assert math.isfinite(norm) and norm > 0 and out.option_scores.shape[-1] == 5
        assert all(not p.requires_grad for p in model.loaded_receiver_model.model.parameters())
        write_json(ROOT / "checks" / (cfg["dataset"] + "_runner_check.json"), {
            "passed": True, "five_option_debug_checked": True,
            "loss": float(out.loss.detach()), "gradient_norm": norm,
            "no_optimizer_steps": True, "budget": model.get_budget_config()})
        compat.save_audit(cfg["dataset"] + "_runner_check")
        print("Runner check passed; no optimizer steps", flush=True)
        return
    output = ROOT / "runs" / cfg["dataset"]
    if args.mode == "train" and output.exists():
        raise FileExistsError("Refusing to overwrite existing training directory: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    def evaluate(split, destination):
        samples = CPMBTrainDataset(data / (split + ".jsonl")).samples
        records, correct = [], 0
        model.eval()
        with torch.no_grad():
            for i, sample in enumerate(samples):
                labels = [c["label"] for c in sample.choices]
                if cfg["evaluation"]["scoring"] == "generate":
                    raw, metrics = model.generate_choices([sample], max_new_tokens=cfg["evaluation"]["max_new_tokens"])
                    prediction, scores = parse_label(raw, labels), None
                else:
                    result = model.compute_option_scores([sample], option_labels=labels)
                    values = result.option_scores[0].float().cpu().tolist()
                    scores = dict(zip(labels, values)); prediction = labels[max(range(len(values)), key=values.__getitem__)]
                    raw, metrics = prediction, result.metrics
                is_correct = prediction == sample.answer.strip().upper()
                correct += is_correct
                records.append({"id": sample.id, "gold": sample.answer, "prediction": prediction,
                                "raw_output": raw, "option_scores": scores, "correct": is_correct,
                                "estimated_payload_bytes": metrics.get("actual_estimated_comm_bytes_bf16")})
                if (i + 1) % 100 == 0:
                    print(json.dumps({"stage": split, "done": i+1, "total": len(samples)}), flush=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(json.dumps(row, ensure_ascii=False) + chr(10) for row in records))
        return {"correct": correct, "total": len(samples), "accuracy": correct / len(samples),
                "scoring": cfg["evaluation"]["scoring"]}
    if args.mode == "eval":
        destination = output / "formal"
        if (destination / "predictions.jsonl").exists():
            raise FileExistsError("Refusing to overwrite predictions")
        summary = evaluate("test", destination / "predictions.jsonl")
        summary["checkpoint"] = str(args.checkpoint)
        write_json(destination / "summary.json", summary)
    else:
        tr = cfg["training"]
        samples = CPMBTrainDataset(data / "train.jsonl").samples
        params = list(model.trainable_parameters())
        optimizer = torch.optim.AdamW(params, lr=tr["learning_rate"], weight_decay=tr["weight_decay"])
        accumulation = tr["gradient_accumulation_steps"]
        updates = math.ceil(len(samples) / accumulation) * tr["epochs"]
        warmup = max(1, int(updates * tr["warmup_ratio"]))
        def schedule(step):
            return step / warmup if step < warmup else max(0., (updates-step) / max(1, updates-warmup))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        write_json(output / "config.json", cfg)
        write_json(output / "parameters.json", model.get_parameter_summary().__dict__)
        best, step = -1., 0
        rng = random.Random(seed)
        for epoch in range(tr["epochs"]):
            order = list(range(len(samples))); rng.shuffle(order)
            model.train()
            for start in range(0, len(order), accumulation):
                group = order[start:start+accumulation]
                optimizer.zero_grad(set_to_none=True)
                for index in group:
                    loss = model.forward_option_ce([samples[index]]).loss
                    if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
                    (loss / len(group)).backward()
                torch.nn.utils.clip_grad_norm_(params, tr["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); step += 1
                if step % 10 == 0:
                    print(json.dumps({"epoch": epoch+1, "update": step, "updates_total": updates,
                                      "loss": float(loss.detach()), "wall_time": time.time()}), flush=True)
            validation = evaluate("validation", output / ("validation_epoch" + str(epoch+1) + ".jsonl"))
            write_json(output / ("validation_epoch" + str(epoch+1) + ".json"), validation)
            if validation["accuracy"] > best:
                best = validation["accuracy"]
                model.save_trainable_checkpoint(output / "checkpoint_best.pt", step=step, epoch=epoch+1,
                                                extra_state={"validation": validation, "run_config": cfg})
            model.train()
        model.save_trainable_checkpoint(output / "checkpoint_final.pt", step=step, epoch=tr["epochs"],
                                        extra_state={"run_config": cfg})
        write_json(output / "training_complete.json", {"updates": step, "best_validation_accuracy": best})
    compat.save_audit(cfg["dataset"] + "_" + args.mode)

if __name__ == "__main__":
    main()
