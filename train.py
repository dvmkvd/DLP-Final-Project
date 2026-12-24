"""Train Stage 1 (mask generator: SADFM or CFMG) or Stage 2 (ORNet).

Based on train.py of "Beyond the Ground Truth" (Ryou et al., CVPR 2026). See scripts/ for the
settings we used.

  Stage 1:  loss = (1 - lambda^2) * MSE(enhanced, GT) - 0.1 * lambda^2 * (TOPIQ + MUSIQ / 100 + MANIQA)
  Stage 2:  loss = L2(ORNet(GT, lambda), enhanced GT)      with the Stage 1 network frozen
"""
import argparse
import glob
import os
import random
import re

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from diffusers.optimization import get_scheduler
from pyiqa import create_metric
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from arch.builder import add_arch_args, build_mask_generator, build_ornet, enhance, load_weights
from dataloaders.lqgt_dataset import EnhancedGTDataset


def parse_args(argv=None):
    str_list = lambda s: s.split(",")
    int_list = lambda s: [int(x) for x in s.split(",")]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, required=True, choices=[1, 2])
    p.add_argument("--output_dir", required=True)
    add_arch_args(p)
    p.add_argument("--mask_generator", help="Stage 2: checkpoint of the Stage 1 network")
    p.add_argument("--stage2_loss", default="l2", choices=["l2", "l1"], help="l2 = Eq. (5) of the paper")
    p.add_argument("--fidelity_weight", type=float, default=0.0,
                   help="Stage 2: weight of LPIPS + DISTS to the original GT (the released code uses 0.03)")
    # data: comma-separated txt lists, one per dataset, in the same order everywhere
    p.add_argument("--gt", type=str_list, required=True)
    p.add_argument("--sr2x", type=str_list, required=True)
    p.add_argument("--sr3x", type=str_list, required=True)
    p.add_argument("--sr4x", type=str_list, required=True)
    p.add_argument("--repeats", type=int_list, default=[1], help="how often each dataset appears per epoch, e.g. 1,15")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=8)
    # optimisation
    p.add_argument("--max_steps", type=int, required=True)
    p.add_argument("--batch_size", type=int, required=True)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--mixed_precision", default="no", choices=["no", "fp16", "bf16"])
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    # logging and checkpoints
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint in output_dir")
    args = p.parse_args(argv)
    if args.stage == 2 and not args.mask_generator:
        p.error("--stage 2 needs --mask_generator")
    return args


def worker_init_fn(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def frozen_metric(name, accelerator):
    net = create_metric(name, as_loss=True, device=accelerator.device)
    net.requires_grad_(False)
    return accelerator.prepare(net)


def resume(ckpt_dir, model, optimizer, scheduler):
    """Load the newest checkpoint and return its step (0 if there is none)."""
    step_of = lambda path: int(re.findall(r"_(\d+)\.pkl$", path)[0])
    ckpts = sorted(glob.glob(f"{ckpt_dir}/model_train_*.pkl"), key=step_of)
    if not ckpts:
        return 0
    step = step_of(ckpts[-1])
    model.load_state_dict(torch.load(ckpts[-1], map_location="cpu", weights_only=True))
    opt_path = f"{ckpt_dir}/optimizer_last.pt"
    if os.path.exists(opt_path):
        opt = torch.load(opt_path, map_location="cpu", weights_only=True)
        if opt["step"] == step:
            optimizer.load_state_dict(opt["state"])
    for _ in range(step):
        scheduler.step()
    print(f"resumed from {ckpts[-1]}")
    return step


def main(args):
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum, mixed_precision=args.mixed_precision,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    writer = None
    if accelerator.is_main_process:
        os.makedirs(ckpt_dir, exist_ok=True)
        writer = SummaryWriter(os.path.join(args.output_dir, "logs"))

    # networks
    if args.stage == 1:
        model, teacher = build_mask_generator(args), None
        iqa = {name: frozen_metric(name, accelerator) for name in ("topiq_nr", "musiq", "maniqa-pipal")}
    else:
        teacher = load_weights(build_mask_generator(args), args.mask_generator)
        teacher = teacher.to(accelerator.device).eval().requires_grad_(False)
        model = build_ornet()
        fidelity = [frozen_metric(n, accelerator) for n in ("lpips", "dists")] if args.fidelity_weight > 0 else []
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_proc = accelerator.num_processes
    scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=args.warmup_steps * n_proc,
                              num_training_steps=args.max_steps * n_proc)

    # data
    lists = {k: getattr(args, k) for k in ("gt", "sr2x", "sr3x", "sr4x")}
    dataset = EnhancedGTDataset(lists, args.repeats, args.resolution)
    set_seed(args.seed)                                      # the data order does not depend on the networks above
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.num_workers, worker_init_fn=worker_init_fn)
    print(f"{len(dataset)} samples per epoch")
    loader, model, optimizer, scheduler = accelerator.prepare(loader, model, optimizer, scheduler)

    step = resume(ckpt_dir, accelerator.unwrap_model(model), optimizer, scheduler) if args.resume else 0
    if step:
        set_seed(args.seed + step)                           # otherwise the same data and lambdas would repeat
    bar = tqdm(total=args.max_steps, initial=step, desc=f"stage {args.stage}",
               disable=not accelerator.is_local_main_process)
    micro_step = 0
    while step < args.max_steps:
        for batch in loader:
            # one lambda per optimizer step, shared by the accumulated micro-batches
            if micro_step % args.grad_accum == 0:
                lam = torch.rand(1).item()
            micro_step += 1

            with accelerator.accumulate(model):
                gt, srs = batch["gt"], [batch["sr2x"], batch["sr3x"], batch["sr4x"]]
                if args.stage == 1:
                    pred = enhance(model, args, gt, srs, lam).float()
                    quality = 0.1 * (iqa["topiq_nr"](pred).mean() + iqa["musiq"](pred).mean() / 100
                                     + iqa["maniqa-pipal"](pred).mean())
                    loss = F.mse_loss(pred, gt.float()) * (1 - lam * lam) - quality * lam * lam
                else:
                    with torch.no_grad():
                        target = enhance(teacher, args, gt, srs, lam).clamp(-1, 1)
                    pred = model(gt * 0.5 + 0.5, c=lam).clamp(0, 1) * 2 - 1
                    loss = (F.mse_loss if args.stage2_loss == "l2" else F.l1_loss)(pred.float(), target.float())
                    for metric in fidelity:
                        loss = loss + args.fidelity_weight * metric(pred.float(), gt.float()).mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if not accelerator.sync_gradients:
                continue
            step += 1
            bar.update(1)
            if accelerator.is_main_process:
                if step % args.log_every == 0:
                    print(f"step {step}: loss {loss.item():.5f} (lambda {lam:.2f})", flush=True)
                    writer.add_scalar("loss", loss.item(), step)
                if step % args.save_every == 0 or step == args.max_steps:
                    accelerator.unwrap_model(model).save_model(f"{ckpt_dir}/model_train_{step}.pkl")
                    torch.save({"step": step, "state": optimizer.state_dict()}, f"{ckpt_dir}/optimizer_last.pt")
            if step >= args.max_steps:
                break
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
