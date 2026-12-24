"""Build / load the networks, and one function to make the enhanced GT with either mask generator."""
import torch

from arch.CFMG_arch import CFMG
from arch.ORNet_arch import ORNet
from arch.sadfm_arch import SADFM


def add_arch_args(parser):
    parser.add_argument("--arch", default="sadfm", choices=["sadfm", "cfmg"],
                        help="Stage 1 mask generator: sadfm (ours) or cfmg (original paper)")
    parser.add_argument("--no_trust_map", action="store_true",
                        help="sadfm ablation: directional bands + per-pixel weights only")
    parser.add_argument("--num_angles", type=int, default=4, help="sadfm: orientations per ring (1 = none)")
    parser.add_argument("--global_weights", action="store_true", help="sadfm ablation: one set of weights per image")


def build_mask_generator(args):
    if args.arch == "cfmg":
        return CFMG(img_channel=7, output_channel=4, width=32, middle_blk_num=1,
                    enc_blk_nums=[1, 1, 1, 1], dec_blk_nums=[1, 1, 1, 1])
    return SADFM(num_angles=args.num_angles, spatial=not args.global_weights, trust_map=not args.no_trust_map)


def build_ornet():
    return ORNet(img_channel=4, width=64, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 1], dec_blk_nums=[1, 1, 1, 1])


def load_weights(net, path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("params", sd)
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    return net


def enhance(net, args, gt, srs, lam):
    """Enhanced GT. gt and srs (2x, 3x, 4x) are in [-1, 1]; the result is not clamped."""
    gt01, imgs = gt * 0.5 + 0.5, [gt, *srs]
    if args.arch == "sadfm":
        return net(gt01, c=lam, imgs=imgs)[0]
    # CFMG: one ring mask per source, applied to the whole spectrum
    weights, _ = net(gt01, c=lam)
    freq = 0
    for i, img in enumerate(imgs):
        spec = torch.fft.fftshift(torch.fft.fftn(img, dim=(-2, -1), norm="ortho"), dim=(-2, -1))
        freq = freq + spec * weights[:, i].unsqueeze(1)
    return torch.fft.ifftn(torch.fft.ifftshift(freq, dim=(-2, -1)), dim=(-2, -1), norm="ortho").real
