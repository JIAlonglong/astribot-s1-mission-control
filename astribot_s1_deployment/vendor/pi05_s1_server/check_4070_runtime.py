#!/usr/bin/env python3
"""Check Pi0.5 runtime imports and basic CUDA/BF16 operation on the target PC."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'openpi' / 'src'))
sys.path.insert(0, str(HERE / 'openpi_client' / 'src'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=None)
    args = p.parse_args()
    print('Python:', sys.version.split()[0], sys.executable)
    import torch
    import transformers
    print('PyTorch:', torch.__version__, 'bundled CUDA runtime:', torch.version.cuda)
    print('Transformers:', transformers.__version__)
    if transformers.__version__ != '4.53.2':
        raise SystemExit('Expected OpenPi-pinned transformers==4.53.2')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable to PyTorch; check NVIDIA driver and torch wheel.')
    torch.cuda.init()
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    free, total = torch.cuda.mem_get_info(device)
    print(f'GPU: {props.name}; capability={capability[0]}.{capability[1]}; VRAM={total/2**30:.2f} GiB; free={free/2**30:.2f} GiB')
    if capability < (8, 0):
        raise SystemExit('Pi0.5 BF16 runtime needs an Ampere-or-newer GPU; RTX 4070 should report 8.9.')
    if not torch.cuda.is_bf16_supported():
        raise SystemExit('GPU/runtime does not report BF16 support, but this Pi0.5 checkpoint uses BF16.')
    x = torch.randn((512, 512), device=f'cuda:{device}', dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    if not torch.isfinite(y).all():
        raise SystemExit('CUDA BF16 matmul returned nonfinite values.')
    del x, y
    print('CUDA BF16 matmul: OK')
    # Verify the specific Hugging Face architecture patched by OpenPi imports.
    from transformers.models.paligemma.modeling_paligemma import PaliGemmaForConditionalGeneration
    print('PaliGemma Transformers import: OK', PaliGemmaForConditionalGeneration.__name__)
    # This validates the S1 preprocessing/output adapter and OpenPi runtime imports.
    from s1_pi05 import S1Inputs, S1Outputs, make_config
    from openpi.policies.policy_config import create_trained_policy  # noqa: F401
    print('S1/OpenPi inference imports: OK; action horizon:', make_config('runtime_check').model.action_horizon)
    if args.checkpoint:
        from pathlib import Path
        ckpt = Path(args.checkpoint).expanduser()
        model = ckpt / 'model.safetensors'
        stats = ckpt / 'assets/local_s1_joint25/norm_stats.json'
        if not model.is_file() or not stats.is_file():
            raise SystemExit(f'Checkpoint must contain {model} and {stats}')
        print('Checkpoint files: OK')
    if free < 8 * 2**30:
        print('WARNING: less than 8 GiB free GPU memory before model load; Pi0.5 may OOM on this card.')
    print('Environment check passed. Start the server and make one /infer smoke request next.')


if __name__ == '__main__':
    main()
