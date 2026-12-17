"""Infer supported S1 observation/action contracts from trusted local metadata."""
from pathlib import Path
import dataclasses
import json


@dataclasses.dataclass(frozen=True)
class Profile:
    space: str = 'joint25'
    dimension: int = 25
    norm_path: str | None = None

    @property
    def action_space(self):
        return 'absolute_' + self.space

    @property
    def grippers(self):
        return (18, 28) if self.space == 'cartesian29' else (14, 22)


def detect_profile(checkpoint, norm_path=None):
    import torch
    checkpoint = Path(checkpoint)
    metadata_path = checkpoint / 'metadata.pt'
    config = {}
    if metadata_path.is_file():
        # Checkpoints and their metadata are trusted local artifacts.
        config = torch.load(metadata_path, map_location='cpu', weights_only=False).get('config', {})
        if not isinstance(config, dict):
            config = dataclasses.asdict(config)
    data = config.get('data', {})
    structure = str(data.get('repack_transforms', {}))
    if 'cartesian_so3_dict.cartesian_pose_state' not in structure:
        if 'cartesian' in structure:
            raise ValueError('Unsupported Cartesian checkpoint representation')
        return Profile()
    dims = data.get('repack_transforms', {}).get('inputs', [])
    selected = [item['dim'] for item in dims if 'dim' in item]
    if not selected or selected[0] != [list(range(29)), list(range(29))]:
        raise ValueError('Cartesian checkpoint must select the first 29 state/action dimensions')
    if data.get('use_so3') != [True, True] or not data.get('norm_state_path'):
        raise ValueError('Unsupported Cartesian checkpoint transform configuration')
    candidates = [Path(norm_path)] if norm_path else [
        checkpoint / 'norm_stats.json', checkpoint.parent / 'norm_stats.json',
        Path(data['norm_state_path']),
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('Original Cartesian normalization stats missing; pass --norm-stats FILE')
    stats = json.loads(path.read_text())['norm_stats']
    for key in ('state', 'actions'):
        if any(len(stats[key][name]) != 32 for name in ('mean', 'std', 'q01', 'q99')):
            raise ValueError('Cartesian checkpoint requires its original 32D padded normalization stats')
    return Profile('cartesian29', 29, str(path.resolve()))


def create_cartesian_policy(config, checkpoint, profile, device):
    import numpy as np
    from openpi import transforms
    from openpi.policies.policy import Policy
    from openpi.training.config import ModelTransformFactory
    from openpi.shared.normalize import deserialize_json
    from robot_geometry import restore_cartesian_actions

    class Inputs:
        def __call__(self, data):
            keys = {'base_0_rgb': 'cam_high', 'left_wrist_0_rgb': 'cam_left_wrist', 'right_wrist_0_rgb': 'cam_right_wrist'}
            return {
                'image': {dest: np.asarray(data['images'][src]).transpose(1, 2, 0) for dest, src in keys.items()},
                'image_mask': {dest: np.True_ for dest in keys},
                'state': np.pad(data['state'], (0, 3)), 'prompt': data['prompt'],
            }

    class Outputs:
        def __call__(self, data):
            return {'actions': restore_cartesian_actions(data['state'], data['actions'])[:, :29]}

    stats = deserialize_json(Path(profile.norm_path).read_text())
    model = config.model.load_pytorch(config, str(Path(checkpoint) / 'model.safetensors'))
    return Policy(model, transforms=[Inputs(), transforms.Normalize(stats, use_quantiles=True),
                                    *ModelTransformFactory()(config.model).inputs],
                  output_transforms=[transforms.Unnormalize(stats, use_quantiles=True), Outputs()],
                  is_pytorch=True, pytorch_device=device)
