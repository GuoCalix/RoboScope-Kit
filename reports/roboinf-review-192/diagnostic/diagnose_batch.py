"""One saved policy observation, fixed per-lane noise, no simulation or scoring."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from roboinf_benchmark.contracts import Observation
from roboinf_benchmark.policies.adapters import Gr00t


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observation", "checkpoint", "endpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    module_spec = importlib.util.spec_from_file_location("public_endpoint", args.endpoint)
    endpoint_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(endpoint_module)
    with np.load(args.observation, allow_pickle=False) as data:
        obs = Observation({k: data[k] for k in ("head", "left_wrist", "right_wrist")},
                          data["joints"], data["eef"], 0, 0.0).checked_copy()
        short = str(data["instruction"].item())
    long = short + " " + " ".join([short] * 3)
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(args.checkpoint), device="cuda:0", strict=True)
    head = policy.model.action_head
    assert not head.config.strict_vl_padding_mask and not head.mask_vl_padding
    assert not isinstance(head.vl_self_attention, torch.nn.Identity)
    assert not head.vl_self_attention.config.positional_embeddings
    server = endpoint_module.SharedEndpoint(policy, 0, 2)
    adapter = Gr00t(None)
    outputs, calls, offsets = {}, [], {}
    for mask in (False, True):
        # Equivalent to the config-derived branches in Gr00tN1d7ActionHead.__init__.
        head.config.strict_vl_padding_mask = head.mask_vl_padding = mask
        for name, prompts in (("alone", [short]), ("copy", [short, short]), ("long", [short, long])):
            handles, observations, noise, tokens = [], [], [], []
            for text in prompts:
                adapter.instruction = text
                observations.append(adapter.encode(obs))
                handles.append(server.reset({"session_protocol": 1, "policy_seed": 0})["episode"])
            draw = torch.randn
            process = head.process_backbone_output

            def draw_and_record(*args, **kwargs):
                x = draw(*args, **kwargs)
                if kwargs.get("generator") is not None:
                    noise.append(digest(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()))
                return x

            def record_mask(features):
                m = features["backbone_attention_mask"].detach().cpu()
                tokens.extend(dict(width=int(row.numel()), valid=int(row.sum()), first_valid=int(row.nonzero()[0]))
                              for row in m)
                return process(features)

            with patch.object(torch, "randn", draw_and_record), patch.object(head, "process_backbone_output", record_mask):
                replies = server.get_actions(handles, observations)
            for h in handles:
                server.end_episode(h)
            assert len(noise) == len(tokens) == len(prompts) and len(set(noise)) == 1
            x = adapter.decode(replies[0])
            key = f"{name}-mask{int(mask)}"
            outputs[key] = x[:20, [0,1,2,3,4,5,7,8,9,10,11,12]].astype(np.float64)
            calls.append(dict(name=key, noise=noise, tokens=tokens, action_sha256=digest(x.tobytes())))
    assert len({h for call in calls for h in call["noise"]}) == 1
    for a, b in (("copy-mask0","alone-mask0"), ("long-mask0","alone-mask0"), ("long-mask0","copy-mask0"),
                 ("copy-mask1","alone-mask1"), ("long-mask1","alone-mask1"), ("long-mask1","copy-mask1"),
                 ("alone-mask1","alone-mask0")):
        delta = np.abs(outputs[a]-outputs[b])
        offsets[f"{a} vs {b}"] = dict(mean_rad=float(delta.mean()), max_rad=float(delta.max()),
                                      joint_mean_rad=delta.mean(axis=0).tolist())
    args.output.write_text(json.dumps(dict(observation_sha256=digest(args.observation.read_bytes()),
                           short=short, long=long, use_alternate_vl_dit=head.config.use_alternate_vl_dit,
                           seed=0, calls=calls, comparisons=offsets), indent=2)+"\n")


if __name__ == "__main__":
    main()
