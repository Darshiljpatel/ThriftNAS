"""Small training-set smoke test. Run with python -m scripts.diagnose_robustness."""

import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms.functional import gaussian_blur, normalize

from thriftnas.models.genotypes import load_genotype
from thriftnas.models.retrain_net import build_network


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    genotype = load_genotype("results/search_lam0.01/genotype.json")
    model = build_network(36, 10, 8, genotype)
    state = torch.load(
        "results/retrain_lam0.01/model_weights.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.eval().to(device)

    # Sample after initialization to reproduce the original diagnostic RNG sequence.
    dataset = CIFAR10("data", train=True)
    indices = torch.randperm(len(dataset))[:256]
    images = torch.tensor(dataset.data[indices]).permute(0, 3, 1, 2).float() / 255
    labels = torch.tensor(dataset.targets)[indices]
    partner = torch.arange(len(images)).roll(1)
    for _ in range(len(images)):
        same = labels[partner] == labels
        if not same.any():
            break
        partner[same] = (partner[same] + 1) % len(images)
    else:
        raise ValueError("The sample must contain at least two distinct classes.")

    blend = (images + images[partner]) / 2
    pairs = torch.stack([labels, labels[partner]], dim=1).sort().values
    cases = [
        ("clean", images, labels[:, None]),
        ("blur", gaussian_blur(images, 5, 1.0), labels[:, None]),
        ("blend", blend, pairs),
        ("blurred blend", gaussian_blur(blend, 5, 1.0), pairs),
    ]
    print(f"Training-set diagnostic on {device}. Pair inputs use forced top two.")
    for name, batch, target in cases:
        inputs = normalize(batch, [0.4914, 0.4822, 0.4465], [0.247, 0.2435, 0.2616])
        logits = torch.cat([model(x.to(device)).cpu() for x in inputs.split(32)])
        predicted = logits.topk(target.size(1)).indices.sort().values
        correct = int((predicted == target).all(dim=1).sum())
        print(f"{name}: {correct}/{len(images)} ({correct / len(images):.1%})")


if __name__ == "__main__":
    main()
