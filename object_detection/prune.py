# Removes the least important channels of every layer of a trained model.
# Usage: python prune.py <model.pt> <share of channels, e.g. 0.25> <out.pt>
import sys
import torch
import torch_pruning as tp


def main():
    ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    model, share = ckpt["model"].float().eval(), float(sys.argv[2])
    for p in model.parameters():
        p.requires_grad_(True)
    x = torch.rand(1, 3, 256, 256)
    heads = [*model.head.reg_preds, *model.head.obj_preds, *model.head.cls_preds]
    count = lambda: tp.utils.count_ops_and_params(model, x)
    before = count()
    tp.pruner.MagnitudePruner(model, x, importance=tp.importance.GroupMagnitudeImportance(p=2),
                              pruning_ratio=share, ignored_layers=heads, round_to=4).step()
    after = count()
    print(f"{before[0] / 1e6:.0f}M MACs, {before[1] / 1e3:.0f}K parameters -> "
          f"{after[0] / 1e6:.0f}M MACs, {after[1] / 1e3:.0f}K parameters")
    torch.save({"model": model, "size": ckpt["size"]}, sys.argv[3])


if __name__ == "__main__":
    main()
